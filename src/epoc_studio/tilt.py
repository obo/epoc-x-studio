"""Head tilt (nod and sideways tilt) from a headset's accelerometer, relative to the wearer's base posture.

The accelerometer reads the "up" direction in the sensor's own axes (+1 g along the axis that points up). The head's
ear-to-ear axis L ("left") is a fixed axis of the headset: EPOC-X +MOT0, Muse -ay. A nod is a rotation about it, so
whatever the headset's position or the base posture, the nod angle is the angle between the base "up" vector b and the
current one a after removing their L components (that is the rotation about L); a sideways tilt is the change of the L
component itself:

    pitch = angle from b to a in the plane perpendicular to L, positive for nose down (the head nods forward)
    roll  = asin(L.a) - asin(L.b), positive for right ear down

"Forward" in that plane is F = L x U for right-handed sensor axes (U = b without its L component). Evidence: recordings where
the logged activity tells the head posture (head-down "Reading" vs head-up "Watching slides") moved MOT2 (EPOC-X) and ax
(Muse) with the head-down reading higher, which is what this F gives; that the nod axis is MOT0 was seen again in fast moves
(MOT1 and MOT2 swing, MOT0 hardly).

EPOC-X: the headband ("bar") is worn over the head or behind the head, which turns the sensor by about 90 degrees about
the ear-to-ear axis. The position is guessed every GUESS_S seconds from the average gravity direction of the last GUESS_S s:

    bar over the head     gravity near -MOT1      (seen with the bar above the head: (0.08, -0.86, 0.50))
    bar behind the head   gravity near +MOT2      (seen with the bar at the back of the head: (0.66, 0.47, 0.58), a
                                                   rolled-over posture, hence the generous angle)

within MAX_ANGLE_DEG of the direction; anything else (the headset lying on a table, say) is no position: the tilt is then not
reported (valid = false). The guess names the position and restarts the base when it changes; the angles do not depend on it.

Fast moves must show as fast moves: the angles are hardly smoothed (SMOOTH_S). The base is the posture the head rests in: it
follows slowly (BASE_TAU_S) and only while the head is nearly still, so neither a fast nod nor shaking drags it along.
"""
from __future__ import annotations

import collections
import math
import threading
import time
from typing import Callable, Deque, Dict, Optional, Tuple

SMOOTH_S = 0.04          # light low-pass of the angles, only to take the sample noise off
GUESS_S = 5.0            # the headset position is guessed this often, from this much data
MAX_ANGLE_DEG = 65.0     # a position is accepted when the average gravity is within this angle of its direction
SWITCH_MARGIN = 0.2      # another position must score this much better (cosine) than the current one to take over
CALM_S = 1.0             # the head counts as still when the angles varied less than CALM_DEG over this long
CALM_DEG = 6.0
BASE_TAU_S = 60.0        # the base follows the calm posture with this time constant

EPOC_LATERAL = (1.0, 0.0, 0.0)                    # +MOT0 = left
MUSE_LATERAL = (0.0, -1.0, 0.0)                   # -ay = left
EPOC_UP = {"over": (0.0, -1.0, 0.0), "behind": (0.0, 0.0, 1.0)}     # position -> typical "up" in the sensor frame
EPOC_LABEL = {"over": "bar over the head", "behind": "bar behind the head"}
_MIN_COS = math.cos(math.radians(MAX_ANGLE_DEG))


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(v):
    n = math.sqrt(_dot(v, v))
    return (v[0] / n, v[1] / n, v[2] / n) if n > 1e-12 else None


class HeadTilt:
    def __init__(self, kind: str, on_mount: Optional[Callable[[Optional[str]], None]] = None):
        self.kind = "muse" if kind == "muse" else "epocx"
        self.lat = MUSE_LATERAL if self.kind == "muse" else EPOC_LATERAL
        self.on_mount = on_mount
        self.lock = threading.Lock()
        self.mount: Optional[str] = None       # EPOC-X: "over" / "behind" / None (not known yet)
        self.position_ok = self.kind == "muse"  # is the headset in a known position right now
        self.window: Deque[Tuple[float, float, float, float]] = collections.deque()   # (ts, a0, a1, a2), last GUESS_S s
        self.next_guess = 0.0
        self.last = 0.0            # monotonic arrival time of the last accelerometer sample (0: none yet)
        self.last_ts = 0.0         # that sample's own timestamp
        self.base = None           # unit "up" vector of the base posture, sensor frame
        self.base_final = False    # taken from a calm period (else it is the first sample)
        self.p = self.r = 0.0      # smoothed angles relative to the base, degrees
        self.recent: Deque[Tuple[float, float, float, Tuple[float, float, float]]] = collections.deque()  # ts, p, r, a

    # ---- position
    def _guess(self) -> None:
        if self.kind == "muse" or len(self.window) < 8:
            return
        n = len(self.window)
        u = _unit([sum(w[i] for w in self.window) / n for i in (1, 2, 3)])
        if u is None:
            return
        score = {k: _dot(u, up) for k, up in EPOC_UP.items()}
        best = max(score, key=score.get)
        if score[best] < _MIN_COS:
            self.position_ok = False             # no known position (table, hand): keep `mount`, report no tilt
            return
        self.position_ok = True
        old = self.mount
        if old is None or (best != old and score[best] > score[old] + SWITCH_MARGIN):
            self.mount = best
            self.base = None                     # a new position: the base starts afresh
            self.base_final = False
            self.recent.clear()
            if self.on_mount:
                try:
                    self.on_mount(best)
                except Exception:
                    pass

    # ---- angles of a unit up-vector a relative to the base b
    def _angles(self, a, b) -> Optional[Tuple[float, float]]:
        L = self.lat
        la, lb = _dot(a, L), _dot(b, L)
        ap = (a[0] - la * L[0], a[1] - la * L[1], a[2] - la * L[2])
        bp = (b[0] - lb * L[0], b[1] - lb * L[1], b[2] - lb * L[2])
        nb = math.sqrt(_dot(bp, bp)); na = math.sqrt(_dot(ap, ap))
        if nb < 0.25 or na < 0.25:               # the ear-to-ear axis is (nearly) vertical: no nod to speak of
            return None
        ub = (bp[0] / nb, bp[1] / nb, bp[2] / nb)
        fb = _cross(L, ub)                        # forward, in the plane perpendicular to L
        pitch = math.degrees(math.atan2(-_dot(fb, ap), _dot(ub, ap)))
        roll = math.degrees(math.asin(max(-1.0, min(1.0, la))) - math.asin(max(-1.0, min(1.0, lb))))
        return pitch, roll

    # ---- samples
    def push(self, reading, ts: Optional[float] = None, now: Optional[float] = None) -> None:
        """One accelerometer sample (3 numbers, in the sensor's axes, any scale). ts = the sample's own time in seconds
        (spaces the samples of one received chunk correctly); now = arrival time (monotonic), for the age of the data."""
        a_raw = [float(x) for x in reading]
        if not any(a_raw) or not all(math.isfinite(x) for x in a_raw):
            return
        now = time.monotonic() if now is None else now
        ts = now if ts is None else ts
        with self.lock:
            if self.kind == "epocx":
                self.window.append((ts, a_raw[0], a_raw[1], a_raw[2]))
                while self.window and ts - self.window[0][0] > GUESS_S:
                    self.window.popleft()
                if self.next_guess == 0.0:
                    self.next_guess = ts + 1.0            # the first guess early: after 1 s of data
                if ts >= self.next_guess:
                    self._guess()
                    self.next_guess = ts + GUESS_S
                if self.mount is None:
                    return
            a = _unit(a_raw)
            if a is None:
                return
            if self.base is None:
                self.base = a                              # provisional: replaced by the first calm second
                self.p = self.r = 0.0
            ang = self._angles(a, self.base)
            dt = max(0.0, ts - self.last_ts) if self.last else 0.0
            if ang is not None:
                k = 1.0 - math.exp(-dt / SMOOTH_S) if dt > 0 else 1.0
                self.p += (ang[0] - self.p) * k
                self.r += (ang[1] - self.r) * k
            self.last = now
            self.last_ts = ts
            # the base follows the posture only while the head is nearly still
            self.recent.append((ts, self.p, self.r, a))
            while self.recent and ts - self.recent[0][0] > CALM_S:
                self.recent.popleft()
            if len(self.recent) >= 4 and ts - self.recent[0][0] > 0.8 * CALM_S:
                ps = [x[1] for x in self.recent]
                rs = [x[2] for x in self.recent]
                if max(ps) - min(ps) < CALM_DEG and max(rs) - min(rs) < CALM_DEG:
                    m = _unit([sum(x[3][i] for x in self.recent) for i in range(3)])
                    if m is not None:
                        if not self.base_final:
                            self.base, self.base_final = m, True
                        else:
                            al = min(1.0, dt / BASE_TAU_S)
                            nb = _unit([self.base[i] + (m[i] - self.base[i]) * al for i in range(3)])
                            self.base = nb or self.base

    def snapshot(self) -> Dict:
        """For a frame: angles relative to the base, the age of the newest sample (null before the first), the EPOC-X
        position guess. valid is false before the first sample and while the headset is in no known position."""
        with self.lock:
            out: Dict = {"mount": self.mount, "mount_label": EPOC_LABEL.get(self.mount) if self.mount else None}
            if not self.last or self.base is None or not self.position_ok:
                out.update(valid=False, pitch_deg=0.0, roll_deg=0.0,
                           age_s=None if not self.last else round(time.monotonic() - self.last, 2))
                return out
            out.update(valid=True, pitch_deg=round(self.p, 2), roll_deg=round(self.r, 2),
                       age_s=round(time.monotonic() - self.last, 2))
            return out
