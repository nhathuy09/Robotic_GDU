"""Decide when a sign that has been read applies: at the first turning after it.

A sign is readable from 70 cm away, with other side roads possibly in between.
"""
import math

import cv2
import numpy as np

from .corridor import shift
from .perspective import SCALE, SIZE

ACT_CM = 32.        # a sign beside the road applies from here on
KEEP_CM = 450.      # forget an obeyed sign after this distance
KEEP_SEC = 40.


class SignGate:
    def __init__(self, view):
        self.view = view
        self.active = None
        self.pending = None     # label waiting for the car to get close
        self.clear()

    def clear(self):
        self.active = self.pending = None
        self.where, self.lift = None, 1.
        self.track, self.travel = [], 0.
        self.since, self.age = 0., 0.

    def consume(self, turned):
        """A pivot obeyed the sign. A plain corner on the way does not use it up."""
        if turned == self.active:
            self.active = None

    def ground(self, box):
        """Floor point under the lower edge of the sign, (right, forward) cm."""
        x, y, w, h = box
        point = np.float32([[[x+w/2, y+h]]])
        u, v = cv2.perspectiveTransform(point, self.view.matrix)[0, 0]
        s = self.view.axle_offset_cm+(SIZE-v)/SCALE
        return np.array([(u-SIZE/2)/SCALE, s]) if 0 < s < 400 else None

    def update(self, label, box, confirmed, moved, dt, half=20., junction=None):
        """label/box: this frame's reading. confirmed: label that won the vote."""
        step = moved[0] if moved else 0.
        self.since += step
        self.age += dt
        self.travel += step
        if self.where is not None and moved:
            self.where = shift(self.where[None], moved)[0]
        if label and label == confirmed and box is not None:
            seen = self.ground(box)
            if seen is not None:
                if label != self.pending or not self.track or self.travel-self.track[-1][0] > 12:
                    if label != self.pending:
                        self.track = []
                    self.pending, self.lift = label, 1.
                self.track.append((self.travel, float(np.hypot(*seen))))
                # A raised sign looks too far away by a constant factor. Coming
                # 10 cm closer then shortens the apparent distance by more.
                first = self.track[0]
                if self.travel-first[0] > 6:
                    self.lift = min(2.2, max(1., (first[1]-self.track[-1][1])/(self.travel-first[0])))
                self.where = seen/self.lift
        if self.pending and self.where is not None:
            x, s = self.where
            facing = abs(x) < .9*half       # stands across the road, behind a junction
            near = s < ACT_CM
            at_junction = junction is not None and s < junction['distance']+half+25
            if moved is None or facing or near or at_junction:
                self.active, self.pending = self.pending, None
                self.since = self.age = 0.
                self.track = []
        if self.active and (self.since > KEEP_CM or self.age > KEEP_SEC):
            self.active = None
        return self.active

    @property
    def distance(self):
        return round(float(math.hypot(*self.where)), 1) if self.pending and self.where is not None else None
