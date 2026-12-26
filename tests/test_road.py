"""Closed-loop checks on a drawn copy of the mat. No camera, serial or motors.

World: road 31 cm between tape centres, border tape 2.7 cm, dashes 1.9 x 9 cm
with 9 cm gaps. The car starts driving towards +y with the road centre at x=0.
"""
import math
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from handle_frame.lane import Lane
from send_control.guidance import Guidance

OFFSET, HALF, CORNER = 20., 15.5, 110.
ORIGIN = np.array([150., 60.])  # world cm of the canvas corner


def mat(kind, dashes):
    """Draw at 5 px/cm. kind: RIGHT, LEFT, T or X."""
    img = np.full((1300, 1500, 3), 215, np.uint8)

    def tape(points, width):
        px = (np.array(points, float)+ORIGIN)*5
        cv2.polylines(img, [np.int32(px.round())], False, (45, 45, 45), round(width*5))

    top, inner = CORNER+HALF, CORNER-HALF
    if kind in 'TX':
        for side in (-1, 1):
            tape([(side*140, top), (side*HALF, top), (side*HALF, 190)] if kind == 'X'
                 else [(0, top), (side*140, top)], 2.7)
        for side in (-1, 1):
            tape([(side*HALF, -50), (side*HALF, inner), (side*140, inner)], 2.7)
    else:
        side = 1 if kind == 'RIGHT' else -1
        tape([(-side*HALF, -50), (-side*HALF, top), (side*140, top)], 2.7)
        tape([(side*HALF, -50), (side*HALF, inner), (side*140, inner)], 2.7)
    if dashes:
        for y in range(-46, 92, 18):
            tape([(0, y), (0, y+9)], 1.9)
        for side in (-1, 1):
            if kind in ('T', 'X', 'RIGHT' if side > 0 else 'LEFT'):
                for x in range(20, 130, 18):
                    tape([(side*x, CORNER), (side*(x+9), CORNER)], 1.9)
    return img


def view_mask():
    """Wide-and-short camera: the visible floor widens with distance."""
    v, u = np.indices((320, 320))
    return abs(u-160)/5 <= 19+.42*(320-v)/5


def drive(kind, dashes, x=0., yaw=0., sign=None, seconds=9., sign_at=0.):
    """Return the trace of (time, x, y, yaw, state, source)."""
    world, valid = mat(kind, dashes), view_mask()
    lane = Lane(SimpleNamespace(axle_offset_cm=OFFSET, valid=valid))
    pilot = Guidance(OFFSET)
    rng = np.random.default_rng(3)
    y, yaw, dt, trace = 0., math.radians(yaw), .05, []
    motion, missed, wide_until, obeyed = None, 0, -1., False
    for i in range(int(seconds/dt)):
        now = 1+i*dt
        c, s = math.cos(yaw), math.sin(yaw)
        # BEV pixel -> car cm -> world pixel.
        to_car = np.array([[.2, 0, -32], [0, -.2, OFFSET+64], [0, 0, 1]])
        to_world = np.array([[c, s, x+ORIGIN[0]], [-s, c, y+ORIGIN[1]], [0, 0, .2]])*5
        matrix = (to_world @ to_car)[:2]
        bev = cv2.warpAffine(world, matrix, (320, 320), borderValue=(215, 215, 215),
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        bev = np.clip(bev+rng.normal(0, 5, bev.shape), 0, 255).astype(np.uint8)
        bev[~valid] = 0
        # The same wide-search rule as CameraStreamWorker.
        if missed >= 3 or pilot.lost or now-pilot.align_at < .6:
            wide_until = now+.35
        lane.pivoting, lane.approach = pilot.pose is not None, pilot.distance is not None
        seen = sign if (CORNER-y <= sign_at or not sign_at) and not obeyed else None
        path, obs, _ = lane.analyze(bev, now, now < wide_until, seen or pilot.choice, motion)
        obeyed = obeyed or bool(lane.turned)
        missed = 0 if path else missed+1
        left, right = pilot.step(path, obs, seen, now, motion, 140)
        obeyed = obeyed or pilot.consume
        # Loaded straight measurement: 65/70 gives 21 cm/s. Right turn is positive yaw.
        a, b = ((p+5*(p > 0))*.3 if k == 0 else p*.3 for k, p in enumerate((left, right)))
        turn, step = (a-b)/12*dt, (a+b)/2*dt
        x += step*math.sin(yaw+turn/2)
        y += step*math.cos(yaw+turn/2)
        yaw += turn
        motion = step, math.degrees(turn)
        trace.append((now, x, y, math.degrees(yaw), pilot.state, obs['source']))
        if abs(x) > 85 or y > 150:
            break
    return trace


class RoadTest(unittest.TestCase):
    def assert_round_corner(self, trace, side):
        straight = [t for t in trace if 30 < t[2] < 85 and abs(t[1]) < HALF]
        self.assertTrue(straight)
        self.assertLess(max(abs(t[1]) for t in straight), 5.)
        # On the exit road the position across the road is y.
        exit_road = [t for t in trace if side*t[1] > 40]
        self.assertTrue(exit_road, trace[-1])
        self.assertLess(max(abs(t[2]-CORNER) for t in exit_road), 7.)
        self.assertGreater(side*trace[-1][1], 60)

    def corners(self, dashes):
        for kind, side in (('RIGHT', 1), ('LEFT', -1)):
            for x, yaw in ((4, 0), (0, -8)):
                with self.subTest(dashes=dashes, kind=kind, x=x, yaw=yaw):
                    self.assert_round_corner(drive(kind, dashes, x, yaw), side)

    def test_corner_with_centre_dashes(self):
        self.corners(True)

    def test_corner_without_centre_dashes(self):
        self.corners(False)

    def test_t_junction_follows_sign(self):
        for dashes in (True, False):
            for sign, side in (('RIGHT', 1), ('LEFT', -1)):
                with self.subTest(dashes=dashes, sign=sign):
                    self.assert_round_corner(drive('T', dashes, sign=sign), side)

    def test_crossroads_follow_sign(self):
        for sign, side in (('RIGHT', 1), ('LEFT', -1)):
            with self.subTest(sign=sign):
                self.assert_round_corner(drive('X', True, sign=sign), side)

    def test_crossroads_straight_on(self):
        for sign in ('STRAIGHT', None):
            with self.subTest(sign=sign):
                trace = drive('X', True, sign=sign)
                self.assertGreater(trace[-1][2], 145)
                self.assertLess(max(abs(t[1]) for t in trace), 5.)

    def test_t_junction_creeps_until_sign_enters_view(self):
        # The sign becomes readable only 26 cm before the junction centre.
        trace = drive('T', False, sign='LEFT', sign_at=26.)
        self.assertIn('SEEK_SIGN', {t[4] for t in trace})
        self.assert_round_corner(trace, -1)

    def test_t_junction_stops_without_sign(self):
        trace = drive('T', False)
        self.assertEqual(trace[-1][4], 'OBSERVE')
        self.assertLess(trace[-1][2], CORNER-8)


if __name__ == '__main__':
    unittest.main()
