"""Junction geometry and the planned quarter circle. No camera, serial or motors."""
import math
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from handle_frame.lane import Lane, square_heading
from send_control.guidance import Guidance, arc_route, look_ahead, TURN_RADIUS

HALF, OFFSET, SPEED = 15.5, 5., 21/67.5


def draw(distance, kind='X', dashes=False, yaw=0.):
    """BEV with the junction centre `distance` cm ahead. Yaw right is positive."""
    img = np.full((320, 320, 3), 215, np.uint8)
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))

    def tape(points, width=2.7):
        px = [((x*c-y*s)*5+160, 320-(x*s+y*c-OFFSET)*5) for x, y in points]
        cv2.polylines(img, [np.int32(np.round(px))], False, (45, 45, 45), round(width*5))

    near, far = distance-HALF, distance+HALF
    sides = {'RIGHT': (1,), 'LEFT': (-1,)}.get(kind, (-1, 1))
    for side in (-1, 1):
        if side in sides:
            tape([(side*HALF, -40), (side*HALF, near), (side*90, near)])
            tape([(side*HALF, 150), (side*HALF, far), (side*90, far)] if kind == 'X'
                 else [(0, far), (side*90, far)])
        else:
            tape([(side*HALF, -40), (side*HALF, far), (0, far)])
    if dashes:
        for y in np.arange(distance-30, -40, -18):
            tape([(0, y), (0, y+9)], 1.9)
        if len(sides) == 1:
            bend = [(sides[0]*(4-4*math.cos(a)), distance-4+4*math.sin(a))
                    for a in np.linspace(0, math.pi/2, 8)]
            tape([(0, distance-12), *bend, (sides[0]*12, distance)], 1.9)
            tape([(sides[0]*22, distance), (sides[0]*31, distance)], 1.9)
    return cv2.GaussianBlur(img, (3, 3), 0)


class JunctionTest(unittest.TestCase):
    def setUp(self):
        self.view = SimpleNamespace(axle_offset_cm=OFFSET, valid=np.ones((320, 320), bool))

    def look(self, image, sign=None):
        return Lane(self.view).analyze(image, 1., choice=sign)[1]

    def test_crossroads_and_t(self):
        for dashes in (False, True):
            for kind, paths in (('X', {'LEFT', 'RIGHT', 'STRAIGHT'}), ('T', {'LEFT', 'RIGHT'})):
                # From one picture. Closer up the road followed so far decides,
                # see the crossroads and T drives in test_road.
                for distance in (46,):
                    with self.subTest(kind=kind, dashes=dashes, distance=distance):
                        junction = self.look(draw(distance, kind, dashes), 'LEFT')['junction']
                        self.assertEqual(set(junction['paths']), paths)
                        self.assertAlmostEqual(junction['distance'], distance, delta=2)

    def test_full_corner_stripe(self):
        # Arms of 12 cm, as measured on the real mat.
        for kind in ('RIGHT', 'LEFT'):
            for distance in (36, 44, 50):
                with self.subTest(kind=kind, distance=distance):
                    obs = self.look(draw(distance, kind, True))
                    self.assertEqual(obs['curve']['direction'], kind)
                    self.assertEqual(obs['junction']['paths'], [kind])
                    self.assertAlmostEqual(obs['junction']['distance'], distance, delta=2)

    def test_straight_road_has_no_junction(self):
        self.assertIsNone(self.look(draw(150))['junction'])

    def test_square_heading_sign(self):
        for yaw in (-30, -10, 0, 10, 30):
            image = draw(42, yaw=yaw)
            mask = (image[:, :, 0] < 128).astype(np.uint8)*255
            self.assertAlmostEqual(square_heading(image, mask), yaw, delta=1.5)
        blank = np.full((320, 320, 3), 215, np.uint8)
        self.assertIsNone(square_heading(blank, np.zeros((320, 320), np.uint8)))

    def test_route_is_a_tangent_quarter_circle(self):
        for side in (-1, 1):
            arc = np.array(arc_route(side)[1:-1])
            centre = [side*TURN_RADIUS, -TURN_RADIUS]
            self.assertTrue(np.allclose(np.linalg.norm(arc-centre, axis=1), TURN_RADIUS))
            self.assertTrue(np.allclose(arc[-1], [side*TURN_RADIUS, 0]))
        x, y = look_ahead(arc_route(0), 3, -20, 9)
        self.assertEqual((x, round(y)), (0, -11))

    def test_turn_stays_on_the_arc_when_the_motors_differ_from_the_model(self):
        # No optical flow. `dead` is the PWM below which a loaded wheel stalls.
        for side, label in ((1, 'RIGHT'), (-1, 'LEFT')):
            for speed, dead in ((1., 0), (.75, 0), (1.25, 0), (1., 45)):
                with self.subTest(label=label, speed=speed, dead=dead):
                    pilot = Guidance(OFFSET)
                    pilot.distance, pilot.choice, pilot.started = 24., label, 0.
                    pilot.begin(None, 1.)
                    pilot.state = 'APPROACH'
                    pilot.previous = 1.
                    x, y, yaw, states = 0., -24., 0., set()
                    for i in range(70):
                        square = (math.degrees(yaw)+45) % 90-45
                        obs = dict(source='LOST', linked=0, confidence=0., junction=None,
                                   curve=None, square=square)
                        pair = pilot.step(None, obs, None, 1+i*.05, None, 176)
                        if pilot.pose is None:
                            break
                        states.add(pilot.state)
                        left, right = (v if v >= dead else 0 for v in pair)
                        left += 5*(left > 0)
                        turn = (left-right)*SPEED*speed/12*.05
                        step = (left+right)/2*SPEED*speed*.05
                        x += step*math.sin(yaw+turn/2)
                        y += step*math.cos(yaw+turn/2)
                        yaw += turn
                    self.assertIn('TURN_'+label, states)
                    self.assertGreater(side*x, 20)
                    self.assertLess(abs(y), 8)
                    self.assertAlmostEqual(side*math.degrees(yaw), 90, delta=15)


if __name__ == '__main__':
    unittest.main()
