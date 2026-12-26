"""Camera-only regression cases. No serial bridge or motor hardware."""
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from handle_frame.lane import Lane, fit
from handle_frame.curves import dash_curve
from send_control.guidance import Guidance, pursue


def scene(distance, side=1, continuous=True, exits=True):
    canvas = np.full((320,320,3),220,np.uint8)
    row = round(320-5*(distance-15))
    def line(a,b):
        cv2.line(canvas,a,b,(30,30,30),5)
    for v in range(row+66,317,39):
        line((160,v-7),(160,v+7))
    if continuous:
        cv2.ellipse(canvas,(190,row+30),(30,30),0,180,270,(30,30,30),5)
    else:
        line((160,row+12),(160,row+26))
    if exits:
        for u in (228,282):
            line((u-9,row),(u+9,row))
    return canvas if side>0 else cv2.flip(canvas,1)


class CurveTest(unittest.TestCase):
    def setUp(self):
        view = SimpleNamespace(axle_offset_cm=15.,valid=np.ones((320,320),bool))
        self.lane = Lane(view)

    def test_tight_and_hidden(self):
        for side,label in ((1,'RIGHT'),(-1,'LEFT')):
            pilot = Guidance(15)
            states = []
            for i in range(58):
                distance = 50-i*.8
                image = scene(distance,side) if distance >= 26 else np.full((320,320,3),220,np.uint8)
                path,obs,_ = self.lane.analyze(image,i*.05,False,pilot.choice)
                if i==0:
                    self.assertEqual(obs['curve']['direction'],label)
                    self.assertAlmostEqual(obs['junction']['distance'],distance,delta=3)
                pilot.step(path,obs,None,i*.05,(.8,0),140)
                states.append(pilot.state)
            self.assertIn('ADVANCE',states)
            self.assertIn('TURN_'+label,states)
            self.assertNotIn('TURN_'+label,states[:45])
            self.assertFalse(any(s.startswith('SCAN') for s in states))
            # The quarter circle drives the outer wheel harder and never reverses.
            outer,inner = pilot.pair[::side]
            self.assertGreater(outer, inner+60)
            self.assertGreaterEqual(inner, 0)

    def test_no_pivot_without_continuation(self):
        for image in (scene(46,continuous=False),scene(50,exits=False),
                      np.zeros((320,320,3),np.uint8)):
            _,obs,_ = self.lane.analyze(image,1.)
            self.assertIsNone(obs['junction'])

    def test_sign_conflict(self):
        _,obs,_ = self.lane.analyze(scene(45),0.,False,'LEFT')
        self.assertIsNone(obs['curve'])
        self.assertIsNone(obs['junction'])

    def test_gentle_bend_and_straight(self):
        for side in (-1,1):
            points = [(0,19),(0,26),(side*1.5,33),(side*4.5,40),(side*9.5,46)]
            path = fit(points[:3])
            path.curve = dash_curve(path,points,[])
            self.assertEqual(path.curve.side,side)
            self.assertIsNone(path.curve.corner)
            k,target = pursue(path,21,15)
            self.assertGreater(k*side,0)
            self.assertLess(target[1],31)
        straight = fit([(0,20),(0,30),(0,40)])
        self.assertIsNone(dash_curve(straight,straight.points.tolist(),[]))
        self.assertEqual(pursue(straight,21,15)[0],0)

    def test_temporary_direction_memory(self):
        pilot = Guidance(15)
        pilot.base = 70
        pilot.errors.append(-.03)
        for i in range(3):
            pilot.remember_curve({'direction':'RIGHT'},i*.05)
        pilot.search(.15,140)
        self.assertEqual(pilot.direction,1)
        pilot.search(.42,140,hint=-1,edge=-25)
        self.assertGreater(pilot.pair[0],pilot.pair[1])
        pilot.finish(.5)
        self.assertLess(pilot.curve_until,.5)

    def test_reject_one_opposite_branch_jump(self):
        pilot = Guidance(15)
        obs = dict(source='DASH',curve={'direction':'RIGHT'},junction=dict(
            paths=['RIGHT'],distance=45,routes={}))
        for i in range(3):
            pilot.step(fit([(-5,20),(-5,40)]),obs,None,i*.05,None,140)
        self.assertEqual(pilot.choice,'RIGHT')
        obs.update(curve=None,junction=dict(paths=['LEFT'],distance=45,routes={}))
        for t,expected in ((.15,-5),(.20,6)):
            pilot.step(fit([(6,20),(6,40)]),obs,None,t,None,140)
            self.assertEqual(pilot.aim[0],expected)
