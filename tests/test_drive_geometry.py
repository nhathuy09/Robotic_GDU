import unittest
from unittest.mock import patch
import config as cfg
from main import RobotSystem
from handle_frame.lane_features import LaneFeatures

class Geometry(unittest.TestCase):
    def setUp(self):
        w=self.w=RobotSystem(False).camera_worker
        w.running=w.motor_enabled=True
        w._reset_corner()
        w.state='FOLLOW_LANE'
        w.pwm_limit=w._ceiling=176

    def test_trim_and_speed(self):
        w=self.w
        d=dict(path_available=True,confidence=.9,source='PAIR',heading=0.)
        for i in range(25):
            a,b=w._lane_command(10+i*.04,.04,0.,d,None)
        self.assertEqual((a,b),(110,116))
        d.update(heading=.65,curvature=.8)
        for i in range(25):
            a,b=w._lane_command(11+i*.04,.04,.1,d,None)
        self.assertLess(max(a,b),116)
        self.assertGreater(a,b)
        w.pwm_limit=0
        self.assertEqual(w._lane_command(12.,.04,0.,d,None),(0,0))

    def test_arc(self):
        w=self.w
        for side,sign in [('LEFT',-1),('RIGHT',1)]:
            w.state='TURN_'+side
            w.lane_nav.active_cmd=side
            w.lane_nav.timer=.5
            d=dict(path_available=True,source='CURVE',bend=side,heading=sign*.6)
            a,b=w._lane_target(10.,.04,0.,d,side)
            self.assertTrue(0<min(a,b)<max(a,b)<=cfg.TURN_HOLD_PWM)
            self.assertGreater((a-b)*sign,0)
            d['junction']=True
            self.assertEqual(min(w._lane_target(10.,.04,0.,d,side)),0)

    def test_ground(self):
        with patch.object(cfg,'GROUND_CORNERS',((.2,.2),(.8,.2),(.9,.8),(.1,.8))), patch.object(cfg,'GROUND_DISTANCES_CM',(60,15)):
            x,y=LaneFeatures.ground_point((.5,.8))
            self.assertAlmostEqual(x,0.,places=4)
            self.assertAlmostEqual(y,20.,places=4)
            self.assertIsNone(LaneFeatures.ground_point((.99,.99)))
            self.assertAlmostEqual(self.w._wheel_ratio(dict(ground_cm=(10,20))),.24)
