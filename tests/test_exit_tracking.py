import unittest
import numpy as np
from main import RobotSystem

class ExitTracking(unittest.TestCase):
    def setUp(self):
        w=self.w=RobotSystem(False).camera_worker
        w._reset_corner()
        w.running=w.motor_enabled=True
        w.pwm_limit=w._ceiling=176
        w.lane_nav.set_driving(True)

    def test_arc_expires_and_respects_fork(self):
        w=self.w
        w.state='TURN_RIGHT'
        n=w.lane_nav
        n.active_cmd='RIGHT'
        for i in range(11):
            n.timer=i*.04
            d=dict(path_available=True,source='CURVE',heading=.5,bend='RIGHT') if i==0 else {}
            a,b=w._lane_target(10+i*.04,.04,0.,d,None)
            if i<8:self.assertTrue(a>b>0)
            if i>8:self.assertEqual(b,0)
        w._lane_target(11.,.04,0.,dict(path_available=True,source='CURVE',heading=.5,bend='RIGHT'),None)
        self.assertEqual(w._lane_target(11.04,.04,0.,dict(junction=True),None)[1],0)

    def test_settle_bridge_then_search(self):
        w=self.w
        d=dict(path_available=True,source='EDGE',heading=.1,confidence=.67)
        w.state='ALIGN_EXIT'
        w._lane_command(10.,.04,.1,d,None)
        w.state='FOLLOW_LANE'
        w._lane_command(10.04,.04,.14,d,None)
        self.assertEqual(w.speed_phase,'STABILIZE_LANE')
        self.assertLessEqual(abs(w.requested_pwm[0]-w.requested_pwm[1]),24)
        for i in range(1,5):
            w._lane_command(10.04+i*.04,.04,.14,{},None)
            self.assertEqual(w.speed_phase,'BRIDGE_EXIT')
        w._lane_command(10.26,.04,.14,{},None)
        self.assertTrue(w.recovering)
        w.motor_enabled=False
        self.assertEqual(w._lane_command(10.3,.04,.14,d,None),(0,0))

    def test_edge_identity(self):
        f=self.w.lane_nav.features
        f.elapsed=2.
        edge=np.array([0.,0.,.24])
        f.history={'LEFT':(edge,1.95)}
        f.prev_target_x=0.
        self.assertEqual(f._single([(edge,.93)],[])[0],'LEFT')
