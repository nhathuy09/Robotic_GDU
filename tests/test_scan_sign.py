import unittest
from main import RobotSystem


class ScanSign(unittest.TestCase):
    def test_live_lock_only(self):
        w=RobotSystem(False).camera_worker
        w.running=w.motor_enabled=True
        w.lane_nav.set_driving(True)
        w.state='APPROACH_SIGN'
        w.detector.last_reason='INCOMPLETE'
        self.assertEqual(w._search_lane(10,False),(0,0))
        w.lane_nav._remember_sign('RIGHT',.04)
        w.detector.locked_sign='RIGHT'
        w.detector.last_reason='LOCKED'
        self.assertEqual(w._search_lane(10.12,False),(0,0))
        a,b=w._search_lane(10.4,False)
        self.assertGreater(a,b)
        self.assertIsNone(w.lane_nav.active_cmd)

    def test_off_center(self):
        for source,expected in [('DASH_EDGE',True),('DASH',False),('EDGE',False)]:
            w=RobotSystem(False).camera_worker
            w.running=w.motor_enabled=True
            n=w.lane_nav
            n.set_driving(True)
            n.state=w.state='ALIGN_EXIT'
            n.active_cmd='RIGHT'
            w._search_lane(10,False)
            for i in range(3):
                n.elapsed+=.04
                d=dict(source=source,path_available=True,heading=.08)
                _,d['request_search']=n._route(-.72,d,.04)
                w.state=n.state
                w._lane_command(10+n.elapsed,.04,-.72,d,None)
            self.assertEqual(not w.recovering,expected)
