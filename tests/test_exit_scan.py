import unittest
from main import RobotSystem


class ExitScan(unittest.TestCase):
    def worker(self, turn):
        w=RobotSystem(False).camera_worker
        w.running=w.motor_enabled=True
        w._reset_corner()
        w.lane_nav.active_cmd=turn
        w.state='ALIGN_EXIT'
        return w

    def test_direction(self):
        for turn,offset,age,right in [('RIGHT',.54,.15,True),('RIGHT',-.75,.15,False),
                                      ('RIGHT',-.75,.45,True),('LEFT',0,.15,False)]:
            w=self.worker(turn)
            w._lane_command(10-age,.04,offset,dict(path_available=True,source='DASH'),turn)
            for i in range(22):
                w.state='ALIGN_EXIT'
                a,b=w._lane_command(10+.04*i,.04,0,{},turn)
                if w.speed_phase=='OBSERVE_EXIT':
                    break
            else:
                self.fail('missing observation')
            start=w._search_started
            for i in range(1,6):
                w._lane_command(start+.04*i,.04,0,{},turn)
                self.assertEqual(w.requested_pwm,(0,0))
            a,b=w._lane_command(start+.24,.04,0,{},turn)
            self.assertEqual(a>b,right)
            self.assertLessEqual(max(abs(a),abs(b)),105)
            w._lane_command(start+.45,.04,0,{},turn)
            a,b=w._lane_command(start+.68,.04,0,{},turn)
            self.assertNotEqual(a>b,right)

    def test_capture(self):
        w=self.worker('RIGHT')
        w._search_lane(10.,False)
        for i in range(3):
            self.assertEqual(w._search_lane(10.24+i*.04,True,.1),(0,0))
        self.assertIsNone(w._search_lane(10.36,True,.1))
        self.assertFalse(w.recovering)
