import unittest,time
import numpy as np
import config as cfg
from main import RobotSystem

class SmoothTracking(unittest.TestCase):
    def worker(self):
        w=RobotSystem(False).camera_worker;w.running=w.motor_enabled=True
        w.lane_nav.set_driving(True);w.pwm_limit=176;w._ceiling=176.
        w._reset_corner();w.state='FOLLOW_LANE'
        return w

    def good(self):
        return dict(path_available=True,measured=True,source='DASH_EDGE',confidence=.76,heading=0.,curvature=0.)

    def drive(self,w,e=0.,count=40,start=10.):
        return [w._lane_command(start+i*.04,.04,e,self.good(),None) for i in range(count)]

    def test_large_tracking_error_never_triggers_pulse_or_brake(self):
        for e in (-.63,.63,-1.,1.):
            w=self.worker();cmds=self.drive(w,e)
            self.assertGreater(min(cmds[-1]),0)
            self.assertLessEqual(max(map(max,cmds)),cfg.DRIVE_CRUISE_PWM)
            self.assertFalse(w.speed_phase.startswith(('CORRECT','TURN','SEARCH')))

    def test_alternating_error_final_pwm_is_bounded(self):
        w=self.worker();last=(0,0)
        for i in range(100):
            cmd=w._lane_command(10+i*.04,.04,.8 if i%2 else -.8,self.good(),None)
            self.assertLessEqual(max(abs(a-b) for a,b in zip(cmd,last)),17)
            last=cmd

    def test_one_frame_dropout_does_not_trigger_search(self):
        w=self.worker();self.drive(w)
        w._lane_command(11.60,.04,0.,{},None)
        self.assertEqual(w.speed_phase,'HOLD_PATH');self.assertIsNone(w._search_started)
        self.assertGreater(min(w._lane_command(11.64,.04,0.,self.good(),None)),0)
        self.assertIsNone(w._search_started)

    def test_persistent_loss_still_searches(self):
        w=self.worker();self.drive(w)
        w._lane_command(11.8,.04,0.,{},None)
        self.assertEqual(w.state,'SEARCH_LANE');self.assertIsNotNone(w._search_started)

    def test_confirmed_turn_keeps_strong_torque_but_slews_transition(self):
        w=self.worker();last=self.drive(w)[-1]
        w.lane_nav.active_cmd='RIGHT';w.state='TURN_RIGHT'
        for i in range(30):
            w.lane_nav.timer=i*.04
            cmd=w._lane_command(12+i*.04,.04,0.,{},'RIGHT')
            self.assertLessEqual(max(abs(a-b) for a,b in zip(cmd,last)),25)
            self.assertLessEqual(max(cmd),176);last=cmd
        self.assertEqual(cmd[1],0);self.assertGreaterEqual(cmd[0],132)

    def test_uncommitted_turn_label_cannot_request_pivot(self):
        w=self.worker();w.state='TURN_RIGHT'
        self.drive(w,.1)
        self.assertFalse(w.speed_phase.startswith('TURN_'))

    def test_turn_exit_has_no_pwm_jump(self):
        w=self.worker();w.state='TURN_RIGHT';w.lane_nav.active_cmd='RIGHT'
        for i in range(20):
            w.lane_nav.timer=i*.04;w._lane_command(10+i*.04,.04,0.,{},'RIGHT')
        last=w._last_pwm;w.state='ALIGN_EXIT'
        cmd=w._lane_command(10.8,.04,0.,self.good(),None)
        self.assertLessEqual(max(abs(a-b) for a,b in zip(cmd,last)),17)

    def test_stop_and_slider_zero_are_immediate(self):
        w=self.worker();self.drive(w)
        w.pwm_limit=0
        self.assertEqual(w._lane_command(12.,.04,0.,self.good(),None),(0,0))
        w=self.worker();self.drive(w);w.set_motor(False,'manual')
        self.assertEqual(w._lane_command(12.,.04,0.,self.good(),None),(0,0))

    def test_camera_delay_and_invalid_data_stop_immediately(self):
        for dt,e in ((.3,0.),(.04,float('nan'))):
            w=self.worker();self.drive(w)
            self.assertEqual(w._lane_command(12.,dt,e,self.good(),None),(0,0))
            self.assertFalse(w.motor_enabled)

    def test_reduced_slider_is_hard_cap(self):
        w=self.worker();self.drive(w)
        w.pwm_limit=40
        self.assertLessEqual(max(w._lane_command(12.,.04,0.,self.good(),None)),40)

    def test_old_completed_sign_is_not_replayed(self):
        w=self.worker();n=w.lane_nav
        n._remember_sign('RIGHT',.04);n.active_sign=n.pending_signs.popleft();n.active_cmd='RIGHT';n._finish_turn()
        n.elapsed=10.
        w._lane_command(20.,.04,0.,{},None)
        self.assertFalse(w.speed_phase.startswith('REPLAY'))

if __name__=='__main__':unittest.main()
