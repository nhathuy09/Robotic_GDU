import unittest
from main import RobotSystem
import config


class Launch(unittest.TestCase):
    def simulate(self,limit=176,**flags):
        w=RobotSystem(False).camera_worker
        w.running=w.motor_enabled=True
        w.state='APPROACH_SIGN'
        w.pwm_limit=w._ceiling=limit
        w._reset_corner()
        w._assist_until=10+config.START_ASSIST_SEC
        d=dict(path_available=True,source='DASH',heading=-.029,**flags)
        cmds=[]
        for i in range(12):
            cmd=w._lane_command(10.014+i*.04,.04,-.102,d,'RIGHT')
            cmds.append((cmd,w.speed_phase))
        return cmds

    def test_distant_sign(self):
        a=self.simulate()
        print('sign launch',a[:6],a[-1])
        self.assertGreaterEqual(min(a[2][0]),130)
        self.assertLessEqual(max(a[2][0]),150)
        self.assertEqual(a[4][1],'APPROACH')
        self.assertLessEqual(max(a[-1][0]),90)

    def test_no_launch(self):
        for flag in ('junction','curve_visible','entry_near','target_pending','target_held'):
            self.assertFalse(any(p=='LAUNCH' for _,p in self.simulate(**{flag:True})))
        self.assertTrue(all(max(cmd)<=75 for cmd,_ in self.simulate(75)))
