import unittest,cv2
from main import RobotSystem
from tests import test_sign_edges
from handle_frame.sign_detector import SignDetector

class Live(unittest.TestCase):
    def setUp(self):
        self.w=w=RobotSystem(False).camera_worker
        self.n=w.lane_nav
        w.running=w.motor_enabled=True
        self.n.set_driving(True)
        self.n._remember_sign('RIGHT',.04)

    def step(self,**d):
        n,w=self.n,self.w
        n.elapsed+=.04
        _,search=n._route(.1,d,.04)
        d['request_search']=search
        w.state=n.state
        cmd=w._lane_command(n.elapsed+10,.04,.1,d,None)
        self.assertTrue(w.motor_enabled)
        return cmd

    def test_pivot_timeout_with_visible_incoming_curve(self):
        self.w.pwm_limit=self.w._ceiling=176
        for _ in range(4):self.step(bend='RIGHT',depth=.75)
        for _ in range(3):self.step(source='CURVE',measured=True,curve_visible=True)
        self.assertEqual(self.w.requested_pwm,(176,0))
        for _ in range(4):self.step(source='CURVE',measured=True,curve_visible=True)
        self.assertEqual(self.w.requested_pwm,(140,0))
        for _ in range(50):
            self.step(source='CURVE',measured=True,curve_visible=True,heading=.23)
            self.assertNotEqual(self.n.state,'ALIGN_EXIT')
        self.assertEqual(self.w.state,'SEARCH_LANE')
        for _ in range(4):self.step(source='DASH',measured=True,heading=.1)
        self.assertEqual(self.n.state,'ALIGN_EXIT')
        self.assertEqual(self.w._corner_limit(0,{},False,None),100)
        for _ in range(8):self.step(source='DASH',measured=True,heading=.1)
        self.assertEqual(self.n.state,'FOLLOW_LANE')

    def test_center_after_pivot(self):
        for side in ('RIGHT','LEFT'):
            w=self.w
            w._reset_corner()
            w.state='ALIGN_EXIT'
            w._actuator_pwm[:]=(105,0) if side=='RIGHT' else (0,105)
            for i in range(4):
                cmd=w._lane_command(10+i*.04,.04,0.,dict(path_available=True,source='DASH',heading=0.),side)
            self.assertEqual(cmd[0],cmd[1])
            self.assertGreater(min(cmd),0)

    def test_loaded_launch(self):
        w=self.w
        w.state='FOLLOW_LANE'
        w.pwm_limit=w._ceiling=176
        w._reset_corner()
        w._assist_until=10.20
        d=dict(path_available=True,source='DASH_EDGE',confidence=.76)
        cmds=[w._lane_command(10+i*.04,.04,.394,d,None) for i in range(1,16)]
        self.assertEqual(max(cmds[2]),150)
        self.assertGreaterEqual(min(cmds[2]),105)
        self.assertEqual(max(cmds[-1]),116)
        self.assertGreaterEqual(min(cmds[-1]),52)
        print('launch',cmds[:5],cmds[-1])

    def test_search(self):
        self.w.pwm_limit=self.w._ceiling=176
        seen=set()
        phases=[]
        previous=(0,0)
        peaks=set()
        for i in range(120):
            cmd=self.step(corner_edge='RIGHT')
            if not phases or phases[-1]!=self.w.speed_phase:
                phases.append(self.w.speed_phase)
            seen.add(self.w.speed_phase)
            self.assertTrue(all(a*b>=0 for a,b in zip(previous,cmd)))
            self.assertEqual(sum(cmd),0)
            if cmd==(0,0):self.assertNotEqual(previous,(0,0))
            peaks.add(cmd)
            previous=cmd
        self.assertTrue({(-140,140),(140,-140)}<=peaks)
        self.assertGreater(len(phases),8)
        self.assertEqual(phases,(['SEARCH_LEFT','SEARCH_RIGHT']*len(phases))[:len(phases)])
        self.assertTrue({'SEARCH_LEFT','SEARCH_RIGHT'}<=seen)
        for _ in range(4):self.assertGreater(max(self.step(measured=True,source='DASH')),0)
        self.assertFalse(self.w.recovering)

    def test_dark_frame(self):
        seen=set()
        for i in range(125):
            cmd=self.step(block_reason='dark_scene')
            self.assertTrue(self.w.motor_enabled)
            seen.add(self.w.speed_phase)
        self.assertTrue({'SEARCH_LEFT','SEARCH_RIGHT'}<=seen)
        self.w._disable('Manual stop')
        cmd=self.w._lane_command(15.04,.04,0.,dict(block_reason='dark_scene'),None)
        self.assertFalse(self.w.motor_enabled)
        self.assertEqual(cmd,(0,0))

    def test_intermittent_exit(self):
        n=self.n
        for _ in range(5):
            self.step(bend='RIGHT',depth=.75)
        self.assertEqual(n.state,'TURN_RIGHT')
        n.timer=1.28
        n.peak_angle=.356
        n.corner_rotated=True
        n._track_path(-.91,dict(path_available=True),.04)
        for i,heading in enumerate((.2606,None,.2194)):
            n.elapsed+=.04
            d=dict(source='DASH' if heading else 'NONE',path_available=bool(heading),heading=heading or 0.)
            err=n._track_path(.341,d,.04)
            n._route(err,d,.04)
            self.assertEqual(n.state,'TURN_RIGHT' if i<2 else 'ALIGN_EXIT')
        self.assertAlmostEqual(err,.341)

    def test_blink(self):
        for i in range(5):
            self.step(**(dict(bend='RIGHT',depth=.75,target_pending=True) if i%2==0 else {}))
        self.assertEqual(self.w.state,'TURN_RIGHT')
        for i in range(65): self.step()
        self.assertEqual(self.w.state,'SEARCH_LANE')

    def test_far_and_conflict(self):
        for i in range(100):self.step(junction=True,junction_depth=.35,measured=True)
        for i in range(10):self.step(junction=True,junction_depth=.75,side_exits=('LEFT',))
        self.assertIsNone(self.n.active_cmd)

    def test_unsigned_bend(self):
        self.n.pending_signs.clear()
        for i in range(15):self.step(bend='RIGHT',depth=.62,measured=True,source='CURVE')
        self.assertFalse(self.w.recovering)
        self.assertIsNone(self.n.active_cmd)
        for i in range(8):self.step(bend='RIGHT',depth=.85,source='CURVE',junction=True,side_exits=('LEFT','RIGHT'))
        self.assertIsNone(self.n.active_cmd)
        for depth in (.614,.648,.661,.701):
            self.step(bend='RIGHT',depth=depth,measured=True,source='CURVE')
        self.assertEqual(self.n.state,'TURN_RIGHT')
        self.n.set_driving(False)
        self.assertFalse(self.n.pending_signs)

    def test_repeat_sign(self):
        scenes=test_sign_edges.SignEdges(); scenes.setUp()
        d=SignDetector()
        r=scenes.scene('RIGHT',0)
        for _ in range(3):d.update(r,.04)
        self.assertEqual(d.locked_sign,'RIGHT')
        d.reset_with_cooldown(completed_turn=True)
        for _ in range(17):d.update(scenes.blank,.04)
        for _ in range(3):d.update(r,.04)
        self.assertEqual(d.locked_sign,'RIGHT')

    def test_highres(self):
        scenes=test_sign_edges.SignEdges();scenes.setUp()
        for label in scenes.images:
            d=SignDetector()
            for x in (0,1,2):
                f=cv2.resize(scenes.scene(label,x,0,44),(640,480))
                result=d.update(f,.04)
            self.assertEqual(result,label)
            d.draw_debug(scenes.blank.copy())
