"""Post-turn steering regression checks. No hardware connection."""
import unittest

from handle_frame.lane import fit
from send_control.guidance import Guidance


class ExitTest(unittest.TestCase):
    def setUp(self):
        self.p = Guidance(15)
        self.p.started = -1
        self.p.previous = 0
        self.p.side = 1
        self.p.turn_at = -4.  # Past TURN_MAX_SEC, so the turn ends here.
        self.p.state = 'TURN_RIGHT'
        self.p.choice = 'RIGHT'
        self.seen = dict(source='DASH', linked=3, confidence=.56, junction=None)
        self.lost = dict(source='LOST', linked=0, confidence=0., junction=None)
        self.p.step(None,self.lost,None,0,None,140)
        self.assertEqual(self.p.state,'RECOVER')

    def sample(self,t,x=None):
        path = None if x is None else fit([(x,20),(x,35)])
        return self.p.step(path,self.lost if path is None else self.seen,None,t,None,140)

    def test_four_missing_frames_after_exit(self):
        first = self.sample(.52,5)
        self.assertEqual(self.p.state,'REACQUIRE')
        for t in (.58,.64,.70,.75):
            self.assertEqual(self.sample(t),first)
            self.assertEqual(self.p.state,'REACQUIRE')
        self.sample(.81,4)
        self.assertEqual(self.p.state,'ALIGN_EXIT')
        self.assertEqual(self.p.lost,0)

    def test_recheck_has_both_limits(self):
        self.sample(.52,5)
        for t in (.54,.56,.58,.60,.62):
            self.sample(t)
        self.assertNotEqual(self.p.state,'REACQUIRE')
        self.sample(1.4,4)
        self.sample(1.53)
        self.sample(1.66)
        self.assertNotEqual(self.p.state,'REACQUIRE')

    def test_weak_or_far_detection_does_not_extend_motion(self):
        self.seen.update(linked=2,confidence=.4)
        self.sample(.52,5)
        self.sample(.58)
        self.assertNotEqual(self.p.state,'REACQUIRE')
        self.seen.update(linked=3,confidence=.56)
        self.sample(1.15,13)
        self.sample(1.21)
        self.assertNotEqual(self.p.state,'REACQUIRE')

    def test_drift_both_sides_and_expiry(self):
        for side in (-1,1):
            self.p.exit_angles.clear()
            for i,x in enumerate((2,3,4,5,6)):
                self.p.aim=(x*side,26)
                base=2*x*side/(26**2+x*x)
                k=self.p.exit_steering(base,self.seen,1+i*.04)
            self.assertGreater((k-base)*side,0)
            self.p.aim=(4*side,26)
            self.assertEqual(self.p.exit_steering(base,self.seen,1.2),base)
            self.assertEqual(self.p.exit_steering(base,self.seen,4.),base)

    def test_constant_bearing_and_jumps(self):
        for i,r in enumerate((24,26,27,28,29,30,31)):
            self.p.aim=(r*.22,r)
            self.assertEqual(self.p.exit_steering(.014,self.seen,1+i*.05),.014)
        self.p.aim=(-13,24)
        self.assertEqual(self.p.exit_steering(-.032,self.seen,1.35),-.032)
