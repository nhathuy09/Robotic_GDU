import unittest
from handle_frame.bev_lane import LaneNavigator


class Elbow(unittest.TestCase):
    def test_signed_entry(self):
        for side in ('RIGHT','LEFT'):
            n=LaneNavigator()
            n.set_driving(True)
            n._remember_sign(side,.04)
            for depth in (.603,.644,.685,.716,.760):
                n.elapsed+=.04
                n._route(.1,dict(bend=side,depth=depth,source='CURVE',measured=True),.04)
                self.assertEqual(n.state, 'DECIDE_TURN' if depth<.73 else 'TURN_'+side)
