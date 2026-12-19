import unittest
import numpy as np
from handle_frame.bev_lane import LaneNavigator


class TestCenter(unittest.TestCase):
    def test_recent_segment(self):
        p=LaneNavigator().features
        p.gray=np.zeros((240,320),np.uint8)
        p.matrix=np.eye(3)
        p.elapsed=.1
        p.dash_reference=(0.,np.array([0.,0.,.5]))
        mark=np.int32([[[150,120]],[[170,120]],[[170,155]],[[150,155]]])
        self.assertIsNotNone(p._follow_segment([mark]))
        self.assertIsNone(p._follow_segment([mark,mark+np.int32([22,0])]))
        self.assertIsNone(p._follow_segment([]))
        p.elapsed=.26
        self.assertIsNone(p._follow_segment([mark]))

    def test_diverging_edge(self):
        n=LaneNavigator()
        n.set_driving(True)
        n.state='TURN_RIGHT'
        n.active_cmd='RIGHT'
        n.timer=1.10
        n.elapsed=1.25
        n._heading_excursion=.9
        n.corner_rotated=True
        for error,heading in [(-.203,.81),(-.283,.77),(-.363,.73),(-.435,.69),(-.618,.66)]:
            n.elapsed+=.04
            n._route(error,dict(source='EDGE',observed_side='RIGHT',path_available=True,heading=heading),.04)
        self.assertEqual(n.state,'TURN_RIGHT')
        for _ in range(4):
            n.elapsed+=.04
            n._route(.1,dict(source='EDGE',observed_side='RIGHT',path_available=True,heading=.2),.04)
        self.assertEqual(n.state,'ALIGN_EXIT')
