import unittest
from handle_frame.bev_lane import LaneNavigator


class ReleaseTest(unittest.TestCase):
    def replay(self,side,points):
        n=LaneNavigator()
        n.set_driving(True)
        n.state='TURN_'+side
        n.active_cmd=side
        n.timer=1.43
        n.elapsed=1.43
        for i,x in enumerate(points):
            n.elapsed+=.04
            d=dict(source='DASH' if i==2 else 'DASH_EDGE',path_available=True,
                   observed_side=None if i==2 else 'LEFT',heading=.046-.04*i)
            e=n._track_path(2*x-1,d,.04)
            n._route(e,d,.04)
        return n.state

    def test_sweep(self):
        xs=[.8866,.8031,.6989,.6052]
        self.assertEqual(self.replay('RIGHT',xs),'ALIGN_EXIT')
        self.assertEqual(self.replay('LEFT',[1-x for x in xs]),'ALIGN_EXIT')
        self.assertEqual(self.replay('RIGHT',xs[:3]),'TURN_RIGHT')
        self.assertEqual(self.replay('RIGHT',xs[::-1]),'TURN_RIGHT')
        self.assertEqual(self.replay('RIGHT',[.52]*4),'TURN_RIGHT')

    def test_turn_from_scan(self):
        n=LaneNavigator()
        n.set_driving(True)
        n._remember_sign('RIGHT',.04)
        n.searching=True
        for i in range(4):
            n.elapsed+=.04
            n._route(.1,dict(bend='RIGHT',depth=.75,junction=True,junction_depth=.8,side_exits=['RIGHT']),.04)
        self.assertTrue(n.turn_from_search)
        n.searching=False
        n.elapsed+=.96
        n._route(.1,dict(path_available=False),.04)
        self.assertEqual(n.state,'RECOVER_EXIT')
