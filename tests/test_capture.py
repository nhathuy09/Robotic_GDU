import unittest
from main import RobotSystem


class Capture(unittest.TestCase):
    def setUp(self):
        self.w=w=RobotSystem(False).camera_worker
        w.running=w.motor_enabled=True
        self.n=n=w.lane_nav
        n.set_driving(True)
        n.active_cmd='RIGHT'
        n.state=w.state='RECOVER_EXIT'
        w._search_lane(10,False)

    def frame(self,source,error=.2,**kwargs):
        n,w=self.n,self.w
        n.elapsed+=.04
        d=dict(source=source,path_available=source!='NONE',heading=.15,**kwargs)
        _,d['request_search']=n._route(error,d,.04)
        w.state=n.state
        w._lane_command(10+n.elapsed,.04,error,d,'RIGHT')
        return w.state

    def test_pair(self):
        self.assertEqual(self.frame('PAIR',.304),'SEARCH_LANE')
        self.assertEqual(self.frame('PAIR',.277),'ALIGN_EXIT')
        self.assertFalse(self.w.recovering)
        self.assertFalse(self.n.searching)

    def test_sparse(self):
        for i in range(3):
            self.frame('EDGE',-.13,observed_side='RIGHT',junction=True)
            self.frame('NONE')
        self.assertEqual(self.frame('EDGE',-.14,observed_side='RIGHT',junction=True),'ALIGN_EXIT')

    def test_conflict(self):
        for i in range(8):
            self.assertEqual(self.frame('PAIR',junction=True,side_exits=['LEFT']),'SEARCH_LANE')
        self.frame('PAIR')
        self.frame('NONE')
        self.frame('NONE')
        self.assertEqual(self.frame('PAIR'),'SEARCH_LANE')
