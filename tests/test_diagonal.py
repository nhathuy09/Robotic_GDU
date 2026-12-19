import unittest
import cv2
import numpy as np
from main import RobotSystem


class Diagonal(unittest.TestCase):
    def test_guidance(self):
        for flip in (False, True):
            w=RobotSystem(False).camera_worker
            w.running=w.motor_enabled=True
            n=w.lane_nav
            n.set_driving(True)
            im=np.full((240,320,3),200,np.uint8)
            for a,b in [((120,234),(180,212)),((270,174),(316,156))]:
                cv2.line(im,a,b,(20,20,20),14)
            self.assertIsNone(n.features.step(im.copy(),None,.04,False)[-1].get('diagonal'))
            cv2.line(im,(0,160),(319,75),(20,20,20),8)
            if flip: im=cv2.flip(im,1)
            for i in range(10):
                e,w.state,_,d=n.step(im.copy(),None,.04,True)
                self.assertEqual(d.get('diagonal'),'LEFT' if flip else 'RIGHT')
                self.assertFalse(d['path_available'])
                a,b=w._lane_command(10+i*.04,.04,e,d,None)
            self.assertEqual(a>b,not flip)
            self.assertEqual(a,-b)
