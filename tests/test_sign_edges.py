"""Recorded and synthetic sign cases. No camera or serial access."""
import unittest
from pathlib import Path

import cv2
import numpy as np

from handle_frame.sign_detector import SignDetector


class SignEdges(unittest.TestCase):
    def setUp(self):
        self.d = SignDetector()
        self.images = {k: cv2.imread(str(self.d.pictures_dir / name))
                       for k, name in self.d.TEMPLATE_FILES}
        self.blank = np.full((240, 320, 3), 145, np.uint8)

    def scene(self, label, x=80, y=15, size=72, background=None):
        image = cv2.resize(self.images[label], (size, size), interpolation=cv2.INTER_AREA)
        frame = (self.blank if background is None else background).copy()
        frame[max(0,y):y+size, max(0,x):x+size] = image[max(-y,0):min(size,240-y),
                                                       max(-x,0):min(size,320-x)]
        return frame

    def check_lock(self, frame, expected):
        d = SignDetector()
        self.assertEqual([d.update(frame, .04) for _ in range(3)], [None, None, expected])

    def test_edges(self):
        for label in self.images:
            for size in (24, 44, 72):
                for x, y in ((0, 10), (-size//12, 10), (320-size+size//12, 10),
                             (75, 0), (75, -size//12), (110, 15)):
                    with self.subTest(label=label, size=size, x=x, y=y):
                        self.check_lock(self.scene(label, x, y, size), label)

    def test_real_arrow_translations(self):
        path = Path(__file__).parent / 'curve_sign.jpg'
        image = cv2.resize(cv2.imread(str(path)), (320, 240), interpolation=cv2.INTER_AREA)
        for x, y in [(-96,0), (-103,0), (124,0), (132,0), (0,-14), (0,-19), (-100,-18),
                     (0,-50), (149,0)]:
            shifted = cv2.warpAffine(image, np.float32([[1,0,x],[0,1,y]]), (320,240),
                                     borderValue=(145,145,145))
            self.check_lock(shifted, None if y == -50 or x == 149 else "RIGHT")

    def test_partial_or_conflicting(self):
        for frame in (self.scene("LEFT", -23), self.scene("RIGHT", 271),
                      self.scene("STRAIGHT", 80, -22),
                      self.scene("RIGHT", 180, background=self.scene("LEFT", 0))):
            self.check_lock(frame, None)
        stem = self.blank.copy()
        stem[:65, :65] = (155, 65, 20)
        stem[:51, 25:38] = 255
        self.check_lock(stem, None)

    def test_votes_are_local_in_time_and_space(self):
        r = self.scene("RIGHT", 0)
        for sequence in ([r,self.blank,self.blank,r,self.blank,r],
                         [r,r,self.scene("RIGHT", 215)],
                         [r,r,self.scene("LEFT", 0),r]):
            d = SignDetector()
            for frame in sequence:
                self.assertIsNone(d.update(frame, .04))
        for dt in (.04,.04,.5):
            self.assertIsNone(self.d.update(r,dt))

    def test_hold_and_release(self):
        r = self.scene("RIGHT", 0)
        for frame in (r,self.blank,r,self.blank,r):
            lock = self.d.update(frame,.04)
        self.assertEqual(lock, "RIGHT")
        self.assertEqual(self.d.update(self.blank,8.,hold=True), "RIGHT")
        self.d.reset_with_cooldown()
        for _ in range(20):
            self.assertIsNone(self.d.update(r,.04))
        for _ in range(3):
            lock = self.d.update(self.scene("LEFT", 0),.04)
        self.assertEqual(lock, "LEFT")


if __name__ == "__main__":
    unittest.main()
