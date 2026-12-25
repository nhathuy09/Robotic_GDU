"""Signs cut by the top of a camera with a short vertical view. Images only."""
import unittest

import cv2
import numpy as np

from config import PICTURES_DIR
from handle_frame.sign_detector import SignDetector

FILES = {'LEFT': 'left.jpg', 'RIGHT': 'right.jpg', 'STRAIGHT': 'forward.jpg'}


def frame(sign, size, cut):
    """Paste a sign with its top `cut` fraction outside the 640x480 view."""
    img = np.full((480, 640, 3), 190, np.uint8)
    sign = cv2.resize(sign, (size, size), interpolation=cv2.INTER_AREA)[int(size*cut):]
    top = 0 if cut else 60
    img[top:top+len(sign), 250:250+size] = sign
    return cv2.GaussianBlur(img, (3, 3), 0)


def read(img, frames=6):
    signs = SignDetector()
    for _ in range(frames):
        result = signs.update(img, .04)
    return result


class SignClipTest(unittest.TestCase):
    def test_reads_sign_with_top_cut_off(self):
        for label, name in FILES.items():
            picture = cv2.imread(str(PICTURES_DIR/name))
            for size in (60, 90, 140, 200):
                for cut in (0, .1, .2, .3, .4):
                    with self.subTest(label=label, size=size, cut=cut):
                        self.assertEqual(read(frame(picture, size, cut)), label)

    def test_stem_alone_needs_four_votes(self):
        img = frame(cv2.imread(str(PICTURES_DIR/'right.jpg')), 120, .35)
        self.assertIsNone(read(img, 3))
        self.assertEqual(read(img, 4), 'RIGHT')

    def test_ignores_other_blue_objects(self):
        plain = np.full((200, 200, 3), (150, 70, 15), np.uint8)
        through = plain.copy()  # A white strip that runs out of the bottom.
        through[:, 45:70] = 255
        double = plain.copy()
        double[:160, 40:60] = double[:160, 140:160] = 255
        slanted = plain.copy()
        cv2.line(slanted, (30, 0), (170, 165), (255, 255, 255), 22)
        for name, img in dict(plain=plain, through=through, double=double, slanted=slanted).items():
            for cut in (.2, .35, .5):
                with self.subTest(name=name, cut=cut):
                    self.assertIsNone(read(frame(img, 120, cut)))


if __name__ == '__main__':
    unittest.main()
