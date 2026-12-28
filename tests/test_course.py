"""Three legs of the competition map: a bend, a three-way fork and two signs in a row."""
import unittest

import tests.course as course
from handle_frame.perspective import Perspective


class CourseTest(unittest.TestCase):
    def leg(self, *args, **options):
        reached, worst, trace = course.drive(*args, **{'dt': .1, **options})
        self.assertTrue(reached, course.brief(trace)[-400:])
        self.assertLess(worst, 10)

    def test_turn_off_right_at_the_fork(self):
        self.leg('N3P')

    def test_weak_wheels_past_a_missing_border(self):
        # Wheels stall below PWM 45 and need 95 to start; 45 cm of border is missing.
        self.leg('N45', friction=(45, 95))
        self.leg('N45', friction=(45, 95), dashes=False)
        self.leg('N45', friction=(45, 95), dashes=False, dt=.05)     # nearer the camera's rate

    def test_two_signs_in_a_row_without_dashes(self):
        self.leg('N6L', dashes=False)

    def test_narrow_road_left_at_the_fork(self):
        self.leg('N3L', width=30.)

    def test_straight_on_dark_road(self):
        self.leg('N3T', 'asphalt')

    def test_camera_tilt_decides_whether_signs_are_seen(self):
        self.assertIsNotNone(course.VIEW.sign_range())
        low = Perspective((0, 640, 480, False), course.POINTS.tolist(), 5., 21.)
        self.assertIsNone(low.sign_range())


if __name__ == '__main__':
    unittest.main()
