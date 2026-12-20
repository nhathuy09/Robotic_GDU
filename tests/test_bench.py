import unittest
from unittest.mock import Mock, patch

from handle_frame.camera_stream import CameraStreamWorker


class BenchTest(unittest.TestCase):
    def setUp(self):
        self.bridge = Mock()
        self.worker = CameraStreamWorker(self.bridge)

    def test_camera_blocks_pulse(self):
        self.worker.thread = Mock()
        self.assertFalse(self.worker.start_wheel_test("left"))
        self.bridge.arm.assert_not_called()

    def test_limit_zero_blocks_test(self):
        self.worker.set_pwm_limit(0)
        self.assertFalse(self.worker.start_wheel_test("both"))
        self.bridge.arm.assert_not_called()

    @patch("handle_frame.camera_stream.threading.Thread")
    def test_stop_cancels_pending_pulse(self, thread):
        self.assertTrue(self.worker.start_wheel_test("right"))
        token = self.worker._test
        self.worker.halt()
        self.worker._pulse(token, "right", 100)
        self.bridge.send_pwm.assert_not_called()
        self.bridge.stop.assert_called_once()
        self.assertFalse(self.worker.testing)

    @patch("handle_frame.camera_stream.threading.Thread")
    def test_zero_stops_active_test(self, thread):
        self.worker.start_wheel_test("left")
        self.worker.set_pwm_limit(0)
        self.bridge.stop.assert_called_once()
        self.assertFalse(self.worker.testing)

    def test_two_stage_limit_and_timing(self):
        from handle_frame.camera_stream import pulse_command
        self.assertEqual(pulse_command(58, 140, .149, 140), 140)
        self.assertEqual(pulse_command(58, 140, .15, 140), 58)
        self.assertEqual(pulse_command(58, 45, .1, 140), 45)
        self.assertEqual(pulse_command(58, 0, .2, 140), 0)
        self.assertEqual(pulse_command(80, 140, .01), 80)

    def test_invalid_hold_cannot_arm(self):
        self.worker.set_pwm_limit(100)
        for value in (0, -1, 101, 1.5):
            self.assertFalse(self.worker.start_wheel_test('both', value))
        self.bridge.arm.assert_not_called()

    @patch("handle_frame.camera_stream.threading.Thread")
    def test_two_stage_stop(self, thread):
        self.assertTrue(self.worker.start_wheel_test('left', 50))
        args = thread.call_args.kwargs['args']
        self.assertEqual(args[1:], ('left', 50, self.worker.pwm_limit))
        self.worker.halt()
        self.worker._pulse(*args)
        self.bridge.send_pwm.assert_not_called()

    @patch("handle_frame.camera_stream.threading.Thread")
    def test_loaded_both_only(self, thread):
        self.worker.set_pwm_limit(176)
        self.assertTrue(self.worker.start_load_test(58))
        args = thread.call_args.kwargs['args']
        self.assertEqual(args[1:], ('both', 58, 140, .5, -5, True))
        self.assertFalse(self.worker.start_load_test(58))
        self.worker.halt()
        self.worker._pulse(*args)
        self.bridge.send_pwm.assert_not_called()

    def test_loaded_interlocks(self):
        self.worker.set_pwm_limit(139)
        self.assertFalse(self.worker.start_load_test(58))
        self.worker.set_pwm_limit(140)
        for n in (0,39,96,58.5):
            self.assertFalse(self.worker.start_load_test(n))
        self.worker.running = True
        self.assertFalse(self.worker.start_load_test(58))
        self.bridge.arm.assert_not_called()

    @patch("handle_frame.camera_stream.threading.Thread")
    def test_load_timing(self, thread):
        self.worker.set_pwm_limit(140)
        self.assertTrue(self.worker.start_load_test(58))
        args = thread.call_args.kwargs['args']
        ticks = iter([0., .10, .16, .49, .51])
        clock = [0.]
        def advance(_):
            clock[0] = next(ticks)
        with patch.object(args[0], 'wait', side_effect=advance), patch('handle_frame.camera_stream.time.monotonic', side_effect=lambda: clock[0]):
            self.worker._pulse(*args)
        self.assertEqual([c.args for c in self.bridge.send_pwm.call_args_list], [(134,140)]*3 + [(130,136),(53,58)])
        self.bridge.stop.assert_called_once()

    @patch("handle_frame.camera_stream.threading.Thread")
    def test_speed_measurement(self, thread):
        self.worker.set_pwm_limit(140)
        self.assertFalse(self.worker.start_load_test(70, duration=2))
        self.assertFalse(self.worker.start_load_test(95, duration=1.5))
        self.bridge.arm.assert_not_called()
        self.assertTrue(self.worker.start_load_test(70, duration=1.5))
        args = thread.call_args.kwargs['args']
        self.assertEqual(args[4], 1.5)
        clock = [0.]
        ticks = iter([.35, .50, 1.49, 1.50])
        def advance(_):
            clock[0] = next(ticks)
        with patch.object(args[0], 'wait', side_effect=advance), patch('handle_frame.camera_stream.time.monotonic', side_effect=lambda: clock[0]):
            self.worker._pulse(*args)
        self.assertEqual([c.args for c in self.bridge.send_pwm.call_args_list], [(134,140)] + [(65,70)]*3)
        self.bridge.stop.assert_called_once()

    def test_trim_directions(self):
        from handle_frame.camera_stream import balanced_pair
        self.assertEqual(balanced_pair(58, 0), (58,58))
        self.assertEqual(balanced_pair(58, 5), (58,53))
        self.assertEqual(balanced_pair(140, 5, True), (140,134))
        self.assertEqual(balanced_pair(0, -15), (0,0))

    def test_invalid_trim_never_arms(self):
        for n in (-16, 16, 3.5, None):
            self.assertFalse(self.worker.start_load_test(58, n))
        self.bridge.arm.assert_not_called()
