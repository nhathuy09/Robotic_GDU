"""CLI wiring only. All hardware and web server entry points are mocked."""
import sys
import unittest
from unittest.mock import patch

import config
import main


class SerialUIStartup(unittest.TestCase):
    def launch(self, args, expected, camera=False):
        with patch.object(sys, 'argv', ['main.py']+args), \
             patch.object(main, 'RobotSystem') as system, \
             patch.object(main, 'VisionDashboardApp'), \
             patch.object(main.app, 'get', return_value=lambda fn: fn), \
             patch.object(main.app, 'on_shutdown'), \
             patch.object(main.ui, 'run'):
            main.main()
            system.assert_called_once_with(expected)
            worker=system.return_value.camera_worker
            worker.set_motor.assert_not_called()
            if camera:worker.start.assert_called_once_with()
            else:worker.start.assert_not_called()
            system.return_value.serial_bridge.arm.assert_not_called()

    def test_explicit_serial_only_opens_interface(self):
        self.launch(['--serial'],True)

    def test_explicit_no_serial(self):
        self.launch(['--no-serial'],False)

    def test_default_respects_config(self):
        self.launch([],config.ENABLE_SERIAL)

    def test_camera_never_arms_motor(self):
        self.launch(['--serial','--camera','--pwm-limit','155'],True,camera=True)


if __name__=='__main__':
    unittest.main()
