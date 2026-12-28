"""USB unplug and renumbering, with a fake ESP32. No hardware."""
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from send_control import controller
from send_control.controller import ESP32SerialBridge, find_port, packet


class FakeESP32:
    """Echoes sequence numbers. `alive` False behaves like a pulled cable."""
    opened = []
    alive = True
    present = True

    def __init__(self, port, *args, **kwargs):
        if not FakeESP32.present:
            raise OSError('No such file or directory: ' + port)
        FakeESP32.opened.append(port)
        self.seq, self.left, self.right, self.is_open = 7, 0, 0, True
        self.sent = []

    def reset_input_buffer(self):
        pass

    def read_until(self, size):
        time.sleep(.005)
        if not FakeESP32.alive or not self.is_open:
            raise OSError('device disconnected')
        status = 0 if self.left or self.right else 2
        return packet(f'T,1,{self.seq},{self.left},{self.right},{status},0')

    def write(self, frame):
        if not FakeESP32.alive:
            raise OSError('device disconnected')
        _, seq, left, right = frame[1:-4].decode().split(',')
        self.seq, self.left, self.right = int(seq), int(left), int(right)
        self.sent.append((self.left, self.right))
        return len(frame)

    def close(self):
        self.is_open = False


def wait(check, seconds=3.):
    end = time.monotonic()+seconds
    while time.monotonic() < end and not check():
        time.sleep(.01)
    return check()


class SerialTest(unittest.TestCase):
    def setUp(self):
        FakeESP32.opened, FakeESP32.alive, FakeESP32.present = [], True, True
        for name, value in dict(SERIAL_BOOT_DELAY_SEC=0, SERIAL_RETRY_SEC=.03).items():
            p = patch.object(controller, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(controller.serial, 'Serial', FakeESP32)
        p.start()
        self.addCleanup(p.stop)

    def bridge(self):
        b = ESP32SerialBridge('/dev/ttyNONE', 115200)
        self.addCleanup(b.close)
        return b

    def test_reconnects_stopped_and_never_drives_by_itself(self):
        b = self.bridge()
        self.assertTrue(wait(lambda: b.ready))
        self.assertTrue(b.arm())
        b.send_pwm(65, 70)
        FakeESP32.alive = False
        self.assertTrue(wait(lambda: b.fault))
        self.assertFalse(b.armed)
        time.sleep(.1)
        FakeESP32.alive = True
        self.assertTrue(wait(lambda: b.ready))
        self.assertFalse(b.armed)
        self.assertEqual(b.send_pwm(65, 70), 'Đã khóa')
        self.assertEqual(set(b.ser.sent), {(0, 0)})
        self.assertTrue(wait(b.arm))

    def test_connects_when_plugged_in_after_start(self):
        FakeESP32.present = False
        b = self.bridge()
        self.assertFalse(b.ready)
        FakeESP32.present = True
        self.assertTrue(wait(lambda: b.ready))

    def test_find_port(self):
        board = SimpleNamespace(device='/dev/ttyUSB1', vid=0x10C4, pid=0xEA60)
        other = SimpleNamespace(device='/dev/ttyUSB5', vid=1, pid=2)
        with patch.object(controller, 'SERIAL_AUTO_FIND', True):
            for ports, expected in (([board, other], '/dev/ttyUSB1'), ([other], '/dev/ttyNONE'),
                                    ([board, board], '/dev/ttyNONE')):
                with patch.object(controller.list_ports, 'comports', return_value=ports):
                    self.assertEqual(find_port('/dev/ttyNONE'), expected)
        with patch.object(controller, 'SERIAL_AUTO_FIND', False):
            self.assertEqual(find_port('/dev/ttyNONE'), '/dev/ttyNONE')


if __name__ == '__main__':
    unittest.main()
