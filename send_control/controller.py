import os
import threading
import time
from functools import reduce
from operator import xor
from typing import NamedTuple

import serial
from serial.tools import list_ports

from config import (
    ESP32_MAX_PWM,
    SERIAL_AUTO_FIND,
    SERIAL_BOOT_DELAY_SEC,
    SERIAL_FEEDBACK_TIMEOUT,
    MOTOR_FRAME_TIMEOUT,
    SERIAL_RETRY_SEC,
    SERIAL_STOP_REPEAT,
    SERIAL_USB_ID,
)


def find_port(port):
    """USB có thể đổi ttyUSB0 thành ttyUSB1 khi cắm lại. Chỉ tự chọn khi có đúng một mạch."""
    if not SERIAL_AUTO_FIND or os.path.exists(port):
        return port
    found = [p.device for p in list_ports.comports() if (p.vid, p.pid) == SERIAL_USB_ID]
    return found[0] if len(found) == 1 else port


def packet(body: str) -> bytes:
    raw = body.encode("ascii")
    return b"$" + raw + b"*%02X\n" % reduce(xor, raw, 0)


class Feedback(NamedTuple):
    ms: int
    seq: int
    left: int
    right: int
    status: int
    errors: int

    @classmethod
    def parse(cls, raw):
        try:
            if not raw.startswith(b"$T,") or not raw.endswith(b"\n"):
                return None
            line = raw.rstrip(b"\r\n")
            body = line[1:-3].decode("ascii")
            if packet(body)[:-1] != line:
                return None
            data = cls(*map(int, body[2:].split(",")))
            if (0 <= data.seq <= 65535 and data.status in (0, 1, 2, 4)
                    and max(abs(data.left), abs(data.right)) <= 255
                    and min(data.ms, data.errors) >= 0):
                return data
        except (TypeError, ValueError):
            pass
        return None


class ESP32SerialBridge:
    """Một luồng nhận phản hồi độc lập. Chỉ khung hình mới được phát lệnh chạy."""

    def __init__(self, port: str, baudrate: int, timeout: float = 0.05):
        self.port = port
        self.ser = None
        self.seq = 0
        self.feedback = None
        self.fault = ""
        self.armed = False
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._thread = None
        self._last_rx = self._last_tx = self._last_ack = 0.0
        self._pending = False
        self._rx = bytearray()
        self._invalid = 0
        self._lost = False
        self._settings = baudrate, timeout
        try:
            self._open()
            print(f"[Serial] {self.port} @ {baudrate} • STOP ACK #{self.seq}")
        except (OSError, ValueError) as exc:
            self._drop(exc)
            print(f"[Serial] Chỉ xem camera • {exc}")
        self._thread = threading.Thread(target=self._run, name="esp32-rx", daemon=True)
        self._thread.start()

    def _drop(self, reason):
        self.armed = False
        self.fault = str(reason)
        self._lost = True
        ser, self.ser = self.ser, None
        if ser is not None:
            ser.close()

    def _open(self):
        """Mở cổng và chỉ báo sẵn sàng sau khi ESP32 xác nhận đã dừng."""
        baudrate, timeout = self._settings
        self.port = find_port(self.port)
        self._rx.clear()
        self.ser = serial.Serial(self.port, baudrate, timeout=timeout,
                                 write_timeout=timeout, exclusive=True)
        time.sleep(SERIAL_BOOT_DELAY_SEC)
        self.ser.reset_input_buffer()
        # Nhận đúng định dạng T trước khi gửi, rồi kiểm tra ACK cho STOP.
        first = self._wait_for_feedback()
        with self._lock:
            self.seq = first.seq
            self._write(0, 0)
            expected = self.seq
        ack = self._wait_for_feedback(expected)
        if (ack.left, ack.right, ack.status, ack.errors) != (0, 0, 2, first.errors):
            raise OSError("ESP32 chưa xác nhận dừng")
        with self._lock:
            self.feedback = ack
            self._pending = self.seq != ack.seq
            self._last_rx = self._last_ack = time.monotonic()
            self._lost = False
            self.fault = ""

    def _run(self):
        """Giám sát, và khi rút/cắm lại USB thì tự kết nối lại. Không bao giờ tự chạy tiếp."""
        while not self._done.is_set():
            if not self._lost:
                self._monitor()
            if self._done.is_set() or not self._lost:
                return
            with self._lock:
                self._drop(self.fault)
            if self._done.wait(SERIAL_RETRY_SEC):
                return
            try:
                self._open()
                print(f"[Serial] Đã kết nối lại {self.port} • STOP ACK #{self.seq} • động cơ tắt")
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                with self._lock:
                    self._drop(exc)

    def _read_feedback(self):
        # read_until có thể trả lại nửa dòng khi chạm timeout 50 ms.
        # Dùng chung bộ đệm cho bắt tay, giám sát và xác nhận dừng.
        chunk = self.ser.read_until(size=128)
        if not chunk:
            return None
        start = chunk.rfind(b"$")
        if start >= 0:
            self._rx.clear()
            chunk = chunk[start:]
        self._rx.extend(chunk)
        if len(self._rx) > 128:
            self._rx.clear()
            self._invalid += 1
            return None
        if not self._rx.endswith(b"\n"):
            return None
        data = Feedback.parse(bytes(self._rx))
        self._rx.clear()
        if data is None:
            self._invalid += 1
        return data

    def _wait_for_feedback(self, seq=None):
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            data = self._read_feedback()
            if data and (seq is None or data.seq == seq):
                return data
        raise TimeoutError("Thiếu phản hồi hợp lệ từ ESP32")

    def _write(self, left, right):
        self.seq = (self.seq + 1) & 0xFFFF
        frame = packet(f"M,{self.seq},{left},{right}")
        if self.ser.write(frame) != len(frame):
            raise OSError("Ghi thiếu dữ liệu Serial")
        self._last_tx = time.monotonic()
        if not self._pending:
            self._last_ack = self._last_tx
        self._pending = True
        return frame.decode("ascii").strip()

    @property
    def ready(self):
        return (not self.fault and not self._done.is_set() and self.feedback is not None
                and time.monotonic() - self._last_rx < SERIAL_FEEDBACK_TIMEOUT)

    def _stop_locked(self, repeat):
        self.armed = False
        if self.ser is None or not self.ser.is_open:
            return
        for _ in range(max(1, repeat)):
            try:
                self._write(0, 0)
            except OSError as exc:
                self.fault = self.fault or str(exc)
                self._lost = True
                break

    def _trip(self, reason):
        self.fault = str(reason)
        # Lỗi cổng thì mở lại. Lỗi do ESP32 báo vẫn khóa đến khi khởi động lại app.
        self._lost = self._lost or isinstance(reason, (OSError, TypeError))
        self._stop_locked(SERIAL_STOP_REPEAT)
        print(f"[Serial] Dừng • {self.fault}")

    def _monitor(self):
        recovering = False
        probe_at = 0.0
        probe_errors = None
        while not self._done.is_set():
            try:
                data = self._read_feedback()
            except (OSError, TypeError) as exc:
                with self._lock:
                    self._trip(exc)
                return
            with self._lock:
                if self._done.is_set() or (self.fault and not recovering):
                    return
                now = time.monotonic()
                if recovering:
                    # Không phát lại lệnh chạy. Khi nhận lại telemetry, gửi STOP
                    # mới và chỉ mở khóa kết nối khi đúng ACK, PWM 0 và status 2.
                    if data is None:
                        continue
                    if (probe_errors is not None and data.seq == self.seq
                            and data.status == 2 and not data.left and not data.right
                            and data.errors == probe_errors):
                        self.feedback = data
                        self._last_rx = self._last_ack = now
                        self._pending = False
                        self.fault = ""
                        recovering = False
                        print(f"[Serial] Đã kết nối lại • STOP ACK #{data.seq} • động cơ tắt")
                    elif now >= probe_at:
                        try:
                            self._write(0, 0)
                        except OSError as exc:
                            self._trip(exc)
                            return
                        probe_at = now + 1.0
                        probe_errors = data.errors
                    continue
                if data:
                    prev = self.feedback
                    advance = (data.seq - prev.seq) & 0xFFFF
                    if (data.errors != prev.errors or data.status in (1, 4)
                            or advance > ((self.seq - prev.seq) & 0xFFFF)):
                        self._trip("ESP32 báo lỗi, watchdog hoặc sai số thứ tự")
                        return
                    self._last_rx = now
                    if advance:
                        self._last_ack = now
                    self._pending = data.seq != self.seq
                    self.feedback = data
                    if not self.armed and not self._pending and (data.left or data.right or data.status != 2):
                        self._trip("ESP32 chưa dừng")
                        return
                rx_age = now - self._last_rx
                ack_age = now - self._last_ack
                if rx_age >= SERIAL_FEEDBACK_TIMEOUT or (self._pending and ack_age >= SERIAL_FEEDBACK_TIMEOUT):
                    reason = (f"Không có gói ESP32 hợp lệ trong {rx_age:.2f}s"
                              if rx_age >= SERIAL_FEEDBACK_TIMEOUT
                              else f"ACK không tăng trong {ack_age:.2f}s")
                    self._trip(f"{reason} • TX #{self.seq}, RX #{self.feedback.seq}, gói lỗi {self._invalid}")
                    recovering = True
                    probe_at = 0.0
                    probe_errors = None
                    continue
                if self.armed and now - self._last_tx >= MOTOR_FRAME_TIMEOUT:
                    self._stop_locked(SERIAL_STOP_REPEAT)

    def arm(self):
        with self._lock:
            if not self.ready or self._pending or self.feedback.status != 2:
                return False
            self.armed = True
            self._last_tx = time.monotonic()
            return True

    def send_pwm(self, left_pwm: int, right_pwm: int) -> str:
        with self._lock:
            if not self.armed:
                return "Đã khóa"
            if not self.ready or time.monotonic() - self._last_tx >= MOTOR_FRAME_TIMEOUT:
                self._stop_locked(SERIAL_STOP_REPEAT)
                return "Đã dừng"
            def clamp(value):
                return max(-ESP32_MAX_PWM, min(ESP32_MAX_PWM, int(value)))
            try:
                return self._write(clamp(left_pwm), clamp(right_pwm))
            except (OSError, ValueError, OverflowError) as exc:
                self._trip(exc)
                return "Lỗi Serial"

    def stop(self, repeat: int = SERIAL_STOP_REPEAT):
        with self._lock:
            self._stop_locked(repeat)

    def close(self):
        self._done.set()
        self.stop()
        if self._thread:
            self._thread.join(timeout=.5)
        if self.ser is not None:
            self.ser.close()
            self.ser = None
