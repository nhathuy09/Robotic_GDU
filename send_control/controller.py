import threading
import time
from functools import reduce
from operator import xor
from typing import NamedTuple

import numpy as np
import serial

from config import (
    APPROACH_SPEED,
    BASE_SPEED,
    DE_FILTER_ALPHA,
    ESP32_MAX_PWM,
    MAX_DT,
    MAX_WHEEL_SPEED,
    MIN_DT,
    MIN_SPEED,
    PWM_MIN_MOVE,
    REF_DT,
    SERIAL_BOOT_DELAY_SEC,
    SERIAL_FEEDBACK_TIMEOUT,
    MOTOR_FRAME_TIMEOUT,
    SERIAL_STOP_REPEAT,
    WHEEL_STOP_EPS,
)


def speed_to_pwm(wheel_speed: float) -> int:
    """Quy đổi vận tốc bánh xe [-MAX_WHEEL_SPEED, MAX_WHEEL_SPEED] sang PWM [-255, 255]."""
    if abs(wheel_speed) < WHEEL_STOP_EPS:
        return 0

    norm = float(np.clip(abs(wheel_speed) / MAX_WHEEL_SPEED, 0.0, 1.0))
    pwm_mag = PWM_MIN_MOVE + norm * (ESP32_MAX_PWM - PWM_MIN_MOVE)
    pwm_val = int(round(min(ESP32_MAX_PWM, pwm_mag)))
    return pwm_val if wheel_speed > 0 else -pwm_val


class TakagiSugenoController:
    # Tâm 5 tập mờ tam giác (NB, NS, ZE, PS, PB)
    E_CENTERS = np.array([-0.75, -0.32, 0.0, 0.32, 0.75], dtype=np.float32)
    DE_CENTERS = np.array([-0.60, -0.25, 0.0, 0.25, 0.60], dtype=np.float32)

    # Bảng luật mờ 5x5 (hàng: e từ NB->PB, cột: de từ NB->PB) -> giá trị crisp đầu ra [-1, 1]
    RULE_TABLE = np.array(
        [
            [-1.00, -0.88, -0.72, -0.50, -0.25],  # e = NB (lệch trái nhiều)
            [-0.82, -0.60, -0.38, -0.15,  0.05],  # e = NS (lệch trái ít)
            [-0.45, -0.20,  0.00,  0.20,  0.45],  # e = ZE (giữa làn)
            [-0.05,  0.15,  0.38,  0.60,  0.82],  # e = PS (lệch phải ít)
            [ 0.25,  0.50,  0.72,  0.88,  1.00],  # e = PB (lệch phải nhiều)
        ],
        dtype=np.float32,
    )

    def __init__(self, de_alpha: float = DE_FILTER_ALPHA):
        self.de_alpha = float(np.clip(de_alpha, 0.0, 0.99))
        self.prev_error = 0.0
        self.filtered_de = 0.0
        self.initialized = False

    def reset(self):
        """Đặt lại trạng thái bộ lọc đạo hàm khi mất làn hoặc vừa chuyển trạng thái giao lộ."""
        self.prev_error = 0.0
        self.filtered_de = 0.0
        self.initialized = False

    @staticmethod
    def _triangular_memberships(x: float, centers: np.ndarray) -> np.ndarray:
        """Tính độ thuộc của giá trị x trên dãy tâm tam giác có vai bão hòa ở 2 biên."""
        n = len(centers)
        mu = np.zeros(n, dtype=np.float32)
        x = float(np.clip(x, centers[0], centers[-1]))

        for i in range(n):
            if i > 0 and centers[i - 1] < x <= centers[i]:
                mu[i] = (x - centers[i - 1]) / (centers[i] - centers[i - 1])
            elif i < n - 1 and centers[i] <= x < centers[i + 1]:
                mu[i] = (centers[i + 1] - x) / (centers[i + 1] - centers[i])
            elif abs(x - centers[i]) < 1e-6:
                mu[i] = 1.0
        return mu

    def _infer_steer(self, e: float, de: float) -> float:
        """Suy diễn mờ TSK bằng phép nhân tích (Product) và trung bình có trọng số."""
        mu_e = self._triangular_memberships(e, self.E_CENTERS)
        mu_de = self._triangular_memberships(de, self.DE_CENTERS)

        weights = np.outer(mu_e, mu_de)
        weight_sum = float(weights.sum())
        if weight_sum <= 1e-6:
            return float(np.clip(e, -1.0, 1.0))

        return float(np.sum(weights * self.RULE_TABLE) / weight_sum)

    def compute_wheel_speeds(
        self,
        error: float,
        dt: float,
        state: str = "FOLLOW_LANE",
        locked_sign: str | None = None,
    ) -> tuple[float, float]:
        """
        Tính vận tốc 2 bánh (left_speed, right_speed):
        - error > 0: mục tiêu nằm bên phải -> tăng bánh trái, giảm bánh phải để rẽ phải.
        """
        e = float(np.clip(error, -1.0, 1.0))
        safe_dt = float(np.clip(dt, MIN_DT, MAX_DT))

        if not self.initialized:
            raw_de = 0.0
            self.initialized = True
        else:
            raw_de = ((e - self.prev_error) / safe_dt) * REF_DT

        self.prev_error = e
        self.filtered_de = (
            self.de_alpha * self.filtered_de + (1.0 - self.de_alpha) * raw_de
        )
        de = float(np.clip(self.filtered_de, -1.0, 1.0))

        steer_norm = self._infer_steer(e, de)

        # Điều chỉnh tốc độ tịnh tiến và độ nhạy lái theo trạng thái hành trình
        if state != "FOLLOW_LANE":
            # Đang thực hiện rẽ/qua giao lộ
            v_forward = APPROACH_SPEED
            steer_gain = APPROACH_SPEED * 1.15
        elif locked_sign is not None:
            # Đã thấy biển báo, giảm tốc tiếp cận giao lộ để tránh lố cua
            v_forward = APPROACH_SPEED
            steer_gain = APPROACH_SPEED * 0.95
        else:
            # Bám làn bình thường: tự giảm ga khi vào cua gắt
            curve_factor = abs(steer_norm)
            v_forward = BASE_SPEED - curve_factor * (BASE_SPEED - MIN_SPEED)
            steer_gain = v_forward * 0.90

        steer_delta = steer_norm * steer_gain
        left_speed = float(np.clip(v_forward + steer_delta, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED))
        right_speed = float(np.clip(v_forward - steer_delta, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED))
        return left_speed, right_speed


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
        try:
            self.ser = serial.Serial(port, baudrate, timeout=timeout,
                                     write_timeout=timeout, exclusive=True)
            time.sleep(SERIAL_BOOT_DELAY_SEC)
            self.ser.reset_input_buffer()
            # Nhận đúng định dạng T trước khi gửi, rồi kiểm tra ACK cho STOP.
            first = self._wait_for_feedback()
            self.seq = first.seq
            self._write(0, 0)
            ack = self._wait_for_feedback(self.seq)
            if (ack.left, ack.right, ack.status, ack.errors) != (0, 0, 2, first.errors):
                raise OSError("ESP32 chưa xác nhận dừng")
            self.feedback = ack
            self._pending = False
            self._last_rx = self._last_ack = time.monotonic()
            self._thread = threading.Thread(target=self._monitor, name="esp32-rx", daemon=True)
            self._thread.start()
            print(f"[Serial] {port} @ {baudrate} • STOP ACK #{ack.seq}")
        except (OSError, ValueError) as exc:
            self.fault = str(exc)
            if self.ser is not None:
                self.ser.close()
                self.ser = None
            print(f"[Serial] Chỉ xem camera • {exc}")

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
                break

    def _trip(self, reason):
        self.fault = str(reason)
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
