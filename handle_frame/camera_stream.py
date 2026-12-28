"""Capture the latest frame, estimate road geometry and dispatch fresh commands."""
from collections import deque
import logging
import subprocess
import threading
import time

import cv2
from .perspective import Perspective
from .lane import Lane
from .motion import Motion
from .sign_detector import SignDetector
from .sign_gate import SignGate
from send_control.guidance import Guidance, pursue, NOMINAL_SPEED
from send_control.pwm import balanced_pair, launch_pair, pulse_command
from config import (CAM_INDEX, CAP_WIDTH, CAP_HEIGHT, CAM_FPS, CAM_ROTATE_180,
                    PWM_DEFAULT_LIMIT, PWM_SLIDER_MAX, WHEEL_TEST_SEC)


def undervoltage():
    """True while the Pi runs slow because of weak power. False where that is unknown."""
    try:
        out = subprocess.run(['vcgencmd', 'get_throttled'], capture_output=True, text=True, timeout=.5)
        return bool(int(out.stdout.split('=')[1], 16) & 5)
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return False


def jpeg(frame):
    ok, data = cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,82])
    return data.tobytes() if ok else None


class CameraStreamWorker:
    def __init__(self, serial_bridge=None):
        self.serial_bridge = serial_bridge
        self.lock = threading.RLock()
        self.thread = self._test = None
        self.drive_status = 'Xe đang dừng'
        self.running = False
        self.rotate_180 = CAM_ROTATE_180
        self.latest_raw_frame = self.latest_frame_jpg = None
        self.error = ''
        self.fps = 0.
        self.snapshot = None
        self.pwm_limit = PWM_DEFAULT_LIMIT
        self.view = None
        self.auto = None
        self.info = {}
        self.latest_bev = None
        self.trace = deque(maxlen=1800)
        self.last_vision = 0.
        self.ready_frames = 0
        self._latest = None
        self.heartbeat = 0.
        self._checked, self._advice, self._seen, self._signs = -100., '', None, None

    @property
    def following(self):
        return self.auto is not None

    def start_auto(self, level, balance):
        with self.lock:
            if (self.following or self.testing or not self.running or not self.serial_bridge
                    or self.ready_frames < 3 or time.monotonic()-self.last_vision > .18
                    or not 40 <= level <= 95 or not -15 <= balance <= 15
                    or self.pwm_limit < 140 or not self.serial_bridge.arm()):
                return False
            self.auto = Guidance(self.view.axle_offset_cm, level, balance)
            self.heartbeat = time.monotonic()
            self.trace.clear()
            self.drive_status = 'Đang điều khiển'
            return True

    def advice(self):
        """What keeps the car from driving well right now, for the page."""
        now = time.monotonic()
        if now-self._checked > 3:
            self._checked = now
            notes = []
            if undervoltage():
                notes.append('Nguồn Pi bị sụt áp: xử lý chậm 3 lần, cần nguồn 5V/3A riêng.')
            if self.view and self.view is not self._seen:
                self._seen, self._signs = self.view, self.view.sign_range()
            if self.view and self._signs is None:
                notes.append('Camera chúi quá thấp, không thấy biển bên đường: ngẩng lên rồi hiệu chuẩn lại.')
            self._advice = ' '.join(notes)
        return self._advice

    @property
    def testing(self):
        return self._test is not None

    def set_pwm_limit(self, value):
        with self.lock:
            self.pwm_limit = max(0, min(PWM_SLIDER_MAX, int(value)))
            if (self.testing or self.following) and self.pwm_limit == 0:
                self.halt()

    def halt(self, reason='Xe đang dừng'):
        with self.lock:
            self.drive_status = reason
            if self.following:
                self.info = dict(self.info, state='STOP', command=(0,0))
            self.auto = None
            if self.testing:
                self._test.set()
                self._test = None
            if self.serial_bridge:
                self.serial_bridge.stop()

    def start_wheel_test(self, side, hold=None):
        with self.lock:
            if hold is not None and (type(hold) is not int or not 0 < hold <= self.pwm_limit):
                return False
            if (side not in ('left', 'right', 'both') or self.thread or self.testing
                    or not self.pwm_limit or not self.serial_bridge or not self.serial_bridge.arm()):
                return False
            token = self._test = threading.Event()
            threading.Thread(target=self._pulse, args=(token, side, hold or self.pwm_limit, self.pwm_limit if hold else None),
                             daemon=True).start()
            return True

    def start_load_test(self, hold, balance=-5, *, duration=.5):
        """Single forward pulse with independent trim, separate from unloaded tests."""
        with self.lock:
            if (self.thread or self.running or self.testing or self.pwm_limit < 140
                    or duration not in (.5, 1.5)
                    or (duration == 1.5 and (self.pwm_limit, hold, balance) != (140, 70, -5))
                    or type(balance) is not int or not -15 <= balance <= 15
                    or type(hold) is not int or not 40 <= hold <= 95
                    or not self.serial_bridge or not self.serial_bridge.arm()):
                return False
            token = self._test = threading.Event()
            threading.Thread(target=self._pulse, args=(token, 'both', hold, 140, duration, balance, True),
                             daemon=True).start()
            return True

    def _pulse(self, token, side, selected, start=None, duration=WHEEL_TEST_SEC, balance=0, loaded=False):
        begin = time.monotonic()
        end = begin + duration
        bridge = self.serial_bridge
        try:
            while not token.is_set():
                with self.lock:
                    if token is not self._test or not bridge.armed or time.monotonic() >= end:
                        break
                    elapsed = time.monotonic()-begin
                    p = pulse_command(selected, self.pwm_limit, elapsed, start)
                    left, right = balanced_pair(p, balance, start is not None and elapsed < .15)
                    if loaded:
                        goal = balanced_pair(min(selected, self.pwm_limit), balance)
                        left, right = launch_pair(goal, self.pwm_limit, balance, elapsed)
                    bridge.send_pwm(0 if side == 'right' else left, 0 if side == 'left' else right)
                token.wait(max(0., min(.05, end - time.monotonic())))
        finally:
            with self.lock:
                if token is self._test:
                    self.halt()

    def start(self, index=CAM_INDEX, width=CAP_WIDTH, height=CAP_HEIGHT,
              fps=CAM_FPS, rotate_180=CAM_ROTATE_180):
        with self.lock:
            if self.thread or self.testing:
                return
            self.view = Perspective.load()
            self.ready_frames = 0
            self.info = {}
            self.running = True
            self.rotate_180 = rotate_180
            self.error = ''
            self.thread = threading.Thread(target=self._capture, args=(index, width, height, fps),
                                           daemon=True)
            self.thread.start()

    def _encode(self, event):
        view = self.view
        signs = SignDetector()
        if view:
            lane, motion, gate = Lane(view), Motion(view), SignGate(view)
        previous = shown_at = 0.
        missed = wide_until = 0
        while self.running:
            if not event.wait(.1):
                continue
            event.clear()
            item = self._latest
            if not self.running or item is None:
                break
            captured, profile, frame = item
            if captured <= previous:
                continue
            dt = captured-previous if previous else .04
            previous = captured
            pilot = self.auto
            if view is not self.view:
                view = self.view
                lane, motion, gate = Lane(view), Motion(view), SignGate(view)
                missed = wide_until = 0
            if not view or profile != view.profile:
                with self.lock:
                    self.ready_frames = 0
                    self.info = dict(source='CHECK_CALIBRATION')
                    self.latest_bev = None
                    if self.following:
                        self.halt('Sai cấu hình camera')
                self.latest_frame_jpg = jpeg(frame)
                continue
            try:
                bev = view.warp(frame)
                if missed >= 3 or (pilot and (pilot.lost or captured-pilot.align_at < .6)):
                    wide_until = captured + .35
                flow = motion.measure(bev, captured, pilot.side,
                                      pilot.pair[0]*pilot.pair[1] < 0,
                                      *pilot.expected_turn()) if pilot else None
                moved = (flow or pilot.expected_motion(dt)) if pilot else None
                lane.pivoting = pilot is not None and pilot.pose is not None
                lane.approach = pilot is not None and pilot.distance is not None
                path, info, debug = lane.analyze(bev, captured, captured < wide_until,
                                                 gate.active or (pilot and pilot.choice), moved)
                missed = 0 if path else missed+1
                if lane.turned:
                    gate.consume(lane.turned)
                confirmed = signs.update(frame,dt)
                sign = gate.update(signs.last_label, signs.last_bbox, confirmed, moved, dt,
                                   lane.width/2, info['junction'])
                if not pilot:
                    motion.prev = None
                output = (0,0)
                target = pursue(path, NOMINAL_SPEED, view.axle_offset_cm)[1] if path else None
                if pilot:
                    output = pilot.step(path,info,sign,captured,flow,self.pwm_limit)
                    if pilot.consume:
                        signs.reset_with_cooldown(completed_turn=True)
                        gate.consume(pilot.turned)
                    target = pilot.aim
                if target:
                    cv2.circle(debug,lane.pixel(*target),5,(0,0,255),-1)
                info.update(sign=gate.active or gate.pending, obeying=gate.active,
                            sign_distance=gate.distance, detected=signs.last_label,
                            state=pilot.state if pilot else 'PREVIEW',
                            hz=round(1/max(.001,dt),1), command=output,
                            target=target, turn_in=round(lane.turn_in) if lane.turn_in else None,
                            turning=lane.arc,
                            choice=pilot.choice if pilot else None,
                            distance=round(pilot.distance,1) if pilot and pilot.distance is not None else None,
                            yaw=round(pilot.yaw,1) if pilot else None,
                            spin_boost=bool(pilot and pilot.spin_boost),
                            frame_yaw_deg=round(flow[1], 2) if flow is not None else None,
                            flow=flow is not None, lost=missed)
                with self.lock:
                    if not self.running or self.auto is not pilot or view is not self.view:
                        continue
                    self.last_vision = captured
                    ready = (path and info['source'] in ('DASH','EDGES')
                             and abs(path.x(view.axle_offset_cm+10)) <= 10 and path.score >= .4)
                    self.ready_frames = self.ready_frames+1 if ready else 0
                    info['ready'] = self.ready_frames >= 3
                    if pilot:
                        now = time.monotonic()
                        bridge = self.serial_bridge
                        if (not bridge.armed or not bridge.ready or now-captured > .18
                                or now-self.heartbeat > .75 or self.rotate_180 != profile[3]):
                            self.halt('Mất nhịp camera, trình duyệt hoặc Serial')
                            continue
                        output = tuple(max(-self.pwm_limit,min(self.pwm_limit,v)) for v in output)
                        bridge.send_pwm(*output)
                        if not bridge.armed:
                            self.halt('ESP32 đã khóa')
                            continue
                        self.trace.append(dict(info, t=round(captured,3), command=output,
                                               pwm=list(bridge.feedback[2:4])))
                    self.info = info
                # The page refreshes five times a second. Encoding every frame only delays driving.
                if captured-shown_at > .18:
                    shown_at = captured
                    shown = frame.copy()
                    signs.draw_debug(shown)
                    self.latest_frame_jpg = jpeg(shown)
                    self.latest_bev = jpeg(debug)
            except Exception as exc:
                logging.exception('Camera processing error')
                self.error = str(exc)
                self.running = False
                break

    def _capture(self, index, width, height, fps):
        event = threading.Event()
        encoder = None
        cap = None
        try:
            cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(index)
            if not cap.isOpened():
                raise RuntimeError(f'Không mở được /dev/video{index}')
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            start, count = time.monotonic(), 0
            encoder = threading.Thread(target=self._encode, args=(event,), daemon=True)
            encoder.start()
            while self.running:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError('Mất hình webcam')
                captured = time.monotonic()
                rotated = self.rotate_180
                if rotated:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                profile = (index, frame.shape[1], frame.shape[0], rotated)
                self.snapshot = profile, frame
                self.latest_raw_frame = frame
                self._latest = captured, profile, frame
                event.set()
                count += 1
                now = time.monotonic()
                if now - start >= .5:
                    self.fps = count / (now - start)
                    start, count = now, 0
        except (RuntimeError, cv2.error) as exc:
            self.error = str(exc)
        finally:
            self.running = False
            event.set()
            with self.lock:
                if self.following:
                    self.halt('Camera đã dừng')
                self.ready_frames = 0
                self.info = {}
                self.latest_bev = None
            if encoder is not None:
                encoder.join()
            self._latest = None
            if cap is not None:
                cap.release()
            with self.lock:
                self.latest_raw_frame = self.latest_frame_jpg = None
                self.running = False
                self.fps = 0.
                self.snapshot = None
                self.thread = None

    def stop(self):
        self.halt()
        with self.lock:
            self.running = False
            thread = self.thread
        if thread:
            thread.join(timeout=2)
