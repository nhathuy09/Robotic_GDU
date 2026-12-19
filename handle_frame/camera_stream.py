from handle_frame.telemetry_log import save_drive, save_pulse
from collections import deque
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import config as cfg

from config import (
    BEV_SINGLE_PWM_RATIO,
    BEV_DASH_PWM_RATIO,
    CAM_FPS,
    CAM_INDEX,
    CAM_ROTATE_180,
    CAP_HEIGHT,
    CAP_WIDTH,
    CURVE_ENTRY_DEPTH,
    LANE_PWM_LIMIT,
    LANE_MIN_WIDTH_PX,
    PWM_SLIDER_MAX,
    PWM_LIMIT_RISE_PER_SEC,
    START_ASSIST_SEC,
    CURVE_HINT_PWM, CURVE_APPROACH_PWM, CURVE_NEAR_PWM, CURVE_TURN_PWM,
    TURN_LOST_HOLD_SEC,
    TURN_REACQUIRE_FRAMES,
    WHEEL_TEST_SEC,
    MOTOR_FRAME_TIMEOUT,
    LANE_SEARCH_KICK_SEC, LANE_REACQUIRE_PWM, LANE_REPLAY_SEC, LANE_SEARCH_FIRST_SEC, LANE_SEARCH_SWEEP_SEC, LANE_SEARCH_PWM, LANE_SEARCH_REACQUIRE_FRAMES,
    LOST_HOLD_SEC,
    LOST_SLOWDOWN,
    MAX_TIMER_DT,
    OUT_HEIGHT,
    OUT_WIDTH,
)
from send_control.controller import speed_to_pwm


def lane_pwm(left_speed, right_speed, limit=LANE_PWM_LIMIT):
    left, right = speed_to_pwm(left_speed), speed_to_pwm(right_speed)
    limit = max(0, min(255, PWM_SLIDER_MAX, int(limit)))
    scale = min(1.0, limit / max(abs(left), abs(right), 1))
    return round(left * scale), round(right * scale)


class CameraStreamWorker:
    """Điều phối luồng camera nền và kết nối các class xử lý ảnh + điều khiển."""

    def __init__(
        self,
        sign_detector,
        lane_nav=None,
        controller=None,
        serial_bridge=None,
        out_width=OUT_WIDTH,
        out_height=OUT_HEIGHT,
    ):
        self.detector = sign_detector
        self.lane_nav = lane_nav
        self.controller = controller
        self.serial_bridge = serial_bridge
        self.out_width = out_width
        self.out_height = out_height

        self.lock = threading.Lock()
        self.cap = None
        self.thread = None
        self.running = False
        self.active_cfg = None
        self.rotate_180 = CAM_ROTATE_180
        self.motor_enabled = False
        self.pwm_limit = max(0, min(PWM_SLIDER_MAX, LANE_PWM_LIMIT))
        self._ceiling = float(self.pwm_limit)
        self._test = None
        self._assist_until = 0.
        self._drive_trace = deque(maxlen=3000)
        self._recent_frames=deque(maxlen=16)
        self._event_frames=()
        self._drive_save = None
        self._reset_corner()
        self._confirmed_turn = None
        self._good_frames = 0
        self.recovering = False
        self.last_lane_at = 0.0
        self.motor_note = ""
        self.last_stop_reason = ""
        self.last_stop_time = ""

        self.state = "FOLLOW_LANE"
        self.lost_time = 0.0

        self.latest_frame_jpg = None
        self.latest_arrow_jpg = None
        self.error_msg = None
        self.telemetry = {
            "fps": 0.0,
            "actual_cap_res": "--",
            "locked_sign": None,
            "last_label": None,
            "last_score": 0.0,
            "fsm_state": "FOLLOW_LANE",
            "lane_error": 0.0,
            "pwm_cmd": "M,0,0",
            "template_sources": self.detector.get_source_summary(),
        }
        self.latest_raw_frame = None

    @property
    def lane_ready(self):
        return (self.running and self.rotate_180 == CAM_ROTATE_180 and self.last_lane_at > 0 and not self.recovering
                and time.monotonic() - self.last_lane_at < MOTOR_FRAME_TIMEOUT)

    @property
    def testing(self):
        return self._test is not None

    def set_pwm_limit(self, value):
        with self.lock:
            self.pwm_limit = max(0, min(PWM_SLIDER_MAX, int(value)))
            if not self.motor_enabled or self.pwm_limit < self._ceiling:
                self._ceiling = float(self.pwm_limit)
            if not self.pwm_limit and self.motor_enabled:
                self._disable("Giới hạn PWM bằng 0")
            return self.pwm_limit

    def start_wheel_test(self, side):
        """Một xung ngắn, không chia sẻ quyền phát lệnh với camera."""
        with self.lock:
            if (side not in ("left", "right", "both") or self.running or self.motor_enabled
                    or self.thread is not None or not self.pwm_limit or not self.serial_bridge
                    or not self.serial_bridge.arm()):
                return False
            token = self._test = threading.Event()
            self.motor_enabled = True
            self.motor_note = ""
            thread = threading.Thread(target=self._pulse, args=(token, side, self.pwm_limit),
                                      name="wheel-test", daemon=True)
            thread.start()
            return True

    def _pulse(self, token, side, selected):
        started = time.monotonic()
        end = started + WHEEL_TEST_SEC
        samples = []
        try:
            while not token.is_set():
                with self.lock:
                    if (self._test is not token or time.monotonic() >= end
                            or not self.serial_bridge.armed):
                        break
                    p = min(selected, self.pwm_limit)
                    self.telemetry["pwm_cmd"] = self.serial_bridge.send_pwm(
                        0 if side == "right" else p, 0 if side == "left" else p)
                    fb = getattr(self.serial_bridge, 'feedback', None)
                    samples.append((round(time.monotonic()-started,5), self.telemetry["pwm_cmd"],
                                    fb.seq if fb else None, fb.left if fb else None,
                                    fb.right if fb else None, fb.status if fb else None))
                token.wait(max(0.0, min(.05, end - time.monotonic())))
        finally:
            with self.lock:
                if self._test is token:
                    self._disable("Đã kết thúc thử bánh")

            if samples:
                save_pulse(Path(__file__).parent.parent, side, selected, samples,
                           time.monotonic()-started)

    def set_motor(self, enabled, reason=""):
        if not enabled:
            with self.lock:
                self._disable(reason)
                saving = self._drive_save
            # Explicit stop callers may open the final CSV immediately.
            # Neither the capture thread nor its lock waits for disk I/O.
            if saving is not None and threading.current_thread() is not self.thread:
                saving.result()
            return True
        with self.lock:
            if (self.testing or not self.pwm_limit or not self.lane_ready or self.lost_time or not self.serial_bridge
                    or not self.serial_bridge.arm()):
                return False
            self.controller.reset()
            self.lane_nav.set_driving(True)
            self.state = self.lane_nav.state
            self._ceiling = float(self.pwm_limit)
            self._assist_until = time.monotonic() + START_ASSIST_SEC
            self._reset_corner()
            self._drive_trace.clear()
            self._recent_frames.clear()
            self._event_frames=()
            self._sign_frames=[]
            self._drive_start = time.monotonic()
            self.motor_enabled = True
            self.motor_note = ""
            return True

    def _disable(self, reason):
        self._search_started = None
        if self.lane_nav is not None:
            self.lane_nav.searching = False
        if reason and self.motor_enabled:
            self.last_stop_reason=reason
            self.last_stop_time=time.strftime('%H:%M:%S')
        self._assist_until = 0.
        if self._test is not None:
            self._test.set()
            self._test = None
        if self.motor_enabled and self.serial_bridge:
            self.serial_bridge.stop()
        self.motor_enabled = False
        if self._drive_trace:
            rows = self._drive_trace
            self._drive_trace = deque(maxlen=rows.maxlen)
            self._drive_save = save_drive(Path(__file__).parent.parent/"last_drive.csv",
                                          rows, time.monotonic()-self._drive_start, reason,
                                          tuple(sorted(dict(self._event_frames+tuple(getattr(self,"_sign_frames",()))+tuple(self._recent_frames)).items())),
                                          dict(pwm_limit_end=self.pwm_limit, rotate_180=self.rotate_180))
        self.recovering = False
        if self.lane_nav is not None:
            self.lane_nav.set_driving(False)
        self.motor_note = reason
        self.telemetry["pwm_cmd"] = "Đã dừng"

    def start(
        self,
        cam_index=CAM_INDEX,
        cap_width=CAP_WIDTH,
        cap_height=CAP_HEIGHT,
        fps=CAM_FPS,
        rotate_180=CAM_ROTATE_180,
    ):
        target_cfg = (int(cam_index), int(cap_width), int(cap_height))
        with self.lock:
            self.rotate_180 = bool(rotate_180)
            if self.running and self.active_cfg == target_cfg:
                return

        self.stop()
        if self.thread is not None and self.thread.is_alive():
            return

        cap = cv2.VideoCapture(target_cfg[0], cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(target_cfg[0])

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_cfg[1])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_cfg[2])
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_ZOOM, 0)

        if not cap.isOpened():
            cap.release()
            with self.lock:
                self.error_msg = (
                    f"Không mở được camera index={target_cfg[0]}. "
                    "Kiểm tra cáp USB hoặc /dev/video*."
                )
                self.running = False
            return

        real_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        real_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        with self.lock:
            self.cap = cap
            self.active_cfg = target_cfg
            self.error_msg = None
            self.running = True
            self.telemetry["actual_cap_res"] = f"{real_w}x{real_h}"

        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def stop(self):
        with self.lock:
            self.running = False
            self._disable("")
            self.last_lane_at = self.lost_time = 0.0
            self._confirmed_turn = None
            self.recovering = False
            self._good_frames = 0

        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=1.2)
            if self.thread.is_alive():
                with self.lock:
                    self.error_msg = "Camera chưa trả khung hình. Chờ trước khi mở lại."
                return

        with self.lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.thread = None
            if self.lane_nav is not None:
                self.lane_nav.reset()
            self.state = "FOLLOW_LANE"
            self.active_cfg = None
            self.latest_frame_jpg = None
            self.latest_arrow_jpg = None
            self.telemetry["fps"] = 0.0
            self.telemetry["actual_cap_res"] = "--"
            self.telemetry["pwm_cmd"] = "M,0,0"

    def _capture_loop(self):
        try:
            self._process_frames()
        except Exception as exc:
            with self.lock:
                self.error_msg = f"Lỗi xử lý camera • {exc}"
            raise
        finally:
            with self.lock:
                self._disable("")
                self.running = False
                self.last_lane_at = 0.0
                if self.cap is not None:
                    self.cap.release()
                    self.cap = None

    def _reset_corner(self):
        self._hint_until = self._approach_until = self._near_until = 0.
        self.speed_phase = "CRUISE"
        self._arc_memory=None
        self._settle_until=0.
        self._exit_hint=None
        self._exit_turn=None
        self._track_sample=None
        self._motion_cap = float(self.pwm_limit)
        self._align_since = None
        self.command_cap = 0.
        self._search_started = None
        self._search_good = 0
        self._inner_brake = None
        self._replay_used = False
        self._stable_path_since = None
        self._last_pwm = (0,0)
        self._actuator_pwm = np.zeros(2,dtype=float)
        self.requested_pwm = (0,0)
        if self.lane_nav is not None:
            self.lane_nav.searching = False

    def _search_lane(self, now, valid, correction=0., captured=False, diagonal=None):
        if self._search_started is None:
            self._stable_path_since=None
            self._inner_brake = None
            self._search_started = now
            self._diagonal_vote=None
            self._diagonal_used=False
            self._sign_pause_until=now-1.
            self._scan_sign=None
            # Choose once per loss. Never replay an old sign or a rejected target.
            turn = self.lane_nav.active_cmd if self.lane_nav else None
            if not turn and now < self._settle_until:
                turn = self._exit_turn
            self._exit_scan = turn in ('LEFT','RIGHT') and (
                self.state in ('ALIGN_EXIT','RECOVER_EXIT') or now < self._settle_until)
            self._first_scan = turn if self._exit_scan else 'LEFT'
            if self._exit_scan and self._exit_hint:
                stamp,offset = self._exit_hint
                if 0 <= now-stamp <= .28 and abs(offset) >= .16:
                    self._first_scan = 'RIGHT' if offset>0 else 'LEFT'
            self._exit_hint=None
            self._search_return_state = self.state
            self._search_good = 0
            self._last_recovery_error = None
            self._assist_until = 0.
            self.controller.reset()
        if self.state != 'SEARCH_LANE':
            self._search_return_state = self.state
        age = now - self._search_started
        self.recovering = True
        if self.lane_nav is not None:
            self.lane_nav.searching = True
        self.state = 'SEARCH_LANE'
        if valid and self._last_recovery_error is not None and abs(correction-self._last_recovery_error)>.22:
            self._search_good=0
        self._last_recovery_error=correction if valid else None
        self._search_good = self._search_good + 1 if valid else 0
        if (captured and valid) or self._search_good >= LANE_SEARCH_REACQUIRE_FRAMES:
            self.state = self._search_return_state
            self._search_started = None
            self.recovering = False
            self.lost_time = 0.
            self.last_lane_at = now
            self._good_frames = LANE_SEARCH_REACQUIRE_FRAMES
            if self.lane_nav is not None:
                self.lane_nav.searching = False
            self.controller.previous=None
            self.controller.derivative=0.
            self.controller.output=np.array(self._last_pwm,dtype=float)/30.
            return None
        if not self._exit_scan and not valid:
            reason=getattr(self.detector,'last_reason',None)
            pending=self.lane_nav.pending_signs if self.lane_nav else ()
            direction=pending[0]['direction'] if pending else None
            # Pause once per sighting window to collect votes without spinning.
            if direction!=getattr(self.detector,'locked_sign',None):
                direction=None
            if not direction:
                self._scan_sign=None
            if direction in ('LEFT','RIGHT') and self._scan_sign!=direction:
                self._scan_sign=direction
                self._first_scan=direction
                self._search_started=now
                self._sign_pause_until=now+.16
            elif reason in ('INCOMPLETE','VOTING') and now-self._sign_pause_until>.55:
                self._sign_pause_until=now+.20
            if now<self._sign_pause_until:
                self.speed_phase='OBSERVE_SIGN'
                return 0,0
        if not valid and diagonal in ('LEFT','RIGHT') and not self._diagonal_used and (
                not self._scan_sign or self._scan_sign==diagonal):
            prev=self._diagonal_vote
            self._diagonal_vote=now,diagonal
            if prev and prev[1]==diagonal and 0<now-prev[0]<=.12:
                self._first_scan=diagonal
                self._exit_scan=True
                self._diagonal_used=True
                self._search_started=now
                age=0.
            else:
                self.speed_phase='OBSERVE_DIAGONAL'
                return 0,0
        else:
            self._diagonal_vote=None
        if self._exit_scan or self._scan_sign:
            # Stop driving the pivot while confirming paint. Allow for slew to zero.
            if valid:
                self.speed_phase='REACQUIRE'
                self._search_started=now
                return 0,0
            cycle=.22+.20
            sweep=int(age/cycle)
            if age%cycle < .22:
                self.speed_phase='OBSERVE_EXIT'
                return 0,0
            right=(self._first_scan=='RIGHT') != bool(sweep%2)
            self.speed_phase='SEARCH_RIGHT' if right else 'SEARCH_LEFT'
            cap=max(0,round(min(LANE_REACQUIRE_PWM,self.pwm_limit,self._ceiling)))
            self.command_cap=cap
            return (cap,-cap) if right else (-cap,cap)
        # Keep the existing open-road scan outside a turn.
        sweep = 0 if age < LANE_SEARCH_FIRST_SEC else 1 + int(
            (age - LANE_SEARCH_FIRST_SEC) / LANE_SEARCH_SWEEP_SEC)
        if valid:
            self.speed_phase = 'REACQUIRE'
            cap = max(0, round(min(LANE_REACQUIRE_PWM,self.pwm_limit,self._ceiling)))
            self.command_cap = cap
            trim = round(cap * min(.5, abs(correction)))
            return (cap, cap-trim) if correction > 0 else (cap-trim, cap)
        side = 'RIGHT' if sweep % 2 else 'LEFT'
        self.speed_phase = 'SEARCH_' + side
        phase_age = age if not sweep else (age-LANE_SEARCH_FIRST_SEC)%LANE_SEARCH_SWEEP_SEC
        peak=cfg.SEARCH_PEAK_PWM if phase_age<LANE_SEARCH_KICK_SEC else LANE_SEARCH_PWM
        cap = max(0, round(min(peak,self.pwm_limit,self._ceiling)))
        self.command_cap = cap
        return (-cap, cap) if side == 'LEFT' else (cap, -cap)

    def _remember_steering(self, left, right):
        self._last_pwm=(left,right)
        return left, right

    def _relative_cap(self, configured):
        return max(0., min(self.pwm_limit, configured,
                          self.pwm_limit * configured / max(1, PWM_SLIDER_MAX)))

    @staticmethod
    def _depth_approach_cap(depth, entry_depth):
        start = cfg.APPROACH_SLOWDOWN_START_DEPTH
        if depth is None or not np.isfinite(depth) or depth <= start:
            return CURVE_APPROACH_PWM
        if entry_depth <= start:
            return CURVE_NEAR_PWM
        progress = float(np.clip((depth - start) / (entry_depth - start), 0., 1.))
        eased = progress * progress * (3. - 2. * progress)
        return round(CURVE_APPROACH_PWM +
                     (CURVE_NEAR_PWM - CURVE_APPROACH_PWM) * eased)

    def _corner_limit(self, now, dbg, turning, locked_sign):
        if dbg.get('target_pending'):
            self.speed_phase='VERIFY_PATH'
            return min(self.pwm_limit, cfg.CURVE_APPROACH_PWM)
        if self.state == 'ALIGN_EXIT':
            self.speed_phase = 'ALIGN'
            return min(self.pwm_limit, cfg.ALIGN_PWM_LIMIT)
        if dbg.get('entry_near'):
            self.speed_phase = 'NEAR'
            return min(self.pwm_limit, CURVE_NEAR_PWM)
        if self.state == 'APPROACH_SIGN' or locked_sign or dbg.get('junction') or dbg.get('curve_visible') or dbg.get('curve_hint') or dbg.get('edge_bend_side'):
            self.speed_phase = 'APPROACH'
            cap = CURVE_APPROACH_PWM
            if dbg.get('junction'):
                cap = min(cap, self._depth_approach_cap(
                    dbg.get('junction_depth', 0.), cfg.JUNCTION_ENTRY_DEPTH))
            if dbg.get('curve_visible') or dbg.get('curve_hint') or dbg.get('bend'):
                cap = min(cap, self._depth_approach_cap(
                    dbg.get('depth', 0.), cfg.TURN_CURVE_ENTRY_DEPTH))
            if dbg.get('edge_bend_side'):
                cap = min(cap, self._depth_approach_cap(
                    dbg.get('edge_bend_depth', 0.), cfg.TURN_EDGE_ENTRY_DEPTH))
            return min(self.pwm_limit, cap)
        if dbg.get('source') in ('EDGE', 'DASH'):
            self.speed_phase = 'FOLLOW_' + dbg['source']
            return min(self.pwm_limit, cfg.CURVE_HINT_PWM)
        self.speed_phase = 'CRUISE'
        return min(self.pwm_limit,cfg.DRIVE_CRUISE_PWM)

    @staticmethod
    def _wheel_ratio(dbg):
        # Dimensionless differential B/(2R). Only ground-calibrated targets
        # have a metric radius. Otherwise schedule a nominal radius by severity.
        point=dbg.get('ground_cm')
        if point is not None:
            x,y=point
            if np.isfinite([x,y]).all() and y>0:
                return min(.8,cfg.WHEEL_TRACK_CM*abs(x)/(x*x+y*y))
        severity=min(1.,max(abs(dbg.get('heading',0.))/.9,abs(dbg.get('curvature',0.))/2))
        return min(.8,cfg.WHEEL_TRACK_CM/(2*cfg.ROAD_WIDTH_CM)*3*severity)

    def _loaded_drive(self, left, right, cap, start=False):
        """Keep the driving wheel out of the weak region; preserve steering ratio.

        These are provisional Pi commands, not measured wheel velocities.
        Zero/slider limits always take precedence over torque assistance.
        """
        cap=max(0.,min(float(cap),self.pwm_limit,self._ceiling,PWM_SLIDER_MAX))
        peak=max(abs(left),abs(right))
        if peak<=0 or cap<=0:return 0,0
        floor=cfg.DRIVE_START_PWM if start else cfg.DRIVE_OUTER_MIN_PWM
        target=min(cap,max(peak,floor))
        scale=target/peak
        if self.state=='FOLLOW_LANE' and self.speed_phase in ('CRUISE','FOLLOW_DASH','FOLLOW_EDGE') and min(left,right)>0:
            # Preserve the steering differential until the inner wheel hits its floor.
            extra=max(0,cap-target)
            low=min(cap,105 if start else cfg.TRACK_INNER_MIN)
            return tuple(round(max(low,v*scale+extra)) for v in (left,right))
        return round(left*scale),round(right*scale)

    def _lane_command(self, now, dt, error, dbg, locked_sign):
        """Final actuator boundary: every autonomous mode uses the same slew.

        Emergency/manual stops and explicit operator caps bypass soft ramps.
        """
        if not self.motor_enabled or self.state!='ALIGN_EXIT' and self.state!='FOLLOW_LANE':
            self._settle_until=0.
        elif self.state=='FOLLOW_LANE' and self._align_since is not None:
            self._settle_until=now+cfg.EXIT_SETTLE_SEC
        target=self._lane_target(now,dt,error,dbg,locked_sign)
        balance=False
        if self.state!='ALIGN_EXIT' or not self.motor_enabled:
            self._align_since=None
        elif self._align_since is None:
            self._align_since=now
        elif (now-self._align_since<cfg.EXIT_BALANCE_SEC and self.speed_phase=='ALIGN'
              and dbg.get('path_available',dbg.get('measured',False))
              and not any(dbg.get(k) for k in ('target_pending','target_held','junction','curve_visible'))
              and abs(error)<.24 and abs(dbg.get('heading',0.))<.32):
            # Bleed off the pivot differential around centre, preserving mean drive.
            balance=True
            left,right=target
            mean=(left+right)*.5
            weight=max(abs(error)/.24,abs(dbg.get('heading',0.))/.32)
            delta=(left-right)*.5*weight
            target=(round(mean+delta),round(mean-delta))
        self.requested_pwm=tuple(target)
        if not self.motor_enabled or dt<=0 or dt>=MOTOR_FRAME_TIMEOUT or not np.isfinite(dt):
            self._actuator_pwm[:]=0.
            self._last_pwm=(0,0)
            return 0,0
        if not np.isfinite(target).all():
            self._disable('PWM không hợp lệ')
            self._actuator_pwm[:]=0.
            self._last_pwm=(0,0)
            return 0,0
        limit=max(0.,min(self.pwm_limit,self._ceiling,PWM_SLIDER_MAX))
        strong=self.state in ('TURN_LEFT','TURN_RIGHT','SEARCH_LANE')
        rise=cfg.OUTPUT_TURN_SLEW_PER_SEC if strong else cfg.OUTPUT_PWM_RISE_PER_SEC
        fall=cfg.OUTPUT_TURN_SLEW_PER_SEC if strong else cfg.OUTPUT_PWM_FALL_PER_SEC
        step=min(float(dt),.1)
        if balance:
            rise=fall=cfg.EXIT_BALANCE_SLEW
            step=min(step,.05)
        if now < self._assist_until and self.speed_phase=='LAUNCH':
            rise=cfg.START_RISE_PWM_PER_SEC
        if self.state=='SEARCH_LANE' or min(self._actuator_pwm)<0:
            rise=fall=cfg.SEARCH_SLEW
        goal=np.asarray(target,dtype=float)
        # Emit a neutral command on each wheel before reversing its direction.
        goal=np.where(goal*self._actuator_pwm<0,0.,goal)
        self._actuator_pwm += np.clip(goal-self._actuator_pwm,-fall*step,rise*step)
        self._actuator_pwm=np.clip(self._actuator_pwm,-limit,limit)
        return self._remember_steering(*map(int,np.rint(self._actuator_pwm)))

    def _lane_target(self, now, dt, error, dbg, locked_sign):
        """One path-availability decision for readiness, driving and recovery."""
        self.command_cap = 0.
        finite = bool(np.isfinite([error, dbg.get('heading',0.), dbg.get('curvature',0.)]).all())
        valid = bool(dbg.get('path_available', dbg.get('measured',False)) and finite)
        if not self.motor_enabled:
            valid = valid and 0. < dt < MOTOR_FRAME_TIMEOUT and self.rotate_180 == CAM_ROTATE_180
            self._good_frames = 1 if valid else 0
            self.recovering = False
            self.lost_time = 0. if valid else LOST_HOLD_SEC
            self.last_lane_at = now if valid else 0.
            self.controller.reset()
            return 0, 0
        if dbg.get('safety_stop'):
            self._disable('Dừng an toàn: cua không hoàn tất trong thời gian cho phép')
            self.controller.reset()
            return 0, 0
        if dbg.get('route_blocked'):
            self._disable('Dừng an toàn: chưa xác nhận được hướng tại giao lộ')
            self.controller.reset()
            return 0, 0
        if not finite or not np.isfinite(dt) or dt >= MOTOR_FRAME_TIMEOUT or dt <= 0.:
            self._disable('Lỗi dữ liệu hoặc khung hình quá chậm để điều khiển')
            self.controller.reset()
            return 0, 0
        if dbg.get('block_reason') == 'dark_scene':
            # A fresh dark frame is a lost path, not a camera disconnect.
            valid = False
        committed=bool(self.lane_nav and self.lane_nav.active_cmd in ('LEFT','RIGHT') and
                       self.state=='TURN_'+self.lane_nav.active_cmd)
        if committed:
            self._exit_turn=self.lane_nav.active_cmd
            self._exit_hint=None
        if (self.state=='ALIGN_EXIT' or now<self._settle_until) and valid and (
                dbg.get('source') in ('DASH','DASH_EDGE','PAIR','EDGE')
                and not any(dbg.get(k) for k in ('target_pending','target_held','junction','curve_visible'))
                and abs(dbg.get('heading',0.))<.55):
            self._exit_hint=(now,error+.4*dbg.get('heading',0.))
        if not committed:
            self._arc_memory=None
        if committed:
            self._track_sample=None
            # Hold the committed pivot direction even if the lane temporarily
            # leaves the frame mid-corner; the navigator bounds pivot time.
            self._search_started = None
            self.recovering = False
            self.lost_time = 0.
            self.last_lane_at = now
            if self.lane_nav is not None:
                self.lane_nav.searching = False
            self._ceiling = min(self.pwm_limit, self._ceiling+PWM_LIMIT_RISE_PER_SEC*min(dt,.1))
            age=self.lane_nav.timer if self.lane_nav is not None else 0.
            from_scan=getattr(self.lane_nav,"turn_from_search",False)
            pulse=age < cfg.TURN_PULSE_SEC and not from_scan
            power=PWM_SLIDER_MAX if pulse else cfg.TURN_HOLD_PWM
            if not pulse and (dbg.get('exit_candidate') or
                              age >= (.55 if from_scan else cfg.TURN_PIVOT_MAX_SEC)):
                power=min(power,LANE_REACQUIRE_PWM)
            cap = max(0, round(min(power,self.pwm_limit, self._ceiling, PWM_SLIDER_MAX)))
            self._motion_cap = self.command_cap = cap
            # Retain a confirmed arc briefly through gaps in the paint.
            direction=self.lane_nav.active_cmd
            exits=set(dbg.get('side_exits',()))
            blocked=bool(exits-{direction}) or (dbg.get('junction') and exits!={direction})
            if age==0 or blocked or dbg.get('bend') not in (None,'',direction):
                self._arc_memory=None
            if (valid and dbg.get('source')=='CURVE' and dbg.get('bend')==direction
                    and not blocked and not dbg.get('target_held')
                    and dbg.get('heading',0.)*(1 if direction=='RIGHT' else -1)>.12):
                self._arc_memory=(direction,now,max(.35,self._wheel_ratio(dbg)))
            elif (age==0 and not blocked and dbg.get('source')=='CURVE'
                  and dbg.get('bend')==direction and dbg.get('entry_count',0)>=cfg.ENTRY_MIN_FRAMES
                  and dbg.get('depth',0.)>=cfg.TURN_CURVE_ENTRY_DEPTH):
                # Use the confirmed entry geometry, not the held steering estimate.
                self._arc_memory=(direction,now,.45)
            elif valid and dbg.get('source') in ('DASH','DASH_EDGE','PAIR','EDGE'):
                self._arc_memory=None
            arc=self._arc_memory
            if (arc and direction==arc[0] and now-arc[1]<=cfg.ARC_MEMORY_SEC
                    and not dbg.get('exit_candidate') and not self.lane_nav.corner_rotated
                    and dbg.get('block_reason')!='dark_scene'):
                outer=min(cap,round(145-25*arc[2]))
                inner=round(outer*(1-arc[2])/(1+arc[2]))
                self.command_cap=self._motion_cap=outer
                self.speed_phase='TURN_ARC'
                self.controller.reset()
                return self._remember_steering(*((inner,outer) if direction=='LEFT' else (outer,inner)))
            self.speed_phase = 'TURN_PULSE' if pulse else 'TURN_HOLD'
            self.controller.reset()
            return self._remember_steering(*((0,cap) if self.state=='TURN_LEFT' else (cap,0)))
        diagonal=dbg.get('diagonal') if not valid and not dbg.get('block_reason') and locked_sign in (None,'',dbg.get('diagonal')) else None
        if self._search_started is not None:
            self._track_sample=None
            captured=dbg.get('road_captured',False)
            far=dbg.get('far_candidate',False)
            if far and valid and not captured:
                self.speed_phase='OBSERVE_EXIT'
                self._search_good=0
                return 0,0
            usable=valid and not any(dbg.get(k) for k in ('request_search','target_pending','target_held'))
            result=self._search_lane(now,usable and (abs(error)<.65 or (far and captured)),
                                     error+.4*dbg.get('heading',0.),captured=captured,diagonal=diagonal)
            if result is not None:
                return result
        if not valid or dbg.get('request_search'):
            self.lost_time = max(0., now-self.last_lane_at) if self.last_lane_at else 0.
            sample=self._track_sample
            if (sample and not dbg.get('request_search') and not dbg.get('junction')
                    and dbg.get('block_reason')!='dark_scene'
                    and self.state in ('FOLLOW_LANE','ALIGN_EXIT')
                    and (self.state=='ALIGN_EXIT' or now<self._settle_until)
                    and 0 < now-sample[0]<=cfg.EXIT_BRIDGE_SEC):
                age=now-sample[0]
                prediction=sample[1]+sample[2]*min(age,.10)
                delta=np.clip(prediction*.55,-.20,.20)*(1-age/cfg.EXIT_BRIDGE_SEC)
                cap=min(CURVE_NEAR_PWM,self.pwm_limit,self._ceiling)
                self.command_cap=cap
                self.speed_phase='BRIDGE_EXIT'
                return cap*(1+min(delta,0)),cap*(1-max(delta,0))
            self._track_sample=None
            if (not dbg.get('request_search') and self.last_lane_at and
                    self.lost_time<=cfg.TRACK_DROPOUT_GRACE_SEC and
                    self.state in ('FOLLOW_LANE','APPROACH_SIGN','ALIGN_EXIT') and
                    max(self._actuator_pwm)>0):
                self.speed_phase='HOLD_PATH'
                cap=min(self.pwm_limit,CURVE_APPROACH_PWM)
                scale=min(1.,cap/max(1.,max(self._actuator_pwm)))
                self.command_cap=cap
                return tuple(self._actuator_pwm*scale)
            return self._search_lane(now, False, diagonal=diagonal)
        self.last_lane_at = now
        if not dbg.get('target_pending'):
            if self._stable_path_since is None:self._stable_path_since=now
            if now-self._stable_path_since>=.8:self._replay_used=False
        else:self._stable_path_since=None
        self.lost_time = 0.
        self.recovering = False
        self._ceiling = min(self.pwm_limit, self._ceiling+PWM_LIMIT_RISE_PER_SEC*min(dt,.1))
        if dbg.get('target_switch'):
            self.controller.previous=None
            self.controller.derivative=0.
        if (self.state in ('FOLLOW_LANE','ALIGN_EXIT') and abs(error)<.35
                and abs(dbg.get('heading',0.))<.36 and not dbg.get('junction')
                and dbg.get('source') in ('EDGE','DASH','DASH_EDGE','PAIR')
                and not dbg.get('target_pending') and not dbg.get('target_held')):
            prev=self._track_sample
            rate=0.
            if prev and 0<now-prev[0]<.10:
                rate=float(np.clip((error-prev[1])/(now-prev[0]),-1.,1.))
            self._track_sample=(now,error,rate)
        else:
            self._track_sample=None
        self.controller.set_geometry(dbg.get('heading',0.), dbg.get('curvature',0.), dbg.get('confidence',0.))
        # A distant sign alone does not mean the axle is already at the turn.
        straight_start = (self.state in ('FOLLOW_LANE','APPROACH_SIGN')
                          and dbg.get('source') in ('DASH','DASH_EDGE','PAIR')
                          and abs(error)<.25 and abs(dbg.get('heading',0.))<.25)
        assist = (now < self._assist_until and
                  (straight_start or (self.state=='FOLLOW_LANE' and not locked_sign))
                  and not any(dbg.get(k) for k in ('entry_near','target_pending','target_held',
                             'junction','curve_visible','curve_hint','bend','edge_bend_side')))
        speeds = self.controller.compute_wheel_speeds(error,dt,self.state,locked_sign,assist)
        lp,rp = lane_pwm(*speeds,self._ceiling)
        # Visible-path tracking stays continuous. Only the FSM/search may pivot.
        cap = self._corner_limit(now,dbg,False,locked_sign)
        tracking=(self.state=='FOLLOW_LANE' and not assist and not locked_sign
                  and self.speed_phase in ('CRUISE','FOLLOW_DASH','FOLLOW_EDGE'))
        if tracking:
            severity=self._wheel_ratio(dbg)
            cap=min(cap,round(max(CURVE_APPROACH_PWM,cap*(1-.32*severity))))
        if assist and not dbg.get('entry_near'):
            cap=min(self.pwm_limit,cfg.DRIVE_START_PWM)
        self._motion_cap = min(cap,self._motion_cap+PWM_LIMIT_RISE_PER_SEC*min(dt,.1))
        cap = min(self.pwm_limit,self._motion_cap)
        self.command_cap = cap
        left,right=self._loaded_drive(lp,rp,cap,assist)
        if assist and min(left,right)>0:
            self.speed_phase='LAUNCH'
            if straight_start:
                floor=min(cap,130)
                left,right=max(left,floor),max(right,floor)
        if tracking and min(left,right)>0:
            # Fade trim out as steering increases. Never boost either side.
            weight=max(0.,1.-abs(error)/.35)*max(0.,1.-abs(dbg.get('heading',0.))/.4)
            def trim(value,gain):
                return min(value,max(cfg.TRACK_INNER_MIN,round(value*(1+weight*(gain-1)))))
            left,right=trim(left,cfg.MOTOR_TRIM_LEFT),trim(right,cfg.MOTOR_TRIM_RIGHT)
        if (now<self._settle_until and tracking and abs(error)<.35
                and self._track_sample is not None):
            self.speed_phase='STABILIZE_LANE'
            cap=min(cap,CURVE_APPROACH_PWM)
            self._motion_cap=self.command_cap=cap
            left,right=min(left,cap),min(right,cap)
            left,right=max(left,right-24),max(right,left-24)
        return self._remember_steering(left,right)

    def _process_frames(self):
        prev_t = time.monotonic()
        next_preview = 0.0
        previous_mask = None
        while True:
            with self.lock:
                if not self.running or self.cap is None:
                    break
                cap_ref = self.cap
                do_rotate = self.rotate_180

            ret, frame_bgr = cap_ref.read()
            if not ret or frame_bgr is None or frame_bgr.size == 0:
                with self.lock:
                    self.last_lane_at = 0.0
                    if self.motor_enabled:
                        self._disable("Mất hình camera")
                time.sleep(0.005)
                continue

            sign_frame = frame_bgr
            if (
                frame_bgr.shape[1] != self.out_width
                or frame_bgr.shape[0] != self.out_height
            ):
                frame_bgr = cv2.resize(
                    frame_bgr,
                    (self.out_width, self.out_height),
                    interpolation=cv2.INTER_AREA,
                )

            if do_rotate:
                frame_bgr = cv2.rotate(frame_bgr, cv2.ROTATE_180)
                sign_frame = cv2.rotate(sign_frame, cv2.ROTATE_180)

            now = time.monotonic()
            dt = max(1e-4, now - prev_t)
            prev_t = now
            timer_dt = float(np.clip(dt, 0.0, MAX_TIMER_DT))
            fps = 1.0 / dt

            with self.lock:
                if not self.running:
                    break
                if do_rotate != self.rotate_180:
                    continue
                if now >= next_preview:
                    # Immutable preview copy, before any lane or sign drawing.
                    # JPEG encoding happens in the HTTP worker, on demand.
                    self.latest_raw_frame = frame_bgr.copy()
                # 1. Nhận diện biển báo
                calibrated = do_rotate == CAM_ROTATE_180
                locked_sign = None if not calibrated else self.detector.update(
                    sign_frame, timer_dt, hold=(self.motor_enabled and self.lane_nav is not None and self.lane_nav.state in ("TURN_LEFT", "TURN_RIGHT", "GO_STRAIGHT", "ALIGN_EXIT", "RECOVER_EXIT"))
                )

                # 2. Tách làn & điều khiển (nếu đã nạp LaneNavigator & Controller)
                error = 0.0
                cmd_str = "M,0,0"
                if not calibrated:
                    self.state = "PREVIEW"
                    self.last_lane_at = self._good_frames = 0
                    if self.motor_enabled:
                        self._disable("Kiểm tra chiều camera")
                    cmd_str = "Chỉ xem • kiểm tra chiều camera"
                elif self.lane_nav is not None:
                    self.lane_nav.set_driving(self.motor_enabled)
                    if self.motor_enabled:
                        self._recent_frames.append((round(now-self._drive_start,3),frame_bgr.copy()))
                    error, self.state, turn_done, dbg = self.lane_nav.step(
                        frame_bgr, locked_sign, dt, draw_overlay=(now >= next_preview)
                    )
                    if turn_done:
                        self.detector.reset_with_cooldown(completed_turn=True)
                        if self.controller is not None:
                            self.controller.reset()
                        locked_sign = None

                    if self.controller is not None:
                        l_pwm, r_pwm = self._lane_command(now, dt, error, dbg, locked_sign)
                        if self.motor_enabled and self.serial_bridge is not None:
                            if (not self.serial_bridge.armed or dt >= MOTOR_FRAME_TIMEOUT
                                    or time.monotonic() - now >= MOTOR_FRAME_TIMEOUT):
                                self._disable("Ngắt điều khiển • kiểm tra hình và Serial")
                            else:
                                cmd_str = self.serial_bridge.send_pwm(l_pwm, r_pwm)
                                fb = self.serial_bridge.feedback
                                preview = dbg.get("preview")
                                self._drive_trace.append((
                                    round(now-self._drive_start,3), self.detector.last_label,
                                    round(self.detector.last_score,3),locked_sign,dbg.get("bend"),
                                    dbg.get("junction"),dbg.get("measured"),round(error,3),
                                    self.state,self.recovering,cmd_str,
                                    fb.seq if fb else None,fb.left if fb else None,
                                    fb.right if fb else None,None,self.speed_phase,dbg.get("curve_hint"),
                                    round(preview[0],4) if preview else None,
                                    round(preview[1],4) if preview else None,
                                    round(dbg["heading"],4),round(dbg["curvature"],4),dbg["curve_visible"],
                                    dbg.get('corner_angle'),dbg.get('rotation_progress'),
                                    bool(dbg.get('exit_single')),bool(dbg.get('exit_edge_pending')),
                                    dbg.get('observed_side'),round(dt,5),
                                    dbg.get('entry_reason'),dbg.get('entry_count'),dbg.get('entry_evidence_sec'),
                                    dbg.get('depth'),dbg.get('junction_depth'),dbg.get('edge_bend_depth'),
                                    dbg.get('target_pending'),dbg.get('target_held'),dbg.get('block_reason'),
                                    self.detector.last_reason,dbg.get('source'),dbg.get('side_exits')))
                                if (self.detector.last_reason in ('INCOMPLETE','VOTING')
                                        and len(self._sign_frames)<32 and self._recent_frames
                                        and (not self._sign_frames or self._recent_frames[-1][0]-self._sign_frames[-1][0]>.10)):
                                    self._sign_frames.append(self._recent_frames[-1])
                                if not self._event_frames and (self.state=='ALIGN_EXIT' or
                                        (self.recovering and now-self._search_started >= .15)):
                                    self._event_frames=tuple(self._recent_frames)
                                elif self._event_frames and len(self._event_frames)<40 and self._recent_frames:
                                    self._event_frames+=(self._recent_frames[-1],)
                        else:
                            cmd_str = f"Dự kiến {l_pwm} / {r_pwm}"

                # Chỉ giới hạn ảnh xem trước. Nhận diện và điều khiển vẫn xử lý mỗi frame.
                if now < next_preview:
                    continue
                next_preview = now + 0.10
                if self.motor_enabled:
                    cv2.putText(frame_bgr,self.speed_phase,(6,17),cv2.FONT_HERSHEY_SIMPLEX,.44,(20,30,15),3)
                    cv2.putText(frame_bgr,self.speed_phase,(6,17),cv2.FONT_HERSHEY_SIMPLEX,.44,(194,229,235),1)
                if calibrated:
                    self.detector.draw_debug(frame_bgr)
                arrow_mask = self.detector.last_arrow_mask
                last_label = self.detector.last_label
                last_score = self.detector.last_score

            scan_y = int(self.out_height * 0.68)
            cv2.line(frame_bgr, (0, scan_y), (self.out_width, scan_y), (83, 117, 82), 1)

            ok_main, buf_main = cv2.imencode(
                ".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
            )

            arrow_jpg = None
            if arrow_mask is not None and arrow_mask is not previous_mask:
                previous_mask = arrow_mask
                arrow_big = cv2.resize(
                    arrow_mask, (132, 132), interpolation=cv2.INTER_NEAREST
                )
                ok_a, buf_a = cv2.imencode(".jpg", arrow_big)
                if ok_a:
                    arrow_jpg = buf_a.tobytes()

            with self.lock:
                if not self.running:
                    break
                if do_rotate != self.rotate_180:
                    continue
                if ok_main:
                    self.latest_frame_jpg = buf_main.tobytes()
                if arrow_jpg is not None:
                    self.latest_arrow_jpg = arrow_jpg
                self.telemetry["fps"] = fps
                self.telemetry["locked_sign"] = locked_sign
                self.telemetry["last_label"] = last_label
                self.telemetry["last_score"] = last_score
                self.telemetry["fsm_state"] = ("RECOVER_LANE / " + self.state
                    if self.recovering and self.motor_enabled else self.state)
                self.telemetry["lane_error"] = error
                self.telemetry["pwm_cmd"] = cmd_str

    def update_params(
        self,
        rotate_180,
        min_area,
        match_thresh,
        h_min,
        h_max,
        s_min,
        v_min,
    ):
        with self.lock:
            if self.rotate_180 != bool(rotate_180):
                self._disable("Đã đổi chiều camera")
                self.lane_nav.reset()
                self.lane_nav.set_driving(False)
                self.controller.reset()
                self.last_lane_at = 0.
                self.lost_time = 0.
                self._good_frames = 0
                self.detector.reset_with_cooldown()
                self.state = "FOLLOW_LANE"
                self.latest_frame_jpg = self.latest_arrow_jpg = None
                self.telemetry.update(lane_error=0., locked_sign=None, fsm_state="FOLLOW_LANE")
                self.motor_note = ""
            self.rotate_180 = bool(rotate_180)
            self.detector.min_area = int(min_area)
            self.detector.match_thresh = float(match_thresh)
            self.detector.blue_lower = np.array([h_min, s_min, v_min], dtype=np.uint8)
            self.detector.blue_upper = np.array([h_max, 255, 255], dtype=np.uint8)

    def upload_template(self, label, file_bytes, filename):
        if not file_bytes:
            return False
        arr = np.frombuffer(file_bytes, dtype=np.uint8)
        bgr_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr_img is not None:
            with self.lock:
                self.detector.set_template_image(label, bgr_img, source_name=filename)
                self.telemetry["template_sources"] = self.detector.get_source_summary()
            return True
        return False

    def get_template_previews(self):
        previews = {}
        with self.lock:
            for lbl in ("STRAIGHT", "LEFT", "RIGHT"):
                tmpl = self.detector.templates.get(lbl)
                if tmpl is not None:
                    big = cv2.resize(tmpl, (88, 88), interpolation=cv2.INTER_NEAREST)
                    ok, buf = cv2.imencode(".jpg", big)
                    if ok:
                        previews[lbl] = buf.tobytes()
        return previews

    def reset_lock(self):
        with self.lock:
            if self.recovering and self.motor_enabled:
                self._disable("Đã hủy rẽ")
            self._confirmed_turn = None
            self.recovering = False
            if self.lane_nav is not None:
                self.lane_nav.reset()
            self.state = "FOLLOW_LANE"
            self.detector.reset_with_cooldown()
            if self.controller is not None:
                self.controller.reset()

    def get_snapshot(self):
        with self.lock:
            return (
                self.running,
                self.latest_frame_jpg,
                self.latest_arrow_jpg,
                dict(self.telemetry),
                self.error_msg,
            )
