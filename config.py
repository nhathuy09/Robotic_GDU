import os
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
PICTURES_DIR = BASE_DIR / "pictures"
# 1. cấu hình phần sign_detector 
SIGN_MIN_AREA = 180
SIGN_MIN_EXTENT = 0.55
SIGN_BORDER_MARGIN = 6
SIGN_TOP_MARGIN = 2
SIGN_MATCH_THRESH = 0.42
SIGN_VOTE_LEN = 5
SIGN_VOTE_MIN = 3
COOLDOWN_SEC = 0.25
SAME_SIGN_BLOCK_SEC = 2.0
LOCK_TIMEOUT_SEC = 7.0
# 2. cấu hình camera stream 
CAM_INDEX = 0
CAP_WIDTH = 640
CAP_HEIGHT = 480
OUT_WIDTH = 320
OUT_HEIGHT = 240
CAM_FPS = 30.0
CAM_ROTATE_180 = False

# 3. cấu hình lane_detector 
DEFAULT_LANE_PX = 155
AUTO_CALIBRATE_LANE = True
ROAD_WHITE_MIN_THRESH = 115
ROAD_WHITE_MAX_THRESH = 195
BLACK_DASH_THRESH = 105
DASH_MIN_PIXELS = 40

JUNCTION_FAR_RATIO = 1.42
JUNCTION_NEAR_RATIO = 1.32
EXIT_LANE_RATIO = 1.24
DEFAULT_JUNCTION_CMD = None
AUTO_FOLLOW_CONFIRMED_BEND = True

JUNCTION_CONFIRM_SEC = 0.10
CURVE_ENTRY_DEPTH = 0.54
EDGE_BEND_ENTRY_DEPTH = 0.54
# Entry thresholds are independent from perception/slowdown thresholds.
# Cross/edge values are normalized BEV rows; curve is a camera image row.
JUNCTION_ENTRY_DEPTH = 0.62
TURN_CURVE_ENTRY_DEPTH = 0.60
TURN_EDGE_ENTRY_DEPTH = 0.62
# Normalized image/BEV depth where the approach speed ramp begins; not metres.
APPROACH_SLOWDOWN_START_DEPTH = 0.36
# Stop if a detected route still has no geometry confirmation after this delay.
ENTRY_WINDOW_SEC = .30
ENTRY_MIN_FRAMES = 3
DECIDE_GRACE_SEC = .18
SIGN_QUEUE_TTL_SEC = 12.0
ALIGN_EXIT_MAX_SEC = 1.50
EXIT_STABLE_SEC = 0.12
MIN_EXEC_SEC = 0.36
MAX_EXEC_SEC = 1.70
MAX_TARGET_DELTA = 24.0

LOST_HOLD_SEC = 0.20
LOST_SLOWDOWN = 0.70
TURN_LOST_HOLD_SEC = 0.50  # chỉ khi FSM đã xác nhận LEFT hoặc RIGHT
TURN_REACQUIRE_FRAMES = 2  # số khung liên tiếp xác nhận đã bắt lại làn
LANE_MIN_WIDTH_PX = 40

# 4. PD and feedforward baseline, before the configured slider limit.
# These are command units. Actual wheel speed needs encoder calibration.
BASE_SPEED = 3.0
APPROACH_SPEED = 2.3
CURVE_HINT_PWM = 112
# Approach caps are below DRIVE_OUTER_MIN_PWM so the cap can actually slow the chassis.
CURVE_APPROACH_PWM = 90
CURVE_NEAR_PWM = 80
CURVE_TURN_PWM = 132
MIN_SPEED = 1.6
MAX_WHEEL_SPEED = 8.5

DE_FILTER_ALPHA = 0.65
REF_DT = 0.016
MIN_DT = 0.005
MAX_DT = 0.15
MAX_TIMER_DT = 0.5

# ESP32 performs the motor compensation. Pi uses a linear mapping only.
PWM_MIN_MOVE = 0
WHEEL_STOP_EPS = 1e-3
ESP32_MAX_PWM = 255

# 5. cấu hình giao tiếp 
ENABLE_SERIAL = False  # enable explicitly when testing the real motors
SERIAL_PORT = os.environ.get("ESP32_SERIAL_PORT", "/dev/ttyUSB0")
SERIAL_BAUDRATE = 115200
SERIAL_TIMEOUT = 0.05
SERIAL_BOOT_DELAY_SEC = 1.5
SERIAL_STOP_REPEAT = 3
SERIAL_FEEDBACK_TIMEOUT = 0.35  # ESP32 phát telemetry mỗi 100 ms
MOTOR_FRAME_TIMEOUT = 0.22  # ngừng gửi trước watchdog 300 ms trên ESP32
LANE_PWM_LIMIT = 176  # peak limit; cruise and approach have separate lower caps
PREVIEW_PWM_LIMIT = 100  # isolated camera/PWM simulation, no serial bridge
PWM_SLIDER_MAX = 176  # 30% + 70% * (176 / 255) -> duty 200/255
PWM_LIMIT_RISE_PER_SEC = 120  # khi tăng giới hạn lúc xe chạy
WHEEL_TEST_SEC = 1.0
START_ASSIST_SEC = .15
START_RISE_PWM_PER_SEC = 1500.
TRACK_INNER_MIN = 52
PD_START_SLEW_SPEED_PER_SEC = 30.
LOG_INTERVAL_SEC = 0.2
ESP_FEEDBACK_PRINT_SEC = 1.0


# BEV points TL, TR, BR, BL, normalized AFTER rotation. Calibrate on the real camera.
# Width and curvature use normalized image coordinates, not metres.
BEV_SRC = ((0.06, 0.30), 
           (0.94, 0.30), 
           (1.08, 0.94), 
           (-0.08, 0.94))
ROAD_WIDTH_CM = 30.0
CAMERA_HEIGHT_CM = 25.0  # metadata only, pitch and intrinsics still unknown
# Initial width at y=.25 and .85 in the near warp, estimated from this camera.
BEV_WIDTH_PRIOR = (.63, .79)
BEV_SINGLE_SEC = 1.20
BEV_SUPPORTED_SEC = 3.0  # maximum from last pair, even with matching centre dashes
BEV_SINGLE_PWM_RATIO = .75
BEV_DASH_PWM_RATIO = .65
BEV_DASH_ONLY_SEC = 1.0  # from last confirmed outer boundary
LANE_MARKING_DARK = True
PD_KP = 1.3 #2.5
PD_KD = 0.06 #1.1
PD_HEADING_GAIN = 0.35
PD_FF_GAIN = 0.15
PD_SLEW_SPEED_PER_SEC = 15.0

# Alternate while armed and receiving usable camera frames.
# Camera/serial watchdogs remain independent.
LANE_SEARCH_FIRST_SEC = .30
LANE_SEARCH_PWM = 118
SEARCH_PEAK_PWM = 140
SEARCH_SLEW = 1100.
LANE_SEARCH_REACQUIRE_FRAMES = 4

LANE_SEARCH_SWEEP_SEC = .54
TURN_PIVOT_MAX_SEC = 1.2  # change to alignment/search, never disable a run

LANE_REPLAY_SEC = 0.25  # repeat remembered LEFT/RIGHT once per loss episode

LANE_SEARCH_KICK_SEC = .35  # includes the ramp through neutral when reversing
LANE_REACQUIRE_PWM = 105

# Provisional loaded-drive values; verify on the actual chassis, not ACK alone.
DRIVE_OUTER_MIN_PWM = 105
DRIVE_CRUISE_PWM = 116
DRIVE_START_PWM = 150
TURN_PULSE_SEC = .18
TURN_PULSE_PERIOD_SEC = .60
TURN_HOLD_PWM = 140
ALIGN_PWM_LIMIT = 100
EXIT_BALANCE_SEC = .35
EXIT_BALANCE_SLEW = 950.
TRACK_LOOKAHEAD_ROW = .60

# Torque for large tracking corrections, separate from forward cruise.
# Tracking never requests hard pivot pulses; committed turns/search own pivots.
TRACK_STEER_LIMIT = .65
OUTPUT_PWM_RISE_PER_SEC = 300.
OUTPUT_PWM_FALL_PER_SEC = 400.
OUTPUT_TURN_SLEW_PER_SEC = 600.
TRACK_DROPOUT_GRACE_SEC = .12
RECOVERY_SIGN_MAX_AGE_SEC = 2.0

# Chassis and approximate wheel-command correction, not measured RPM.
WHEEL_TRACK_CM = 12.0
CAMERA_FORWARD_CM = 5.0
MOTOR_TRIM_LEFT = .95
MOTOR_TRIM_RIGHT = 1.0
# Optional ground calibration: normalized image points TL, TR, BR, BL
# at the two road edges and far/near distances from the camera plumb line.
GROUND_CORNERS = None
GROUND_DISTANCES_CM = None

# Short-lived observations only; no prediction refreshes a measurement.
ARC_MEMORY_SEC = .32
EXIT_SETTLE_SEC = .45
EXIT_BRIDGE_SEC = .20
EDGE_MEMORY_SEC = .20

SIGNED_ELBOW_DEPTH = .73  # fraction of image height, signed painted bend only
