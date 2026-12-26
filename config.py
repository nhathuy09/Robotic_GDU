import os

CAM_INDEX=0
CAP_WIDTH=640
CAP_HEIGHT=480
CAM_FPS=30.0
CAM_ROTATE_180=False

ESP32_MAX_PWM=255
ENABLE_SERIAL=False
SERIAL_PORT=os.environ.get("ESP32_SERIAL_PORT","/dev/ttyUSB0")
SERIAL_BAUDRATE=115200
# Đặt ESP32_SERIAL_PORT thì chỉ dùng đúng cổng đó, không tự tìm.
SERIAL_AUTO_FIND="ESP32_SERIAL_PORT" not in os.environ
SERIAL_USB_ID=(0x10C4,0xEA60)  # CP2102 trên mạch ESP32
SERIAL_RETRY_SEC=1.0
SERIAL_TIMEOUT=0.05
SERIAL_BOOT_DELAY_SEC=1.5
SERIAL_STOP_REPEAT=3
SERIAL_FEEDBACK_TIMEOUT=0.35
MOTOR_FRAME_TIMEOUT=0.22

# Đo trên sa bàn: lòng đường 28 cm, tâm băng keo trái đến tâm băng keo phải khoảng 31 cm.
ROAD_WIDTH_CM=31.  # Chỉ là giá trị ban đầu. Khi chạy, xe tự đo x+y từ hai biên.
# Tiêu cự webcam ở ảnh rộng 640 px, tính từ các vạch trên sa bàn. Dùng để tự đo chiều dài khung hiệu chuẩn.
CAMERA_FOCAL_PX=670.
ROAD_WIDTH_TOL_CM=6.

PWM_SLIDER_MAX=176
PWM_DEFAULT_LIMIT=176
WHEEL_TEST_SEC=1.0
# Dưới mức này bánh có tải đứng hẳn. Khi bám đường, bánh phía trong không xuống thấp hơn.
WHEEL_MIN_PWM=50
# Bánh đã đứng cần xung mạnh hơn để quay lại.
WHEEL_RESTART_PWM=140
WHEEL_RESTART_SEC=.12

from pathlib import Path
PICTURES_DIR = Path(__file__).resolve().parent / 'pictures'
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
# Chưa đọc được biển thì bò thêm đến khi cách tâm giao lộ chừng này (cm, tính từ trục sau).
SIGN_CREEP_STOP_CM = 13.
SIGN_CREEP_MAX_SEC = 2.5
