<p align="center">
  <img src="docs/gdu-logo.png" width="155" alt="Gia Định University">
</p>

# Robotic GDU · V8.3.1

Phần mềm trên **Raspberry Pi 4** cho xe hai bánh vi sai chạy trên sa bàn có vạch đen, nền sáng và nét đứt ở giữa. Pi xử lý ảnh từ webcam USB, chọn đường đi và gửi lệnh cho hai bánh. ESP32 nhận lệnh qua Serial và điều khiển động cơ qua L298N. Người vận hành xem ảnh, hiệu chuẩn và điều khiển phiên chạy trên NiceGUI.

**V8.3.1 tập trung vào lúc thoát cua.** Sau khi rẽ, nếu camera vừa bắt lại một cụm nét đứt gần tâm rồi mất tín hiệu ngắn, xe giữ lệnh căn hướng tối đa 4 khung hoặc 0,24 giây, tùy giới hạn nào đến trước. Trong 3,5 giây đầu sau khi rẽ, bộ điều khiển theo dõi góc tới điểm đích qua nhiều khung để chỉnh hướng sớm khi độ lệch tăng.

> Xe chưa phát hiện vật cản và có thể tiếp tục xoay dò khi mất vạch. Chỉ thử trên sa bàn trống, có người giám sát và có thể ngắt nguồn. Bấm **Dừng xe** nếu xe đi ra ngoài hoặc xoay kéo dài.

## Chạy lần đầu

Cấu hình đã kiểm thử dùng Python 3.13.5, webcam 640 × 480 và ESP32 có firmware tương thích. Kho mã này chứa phần mềm phía Pi. Firmware ESP32 được nạp riêng.

Từ thư mục gốc của dự án, tạo môi trường Python và cài các phiên bản thư viện trong [requirements.txt](requirements.txt).

```bash
python3 -m venv venv
venv/bin/python -m pip install -r requirements.txt
venv/bin/python -B -m unittest discover -s tests -v
venv/bin/python -B main.py --camera --no-serial
```

Mở [NiceGUI trên Pi](http://localhost:8080) hoặc dùng `http://<IP-của-Pi>:8080` từ máy cùng mạng. Giao diện mặc định lắng nghe trên mọi địa chỉ mạng và chưa có đăng nhập. Chỉ sử dụng trong mạng tin cậy.

### Hiệu chuẩn camera

1. Cố định camera, chọn đúng thiết bị, độ phân giải và chiều xoay. Đặt xe song song với một khung chữ nhật rộng 30 cm, dài 40 cm trên sàn.
2. Chọn **Hiệu chuẩn 4 điểm**. Nhập khoảng cách thực từ tâm trục bánh sau đến cạnh gần của khung.
3. Chọn lần lượt **A xa trái → B xa phải → C gần phải → D gần trái**. Kiểm tra khung vàng và lưới 5 cm trên ảnh nhìn từ trên xuống (BEV) rồi lưu.
4. Đặt xe ở đoạn thẳng. Kiểm tra đường vàng bám tâm nét đứt, hai biên phù hợp với mặt đường và chấm đỏ nằm trên hướng cần đi.

Pi lưu thông số trong `calibration.json` tại thư mục gốc. Tệp này phụ thuộc vào cách lắp camera và được loại khỏi Git. Khi đổi góc camera, cần hiệu chuẩn lại ngay cả khi giữ nguyên độ phân giải. Khung 30 × 40 cm là mốc đo khi hiệu chuẩn, chiều rộng đường lấy từ `ROAD_WIDTH_CM` trong [config.py](config.py) (31 cm giữa tâm hai băng keo biên, lòng đường 28 cm) rồi tinh chỉnh dần theo ảnh. Nếu đổi sa bàn, đo lại và sửa giá trị này.

**Chọn góc nghiêng camera.** Webcam nhìn rộng theo ngang nhưng hẹp theo dọc, nên góc nghiêng quyết định xe có thấy cả vạch lẫn biển hay không. Ngẩng camera lên đến khi mép dưới ảnh vừa hết thấy mũi xe. Đặt xe cách tâm cua khoảng 25 cm (tính từ trục sau): ảnh phải thấy ít nhất nửa dưới của biển và băng keo biên. Cố định camera rồi mới hiệu chuẩn.

### Kết nối động cơ

Dừng phiên chỉ xem bằng `Ctrl+C` trong terminal trước khi mở phiên có Serial.

```bash
venv/bin/python -B main.py --camera --serial --pwm-limit 140
```

Cổng mặc định là `/dev/ttyUSB0` ở 115200 baud. Có thể đặt biến môi trường `ESP32_SERIAL_PORT` nếu cổng thay đổi. Khi kết nối, Pi gửi lệnh dừng và kiểm tra phản hồi của ESP32.

| Thiết lập | Mức thử ban đầu | Ý nghĩa |
| --- | ---: | --- |
| Giới hạn PWM Pi | 140 | Giá trị đặt bằng lệnh trên. Nếu bỏ tham số, cấu hình mặc định là 176. |
| PWM duy trì | 70 | Mức cơ sở trước khi cân bằng và chỉnh hướng. |
| Cân bằng | −5 | Giảm bánh trái 5 đơn vị. Khi chạy thẳng đều, lệnh dự kiến là 65/70. |

Để **Chạy bám đường**, cần Serial sẵn sàng, giới hạn từ 140, ảnh mới và ít nhất 3 khung ổn định với nguồn `DASH` hoặc `EDGES`. Kiểm tra phản hồi PWM 0/0 trước khi tích **Đường trống, sẵn sàng dừng xe** và tự bấm chạy. Khi thử bánh thủ công cần tắt camera. Với bài thử không tải, kê chắc xe và nhấc hai bánh khỏi sàn.

## Xe nhận diện đường và quyết định rẽ như thế nào?

1. **Đổi góc nhìn.** Phép chiếu phối cảnh đưa ảnh về BEV 320 × 320 px ở 5 px/cm. Tọa độ tính từ tâm trục sau, chiều dương sang phải và về phía trước.
2. **Nối vạch.** Bộ lọc dùng độ sáng và tương phản cục bộ để tách băng keo đen. Cửa sổ trượt nối các nét đứt theo hướng đường. Nét đứt dài 8–10 cm được phân biệt với băng keo biên nhờ bề rộng. Khi thiếu nét hoặc không có nét giữa, xe dùng hai biên. Khi chỉ thấy một biên, xe suy ra tâm đường từ bề rộng đường đã biết.
3. **Theo đường cong.** Cửa sổ tìm kiếm xoay theo tiếp tuyến. Đường nội suy Hermite nối các điểm theo thứ tự di chuyển, kể cả khi lối ra gần nằm ngang. Pure Pursuit nhìn gần hơn khi độ cong tăng rồi phân phối lệnh cho hai bánh cách nhau 12 cm.
4. **Chọn nhánh.** Bộ nhận diện tìm biển xanh, tách mũi tên bằng Otsu và so với ba ảnh trong [pictures](pictures/). Biển cần ít nhất 3 phiếu trong cửa sổ 5 khung. Nếu mép trên của ảnh cắt mất đầu mũi tên, vị trí thân mũi tên (trái, giữa, phải) cho biết loại biển và cần 4 phiếu. Hệ thống đối chiếu hướng biển với các nhánh quan sát được. Nhánh được tìm từ nét đứt, hoặc từ băng keo biên chắn ngang phía trước khi không có nét giữa.
5. **Đi qua vùng mù.** Khi lối vào khuất khỏi camera, Pi dùng chuyển động quang học (Optical Flow) hoặc tốc độ ước tính để cập nhật khoảng cách. Mốc đo khi chạy thẳng là khoảng 21 cm/s với lệnh 65/70. Xe không có encoder nên tốc độ và góc quay đều là ước lượng.

### Đọc trạng thái khi thử xe

| Trạng thái | Hành vi |
| --- | --- |
| `PREVIEW` | Xem nhận diện và điểm đích trước khi bật điều khiển. |
| `FOLLOW`, `CURVE_LEFT/RIGHT` | Bám đường thẳng hoặc cung cong. |
| `APPROACH`, `OBSERVE` | Giảm tốc khi đến gần nhánh rẽ. Nếu đến gần mà chưa chọn được hướng, xe có thể dừng quan sát. |
| `SEEK_SIGN` | Đã thấy giao lộ nhiều hướng nhưng chưa đọc được biển. Đi chậm tối đa 2,5 giây để biển lọt vào khung hình, sau đó dừng ở `OBSERVE`. |
| `ADVANCE` | Ước lượng khoảng cách còn lại khi đầu cua khuất khỏi camera. |
| `TURN_LEFT/RIGHT` | Rẽ gắt với lệnh bánh ngoài 140 và bánh trong 0. Mốc thời gian kết thúc là 1 giây, có thể thoát sớm theo góc quay hoặc đường ra. |
| `REACQUIRE`, `ALIGN_EXIT` | Xác nhận vạch xuất hiện trở lại và căn xe theo đường ra. |
| `PREDICT`, `RECOVER`, `GUIDE_*`, `SCAN_*` | Dự đoán ngắn hạn, tìm theo hướng gần nhất, dùng biên chéo hoặc quét hai phía. |

Khi xoay dò, `GUIDE` và `SCAN` dùng chung xung đề ±140 trong 0,15 giây, sau đó duy trì ±112 hoặc ±100 khi tinh chỉnh. Giới hạn PWM trên giao diện vẫn có hiệu lực. Lỗi camera, mất nhịp trình duyệt điều khiển hoặc lỗi Serial có thể ngắt phiên chạy.

## Xem dữ liệu và kiểm tra lỗi

| Đường dẫn trên NiceGUI | Dữ liệu |
| --- | --- |
| `/api/status` | Trạng thái camera, nhận diện, lệnh dự kiến, Serial và phản hồi ESP32. |
| `/api/drive` | Tối đa 1.800 mẫu trong bộ nhớ của lượt gần nhất. Lưu trước khi chạy lượt mới hoặc khởi động lại. |
| `/preview/camera.jpg` | Ảnh camera có đánh dấu biển báo. |
| `/preview/bev.jpg` | Ảnh BEV có cửa sổ trượt và điểm đích. |

Đối chiếu `state` với `source`, `linked`, `target` và `lost` để tách lỗi mất vạch khỏi lỗi điều khiển. `command` là lệnh Pi, `pwm` là phản hồi ESP32. Hai giá trị có thể lệch một vài khung và đều không đo tốc độ bánh. `spin_boost` đánh dấu xung trợ lực khi xoay dò. `frame_yaw_deg` có thể trống nếu không đủ điểm ảnh để đo.

## Đọc mã nguồn

| Thành phần | Tệp chính |
| --- | --- |
| Khởi động, giao diện và cấu hình | [main.py](main.py), [app.py](app.py), [config.py](config.py) |
| Hiệu chuẩn | [calibration_ui.py](calibration_ui.py), [perspective.py](handle_frame/perspective.py) |
| Thu ảnh, nhận diện vạch và đường cong | [camera_stream.py](handle_frame/camera_stream.py), [lane.py](handle_frame/lane.py), [curves.py](handle_frame/curves.py) |
| Chuyển động và biển báo | [motion.py](handle_frame/motion.py), [sign_detector.py](handle_frame/sign_detector.py) |
| Điều khiển, PWM và Serial | [guidance.py](send_control/guidance.py), [pwm.py](send_control/pwm.py), [controller.py](send_control/controller.py) |
| Kiểm thử ngoại tuyến | [Thử bánh](tests/test_bench.py), [Đường cong](tests/test_curves.py), [Thoát cua](tests/test_exit.py), [Bám đường vòng kín](tests/test_road.py), [Biển bị cắt](tests/test_sign_clip.py) |

Các bài kiểm thử dùng dữ liệu mô phỏng hoặc đối tượng giả lập. Cần chạy trên sa bàn để đánh giá độ bám thực tế khi đổi ánh sáng, nguồn điện hoặc góc camera.
