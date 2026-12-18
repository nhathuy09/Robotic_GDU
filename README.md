<p align="center">
  <img src="docs/gdu-logo.png" width="185" alt="Logo Trường Đại học Gia Định – Gia Dinh University">
</p>

<h1 align="center">Robotic GDU</h1>
<p align="center"><strong>Xe tự hành bám làn và rẽ theo biển báo trên sa bàn</strong><br>
Trường Đại học Gia Định · Gia Dinh University</p>

Raspberry Pi 4 đọc hình từ webcam, tìm tâm đường và quyết định khi nào cần rẽ. ESP32 nhận lệnh riêng cho từng bánh qua USB Serial và điều khiển động cơ qua L298N. Người vận hành xem hình, chỉnh giới hạn PWM và dừng xe từ trình duyệt qua NiceGUI.

**Mục tiêu chạy thử** là đi giữa hai biên ngoài của mặt đường rộng khoảng 30 cm. Xe được phép đè lên vạch đứt ở giữa. Sa bàn sử dụng vạch tối trên nền sáng và biển mũi tên trái, phải hoặc đi thẳng.

> [!WARNING]
> Xe chưa có encoder, IMU hay chức năng tránh vật cản. Khi mất vạch, xe có thể tiếp tục xoay dò kể cả khi ảnh bị tối. Chỉ thử trong khu vực trống, có người giám sát và có thể ngắt nguồn động cơ trực tiếp. Không dựa vào nút trên trình duyệt khi kết nối mạng bị gián đoạn.

## Mục lục

- [Chạy nhanh](#chạy-nhanh)
- [Phần cứng](#phần-cứng)
- [Cài đặt trên Raspberry Pi](#cài-đặt-trên-raspberry-pi)
- [Vận hành với NiceGUI](#vận-hành-với-nicegui)
- [Nhận diện đường và biển báo](#nhận-diện-đường-và-biển-báo)
- [Điều khiển và chuyển trạng thái](#điều-khiển-và-chuyển-trạng-thái)
- [Giao tiếp với ESP32](#giao-tiếp-với-esp32)
- [Hiệu chỉnh trên sa bàn](#hiệu-chỉnh-trên-sa-bàn)
- [Kiểm thử và nhật ký](#kiểm-thử-và-nhật-ký)
- [Xử lý sự cố](#xử-lý-sự-cố)
- [Cấu trúc mã nguồn](#cấu-trúc-mã-nguồn)

## Chạy nhanh

Nếu Pi đã có thư mục `~/robotic_gdu` và môi trường `venv`, hãy bắt đầu ở chế độ chỉ xem camera.

```bash
cd ~/robotic_gdu
source venv/bin/activate
python main.py --camera --no-serial
```

Mở **[NiceGUI trên cổng 8080](http://localhost:8080)** nếu dùng trình duyệt trên Pi hoặc đã chuyển tiếp cổng qua SSH. Nếu đây là lần đầu cài dự án, xem [hướng dẫn cài đặt](#cài-đặt-trên-raspberry-pi).

Để chuyển sang thử xe thật, nhấn `Ctrl+C` ở terminal đang chạy, chờ ứng dụng thoát rồi chạy:

```bash
python main.py --camera --serial
```

Khi kết nối thành công, terminal hiển thị cổng, tốc độ truyền và `STOP ACK`. **Mở Serial chưa bật động cơ.** Chỉ bật gửi lệnh trên giao diện khi đã sẵn sàng thử.

## Phần cứng

| Thành phần | Cấu hình xe thử nghiệm | Vai trò |
|---|---|---|
| Raspberry Pi 4 | RAM 4 GB, hệ điều hành không có desktop | Xử lý ảnh, điều khiển và chạy máy chủ web |
| Webcam USB | 640 × 480, lắp phía trước ở độ cao khoảng 25 cm | Quan sát vạch đường và biển |
| ESP32 | USB Serial, 115200 baud | Nhận lệnh, xuất PWM và trả trạng thái |
| L298N | Hai kênh động cơ | Điều khiển chiều và công suất mỗi bánh |
| Khung xe | Rộng khoảng 20 cm, hai bánh chủ động đường kính 7 cm, một bánh tự do phía trước | Đổi hướng bằng chênh lệch tốc độ bánh |
| Nguồn | Pi dùng sạc dự phòng 5 V / 3 A, ESP32 nhận điện qua USB, động cơ dùng hai cell nối tiếp 7,4 V danh định | Cấu hình nguồn của xe thử nghiệm |

Firmware ESP32 được quản lý riêng. Kho mã này chứa phần mềm trên Pi. Trước khi vận hành, kiểm tra firmware hỗ trợ lệnh có dấu, phản hồi trạng thái và đúng thứ tự bánh trái/phải.

```mermaid
flowchart LR
    CAM[Webcam USB] --> PI[Raspberry Pi 4]
    PI --> L[Phát hiện tâm đường]
    PI --> S[Nhận diện biển]
    L --> F[FSM]
    S --> F
    F --> C[PD và điều phối PWM]
    C -->|USB Serial| E[ESP32]
    E --> D[L298N]
    D --> W[Hai bánh chủ động]
    E -->|Phản hồi PWM| PI
    PI <--> UI[NiceGUI]
```

## Cài đặt trên Raspberry Pi

Môi trường tham chiếu dùng Python 3.13. Các phiên bản thư viện được ghi trong [requirements.txt](requirements.txt). Chạy các lệnh dưới đây từ thư mục chứa `main.py`.

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip v4l-utils
python3 --version
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Kiểm tra thư viện và thiết bị trước khi mở ứng dụng:

```bash
python -X faulthandler -c "import numpy, cv2, serial, nicegui, fastapi; print('Import OK')"
v4l2-ctl --list-devices
lsusb
ls -l /dev/video* /dev/ttyUSB* /dev/ttyACM*
```

Một số mẫu thiết bị có thể không tồn tại. Chọn cổng đang xuất hiện trên Pi. Nếu hệ thống báo thiếu quyền, kiểm tra `id` và nhóm sở hữu thiết bị bằng `ls -l`. Với thiết bị thuộc nhóm `video` và `dialout`, có thể cấp quyền cho tài khoản hiện tại bằng `sudo usermod -aG video,dialout "$USER"`, sau đó đăng xuất và đăng nhập lại.

### Truy cập từ máy tính

Cách dùng qua SSH với cổng web chỉ lắng nghe trên Pi:

```bash
# Trên Pi
python main.py --camera --no-serial --host 127.0.0.1
```

```bash
# Trên máy tính, thay tên máy bằng IP của Pi nếu cần
ssh -N -L 18080:127.0.0.1:8080 gdu@rpi4-ai.local
```

Giữ phiên SSH và mở [http://localhost:18080](http://localhost:18080). Nếu dùng VS Code Remote SSH, có thể chuyển tiếp cổng 8080 trong mục **Ports** và mở địa chỉ mà VS Code cung cấp.

Khi dùng địa chỉ lắng nghe mặc định `0.0.0.0`, chạy `hostname -I` trên Pi rồi mở `http://<IP-của-Pi>:8080` trên máy cùng mạng. Chỉ dùng mạng tin cậy vì giao diện có quyền điều khiển xe.

## Vận hành với NiceGUI

| Tùy chọn | Công dụng |
|---|---|
| `--camera` | Mở camera ngay khi khởi động |
| `--no-serial` | Xem và kiểm tra hình mà không mở cổng động cơ |
| `--serial` | Kết nối ESP32 và chờ người dùng bật điều khiển |
| `--host`, `--port` | Chọn địa chỉ và cổng web, mặc định `0.0.0.0` và `8080` |
| `--pwm-limit 120` | Đặt giới hạn lệnh Pi ban đầu cho phiên chạy |
| `--help` | Xem toàn bộ tùy chọn dòng lệnh |

1. **Kiểm tra hình.** Đặt xe giữa đoạn thẳng, hướng song song hai biên. Phần đường gần xe phải nằm phía dưới ảnh. Kiểm tra tùy chọn xoay 180° nếu hình bị ngược.
2. **Kiểm tra tâm đường.** Quan sát đường màu đỏ, điểm đích và sai số. Đẩy xe bằng tay sang hai phía để kiểm tra dấu sai số khi động cơ đang tắt.
3. **Kiểm tra chiều bánh.** Kê xe chắc chắn để cả hai bánh chủ động rời mặt đất. Khi camera tắt và Serial đã sẵn sàng, dùng mục thử bánh. Kiểm tra từng bánh và khả năng đảo chiều trước khi thử dò làn.
4. **Chạy có giám sát.** Đặt xe trở lại đường, bật camera, đợi nhận được làn rồi bật **Gửi lệnh chạy động cơ xuống ESP32**. Theo dõi trạng thái FSM và hai giá trị PWM.
5. **Kết thúc.** Bấm **Dừng xe**, xác nhận cả hai bánh dừng và xem nhật ký. Nút **Mở khóa lệnh** dùng để xóa lệnh biển đã chốt. Dùng nút dừng khi cần dừng xe.

## Nhận diện đường và biển báo

### Từ ảnh camera đến tâm đường

Ảnh xử lý là 320 × 240 theo cấu hình hiện tại. [lane_features.py](handle_frame/lane_features.py) biến đổi phối cảnh để quan sát mặt đường từ trên xuống (BEV), lọc vạch tối, dò các đoạn vạch và khớp đường cong. Tùy hình ảnh, hệ thống kết hợp các nguồn sau:

| Nguồn | Dữ liệu quan sát | Cách sử dụng |
|---|---|---|
| `PAIR` | Hai biên ngoài | Tính trung điểm và cập nhật ước lượng bề rộng |
| `DASH_EDGE` | Nét đứt và biên hỗ trợ | Bám trục nét đứt, đối chiếu với biên ngoài |
| `DASH` | Chuỗi nét đứt | Dùng vị trí và hướng chuỗi nét để tìm tâm |
| `EDGE` | Một biên ngoài | Suy ra tâm từ phía biên và bề rộng đường đã ước lượng |
| `CURVE` | Đoạn cong | Tính điểm nhìn trước và hướng tiếp tuyến |
| `NONE` | Chưa có đường bám hợp lệ | Xem thêm trạng thái giữ đường hoặc dò lại làn |

Với trục ngang chuẩn hóa từ 0 đến 1, sai số là `e = 2 × (x_mục_tiêu − 0,5)`, giới hạn trong khoảng −1 đến 1. Giá trị dương cho biết điểm đích nằm bên phải tâm ảnh. Khoảng lệch hiển thị theo cm là ước lượng phụ thuộc phép chiếu và bề rộng đường đã khai báo.

### Nhận diện biển

[sign_detector.py](handle_frame/sign_detector.py) lọc nền xanh trong không gian màu HSV, tách mũi tên trắng rồi so khớp với ba mẫu. Các khung hình được bỏ phiếu theo thời gian và vị trí để giảm chốt nhầm.

| Rẽ trái | Đi thẳng | Rẽ phải |
|:---:|:---:|:---:|
| <img src="pictures/left.jpg" width="85" alt="Rẽ trái"> | <img src="pictures/forward.jpg" width="85" alt="Đi thẳng"> | <img src="pictures/right.jpg" width="85" alt="Rẽ phải"> |
| `LEFT` | `STRAIGHT` | `RIGHT` |

Mặc định cần tối thiểu 3 phiếu trong cửa sổ 5 khung. Khi biển sát mép, detector kiểm tra hình dạng và độ chênh điểm giữa các mẫu. Nếu mất phần quan trọng của mũi tên, trạng thái có thể là `INCOMPLETE`. Sau khi hoàn tất cua, thời gian chặn biển trùng hướng được rút xuống tối đa 0,65 giây để xử lý hai cua cùng chiều liên tiếp.

## Điều khiển và chuyển trạng thái

### Khi nào xe bắt đầu rẽ?

[bev_lane.py](handle_frame/bev_lane.py) lưu hướng đã chốt và đánh giá hình học phía trước. Thấy biển hoặc thấy cua từ xa khiến xe chuẩn bị giảm tốc. Xe đợi đến vùng vào cua và kiểm tra hướng rẽ trước khi chuyển sang lệnh xoay mạnh.

| Trạng thái | Hành vi cần quan sát |
|---|---|
| `FOLLOW_LANE` | Bám tâm bằng sai số ngang, hướng đường và độ cong |
| `APPROACH_SIGN` | Giảm tốc khi có dấu hiệu biển, cua hoặc giao lộ |
| `DECIDE_TURN` | Đối chiếu hướng, độ gần và số khung hình xác nhận |
| `TURN_LEFT`, `TURN_RIGHT` | Tăng lực bánh ngoài, giảm bánh trong và theo dõi hình học đường ra |
| `GO_STRAIGHT` | Thực hiện hướng đi thẳng đã chọn |
| `RECOVER_EXIT` | Đã hết thời gian xoay mà chưa xác nhận được đường ra hoặc cần dò lại sau căn hướng |
| `SEARCH_LANE` | Bộ điều khiển luân phiên xoay hai hướng để tìm lại vạch |
| `ALIGN_EXIT` | Cân bằng hai bánh và căn xe vào đường mới trước khi trở về bám làn |

Khi chưa chốt biển, xe có thể rẽ theo một đường cong duy nhất nếu nhánh hình học có đủ bằng chứng. Nhánh này yêu cầu nguồn `CURVE`, ít nhất 4 mẫu trong cửa sổ xác nhận, độ sâu chuẩn hóa đạt 0,69 và không có dấu hiệu giao lộ hoặc hướng xung đột. Một vạch cong đơn lẻ chưa đủ để xác định giao lộ.

### PD và bù độ cong

Trong [bev_pd.py](send_control/bev_pd.py), bộ điều khiển tính mức lái từ bốn thành phần:

```text
steer = Kp × e + Kd × đạo_hàm_đã_lọc + K_hướng × góc_hướng + K_ff × độ_cong
bánh_trái = tốc_độ_cơ_sở × (1 + steer)
bánh_phải = tốc_độ_cơ_sở × (1 − steer)
```

Đây là giá trị mục tiêu trước khi giới hạn tốc độ thay đổi và quy đổi PWM. Đạo hàm được lọc theo thời gian, mức lái được giới hạn ở ±0,65. Hệ số hướng tăng từ 0,35 lên 1,0 trong `ALIGN_EXIT`. Khi mục tiêu gần tâm và hướng đã gần thẳng, bộ điều khiển giảm chênh lệch hai bánh trong 0,35 giây đầu để hạn chế xoay quá góc.

### Các thông số nên biết

Giá trị dưới đây lấy từ [config.py](config.py). Sau khi sửa cấu hình, dừng xe rồi khởi động lại ứng dụng.

| Nhóm | Biến | Mặc định | Ý nghĩa |
|---|---|---:|---|
| Hình học | `ROAD_WIDTH_CM` / `CAMERA_HEIGHT_CM` | 30 / 25 | Bề rộng toàn đường và chiều cao camera, đơn vị cm |
| Nhìn trước | `TRACK_LOOKAHEAD_ROW` | 0,60 | Hàng lấy điểm đích trong ảnh chuẩn hóa |
| Bám đường | `PD_KP` / `PD_KD` | 1,3 / 0,06 | Hệ số sai số và đạo hàm |
| Bù hướng | `PD_HEADING_GAIN` / `PD_FF_GAIN` | 0,35 / 0,15 | Ảnh hưởng của hướng và độ cong |
| Khởi động | `START_ASSIST_SEC` / `DRIVE_START_PWM` | 0,15 s / 150 | Trợ lực khi bắt đầu bám làn |
| Chạy thẳng | `DRIVE_CRUISE_PWM` | 116 | Giới hạn khi chạy bình thường |
| Tiếp cận | `CURVE_APPROACH_PWM` / `CURVE_NEAR_PWM` | 90 / 80 | Mức tiếp cận và mức sát cua |
| Rẽ | `TURN_PULSE_SEC` / `TURN_HOLD_PWM` | 0,18 s / 140 | Thời gian xung đầu và lệnh duy trì rẽ |
| Căn hướng | `ALIGN_PWM_LIMIT` | 100 | Giới hạn mục tiêu khi căn đường ra |
| Dò lại | `SEARCH_PEAK_PWM` / `LANE_SEARCH_PWM` | 140 / 118 | Lệnh đầu và duy trì mỗi lượt quét |
| Tìm vạch | `LANE_SEARCH_FIRST_SEC` / `LANE_SEARCH_SWEEP_SEC` | 0,30 s / 0,54 s | Thời gian quét đầu và mỗi lượt tiếp theo |
| Xác nhận | `LANE_SEARCH_REACQUIRE_FRAMES` | 4 | Số khung hợp lệ liên tiếp để bắt lại đường |
| Giới hạn | `PWM_SLIDER_MAX` | 176 | Mức tối đa của thanh trượt trên Pi |

**Mất làn và mất camera là hai tình huống khác nhau.** Nếu vẫn nhận hình nhưng không tìm thấy đường, xe có thể giữ lệnh ngắn rồi xoay dò trái/phải liên tục. Hai bánh nhận lệnh trái dấu, đi qua mức 0 trước khi đảo chiều. Khi mất hình, khung xử lý quá chậm hoặc mất phản hồi Serial, hệ thống có thể ngắt điều khiển. Không dùng cách che camera để dừng xe.

## Giao tiếp với ESP32

[controller.py](send_control/controller.py) gửi từng gói ASCII, kết thúc bằng ký tự xuống dòng. Phần sau dấu `*` là XOR của các byte nằm giữa `$` và `*`, biểu diễn bằng hai chữ số hex.

```text
Pi → ESP32   $M,seq,left,right*HH
ESP32 → Pi   $T,ms,seq,left,right,status,errors*HH
```

- `seq` là số thứ tự 16 bit. Đối chiếu trường này khi so sánh lệnh với phản hồi.
- `left` và `right` là giá trị có dấu. Lệnh âm yêu cầu đảo chiều bánh tương ứng.
- `status` và `errors` do firmware trả về. Kiểm tra chúng cùng với thông báo lỗi trên giao diện.
- Nếu cổng khác mặc định, chạy `ESP32_SERIAL_PORT=/dev/ttyACM0 python main.py --camera --serial` với đường dẫn đúng của thiết bị.

**Cách đọc PWM:** thanh trượt giới hạn lệnh do Pi gửi. Ví dụ, nếu Pi gửi `105/32` và ESP32 trả `150/99`, hãy kiểm tra số thứ tự gói và cơ chế bù lực trong firmware. Không thể suy ra tốc độ bánh thực từ phản hồi PWM khi chưa có encoder.

## Hiệu chỉnh trên sa bàn

| Bước | Cách kiểm tra | Dấu hiệu cần xử lý |
|---|---|---|
| 1. Camera | Cố định góc nghiêng, đặt xe giữa đoạn thẳng và xem ảnh gốc | Hai biên không cùng xuất hiện hoặc phần thân xe che vùng gần |
| 2. Phối cảnh | Đối chiếu bốn điểm `BEV_SRC` với mặt đường sau khi thay đổi góc camera | Đường thẳng bị nghiêng hoặc tâm lệch có hệ thống |
| 3. Mất một biên | Tắt động cơ, đẩy xe bằng tay để một biên ra khỏi khung | Đường mục tiêu nhảy sang nửa đường kế bên |
| 4. Biển báo | Đưa từng biển từ giữa ra sát mép ảnh | Nhầm hướng, chỉ thấy hộp xanh hoặc mũi tên bị cắt |
| 5. Qua cua | Theo dõi từ `DECIDE_TURN` đến `ALIGN_EXIT` và `FOLLOW_LANE` | Xe quay quá góc, giữ một bánh ở 0 quá lâu hoặc dò liên tục |

Chỉ đổi một nhóm tham số mỗi lượt. Giữ cùng vị trí xuất phát, góc camera và điều kiện chiếu sáng. Với hai cua liên tiếp, ghi lại thời điểm xóa lệnh cũ, thời điểm chốt biển mới và số lần vào `SEARCH_LANE`.

## Kiểm thử và nhật ký

### Kiểm thử tự động

Từ thư mục gốc, kích hoạt môi trường ảo và chạy:

```bash
source venv/bin/activate
python -B -m unittest discover -s tests -t . -v
```

Các bài kiểm thử bao gồm quyết định rẽ, dò làn, giới hạn PWM, nhận biển ở mép ảnh, khởi động giao diện và ghi nhật ký. Chúng không đo lực kéo, độ trượt bánh hay quỹ đạo thực tế của xe.

### Quan sát khi ứng dụng đang chạy

Trong một terminal khác trên Pi:

```bash
curl -fsS http://127.0.0.1:8080/api/status | python -m json.tool
curl -fsS http://127.0.0.1:8080/preview/raw.jpg -o /tmp/robotic-gdu-frame.jpg
```

`/api/status` trả trạng thái động cơ, FSM, nguồn nhận diện, PWM và phản hồi ESP32. `/preview/raw.jpg` cung cấp ảnh trước khi vẽ lớp nhận diện. Máy chủ có thể trả HTTP 503 nếu chưa có ảnh.

### Đọc kết quả sau khi dừng xe

[telemetry_log.py](handle_frame/telemetry_log.py) ghi dữ liệu ở luồng riêng. Hãy chờ ghi xong và sao lưu hai tệp trước lượt chạy tiếp theo nếu cần so sánh.

- `last_drive.csv` lưu phần nhật ký gần nhất, gồm thời gian, FSM, lệnh, phản hồi, sai số và lý do dừng.
- `last_drive.npz` lưu một số khung ảnh gốc cùng mốc thời gian khi có dữ liệu. Đây là các đoạn ảnh chọn lọc, không phải video toàn lượt.

Ví dụ in các lần chuyển trạng thái:

```bash
python - <<'PY'
import csv

previous = None
with open("last_drive.csv", encoding="utf-8") as stream:
    for row in csv.DictReader(stream):
        if row["state"] != previous or row["stop_reason"]:
            print(row["seconds"], row["state"], row["source"],
                  row["command"], row["stop_reason"])
            previous = row["state"]
PY
```

Khi phân tích một cua, đối chiếu `lock`, `bend`, `entry_reason`, `rotation_progress` và `block_reason`. Để phân biệt sai lệch nhận diện với sai lệch điều khiển, xem đồng thời `error`, `heading`, `command`, `feedback_seq`, `duty_left` và `duty_right`.

## Xử lý sự cố

| Hiện tượng | Kiểm tra trước |
|---|---|
| Không mở được giao diện | Kiểm tra terminal còn chạy, đúng IP và cổng chuyển tiếp. Thử `curl -fsS http://127.0.0.1:8080/api/status` trên Pi. |
| `Address already in use` | Dùng `ss -ltnp 'sport = :8080'` để tìm phiên đang giữ cổng. Dừng xe trước khi đóng phiên cũ. |
| Không khóa được `/dev/ttyUSB0` | Kiểm tra `fuser -v /dev/ttyUSB0`. Đóng Serial Monitor hoặc ứng dụng đang giữ cổng. |
| ESP32 không xuất hiện | Kiểm tra `lsusb`, cáp dữ liệu và tên cổng sau khi cắm lại. Khởi động lại ứng dụng với `--serial`. |
| Camera có hình nhưng chưa cho chạy | Kiểm tra chiều camera, trạng thái `lane_ready`, `serial_ready`, giới hạn PWM và nguồn đường bám. |
| Đã chốt biển nhưng chưa rẽ | Xem `entry_reason`, `curve_depth`, `junction_depth` và `side_exits`. Biển có thể đã chốt khi xe còn xa cua. |
| Xe dò liên tục sau cua | Dừng xe, kiểm tra ảnh gốc và các hàng trước lần đầu vào `SEARCH_LANE`. Xác định xe mất biên, xoay quá góc hay chưa nhìn thấy đường ra. |
| Có PWM nhưng xe đứng yên | Dừng xe, kê bánh và kiểm tra riêng từng bánh, nguồn động cơ, driver và cơ cấu truyền động. Phản hồi Serial không xác nhận bánh đã quay. |
| Python báo `Bus error` | Chạy `python -X faulthandler -c "import numpy; import cv2"` để xác định lỗi có xảy ra trước khi ứng dụng khởi động hay không. |

## Cấu trúc mã nguồn

```text
robotic_gdu/
├── main.py                     # Khởi tạo phần cứng, tham số CLI và API
├── app.py                      # Giao diện NiceGUI
├── config.py                   # Thông số thị giác, điều khiển và Serial
├── handle_frame/
│   ├── camera_stream.py        # Lấy ảnh, điều phối PWM và dò lại làn
│   ├── lane_features.py        # Phép chiếu BEV, biên, nét đứt và độ cong
│   ├── bev_lane.py             # Theo dõi đường mục tiêu và FSM
│   ├── sign_detector.py        # Phân loại và chốt hướng biển báo
│   └── telemetry_log.py        # Ghi nhật ký và ảnh theo thời gian
├── send_control/
│   ├── bev_pd.py               # PD và bù độ cong
│   └── controller.py           # Quy đổi PWM, đóng gói và đọc Serial
├── pictures/                   # Ảnh mẫu dùng khi nhận diện
├── docs/gdu-logo.png           # Logo dùng trong README
├── tests/                      # Kiểm thử tự động và ảnh thử
├── requirements.txt
└── .gitignore
```

Trước khi đưa lên Git, chạy `git status --short --untracked-files=all`. Giữ logo và ba ảnh mẫu trong kho để README và bộ nhận diện hoạt động sau khi clone. Môi trường ảo, cache và nhật ký chạy xe đã được loại khỏi danh sách theo dõi qua [.gitignore](.gitignore).
