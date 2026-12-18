import base64
import time

from fastapi import Response
from nicegui import app, run, ui

from config import (
    CAM_FPS, CAM_INDEX, CAM_ROTATE_180, CAP_HEIGHT, CAP_WIDTH,
    PWM_SLIDER_MAX, WHEEL_TEST_SEC, TURN_LOST_HOLD_SEC,
    SIGN_MATCH_THRESH, SIGN_MIN_AREA,
)

TEMPLATES = {"STRAIGHT": "forward.jpg", "LEFT": "left.jpg", "RIGHT": "right.jpg"}
RESOLUTIONS = {
    "640x480": "640×480 (Góc rộng 4:3)",
    "1280x720": "1280×720 (Góc siêu rộng 16:9)",
    "320x240": "320×240 (Crop tâm)",
}
CSS = """
:root { --green:#527553; --cream:#EBE5C2; --ink:#223323; --card:#F6F2DF; }
body, .q-page { background:var(--cream); color:var(--ink); }
body { font-family: "Segoe UI", Arial, sans-serif; }
.nicegui-content { display:block; padding:clamp(16px,3vw,44px); max-width:1600px; margin:auto; }
.q-drawer, .q-drawer__content { background:#E2DBB5; }
.q-drawer { border-right:2px solid var(--green); }
.controls { width:100%; gap:12px; padding:8px; }
.section-title { font-size:17px; font-weight:700; }
.controls .q-field__control, .controls .q-uploader { background:var(--card); border-radius:8px; }
.controls .q-uploader { width:100%; box-shadow:none; }
.controls .q-uploader__list:empty { display:none; }
.controls .q-uploader__list { min-height:0; padding:0; }
.controls .q-uploader__title { font-size:13px; }
.controls .q-field__label, .controls .q-checkbox, .controls .q-slider { color:var(--ink); }
.controls .q-checkbox { margin-left:-8px; font-size:14px; }
.controls .q-slider { margin:0 7px; width:calc(100% - 14px); }
.setting { gap:0; width:100%; font-weight:600; font-size:13px; }
.readout { color:#3F5D40; font-weight:700; font-variant-numeric:tabular-nums; }
.vision-banner { display:flex; gap:12px; align-items:center; flex-wrap:wrap; background:var(--green);
    color:var(--cream); padding:16px 22px; border-radius:12px; margin-bottom:18px;
    box-shadow:0 4px 12px rgba(45,68,46,.18); }
.banner-title { font-size:1.35rem; line-height:1.25; font-weight:700; }
.subtitle { margin-top:4px; opacity:.92; font-size:.88rem; }
.status-pill { border:1px solid var(--cream); margin-left:auto; padding:6px 14px;
    border-radius:999px; font-weight:700; font-size:.82rem; letter-spacing:.6px; }
.status-on { background:var(--cream); color:var(--green); }
.actions { gap:10px; margin-bottom:22px; }
.actions .q-btn { text-transform:none; font-weight:600; border-radius:8px; padding:7px 16px;
    border:1.5px solid var(--green); }
.actions .alt { color:var(--green); background:var(--card); }
.actions .alt:hover { background:var(--green); color:var(--cream); }
.views { display:grid; align-items:start; gap:clamp(16px,2vw,32px); grid-template-columns:minmax(0,2fr) minmax(280px,1.1fr); }
.standby { background:var(--card); border:2px dashed var(--green); border-radius:12px; min-height:360px;
    align-items:center; justify-content:center; color:var(--green); text-align:center; padding:20px; gap:6px; }
.metric { background:var(--card); border:1.5px solid var(--green); border-radius:10px;
    padding:11px 14px; gap:2px; width:100%; }
.metric-label { text-transform:uppercase; font-size:.76rem; font-weight:700; color:var(--green); letter-spacing:.5px; }
.metric-value { font-weight:700; font-size:1rem; overflow-wrap:anywhere; font-variant-numeric:tabular-nums; }
.preview { width:100%; border-radius:12px; }
.templates { display:grid; width:100%; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; }
.templates img { width:100%; height:auto; border-radius:6px; image-rendering:pixelated; }
@media (max-width:820px) {
    .views { grid-template-columns:1fr; }
    .status-pill { margin-left:0; }
    .actions .q-btn { padding:6px 9px; }
    .standby { min-height:240px; }
    .vision-banner { padding:14px; }
}
"""


class VisionDashboardApp:
    """Một camera và một bộ điều khiển dùng chung cho các phiên NiceGUI."""

    def __init__(self, camera_worker):
        self.worker = camera_worker
        self.camera = (CAM_INDEX, CAP_WIDTH, CAP_HEIGHT)
        self.params = dict(rotate_180=CAM_ROTATE_180, min_area=SIGN_MIN_AREA,
                           match_thresh=SIGN_MATCH_THRESH, h_min=95, h_max=135, s_min=80, v_min=40)
        self.owner = None
        self.busy = False
        self.version = 0
        self.templates = {}
        self._refresh_templates()

    def _refresh_templates(self):
        self.templates = {
            key: "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
            for key, data in self.worker.get_template_previews().items()
        }

    def register(self):
        @app.get("/preview/{kind}.jpg")
        async def preview(kind: str):
            # Đọc tham chiếu tới bytes bất biến, không đọc camera hoặc nén lại cho từng trình duyệt.
            data = {"camera": self.worker.latest_frame_jpg,
                    "arrow": self.worker.latest_arrow_jpg}.get(kind)
            return Response(data, media_type="image/jpeg", status_code=200 if data else 204,
                            headers={"Cache-Control": "no-store"})

        ui.page("/")(self.page)

    def _serial_ready(self):
        bridge = self.worker.serial_bridge
        return bridge is not None and bridge.ready

    def _apply(self):
        self.worker.update_params(**self.params)
        self.version += 1

    def page(self):
        ui.colors(primary="#527553", secondary="#EBE5C2", positive="#527553")
        ui.add_css(CSS)
        client = ui.context.client
        worker = self.worker
        simulation = getattr(worker, "simulation", False)
        controls = {}
        syncing = False
        seen_version = -1
        last_frame = last_arrow = last_templates = None
        last_state = None
        heartbeat = 0.0

        def halt():
            worker.set_motor(False)
            self.owner = None
            self.version += 1

        def pulse(side):
            if (not lifted.value or self.busy or self.owner is not None
                    or time.monotonic() - heartbeat > 1.0 or not worker.start_wheel_test(side)):
                ui.notify("Tắt camera, kê xe và chờ ESP32 xác nhận dừng", type="warning")
                return
            self.owner = client.id
            lifted.value = False
            self.version += 1

        def disconnect():
            if self.owner == client.id:
                halt()

        client.on_disconnect(disconnect)

        def alive():
            nonlocal heartbeat
            heartbeat = time.monotonic()

        # Nếu trình duyệt điều khiển mất mạng, không chờ hết thời gian chờ WebSocket.
        ui.on("driver_heartbeat", alive)
        ui.run_javascript("setInterval(() => emitEvent('driver_heartbeat'), 250)")

        def change(key, value):
            if syncing or value is None:
                return
            if key == "hue":
                self.params.update(h_min=int(value["min"]), h_max=int(value["max"]))
            elif key == "pwm":
                if self.owner in (None, client.id) and not worker.testing:
                    worker.set_pwm_limit(value)
                self.version += 1
                return
            elif key == "motor":
                if not value:
                    halt()
                    return
                if (self.busy or self.owner is not None or time.monotonic() - heartbeat > 1.0
                        or not worker.set_motor(True)):
                    motor.value = False
                    ui.notify("Cần thấy làn và nhận xác nhận dừng từ ESP32", type="warning")
                    return
                self.owner = client.id
                self.version += 1
                return
            else:
                self.params[key] = value
            self._apply()

        def slider(title, key, low, high, step):
            with ui.column().classes("setting"):
                with ui.row().classes("w-full items-center justify-between gap-1"):
                    ui.label(title)
                    readout = ui.label().classes("readout")
                if key == "hue":
                    widget = ui.range(min=low, max=high, step=step,
                                      value={"min": self.params["h_min"], "max": self.params["h_max"]})
                    readout.bind_text_from(widget, "value", lambda v: f'{v["min"]} – {v["max"]}')
                else:
                    current = worker.pwm_limit if key == "pwm" else self.params[key]
                    widget = ui.slider(min=low, max=high, step=step, value=current)
                    widget.props(f'aria-label="{title}"')
                    readout.bind_text_from(widget, "value", lambda v: f"{v:.2f}" if step < 1 else str(int(v)))
                widget.on_value_change(lambda e: change(key, e.value))
                controls[key] = widget

        async def upload(event, label):
            data = await event.file.read()
            success = await run.io_bound(worker.upload_template, label, data, event.file.name)
            if success:
                self._refresh_templates()
                ui.notify(f"Đã cập nhật mẫu {label}", type="positive")
            else:
                ui.notify("Không đọc được ảnh mẫu", type="negative")
            event.sender.reset()

        with ui.left_drawer(value=None).props("width=320 breakpoint=1050") as drawer:
            with ui.column().classes("controls"):
                ui.label("Cấu hình Phần cứng").classes("section-title")
                index = ui.number("Cổng Camera (/dev/videoX)", value=self.camera[0],
                                  min=0, max=10, precision=0, step=1).props("outlined dense").classes("w-full")
                resolution = ui.select(RESOLUTIONS, value=f"{self.camera[1]}x{self.camera[2]}",
                                       label="Độ phân giải cảm biến (FOV)").props("outlined dense").classes("w-full")
                controls["rotate_180"] = ui.checkbox("Xoay ngược camera 180°", value=self.params["rotate_180"],
                                                      on_change=lambda e: change("rotate_180", e.value))
                motor = ui.checkbox("Gửi lệnh chạy động cơ xuống ESP32", value=False,
                                    on_change=lambda e: change("motor", e.value))
                link_status = ui.label().classes("text-xs")
                slider("Giới hạn PWM gửi từ Pi", "pwm", 0, PWM_SLIDER_MAX, 1)
                ui.label("Kéo về 0 để dừng. Pi 176 ≈ PWM 200/255 trên ESP32.").classes("text-xs")
                with ui.expansion("Thử bánh khi tắt camera", icon="settings_input_component").classes("w-full"):
                    ui.label(f"Mỗi lần chạy {WHEEL_TEST_SEC:.1f} giây ở mức PWM đã chọn.").classes("text-xs")
                    lifted = ui.checkbox("Đã kê xe, hai bánh rời mặt đất")
                    test_buttons = []
                    with ui.row().classes("w-full gap-1"):
                        for title, side in (("Trái", "left"), ("Phải", "right"), ("Cả hai", "both")):
                            def on_test(which=side):
                                pulse(which)
                            test_buttons.append(ui.button(title, on_click=on_test).props("dense no-caps unelevated").classes("grow"))
                ui.separator()
                ui.label("Tinh chỉnh Template Matching").classes("section-title")
                slider("Diện tích tối thiểu (px)", "min_area", 60, 600, 10)
                slider("Ngưỡng khớp mẫu (TM_CCOEFF)", "match_thresh", .20, .85, .02)
                ui.label("Bộ lọc màu xanh HSV").classes("section-title")
                slider("Hue (H)", "hue", 70, 150, 1)
                slider("Saturation tối thiểu (S)", "s_min", 30, 200, 5)
                slider("Value tối thiểu (V)", "v_min", 20, 180, 5)
                ui.separator()
                ui.label("Nạp ảnh biển thật (Tùy chọn)").classes("section-title")
                for label, name in TEMPLATES.items():
                    async def receive(e, key=label):
                        await upload(e, key)
                    ui.upload(label=f"Ảnh mẫu {label} ({name})", auto_upload=True, on_upload=receive,
                              max_file_size=8_000_000, on_rejected=lambda: ui.notify("Chọn JPG/PNG dưới 8 MB")
                              ).props('accept=".jpg,.jpeg,.png" flat')

        async def camera_action(start):
            if self.busy or worker.testing or worker.running == start:
                return
            if start and (index.value is None or not 0 <= index.value <= 10):
                ui.notify("Chọn cổng camera từ 0 đến 10", type="warning")
                return
            self.busy = True
            try:
                halt()
                self._apply()
                if start:
                    w, h = map(int, resolution.value.split("x"))
                    self.camera = (int(index.value), w, h)
                    await run.io_bound(worker.start, *self.camera, CAM_FPS, self.params["rotate_180"])
                else:
                    await run.io_bound(worker.stop)
            finally:
                self.busy = False
                self.version += 1

        async def start_camera():
            await camera_action(True)

        async def stop_camera():
            await camera_action(False)

        def reset():
            worker.reset_lock()
            ui.notify("Đã mở khóa lệnh biển báo", type="positive")

        with ui.element("div").classes("vision-banner"):
            with ui.column().classes("gap-0"):
                ui.label("Robotic GDU · Mô phỏng PWM · Serial tắt" if simulation else
                         "Hệ thống Thị giác & Điều khiển Robot — Robotic GDU").classes("banner-title")
                subtitle = ui.label().classes("subtitle")
            badge = ui.label().classes("status-pill")

        with ui.row().classes("actions items-center"):
            ui.button(icon="menu", on_click=drawer.toggle).props('flat aria-label="Cấu hình"').tooltip("Cấu hình")
            start_btn = ui.button("Bật Camera", icon="play_arrow", on_click=start_camera).props("unelevated")
            stop_btn = ui.button("Tắt Camera", icon="stop", on_click=stop_camera, color=None).props("unelevated").classes("alt")
            halt_btn = ui.button("Dừng xe", icon="stop_circle", on_click=halt, color="negative").props("unelevated")
            ui.button("Mở khóa lệnh (Reset Lock)", icon="refresh", on_click=reset,
                      color=None).props("unelevated").classes("alt")

        with ui.element("div").classes("views"):
            with ui.column().classes("w-full gap-0"):
                with ui.column().classes("standby w-full") as standby:
                    ui.icon("videocam_off", size="36px")
                    standby_title = ui.label().classes("text-lg font-bold")
                    hint = ui.label()
                camera_img = ui.interactive_image("/preview/camera.jpg").classes("preview")
                with ui.row().classes("w-full gap-3 mt-3 no-wrap"):
                    pwm_labels = []
                    for side in ("Bánh trái", "Bánh phải"):
                        with ui.column().classes("metric grow").style("min-width:0"):
                            ui.label(side).classes("metric-label")
                            pwm_labels.append(ui.label().classes("metric-value"))
                lane_status = ui.label().classes("text-sm font-bold mt-2")
                stop_history = ui.label().classes("text-xs mt-1").style('color:#687061')
            with ui.column().classes("gap-2 w-full"):
                values = []
                for title in ("Tốc độ xử lý & FOV", "Lệnh biển báo đã khóa", "Khớp tức thời & Trạng thái FSM",
                              "Lệnh Pi & Sai số làn", "Nguồn ảnh mẫu"):
                    with ui.column().classes("metric"):
                        ui.label(title).classes("metric-label")
                        values.append(ui.label().classes("metric-value"))
                feedback_text = ui.label().classes("text-sm font-bold")
                values[0].style("font-size:1.15rem")
                values[1].style("font-size:1.15rem;color:#527553")
                values[4].style("font-size:.8rem;font-weight:400")
                with ui.column().classes("items-center w-full gap-1") as arrow_panel:
                    arrow_img = ui.interactive_image("/preview/arrow.jpg").style("width:140px")
                    ui.label("Mask mũi tên tách từ Camera (44×44)").classes("text-xs")
                ui.label("Bộ mẫu biển thật đang so khớp (44×44)").classes("metric-label mt-2")
                thumbs = {}
                with ui.element("div").classes("templates"):
                    for label in TEMPLATES:
                        with ui.column().classes("items-center gap-1"):
                            thumbs[label] = ui.element("img").props(f'alt="{label}"')
                            ui.label(label).classes("text-xs font-bold")

        def refresh():
            nonlocal syncing, seen_version, last_frame, last_arrow, last_templates
            nonlocal last_state
            running, frame, arrow, info, err = worker.get_snapshot()
            # Không cập nhật lại các widget khi chưa có ảnh hoặc cấu hình mới.
            bridge = worker.serial_bridge
            if self.owner == client.id and time.monotonic() - heartbeat > 1.0:
                halt()
            linked = self._serial_ready()
            active = linked and bridge.armed and worker.motor_enabled
            testing = worker.testing
            if self.owner is not None and not active:
                if worker.motor_enabled:
                    worker.set_motor(False, "Không còn tín hiệu điều khiển")
                self.owner = None
                self.version += 1
            lane_ok = worker.lane_ready and not worker.lost_time
            online = time.monotonic() - heartbeat <= 1.0
            fb = bridge.feedback if bridge else None
            state = (running, self.busy, self.version, err, index.value, resolution.value, linked,
                     testing, lifted.value, worker.pwm_limit, worker.recovering, info["pwm_cmd"],
                     active, lane_ok, online, fb[1:] if fb else None, worker.motor_note, bridge.fault if bridge else "")
            if (state == last_state and frame is last_frame and arrow is last_arrow
                    and self.templates is last_templates):
                return
            last_state = state
            if seen_version != self.version:
                syncing = True
                try:
                    for key, widget in controls.items():
                        if key == "pwm":
                            widget.value = worker.pwm_limit
                        elif key == "hue":
                            widget.value = {"min": self.params["h_min"], "max": self.params["h_max"]}
                        else:
                            widget.value = self.params[key]
                    motor.value = active and not testing
                    if running:
                        index.value = self.camera[0]
                        resolution.value = f"{self.camera[1]}x{self.camera[2]}"
                    seen_version = self.version
                finally:
                    syncing = False
            start_btn.set_enabled(not running and not self.busy and not testing)
            stop_btn.set_enabled(running and not self.busy)
            index.set_enabled(not running and not self.busy)
            resolution.set_enabled(not running and not self.busy)
            permitted = online and not self.busy and linked and worker.pwm_limit > 0
            motor.set_enabled(not testing and (active or (permitted and lane_ok)))
            controls["pwm"].set_enabled(not testing and self.owner in (None, client.id))
            if running or not online or not linked:
                lifted.value = False
            lifted.set_enabled(permitted and not running and not active)
            for button in test_buttons:
                button.set_enabled(permitted and not running and not active and lifted.value)
            halt_btn.set_enabled(active or testing or worker.motor_enabled)
            duties = info["sim"] if simulation else (fb.left, fb.right) if linked else (None, None)
            for label, duty in zip(pwm_labels, duties):
                label.set_text(f"Lệnh Pi dự kiến {duty}" if simulation else
                               f"PWM {duty} / 255" if duty is not None else "Chưa có PWM")
            if running and worker.rotate_180 != CAM_ROTATE_180:
                lane_status.set_text("Chỉ xem • " + ("Bật" if CAM_ROTATE_180 else "Bỏ") + " xoay 180° để bám làn")
            elif worker.recovering:
                lane_status.set_text(f"Dò lại làn · {worker.speed_phase}" if worker._search_started is not None else f"Chờ xác nhận làn · {worker.lost_time:.2f} s")
            elif testing:
                lane_status.set_text("Đang thử bánh • bấm Dừng xe để ngắt")
            elif simulation:
                lane_status.set_text(worker.motor_note or ("Đang tính PWM · Động cơ tắt" if any(info["sim"]) else "Chờ nhận diện làn" if running else ""))
            elif running and not worker.motor_enabled:
                readiness = "Đã bắt lại làn, có thể bật lại điều khiển" if lane_ok else "Chưa đủ dữ liệu làn để bật điều khiển"
                lane_status.set_text("Xe đang dừng · " + readiness)
            else:
                lane_status.set_text(worker.motor_note or ("Đã thấy làn" if lane_ok else "Chưa thấy làn" if running else ""))
            reason=getattr(worker,'last_stop_reason','')
            stopped_at=getattr(worker,'last_stop_time','')
            stop_history.set_text(f'Lịch sử ngắt {stopped_at} · {reason}' if reason else '')
            if linked:
                link_status.set_text(f"ESP32 • {bridge.port} • " + ("Đang thử bánh" if testing else
                                     "Đang chạy" if active else "Đang khóa ở mức 0" if not worker.pwm_limit else
                                     "Chờ trình duyệt" if not online else "Sẵn sàng" if lane_ok else "Chờ nhận diện làn"))
                mode = "Đang thử bánh" if testing else "Đang điều khiển" if active else "Đã tắt điều khiển"
                feedback_text.set_text(f"{mode} · ESP32 #{fb.seq}")
            elif simulation:
                link_status.set_text("Mô phỏng • Không kết nối ESP32")
                feedback_text.set_text("PWM tính trên Pi • Không phát lệnh")
            else:
                link_status.set_text("Chỉ xem camera • Serial đã tắt" if not bridge else "ESP32 mất kết nối")
                feedback_text.set_text(bridge.fault if bridge else "Chỉ xem camera")
            rotation = "Có" if self.params["rotate_180"] else "Không"
            size = resolution.value.replace("x", "×")
            subtitle.set_text(f"Camera: /dev/video{int(index.value or 0)}  |  Độ phân giải: {size}  |  Xoay 180°: {rotation}")
            status = "● CAMERA ĐANG BẬT" if running else "○ CAMERA ĐÃ TẮT"
            if badge.text != status:
                badge.set_text(status)
                badge.classes(add="status-on" if running else None, remove=None if running else "status-on")
            standby.set_visibility(not running or not frame)
            standby_title.set_text("Lỗi camera" if err else "Đang mở camera…" if running or self.busy
                                   else "Camera đang ở chế độ chờ (Standby)")
            hint.set_text(err or ("" if running or self.busy else "Nhấn Bật Camera để khởi động luồng xử lý."))
            camera_img.set_visibility(bool(running and frame))
            arrow_panel.set_visibility(bool(running and arrow))
            if running and frame and frame is not last_frame:
                camera_img.force_reload()
            if running and arrow and arrow is not last_arrow:
                arrow_img.force_reload()
            last_frame, last_arrow = frame, arrow
            if last_templates is not self.templates:
                for label, data in self.templates.items():
                    thumbs[label].props(f'src="{data}"')
                last_templates = self.templates
            values[0].set_text(f"{info['fps']:.1f} FPS ({info['actual_cap_res']})")
            values[1].set_text((info["locked_sign"] or "CHƯA CHỐT") if running else "CHƯA CHỐT")
            match = f"{info['last_label']} ({info['last_score']:.2f})" if info["last_label"] else "-- (0.00)"
            values[2].set_text(f"{match}  |  {info['fsm_state']}" if running else "—")
            values[3].set_text(f"{info['pwm_cmd']}  (err: {info['lane_error']:+.2f})" if running
                               else info["pwm_cmd"] if testing else "0 / 0")
            values[4].set_text(info["template_sources"])

        refresh()
        ui.timer(.10, refresh, immediate=False)
