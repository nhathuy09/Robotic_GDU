from calibration_ui import calibration_panel
import time
from fastapi import Response
from nicegui import app, run, ui
from send_control.guidance import NOMINAL_SPEED
from config import CAM_FPS,CAM_INDEX,CAM_ROTATE_180,CAP_HEIGHT,CAP_WIDTH,PWM_SLIDER_MAX,WHEEL_TEST_SEC

RESOLUTIONS={"640x480":"640×480 (4:3)","1280x720":"1280×720 (16:9)","320x240":"320×240"}
CSS="""<style>
:root{--green:#527553;--cream:#EBE5C2;--ink:#223323;--card:#F6F2DF}
body,.q-page{background:var(--cream);color:var(--ink);font-family:"Segoe UI",Arial,sans-serif}
.nicegui-content{display:block;padding:clamp(16px,3vw,40px);max-width:1500px;margin:auto}
.q-drawer,.q-drawer__content{background:#E2DBB5}.controls{width:100%;gap:12px;padding:8px}
.banner{display:flex;align-items:center;flex-wrap:wrap;gap:12px;background:var(--green);color:var(--cream);padding:16px 22px;border-radius:12px;margin-bottom:18px}
.title{font-size:1.3rem;font-weight:700}.pill{margin-left:auto;border:1px solid var(--cream);border-radius:999px;padding:6px 14px;font-weight:700}
.actions{gap:10px;margin-bottom:20px}.actions .q-btn{text-transform:none;font-weight:600;border-radius:8px;padding:7px 15px}
.grid{display:grid;grid-template-columns:minmax(0,2fr) minmax(260px,1fr);gap:20px;align-items:start}
.preview{width:100%;border-radius:10px}.metric{background:var(--card);border:1.5px solid var(--green);border-radius:10px;padding:12px 14px;gap:2px}
.metric-label{color:var(--green);font-weight:700;font-size:.78rem;text-transform:uppercase}.metric-value{font-size:1.02rem;font-weight:700}
@media(max-width:820px){.grid{grid-template-columns:1fr}.pill{margin-left:0}}
</style>"""

class Dashboard:
    def __init__(self,worker):
        self.worker=worker; self.camera=(CAM_INDEX,CAP_WIDTH,CAP_HEIGHT); self.owner=None; self.busy=False
    def register(self):
        @app.get("/preview/camera.jpg")
        async def preview():
            data=self.worker.latest_frame_jpg
            return Response(data,media_type="image/jpeg",status_code=200 if data else 204,headers={"Cache-Control":"no-store"})
        @app.get("/preview/bev.jpg")
        async def overhead():
            data = self.worker.latest_bev
            return Response(data, media_type="image/jpeg", status_code=200 if data else 204,
                            headers={"Cache-Control": "no-store"})

        ui.page("/")(self.page)
    def page(self):
        ui.colors(primary="#527553",secondary="#EBE5C2",positive="#527553"); ui.add_head_html(CSS)
        worker=self.worker; client=ui.context.client; heartbeat=time.monotonic()
        def halt():
            worker.halt()
            self.owner = None
            consent.value = False
        def follow():
            if (not consent.value or self.busy or self.owner is not None
                    or time.monotonic()-heartbeat > .6
                    or not worker.start_auto(int(loaded.value or 0),int(balance.value))):
                ui.notify("Cần đường trống, vạch ổn định, Serial sẵn sàng và giới hạn từ 140",type="warning")
                return
            self.owner = client.id
            consent.value = False

        def pulse(side):
            if (not lifted.value or self.busy or self.owner is not None or time.monotonic()-heartbeat>1
                or not worker.start_wheel_test(side,int(hold.value) if two_stage.value else None)):
                ui.notify("Tắt camera, kê xe và chờ ESP32 xác nhận dừng",type="warning"); return
            self.owner=client.id; lifted.value=False
        def load_pulse(duration):
            if (not clear.value or self.busy or self.owner is not None or time.monotonic()-heartbeat>1
                or not worker.start_load_test(int(loaded.value),int(balance.value),duration=duration)):
                ui.notify("Kiểm tra Serial, tắt camera và đặt giới hạn từ 140",type="warning"); return
            self.owner=client.id; clear.value=False
        def disconnect():
            if self.owner==client.id: halt()
        client.on_disconnect(disconnect)
        def alive():
            nonlocal heartbeat
            heartbeat=time.monotonic()
            if self.owner == client.id:
                worker.heartbeat = heartbeat
        ui.on("driver_heartbeat",alive); ui.run_javascript("setInterval(() => emitEvent('driver_heartbeat'), 250)")
        with ui.left_drawer(value=None).props("width=320 breakpoint=1050") as drawer:
            with ui.column().classes("controls"):
                ui.label("Phần cứng").classes("text-lg font-bold")
                index=ui.number("Cổng camera (/dev/videoX)",value=self.camera[0],min=0,max=10,precision=0,step=1).props("outlined dense").classes("w-full")
                resolution=ui.select(RESOLUTIONS,value=f"{self.camera[1]}x{self.camera[2]}",label="Độ phân giải camera").props("outlined dense").classes("w-full")
                rotation=ui.checkbox("Xoay camera 180°").bind_value(worker,"rotate_180")
                ui.label("Giới hạn PWM gửi từ Pi").classes("metric-label")
                slider=ui.slider(min=0,max=PWM_SLIDER_MAX,step=1,value=worker.pwm_limit).props("label-always")
                slider.on_value_change(lambda e:worker.set_pwm_limit(e.value))
                ui.label("Kéo về 0 để khóa lệnh.").classes("text-xs")
                ui.label("Cân bằng động cơ").classes("metric-label")
                balance=ui.slider(min=-15,max=15,step=1,value=-5).props("label-always").classes("w-full")
                ui.label("Âm giảm trái · dương giảm phải").classes("text-xs")
                loaded=ui.number("PWM duy trì chạy thẳng",min=40,max=95,step=1,value=70,precision=0).props("outlined dense").classes("w-full")
                with ui.expansion("Thử bánh khi tắt camera",icon="settings_input_component").classes("w-full"):
                    ui.label(f"Thời lượng xung {WHEEL_TEST_SEC:.1f} giây").classes("text-xs")
                    two_stage=ui.checkbox("Đề mức giới hạn 0,15 giây rồi hạ lực")
                    hold=ui.number("PWM duy trì bánh",min=1,max=PWM_SLIDER_MAX,step=1,value=58,precision=0).props("outlined dense").classes("w-full")
                    hold.bind_visibility_from(two_stage,"value"); lifted=ui.checkbox("Đã kê xe, hai bánh rời mặt đất")
                    with ui.row().classes("w-full gap-1"):
                        for title,side in (("Trái","left"),("Phải","right"),("Cả hai","both")):
                            ui.button(title,on_click=lambda which=side:pulse(which)).props("dense no-caps").classes("grow")
                with ui.expansion("Thử thẳng có tải",icon="straight").classes("w-full"):
                    ui.label("Lệnh PWM có thời lượng giới hạn; không tự lái.").classes("text-xs")
                    clear=ui.checkbox("Xe trên sàn, đường trống, sẵn sàng ngắt nguồn")
                    ui.button("Chạy thẳng 0,5 giây",on_click=lambda:load_pulse(.5)).props("no-caps")
                    ui.button("Đo thẳng 1,5 giây",on_click=lambda:load_pulse(1.5)).props("outline no-caps")
        async def camera_action(start):
            if self.busy or worker.testing or worker.running==start:return
            if start and (index.value is None or not 0<=index.value<=10):
                ui.notify("Chọn cổng camera từ 0 đến 10",type="warning");return
            self.busy=True
            try:
                halt()
                if start:
                    w,h=map(int,resolution.value.split("x"));self.camera=(int(index.value),w,h)
                    await run.io_bound(worker.start,*self.camera,CAM_FPS,rotation.value)
                else: await run.io_bound(worker.stop)
            finally:self.busy=False
        with ui.element("div").classes("banner"):
            ui.label("Robotic GDU · Camera, Serial & PWM").classes("title"); badge=ui.label().classes("pill")
        with ui.row().classes("actions items-center"):
            ui.button(icon="menu",on_click=drawer.toggle).props('flat aria-label="Cấu hình"')
            ui.button("Bật camera",icon="play_arrow",on_click=lambda:camera_action(True)).props("unelevated")
            ui.button("Tắt camera",icon="stop",on_click=lambda:camera_action(False)).props("outline")
            ui.button("Dừng xe",icon="stop_circle",on_click=halt,color="negative").props("unelevated")
        with ui.row().classes("items-center mb-4"):
            consent = ui.checkbox("Đường trống, sẵn sàng dừng xe")
            start = ui.button("Chạy bám đường", icon="directions_car", on_click=follow).props("no-caps")
            readiness = ui.label().classes("font-bold")
        with ui.element("div").classes("grid"):
            with ui.column().classes("w-full gap-3"):
                preview=ui.interactive_image("/preview/camera.jpg").classes("preview")
                with ui.row().classes("w-full gap-3 no-wrap"):
                    left_pwm=ui.label().classes("metric metric-value grow");right_pwm=ui.label().classes("metric metric-value grow")
                status_text=ui.label().classes("font-bold")
            with ui.column().classes("w-full gap-3"):
                with ui.column().classes("metric"):
                    ui.label("Camera").classes("metric-label");fps_text=ui.label().classes("metric-value")
                with ui.column().classes("metric"):
                    ui.label("USB Serial").classes("metric-label");serial_text=ui.label().classes("metric-value")
                with ui.column().classes("metric"):
                    ui.label("Phản hồi ESP32").classes("metric-label");feedback_text=ui.label().classes("metric-value")
                with ui.column().classes("metric w-full"):
                    ui.label("BEV · 5 px/cm").classes("metric-label")
                    overhead = ui.interactive_image("/preview/bev.jpg").classes("preview")
                    calibrate = calibration_panel(worker)
                    nav = ui.label().classes("metric-value")
                    route = ui.label()
                    hint = ui.label().classes("text-red-600 font-bold")
                    ui.label("Xanh dương / xanh lá · biên trái / phải. Vàng · đường bám. Đỏ · mục tiêu.").classes("text-xs")

        def refresh():
            bridge=worker.serial_bridge; fb=bridge.feedback if bridge and bridge.ready else None
            if self.owner==client.id:
                if time.monotonic()-heartbeat > .75:
                    halt()
                elif not worker.testing and not worker.following:
                    self.owner = None
            data = worker.info
            active = worker.following
            ready = bool(data.get("ready") and fb and worker.pwm_limit>=140 and worker.running
                         and time.monotonic()-worker.last_vision < .18)
            start.set_enabled(ready and not active and not self.busy and consent.value)
            readiness.text = ("Đang chạy" if active else "Sẵn sàng" if ready else
                              "Chờ đường ổn định, Serial và giới hạn ≥140")
            if data.get("source") == "CHECK_CALIBRATION":
                readiness.text = "Cấu hình camera cần hiệu chuẩn"
            calibrate.set_enabled(worker.running and not active)
            rotation.set_enabled(not active)
            balance.set_enabled(not active)
            loaded.set_enabled(not active)
            overhead.set_visibility(bool(worker.latest_bev))
            if worker.latest_bev:
                overhead.set_source(f"/preview/bev.jpg?t={time.monotonic_ns()}")
            nav.text = f"{data.get('state','—')} · {data.get('source','—')} · {data.get('linked',0)} nét"
            if data.get('exit_dashes'):
                nav.text += " · " + " / ".join(f"{k} {n} nét" for k,n in data['exit_dashes'].items())
            j = data.get('junction') or {}
            distance = data.get('distance') if data.get('distance') is not None else j.get('distance')
            route.text = (f"Biển {data.get('sign') or '—'} · Nhánh {data.get('choice') or ', '.join(j.get('paths',[])) or '—'}"
                          f" · Cách {distance if distance is not None else '—'} cm · Pi {data.get('command',(0,0))}")
            ahead = data.get('turn_in')
            if data.get('turning'):
                route.text += " · ĐANG RẼ"
            elif ahead is not None:
                route.text += f" · Bẻ lái sau {ahead} cm (~{max(0, ahead)/NOMINAL_SPEED:.1f} s)"
            hint.text = worker.advice()
            if worker.running and worker.latest_frame_jpg:preview.set_source(f"/preview/camera.jpg?t={time.monotonic_ns()}")
            badge.text="CAMERA ĐANG BẬT" if worker.running else "CAMERA ĐANG TẮT"
            fps_text.text=f"{worker.fps:.1f} FPS" if worker.running else "—"
            serial_text.text=(f"ESP32 • {'Sẵn sàng' if bridge.ready else 'Chưa sẵn sàng'}" if bridge else "Serial đã tắt")
            feedback_text.text=f"#{fb.seq} · PWM {fb.left}/{fb.right}" if fb else (bridge.fault if bridge else "—")
            left_pwm.text=f"Bánh trái · PWM {fb.left if fb else 0} / 255"
            right_pwm.text=f"Bánh phải · PWM {fb.right if fb else 0} / 255"
            status_text.text = worker.error or ("Đang thử PWM" if worker.testing else worker.drive_status)
        ui.timer(.2,refresh)
