import argparse
import cv2
from fastapi import Response

from nicegui import app, ui

from app import VisionDashboardApp
from config import (
    DE_FILTER_ALPHA,
    ENABLE_SERIAL,
    OUT_HEIGHT,
    OUT_WIDTH,
    PICTURES_DIR,
    SERIAL_BAUDRATE,
    SERIAL_PORT,
    SERIAL_TIMEOUT,
)
from handle_frame.camera_stream import CameraStreamWorker
from handle_frame.bev_lane import LaneNavigator
from handle_frame.sign_detector import SignDetector
from send_control.controller import ESP32SerialBridge
from send_control.bev_pd import PDFeedforwardController


class RobotSystem:
    """Bộ kết nối trung tâm khởi tạo và liên kết toàn bộ các class của hệ thống."""

    def __init__(self, enable_serial):
        # 1. Khối thị giác máy tính
        self.sign_detector = SignDetector(pictures_dir=PICTURES_DIR)
        self.lane_nav = LaneNavigator(frame_w=OUT_WIDTH, frame_h=OUT_HEIGHT)

        # 2. Khối điều khiển & giao tiếp phần cứng ESP32-S3
        self.controller = PDFeedforwardController()
        self.serial_bridge = (
            ESP32SerialBridge(SERIAL_PORT, SERIAL_BAUDRATE, SERIAL_TIMEOUT)
            if enable_serial
            else None
        )

        # 3. Luồng camera nền điều phối toàn bộ pipeline
        self.camera_worker = CameraStreamWorker(
            sign_detector=self.sign_detector,
            lane_nav=self.lane_nav,
            controller=self.controller,
            serial_bridge=self.serial_bridge,
            out_width=OUT_WIDTH,
            out_height=OUT_HEIGHT,
        )


    def shutdown(self):
        self.camera_worker.stop()
        if self.serial_bridge is not None:
            self.serial_bridge.close()


def main():
    try:
        parser = argparse.ArgumentParser(description="Robotic GDU • NiceGUI")
        parser.add_argument("--host", default="0.0.0.0")
        parser.add_argument("--port", type=int, default=8080)
        parser.add_argument("--camera", action="store_true", help="Bật camera, vẫn chờ người dùng bật động cơ")
        parser.add_argument("--pwm-limit", type=int, default=None, help="Giới hạn lệnh Pi lúc mở giao diện")
        serial_flags = parser.add_mutually_exclusive_group()
        serial_flags.add_argument("--serial", dest="serial", action="store_true", help="Kết nối ESP32, chờ người dùng bật chạy")
        serial_flags.add_argument("--no-serial", dest="serial", action="store_false", help="Chỉ xem camera, không mở ESP32")
        parser.set_defaults(serial=ENABLE_SERIAL)
        args = parser.parse_args()
        system = RobotSystem(args.serial)
        if args.pwm_limit is not None:
            system.camera_worker.set_pwm_limit(args.pwm_limit)

        @app.get('/api/status')
        def status():
            worker = system.camera_worker
            bridge = system.serial_bridge
            feedback = bridge.feedback if bridge else None
            lane = worker.lane_nav.last_debug
            return dict(motor_enabled=worker.motor_enabled, testing=worker.testing,
                        camera_running=worker.running, lane_ready=worker.lane_ready,
                        fsm=worker.state, pwm_limit=worker.pwm_limit,
                        serial_enabled=bridge is not None, serial_ready=bool(bridge and bridge.ready),
                        serial_armed=bool(bridge and bridge.armed),
                        lane_measured=bool(lane.get('measured')), lane_confidence=float(lane.get('confidence',0.)),
                        sign_locked=worker.detector.locked_sign, sign_reason=worker.detector.last_reason,
                        control_phase=worker.speed_phase,command_cap=float(worker.command_cap),
                        requested_pwm=worker.requested_pwm,output_pwm=list(worker._last_pwm),
                        searching=worker._search_started is not None,
                        path_source=lane.get('source','NONE'),
                        raw_error=lane.get('raw_error'),filtered_error=lane.get('filtered_error'),
                        target_pending=bool(lane.get('target_pending')),target_held=bool(lane.get('target_held')),
                        edge_bend=lane.get('edge_bend_side'),edge_bend_confirmed=bool(lane.get('edge_bend_confirmed')),
                        entry_near=bool(lane.get('entry_near')),entry_reason=lane.get('entry_reason'),
                        junction_depth=lane.get('junction_depth'),curve_depth=lane.get('depth'),
                        edge_bend_depth=lane.get('edge_bend_depth'),
                        replay_sign_id=getattr(worker,'_replay_sign_id',None) if worker._search_started is not None else None,
                        sign_queue=lane.get('sign_queue',[]),active_sign=lane.get('active_sign'),
                        sign_history=lane.get('sign_history',[]),
                        rotation_progress=float(lane.get('rotation_progress',0.) or 0.),
                        exit_single=bool(lane.get('exit_single')),exit_edge_pending=bool(lane.get('exit_edge_pending')),
                        observed_edge=lane.get('observed_side'),
                        single_ready=bool(lane.get('single_ready')),single_frames=int(lane.get('single_frames',0)),
                        last_stop_reason=worker.last_stop_reason,last_stop_time=worker.last_stop_time,
                        fault=bridge.fault if bridge else '', stop_reason=worker.motor_note,
                        feedback=dict(seq=feedback.seq,left=feedback.left,right=feedback.right,
                                    status=feedback.status,errors=feedback.errors) if feedback else None)

        @app.get('/preview/raw.jpg')
        def raw_image():
            frame = system.camera_worker.latest_raw_frame
            if frame is None:
                return Response(status_code=503)
            ok, encoded = cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,95])
            return Response(content=encoded.tobytes(),media_type='image/jpeg',headers={'Cache-Control':'no-store'}) if ok else Response(status_code=503)
        dashboard = VisionDashboardApp(system.camera_worker)
        dashboard.register()
        app.on_shutdown(system.shutdown)
        if args.camera:
            system.camera_worker.start()
        ui.run(title="Robotic GDU - Control Center", host=args.host, port=args.port,
            show=False, reload=False, language="vi", dark=False)
    except KeyboardInterrupt:
        print("Shutting down...")
        system.shutdown()


if __name__ == "__main__":
    main()
