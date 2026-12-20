import argparse
from nicegui import app, ui
from app import Dashboard
from config import ENABLE_SERIAL, SERIAL_BAUDRATE, SERIAL_PORT, SERIAL_TIMEOUT
from handle_frame.camera_stream import CameraStreamWorker
from send_control.controller import ESP32SerialBridge

class RobotSystem:
    def __init__(self, enable_serial):
        self.serial_bridge = ESP32SerialBridge(SERIAL_PORT, SERIAL_BAUDRATE, SERIAL_TIMEOUT) if enable_serial else None
        self.camera_worker = CameraStreamWorker(self.serial_bridge)

    def shutdown(self):
        self.camera_worker.stop()
        if self.serial_bridge is not None:
            self.serial_bridge.close()

def main():
    parser = argparse.ArgumentParser(description="Robotic GDU • NiceGUI")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--camera", action="store_true", help="Bật camera khi khởi động")
    parser.add_argument("--pwm-limit", type=int, default=None, help="Giới hạn PWM ban đầu")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--serial", dest="serial", action="store_true")
    group.add_argument("--no-serial", dest="serial", action="store_false")
    parser.set_defaults(serial=ENABLE_SERIAL)
    args = parser.parse_args()

    system = RobotSystem(args.serial)
    worker = system.camera_worker
    if args.pwm_limit is not None:
        worker.set_pwm_limit(args.pwm_limit)

    @app.get("/api/status")
    def status():
        bridge = system.serial_bridge
        feedback = bridge.feedback if bridge and bridge.ready else None
        return {
            "camera_running": worker.running,
            "fps": worker.fps,
            "camera_error": worker.error,
            "testing": worker.testing,
            "following": worker.following,
            "vision": worker.info,
            "drive_status": worker.drive_status,
            "pwm_limit": worker.pwm_limit,
            "serial_enabled": bridge is not None,
            "serial_ready": bool(bridge and bridge.ready),
            "serial_armed": bool(bridge and bridge.armed),
            "fault": bridge.fault if bridge else "",
            "feedback": feedback._asdict() if feedback else None,
        }

    @app.get("/api/drive")
    def drive():
        with worker.lock:
            return list(worker.trace)

    Dashboard(worker).register()
    app.on_shutdown(system.shutdown)
    if args.camera:
        worker.start()
    ui.run(title="Robotic GDU - Control Center", host=args.host, port=args.port,
           show=False, reload=False, language="vi", dark=False)

if __name__ == "__main__":
    main()
