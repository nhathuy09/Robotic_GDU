"""Concurrency regressions. No camera or serial devices."""
import csv
import json
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from handle_frame.telemetry_log import PreviewLog, save_drive
from main import RobotSystem


class TelemetryTests(unittest.TestCase):
    def test_tail_cursor_and_bounded_history(self):
        log = PreviewLog(capacity=75)
        try:
            for i in range(90):
                log.append((i, 'RIGHT', i, 0))
            log.queue.join()
            tail = json.loads(log.response())
            self.assertEqual(len(tail['samples']), 60)
            self.assertEqual(tail['samples'][0][0], 30)
            data = json.loads(log.response(after=85))
            self.assertEqual([r[0] for r in data['samples']], [86,87,88,89])
            self.assertEqual(json.loads(log.response(full=True))['count'], 75)
            self.assertTrue(json.loads(log.response(after=0))['truncated'])
            self.assertEqual(data['dropped'], 0)
        finally:
            log.close()

    def test_reader_lock_cannot_block_producer(self):
        log = PreviewLog(pending=2)
        done = threading.Event()
        def camera():
            for i in range(1000):
                log.append((i, 0, 0))
            done.set()
        try:
            with log.lock:
                producer = threading.Thread(target=camera)
                producer.start()
                self.assertTrue(done.wait(.5), 'Camera waited for reader lock')
                self.assertGreater(log.dropped, 0)
            producer.join()
        finally:
            log.close()

    def test_bad_record_does_not_kill_consumer(self):
        log = PreviewLog()
        try:
            log.append((1,float('nan')))
            log.append((2,'OK'))
            log.queue.join()
            data = json.loads(log.response())
            self.assertEqual(data['errors'], 1)
            self.assertEqual(data['samples'], [[2,'OK']])
        finally:
            log.close()

    def test_capture_stop_does_not_wait_for_disk(self):
        worker = RobotSystem(False).camera_worker
        worker._drive_start = time.monotonic()
        worker._drive_trace.append((.04, 'RIGHT'))
        entered, release = threading.Event(), threading.Event()
        def slow_write(*args):
            entered.set()
            release.wait(2.)
        with patch('handle_frame.telemetry_log._write_drive', side_effect=slow_write):
            try:
                with worker.lock:
                    worker._disable('test')
                self.assertTrue(entered.wait(.5))
                self.assertFalse(worker._drive_save.done())
                self.assertEqual(len(worker._drive_trace), 0)
            finally:
                release.set()
                worker._drive_save.result(timeout=2.)

    def test_saved_csv_remains_readable(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'drive.csv'
            save_drive(path, [(.04,'RIGHT')], .5, 'test stop').result(timeout=2.)
            with path.open(encoding='utf8') as fp:
                data = list(csv.DictReader(fp))
            self.assertEqual(data[0]['sign'], 'RIGHT')
            self.assertEqual(data[-1]['stop_reason'], 'test stop')


if __name__ == '__main__':
    unittest.main()
