"""Bounded PWM preview history and post-stop CSV writer. No device access."""
import csv
import json
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from queue import Full, Queue


class PreviewLog:
    """Single camera producer. Readers never acquire the camera lock."""

    def __init__(self, capacity=12000, pending=256):
        self.queue = Queue(maxsize=pending)
        self.history = deque(maxlen=capacity)
        self.lock = threading.Lock()
        self.dropped = self.errors = self.written = 0
        self.closed = False
        self.worker = threading.Thread(target=self._consume, name="pwm-history", daemon=True)
        self.worker.start()

    def append(self, sample):
        # Camera owns the producer. On overload keep control live and count loss.
        if self.closed:
            return
        try:
            self.queue.put_nowait(sample)
        except Full:
            self.dropped += 1

    def _consume(self):
        while True:
            row = self.queue.get()
            try:
                if row is None:
                    return
                encoded = json.dumps(row, ensure_ascii=False, allow_nan=False,
                                     separators=(",", ":")).encode("utf8")
                with self.lock:
                    self.history.append((row[0], encoded))
                    self.written += 1
            except (TypeError, ValueError, OverflowError):
                self.errors += 1
            finally:
                self.queue.task_done()

    def response(self, full=False, after=None, **metadata):
        # Copy only references while locked. JSON encoding per row happens once.
        with self.lock:
            oldest = self.history[0][0] if self.history else None
            newest = self.history[-1][0] if self.history else None
            written = self.written
            rows = []
            source = reversed(self.history)
            if not full and after is None:
                source = islice(source, 60)
            for stamp, encoded in source:
                if after is not None and stamp <= after:
                    break
                rows.append(encoded)
        rows.reverse()
        metadata.update(count=len(rows), oldest=oldest, newest=newest, written=written,
                        truncated=after is not None and oldest is not None and after < oldest,
                        pending=self.queue.qsize(), dropped=self.dropped, errors=self.errors)
        prefix = json.dumps(metadata, ensure_ascii=False, allow_nan=False).encode("utf8")
        return prefix[:-1] + b',"samples":[' + b','.join(rows) + b']}'

    def close(self):
        # Called only after the producer has stopped, outside the camera lock.
        if not self.closed:
            self.closed = True
            self.queue.put(None)
            self.worker.join()


_files = ThreadPoolExecutor(max_workers=1, thread_name_prefix="drive-csv")


def _write_drive(path, rows, seconds, reason, frames=(), settings=None):
    tmp = path.with_suffix(".csv.tmp")
    try:
        with tmp.open("w", encoding="utf8", newline="") as fp:
            out = csv.writer(fp)
            out.writerow(("seconds","sign","score","lock","bend","junction","valid",
                          "error","state","recovery","command","feedback_seq",
                          "duty_left","duty_right","stop_reason","speed_phase","curve_hint",
                          "preview_x","preview_y","heading","feedforward","curve_visible",
                          "corner_angle","rotation_progress","exit_single","exit_edge_pending",
                          "observed_side","frame_dt","entry_reason","entry_count","entry_evidence_sec",
                          "curve_depth","junction_depth","edge_bend_depth","target_pending","target_held",
                          "block_reason","sign_reason","source","side_exits"))
            out.writerows(rows)
            out.writerow((round(seconds,3),)+("",)*9+
                         ("STOP","","","",reason or "Manual stop")+("",)*25)
        tmp.replace(path)
        if frames:
            import numpy as np
            image_tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(image_tmp,seconds=[t for t,_ in frames],
                                frames=np.stack([f for _,f in frames]))
            image_tmp.replace(path.with_suffix('.npz'))
        if settings is not None:
            from drive_metrics import archive
            archive(path.parent, path, bool(frames), settings)
    except OSError as exc:
        print("[Drive log]", exc)


def save_drive(path, rows, seconds, reason, frames=(), settings=None):
    return _files.submit(_write_drive, path, rows, seconds, reason, frames, settings)


def save_pulse(root, side, selected, samples, elapsed):
    def write():
        try:
            from drive_metrics import new_run, summarize
            folder=new_run(root, 'wheel_'+side, dict(side=side,pwm_limit=selected,
                           elapsed_including_stop=round(elapsed,4)))
            path=folder/'pulse.csv'
            with path.open('w',newline='') as fp:
                out=csv.writer(fp)
                out.writerow(('seconds','command','feedback_seq','duty_left','duty_right','status'))
                out.writerows(samples)
            summarize(path)
        except Exception as exc:
            print('[Wheel log]',exc)
    return _files.submit(write)
