"""Ground coordinates in cm relative to the BEV bottom, x right, y forward."""
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

SIZE = 320
SCALE = 5
# A, B, C, D: far left clockwise. Rectangle centred on the vehicle axis.
GROUND = np.float32([[-15, 55], [15, 55], [15, 15], [-15, 15]])
DEST = GROUND * [SCALE, -SCALE] + [SIZE / 2, SIZE]
FILE = Path(__file__).resolve().parents[1] / 'calibration.json'


class Perspective:
    def __init__(self, profile, points, axle_offset_cm=5.):
        self.axle_offset_cm = axle_offset_cm
        index, width, height, rotated = profile
        self.profile = tuple(profile)
        p = np.asarray(points, np.float32)
        if (p.shape != (4, 2) or not np.isfinite(p).all()
                or (p < 0).any() or (p >= [width, height]).any()):
            raise ValueError('Chọn đủ bốn góc nằm trong ảnh.')
        a, b, c, d = p
        if not (a[0] < b[0] and d[0] < c[0] and max(a[1], b[1]) < min(c[1], d[1])
                and cv2.isContourConvex(p) and cv2.contourArea(p) > .035 * width * height
                and np.min(np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)) > 12):
            raise ValueError('Kiểm tra thứ tự A, B, C, D và kích thước khung.')
        self.points = p.tolist()
        self.matrix = cv2.getPerspectiveTransform(p, DEST.astype(np.float32))
        inv = cv2.getPerspectiveTransform(DEST.astype(np.float32), p)
        y, x = np.indices((SIZE, SIZE), dtype=np.float32)
        den = inv[2, 0]*x + inv[2, 1]*y + inv[2, 2]
        if np.min(den) <= 1e-6:
            raise ValueError('Phối cảnh bất thường. Căn thẳng camera và chọn lại các góc.')
        uv = cv2.perspectiveTransform(np.dstack((x, y)), inv)
        self.valid = ((uv >= 0) & (uv <= [width-1, height-1])).all(axis=2)
        self.maps = cv2.convertMaps(uv, None, cv2.CV_16SC2)

    def warp(self, frame):
        if frame.shape[1::-1] != self.profile[1:3]:
            raise ValueError('Độ phân giải đã thay đổi.')
        out = cv2.remap(frame, *self.maps, cv2.INTER_LINEAR)
        out[~self.valid] = 0
        return out

    def preview(self, frame):
        return self.grid(self.warp(frame))

    def grid(self, bev):
        out = bev.copy()
        overlay = out.copy()
        for i in range(10, SIZE, 25):
            cv2.line(overlay, (i, 0), (i, SIZE-1), (64, 145, 70))
        for j in range(SIZE-25, 0, -25):
            cv2.line(overlay, (0, j), (SIZE-1, j), (64, 145, 70))
        cv2.addWeighted(overlay, .45, out, .55, 0, out)
        cv2.polylines(out, [DEST.astype(np.int32)], True, (50, 170, 250), 2)
        out[~self.valid] = (47, 54, 49)
        return out

    def save(self, path=FILE):
        data = dict(version=2, axle_offset_cm=self.axle_offset_cm, profile=self.profile, points=self.points)
        with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
            json.dump(data, f, allow_nan=False)
        Path(f.name).replace(path)

    @classmethod
    def load(cls, path=FILE):
        try:
            data = json.loads(path.read_text())
            if data['version'] == 2 and data.get('axle_offset_cm') in (5,10,15,20,25,30,35):
                return cls(data['profile'], data['points'], data['axle_offset_cm'])
            if data['version'] == 1:
                return cls(data['profile'], data['points'])
        except (OSError, KeyError, ValueError, TypeError, OverflowError, cv2.error):
            return None
