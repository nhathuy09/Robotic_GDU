"""Ground coordinates in cm relative to the BEV bottom, x right, y forward."""
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from config import CAMERA_FOCAL_PX

SIZE = 320
SCALE = 5
# A, B, C, D: far left clockwise. Rectangle centred on the vehicle axis.
GROUND = np.float32([[-15, 55], [15, 55], [15, 15], [-15, 15]])
DEST = GROUND * [SCALE, -SCALE] + [SIZE / 2, SIZE]


def frame_length(points, width, height):
    """Length in cm of the 30 cm wide calibration frame, from the webcam's focal length.

    A sheet of A4 clicked as if it were 40 cm long doubles every distance ahead,
    and the car then turns far too late. Returns 40 when the frame fits.
    """
    f = CAMERA_FOCAL_PX*width/640
    camera = np.array([[f, 0, width/2], [0, f, height/2], [0, 0, 1.]])
    image = np.float32(points)
    errors = {}
    for length in range(12, 61):
        ground = np.float32([[-15, 15+length, 0], [15, 15+length, 0], [15, 15, 0], [-15, 15, 0]])
        try:
            _, turns, shifts, _ = cv2.solvePnPGeneric(ground, image, camera, None,
                                                      flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            continue
        for turn, move in zip(turns, shifts):
            seen = cv2.projectPoints(ground, turn, move, camera, None)[0][:, 0]
            error = float(np.linalg.norm(seen-image, axis=1).mean())
            errors[length] = min(error, errors.get(length, 1e9))
    if not errors:
        return 40.
    best = min(errors, key=errors.get)
    if errors[best] > .02*width or abs(best-40) <= 5:
        return 40.
    return 21. if 18 <= best <= 24 else float(best)
FILE = Path(__file__).resolve().parents[1] / 'calibration.json'


class Perspective:
    def __init__(self, profile, points, axle_offset_cm=5., length_cm=None):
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
        self.length_cm = length_cm or frame_length(p, width, height)
        dest = GROUND.copy()
        dest[:2, 1] = 15+self.length_cm
        self.dest = (dest*[SCALE, -SCALE]+[SIZE/2, SIZE]).astype(np.float32)
        self.matrix = cv2.getPerspectiveTransform(p, self.dest)
        inv = cv2.getPerspectiveTransform(self.dest, p)
        y, x = np.indices((SIZE, SIZE), dtype=np.float32)
        den = inv[2, 0]*x + inv[2, 1]*y + inv[2, 2]
        if np.min(den) <= 1e-6:
            raise ValueError('Phối cảnh bất thường. Căn thẳng camera và chọn lại các góc.')
        uv = cv2.perspectiveTransform(np.dstack((x, y)), inv)
        self.valid = ((uv >= 0) & (uv <= [width-1, height-1])).all(axis=2)
        self.maps = cv2.convertMaps(uv, None, cv2.CV_16SC2)

    def sign_range(self, beside=27., size=9., bottom=1.):
        """(nearest, farthest) cm ahead at which a sign beside the road fits in the picture.

        None when the camera looks down too steeply to ever see one.
        """
        width, height = self.profile[1:3]
        f = CAMERA_FOCAL_PX*width/640
        camera = np.array([[f, 0, width/2], [0, f, height/2], [0, 0, 1.]])
        far = 15+self.length_cm
        sheet = np.float32([[-15, far, 0], [15, far, 0], [15, 15, 0], [-15, 15, 0]])
        _, turns, moves, errors = cv2.solvePnPGeneric(sheet, np.float32(self.points), camera, None,
                                                      flags=cv2.SOLVEPNP_IPPE)
        best = int(np.argmin(errors))
        project = camera@np.hstack((cv2.Rodrigues(turns[best])[0], moves[best]))
        up = np.sign(-(cv2.Rodrigues(turns[best])[0].T@moves[best])[2, 0])
        seen = []
        for s in range(15, 161, 3):
            fits = 0
            for side in (-1, 1):    # signs stand on either side
                corners = np.array([[side*beside+u, s, up*z, 1.] for u in (-size/2, size/2)
                                    for z in (bottom, bottom+size)])@project.T
                uv = corners[:, :2]/corners[:, 2:]
                # Below 34 px the arrow is too small to read.
                if ((corners[:, 2] > 5).all() and (uv >= 2).all() and (uv <= [width-3, height-3]).all()
                        and np.ptp(uv[:, 1]) > 34):
                    fits += 1
            if fits == 2:
                seen.append(s)
        return (min(seen), max(seen)) if seen else None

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
        cv2.polylines(out, [self.dest.astype(np.int32)], True, (50, 170, 250), 2)
        out[~self.valid] = (47, 54, 49)
        return out

    def save(self, path=FILE):
        data = dict(version=2, axle_offset_cm=self.axle_offset_cm, length_cm=self.length_cm, profile=self.profile, points=self.points)
        with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
            json.dump(data, f, allow_nan=False)
        Path(f.name).replace(path)

    @classmethod
    def load(cls, path=FILE):
        try:
            data = json.loads(path.read_text())
            if data['version'] == 2 and 0 <= data.get('axle_offset_cm', -1) <= 45:
                return cls(data['profile'], data['points'], data['axle_offset_cm'], data.get('length_cm'))
            if data['version'] == 1:
                return cls(data['profile'], data['points'])
        except (OSError, KeyError, ValueError, TypeError, OverflowError, cv2.error):
            return None
