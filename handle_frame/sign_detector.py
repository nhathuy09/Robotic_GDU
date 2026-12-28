from collections import deque
import os
import time
from pathlib import Path

import cv2
import numpy as np

from config import (
    COOLDOWN_SEC,
    LOCK_TIMEOUT_SEC,
    PICTURES_DIR,
    SAME_SIGN_BLOCK_SEC,
    SIGN_BORDER_MARGIN,
    SIGN_MATCH_THRESH,
    SIGN_MIN_AREA,
    SIGN_MIN_EXTENT,
    SIGN_TOP_MARGIN,
    SIGN_VOTE_LEN,
    SIGN_VOTE_MIN,
)


class SignDetector:
    """Nhận diện biển chỉ hướng màu xanh dương bằng Otsu + Template Matching."""

    TEMPLATE_FILES = (
        ("STRAIGHT", "forward.jpg"),
        ("LEFT", "left.jpg"),
        ("RIGHT", "right.jpg"),
    )

    def __init__(self, pictures_dir: Path = PICTURES_DIR):
        self.pictures_dir = Path(pictures_dir)
        self.min_area = SIGN_MIN_AREA
        self.min_extent = SIGN_MIN_EXTENT
        self.match_thresh = SIGN_MATCH_THRESH
        self.blue_lower = np.array([95, 80, 40], dtype=np.uint8)
        self.blue_upper = np.array([135, 255, 255], dtype=np.uint8)
        self.arrow_s_max = 110

        self.fallback_templates = self._create_fallback_templates()
        self.custom_templates = {}
        self.loaded_sources = {}
        self.templates = dict(self.fallback_templates)
        self._load_templates_from_disk()

        self.vote_buf = deque(maxlen=SIGN_VOTE_LEN)
        self.locked_sign = None
        self.cooldown_left = 0.0
        self.blocked_label = None
        self.block_left = 0.0
        self.last_bbox = None
        self.last_label = None
        self.last_score = 0.0
        self.last_arrow_mask = None
        self.debug_candidates = []
        self.miss_frames = 0
        self.lock_age = 0.0
        self.last_reason = "SEARCH"
        self.last_margin = 0.0
        self.last_edge = False
        self.last_partial = False
        self._track_box = None
        self._vote_clock = 0.0
        self._last_update = time.monotonic()
        self._refresh_shapes()

    @staticmethod
    def _normalize(mask):
        """Fit the arrow itself into 44x44, preserving its aspect ratio."""
        pts = cv2.findNonZero((mask >= 100).astype(np.uint8))
        if pts is None:
            return np.zeros((44, 44), np.uint8)
        x, y, w, h = cv2.boundingRect(pts)
        scale = 40.0 / max(w, h)
        a, b = max(1, round(w * scale)), max(1, round(h * scale))
        out = np.zeros((44, 44), np.uint8)
        i, j = (44 - b) // 2, (44 - a) // 2
        out[i:i+b, j:j+a] = cv2.resize(mask[y:y+h, x:x+w], (a, b))
        return cv2.GaussianBlur(out, (5, 5), 0)

    def _refresh_shapes(self):
        self._shapes = {k: self._normalize(v) for k, v in self.templates.items()}

    def _arrow(self, crop, clipped, repair=False):
        # A missing blue margin changes the sign's centre. Locate the white
        # component before normalizing, without filling in any hidden pixels.
        hsv = cv2.cvtColor(cv2.resize(crop, (64, 64)), cv2.COLOR_BGR2HSV)
        _, mask = cv2.threshold(hsv[:, :, 2], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        mask[hsv[:, :, 1] >= self.arrow_s_max] = 0
        left, top, right, bottom = clipped
        if not left:
            mask[:, :5] = 0
        if not right:
            mask[:, -5:] = 0
        if not top:
            mask[:5] = 0
        if not bottom:
            mask[-5:] = 0
        if any(clipped) and min(crop.shape[:2])>=64:
            # Exclude narrow white print borders before choosing the largest blob.
            mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        if repair:
            mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            return None
        idx = 1 + int(np.argmax(stats[1:, 4]))
        x, y, w, h, area = stats[idx]
        if w < 13 or h < 21 or not 180 <= area <= 2100:
            return None
        # A cut through the glyph is different from a cut through blue paper.
        if ((left and x == 0) or (top and y == 0) or
                (right and x+w == 64) or (bottom and y+h == 64)):
            return None
        blob = (labels[y:y+h, x:x+w] == idx).astype(np.uint8)
        upper = np.where(blob[:int(h*.55)])[1]
        stem = np.where(blob[int(h*.68):])[1]
        if not len(upper) or not len(stem):
            return None
        if np.ptp(upper) < 1.35 * max(1, np.ptp(stem)):
            return None
        return self._normalize(blob * 255), float(np.mean(stem)) / w

    def _stem_label(self, crop):
        """Read a sign whose top is cut off by the short vertical view.

        The arrow head is gone but the stem still stands left of centre on a
        right-turn sign, right of centre on a left-turn sign, and in the middle
        on a straight-ahead sign. The sign is square, so its width gives the scale.
        """
        height, width = crop.shape[:2]
        if width < 40 or not .45*width <= height <= .95*width:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        blue = cv2.inRange(hsv, self.blue_lower, self.blue_upper) > 0
        level, _ = cv2.threshold(hsv[:, :, 2], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        white = (hsv[:, :, 2] > level) & (hsv[:, :, 1] < self.arrow_s_max) & ~blue
        lo, hi = round(.13*width), round(.87*width)
        centres, rows = [], range(round(height-.42*width), round(height-.24*width))
        for row in rows:
            line = white[row, lo:hi]
            ends = np.flatnonzero(np.diff(np.pad(line.astype(np.int8), 1))).reshape(-1, 2)
            ends = [(a, b) for a, b in ends if b-a > .03*width]
            if len(ends) != 1 or np.count_nonzero(blue[row, lo:hi]) < .55*(hi-lo):
                continue
            a, b = ends[0]
            if .06*width <= b-a <= .22*width:
                centres.append((lo+(a+b)/2)/width)
        # Under the stem there must be blue again, otherwise it is not this glyph.
        foot = blue[round(height-.13*width):round(height-.09*width), lo:hi]
        if len(centres) < .8*len(rows) or np.ptp(centres) > .08 or foot.mean() < .7:
            return None
        x = float(np.median(centres))
        if .16 <= x <= .36:
            return "RIGHT"
        if .64 <= x <= .84:
            return "LEFT"
        return "STRAIGHT" if .45 <= x <= .55 else None

    @staticmethod
    def _same_track(a, b):
        x, y, w, h = a
        u, v, p, q = b
        return (abs(x+w/2-u-p/2) < .85*max(w, p) and
                abs(y+h/2-v-q/2) < .85*max(h, q) and
                .30 < (w*h)/(p*q) < 3.3)

    def preprocess_arrow_mask(self, bgr_roi):
        """Chuẩn hóa 64x64, cắt 16% viền ngoài, tách mũi tên bằng Otsu và làm mờ nhẹ."""
        roi = cv2.resize(bgr_roi, (64, 64), interpolation=cv2.INTER_AREA)
        crop = roi[10:54, 10:54]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        v_chan = hsv[:, :, 2]
        _, v_mask = cv2.threshold(v_chan, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        s_mask = (hsv[:, :, 1] < self.arrow_s_max).astype(np.uint8) * 255
        mask = cv2.bitwise_and(v_mask, s_mask)
        return cv2.GaussianBlur(mask, (5, 5), 0)

    def _find_texture_file(self, filename):
        candidates = [
            self.pictures_dir / filename,
            self.pictures_dir / "textures" / filename,
        ]
        for path in candidates:
            if path.is_file():
                return str(path)
        return None

    def _load_templates_from_disk(self):
        for label, fname in self.TEMPLATE_FILES:
            path = self._find_texture_file(fname)
            if path is not None:
                img = cv2.imread(path)
                if img is not None:
                    self.custom_templates[label] = self.preprocess_arrow_mask(img)
                    self.loaded_sources[label] = os.path.basename(path)

        if "RIGHT" not in self.custom_templates and "LEFT" in self.custom_templates:
            self.custom_templates["RIGHT"] = cv2.flip(self.custom_templates["LEFT"], 1)
            self.loaded_sources["RIGHT"] = f"flip({self.loaded_sources['LEFT']})"
        if "LEFT" not in self.custom_templates and "RIGHT" in self.custom_templates:
            self.custom_templates["LEFT"] = cv2.flip(self.custom_templates["RIGHT"], 1)
            self.loaded_sources["LEFT"] = f"flip({self.loaded_sources['RIGHT']})"

        self.templates = {**self.fallback_templates, **self.custom_templates}

    @staticmethod
    def _create_fallback_templates():
        def make_canvas():
            return np.zeros((44, 44), dtype=np.uint8)

        arrow_left = make_canvas()
        cv2.line(arrow_left, (26, 14), (26, 38), 255, 5)
        cv2.line(arrow_left, (8, 14), (26, 14), 255, 5)
        cv2.line(arrow_left, (15, 8), (8, 14), 255, 5)
        cv2.line(arrow_left, (15, 20), (8, 14), 255, 5)

        arrow_right = make_canvas()
        cv2.line(arrow_right, (18, 14), (18, 38), 255, 5)
        cv2.line(arrow_right, (36, 14), (18, 14), 255, 5)
        cv2.line(arrow_right, (29, 8), (36, 14), 255, 5)
        cv2.line(arrow_right, (29, 20), (36, 14), 255, 5)

        arrow_straight = make_canvas()
        cv2.line(arrow_straight, (22, 8), (22, 38), 255, 5)
        cv2.line(arrow_straight, (15, 16), (22, 8), 255, 5)
        cv2.line(arrow_straight, (29, 16), (22, 8), 255, 5)

        return {
            "LEFT": cv2.GaussianBlur(arrow_left, (5, 5), 0),
            "RIGHT": cv2.GaussianBlur(arrow_right, (5, 5), 0),
            "STRAIGHT": cv2.GaussianBlur(arrow_straight, (5, 5), 0),
        }

    def set_template_image(self, label, bgr_img, source_name="upload"):
        if bgr_img is None or bgr_img.size == 0:
            return
        self.custom_templates[label] = self.preprocess_arrow_mask(bgr_img)
        self.loaded_sources[label] = source_name
        self.templates = {**self.fallback_templates, **self.custom_templates}
        self._refresh_shapes()
        self.vote_buf.clear()

    def get_source_summary(self):
        return " | ".join(
            f"{lbl}: {self.loaded_sources.get(lbl, 'mẫu vẽ dự phòng')}"
            for lbl in ("STRAIGHT", "LEFT", "RIGHT")
        )

    def update(self, frame_bgr, dt, hold=False):
        self.last_bbox = None
        self.last_label = None
        self.last_score = 0.0
        self.debug_candidates = []
        self.last_reason = "SEARCH"
        self.last_margin = 0.0
        self.last_edge = False
        self.last_partial = False
        # The camera clamps dt for the FSM. Also check real time for long gaps.
        now = time.monotonic()
        self._vote_clock += max(now - self._last_update, dt)
        self._last_update = now

        if self.block_left > 0.0:
            self.block_left = max(0.0, self.block_left - dt)
            if self.block_left == 0.0:
                self.blocked_label = None

        if self.cooldown_left > 0.0:
            self.last_reason = "COOLDOWN"
            self.cooldown_left = max(0.0, self.cooldown_left - dt)
            return self.locked_sign

        if self.locked_sign is not None:
            self.lock_age = 0.0 if hold else self.lock_age + dt
            if self.lock_age > LOCK_TIMEOUT_SEC:
                self.vote_buf.clear()
                self.locked_sign = None
                self.lock_age = 0.0

        h, w = frame_bgr.shape[:2]
        self._input_shape=(h,w)
        roi_top = frame_bgr[0 : int(h * 0.76), :]
        hsv = cv2.cvtColor(roi_top, cv2.COLOR_BGR2HSV)
        blue_mask = cv2.inRange(hsv, self.blue_lower, self.blue_upper)

        kernel = np.ones((3, 3), np.uint8)
        blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel)
        blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        self.last_arrow_mask = None
        matches = []

        self.last_reason='NO_BLUE' if not contours else 'SMALL'
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area * max(1.,w/320.):
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            box = (x, y, bw, bh)
            self.debug_candidates.append(box)
            if y <= SIGN_TOP_MARGIN and x > SIGN_BORDER_MARGIN and x+bw < w-SIGN_BORDER_MARGIN:
                label = self._stem_label(roi_top[y:y+bh, x:x+bw])
                if label and not (self.block_left > 0.0 and label == self.blocked_label):
                    # Ranked below any complete arrow in the same frame.
                    matches.append((.40, area, label, box, None, 0., True))
                    continue
            aspect = bw / float(bh)
            extent = area / float(bw * bh)
            edge = (x <= SIGN_BORDER_MARGIN or x+bw >= w-SIGN_BORDER_MARGIN
                    or y <= SIGN_TOP_MARGIN or y+bh >= len(roi_top)-1)
            if not ((.40 if edge else .55) <= aspect <= (2.05 if edge else 1.60)) or extent < self.min_extent:
                self.last_reason = "BOX"
                continue
            clipped = (x == 0, y == 0, x+bw == w, y+bh == len(roi_top))
            arrow = self._arrow(roi_top[y:y+bh, x:x+bw], clipped)
            if arrow is None and not any(clipped) and min(bw,bh)>=24:
                arrow=self._arrow(roi_top[y:y+bh,x:x+bw],clipped,repair=True)
            if arrow is None:
                self.last_reason = "INCOMPLETE"
                continue
            mask, stem = arrow
            scores = sorted(((float(cv2.matchTemplate(mask, tmpl, cv2.TM_CCOEFF_NORMED)[0, 0]), label)
                             for label, tmpl in self._shapes.items()), reverse=True)
            score, label = scores[0]
            margin = score - scores[1][0]
            if (score < max(self.match_thresh, .55 if edge else .42)
                    or margin < (.15 if edge else .10)
                    or (label == "RIGHT" and stem > .38)
                    or (label == "LEFT" and stem < .62)
                    or (label == "STRAIGHT" and abs(stem-.5) > .15)):
                self.last_reason = "UNCERTAIN"
                continue
            if self.block_left > 0.0 and label == self.blocked_label:
                self.last_reason = "BLOCKED"
                continue
            matches.append((score, area, label, box, mask, margin, edge))

        if len({m[2] for m in matches}) > 1:
            matches.clear()
            self.vote_buf.clear()
            self.last_reason = "CONFLICT"
        if matches:
            (self.last_score, _, self.last_label, self.last_bbox, self.last_arrow_mask,
             self.last_margin, self.last_edge) = max(matches, key=lambda m: m[:2])
            if self._track_box and not self._same_track(self._track_box, self.last_bbox):
                self.vote_buf.clear()
            self._track_box = self.last_bbox
            self.miss_frames = 0
            self.last_partial = self.last_arrow_mask is None
            self.last_reason = "VOTING"
        else:
            self.miss_frames += 1
            if self.miss_frames>=3:
                self._track_box=None
                self.vote_buf.clear()
        # Include misses in the five-frame window. Never combine votes from
        # distinct signs, opposite directions or a stalled camera.
        while self.vote_buf and self._vote_clock - self.vote_buf[0][0] > .35:
            self.vote_buf.popleft()
        if self.last_label and any(v and v != self.last_label for _, v in self.vote_buf):
            self.vote_buf.clear()
        self.vote_buf.append((self._vote_clock, self.last_label))
        # A stem alone is weaker evidence than a whole arrow: ask for one more vote.
        needed = SIGN_VOTE_MIN + int(self.last_partial)
        if self.last_label and sum(v == self.last_label for _, v in self.vote_buf) >= needed:
            self.locked_sign = self.last_label
            self.last_reason = "LOCKED"
            self.lock_age = 0.0
        return self.locked_sign

    def reset_with_cooldown(self, completed_turn=False):
        if self.locked_sign is not None:
            self.blocked_label = self.locked_sign
            self.block_left = min(.65,SAME_SIGN_BLOCK_SEC) if completed_turn else SAME_SIGN_BLOCK_SEC
        self.vote_buf.clear()
        self._track_box = None
        self.last_arrow_mask = None
        self.locked_sign = None
        self.cooldown_left = COOLDOWN_SEC
        self.lock_age = 0.0

    def draw_debug(self, display_bgr):
        h,w=getattr(self,'_input_shape',display_bgr.shape[:2])
        def scaled(box):
            return tuple(round(v*s) for v,s in zip(box,(display_bgr.shape[1]/w,display_bgr.shape[0]/h)*2))
        for cx, cy, cw, ch in map(scaled,self.debug_candidates):
            cv2.rectangle(display_bgr, (cx, cy), (cx + cw, cy + ch), (0, 165, 255), 1)

        if self.locked_sign:
            # Say on the picture which sign was read, also after it left the view.
            cv2.rectangle(display_bgr, (0, 0), (250, 30), (83, 117, 82), -1)
            cv2.putText(display_bgr, f"DA DOC BIEN: {self.locked_sign}", (8, 21),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        if self.last_bbox is not None and self.last_label is not None:
            bx, by, bw, bh = scaled(self.last_bbox)
            cv2.rectangle(display_bgr, (bx, by), (bx + bw, by + bh), (83, 117, 82), 2)
            cv2.putText(
                display_bgr,
                f"{self.last_label} {self.last_score:.2f}",
                (min(bx, max(0, display_bgr.shape[1]-130)), by-5 if by >= 20 else by+bh+16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (83, 117, 82),
                2,
            )
