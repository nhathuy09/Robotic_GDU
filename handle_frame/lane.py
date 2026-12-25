"""Local road geometry. Coordinates are (right, forward) in cm from the axle."""
from dataclasses import dataclass, replace
from .curves import Curve, stripe_curve, dash_curve
import math

import cv2
import numpy as np

from .perspective import SCALE, SIZE
from config import ROAD_WIDTH_CM, ROAD_WIDTH_TOL_CM


@dataclass
class Track:
    coeff: np.ndarray
    points: np.ndarray
    score: float
    curve: Curve | None = None

    def x(self, s):
        a, b, c = self.coeff
        return a*s*s + b*s + c

    def slope(self, s):
        return 2*self.coeff[0]*s + self.coeff[1]

    def bend(self, s):
        return 2*self.coeff[0] / (1+self.slope(s)**2)**1.5


def fit(points):
    """Fit only when the observed span supports the polynomial degree."""
    pts = np.array(points, dtype=float)
    if len(pts) < 2 or np.ptp(pts[:, 1]) < 4:
        return None
    for _ in range(2):
        x, s = pts.T
        degree = 2 if len(pts) >= 4 and np.ptp(s) >= 15 else 1
        coeff = np.pad(np.polyfit(s, x, degree), (2-degree, 0))
        residual = np.abs(np.polyval(coeff, s)-x)
        if max(residual) <= 1.6:
            score = min(1., .2 + np.ptp(s)/55 + len(pts)*.055)
            return Track(coeff, pts, float(score/(1+.3*residual.mean())))
        pts = pts[residual < 1.6]
        if len(pts) < 3:
            break
    return None


def segment(bev, valid, wide):
    # A sign stands above the ground plane. Exclude its face and backing.
    blue = cv2.inRange(cv2.cvtColor(bev, cv2.COLOR_BGR2HSV), (95,75,35), (135,255,255))
    if cv2.countNonZero(blue) > 80:
        valid = valid.copy()
        for part in cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            u,v,w,h = cv2.boundingRect(part)
            if w*h > 95 and cv2.contourArea(part) > .24*w*h:
                valid[:v+2*h+6, max(0,u-w//3):u+w+w//3+1] = False
    gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)
    # Local contrast recovers faded tape on bright tiles.
    contrast = cv2.subtract(cv2.blur(gray, (29, 29)), gray)
    mask = valid & (((gray < 128) & (contrast > 15)) |
                    ((gray < 213) & (contrast > (29 if wide else 37))))
    # Avoid treating the backing of a sign and furniture as black tape.
    mask &= (cv2.absdiff(bev[:,:,0],bev[:,:,2]) < 53)
    return cv2.morphologyEx(mask.astype('uint8')*255, cv2.MORPH_OPEN,
                            np.ones((3, 3), np.uint8))


def long_dash(center, width, length, theta, area, valid):
    """Centre dashes on this mat are 8-10 cm long but narrower than border tape."""
    if not (35 < length <= 60 and 3 <= width <= 14 and area/length <= 12):
        return False
    # A border half outside the view looks equally thin. Need floor on both sides.
    reach = width/2+5
    for side in (-1, 1):
        u = round(center[0]-side*reach*math.sin(theta))
        v = round(center[1]+side*reach*math.cos(theta))
        if not (0 <= u < SIZE and 0 <= v < SIZE and (valid is None or valid[v, u])):
            return False
    return True


def features(mask, offset, wide, contours=None, valid=None):
    solid = np.zeros_like(mask)
    dashes, cross = [], []
    if contours is None:
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < (13 if wide else 26):
            continue
        (u, v), dims, angle = cv2.minAreaRect(contour)
        width, length = sorted(dims)
        theta = math.radians(angle + (90 if dims[0] < dims[1] else 0))
        if long_dash((u, v), width, length, theta, area, valid):
            # Three samples keep the heading and bridge the 8-10 cm gaps.
            for k in (-.4, 0., .4):
                x = (u+k*length*math.cos(theta)-160)/SCALE
                s = offset+(SIZE-v-k*length*math.sin(theta))/SCALE
                if abs(math.sin(theta)) > .57:
                    dashes.append((x, s))
                if abs(math.cos(theta)) > .72:
                    cross.append((s, x))
        elif length > 35:
            cv2.drawContours(solid, [contour], -1, 255, -1)
        elif (3 <= width <= 15 and 7 <= length <= 32 and
              1.17 <= length/width <= 6 and area >= .48*width*length):
            x, s = (u-160)/SCALE, offset+(SIZE-v)/SCALE
            if abs(math.sin(theta)) > .57:
                dashes.append((x, s))
            if abs(math.cos(theta)) > .72:
                cross.append((s, x))
    return solid, dashes, cross


def slices(mask, offset, wide, step=15):
    """Horizontal slices, one centre per narrow run, no global histogram peak."""
    rows = np.arange(310, 0 if wide else 25, -step)
    total = np.cumsum(mask > 0, axis=0, dtype=np.int32)
    # One padded column on each side closes runs that touch the image border.
    hits = np.zeros((len(rows), mask.shape[1]+2), np.int8)
    hits[:, 1:-1] = total[rows+7]-total[rows-8] >= 6
    index, ends = np.nonzero(np.diff(hits, axis=1))
    points = []
    for row, lo, hi in zip(rows[index[::2]].tolist(), ends[::2].tolist(), ends[1::2].tolist()):
        if 3 <= hi-lo <= 20 and (wide or 5 < lo < 310):
            points.append(((lo+hi-1-320)/10, offset+(SIZE-row)/SCALE))
    return points


def windows(points, gap, width, minimum):
    """Slide along the local tangent, bridging empty bands between dashes."""
    rest = sorted(points, key=lambda p: p[1])
    tracks = []
    while len(rest) >= minimum:
        path = [rest.pop(0)]
        slope = 0.
        while rest:
            x, s = path[-1]
            best, cost = None, float('inf')
            for i, (u, t) in enumerate(rest):
                ds = t-s
                if ds > gap:
                    break
                if ds < 1.9:
                    continue
                err = abs(u-x-slope*ds)
                radius = width + ds*(.54 if len(path)==1 else .22)
                if err <= radius and err+.25*ds < cost:
                    best, cost = i, err+.25*ds
            if best is None:
                break
            u, t = rest.pop(best)
            slope = (u-x)/(t-s)
            path.append((u, t))
        if len(path) >= minimum:
            tr = fit(path)
            if tr is not None:
                tracks.append(tr)
    return tracks


@dataclass
class Branch:
    distance: float
    points: np.ndarray  # outgoing dash centres in (right, forward) cm
    edges: list
    route: np.ndarray   # continuous path through the bend


def join_corner(incoming, outgoing, x, s, side, reach):
    """A quadratic Bézier joins the measured tangents, including vertical exits."""
    start = max(s-6., incoming.points[0, 1])
    end = x + side*min(6., reach*.65)
    a = np.array([incoming.x(start), start])
    b = np.array([end, outgoing.x(end)])
    # Intersect the two tangents so the join is smooth at both ends.
    u, v = incoming.slope(start), outgoing.slope(end)
    det = 1.-u*v
    control = np.array([x, s])
    if abs(det) > .25:
        t = (b[1]-a[1]-v*(b[0]-a[0])) / det
        candidate = a + t*np.array([u, 1.])
        if t > 0 and side*(b[0]-candidate[0]) > 0 and np.linalg.norm(candidate-control)<4:
            control = candidate
    w = np.linspace(0., 1., 10)[:, None]
    bend = (1-w)**2*a + 2*(1-w)*w*control + w*w*b
    tail = np.linspace(end, x+side*reach, 10)[1:]
    return np.vstack((bend, np.column_stack((tail, outgoing.x(tail)))))


def branches(center, cross, solid, offset):
    """Track exits along x instead of forcing the incoming x(s) fit through 90°."""
    if center is None or len(cross) < 2:
        return {}
    rows = windows(cross, 16, 2., 2)
    if not rows:
        return {}
    # After transposition a strip at column u measures forward distance.
    sideways = [(offset+32-v, 32-u) for v,u in slices(solid.T, 0, True, step=10)]
    borders = windows(sideways, 5., 1.45, 3)
    found = {}
    for tr in rows:
        s = float(np.median(tr.points[:, 0]))
        for _ in range(3):
            x = center.x(s)
            s = tr.x(x)
        if not offset < s < offset+58 or abs(x)>25 or abs(tr.slope(x))>.85:
            continue
        if not center.points[0,1]-6 <= s <= center.points[-1,1]+16:
            continue
        if abs(center.x(s)-x)>1.5 or abs(center.slope(s)*tr.slope(x)-1)<.25:
            continue
        for side, label in ((-1, 'LEFT'), (1, 'RIGHT')):
            progress = side*(tr.points[:,1]-x)
            local = tr.points[progress >= -3.]
            reach = float(max(progress))
            if len(local)<2 or reach < 7 or min(abs(local[:,1]-x)) > 14:
                continue
            matched = {}
            for edge in borders:
                # Compare over actual shared support, not a fixed column.
                along = side*(edge.points[:,1]-x)
                pts = edge.points[(along >= -1.) & (along <= reach+6.)]
                if len(pts)<3:
                    continue
                gaps = pts[:,0]-tr.x(pts[:,1])
                gap = float(np.median(gaps))
                mid = float(np.mean(pts[:,1]))
                if not (6 < abs(gap) < 24 and np.ptp(gaps)<5 and
                        abs(edge.slope(mid)-tr.slope(mid)) < .48):
                    continue
                key = side*gap > 0  # outside of right turn is left boundary
                if key not in matched or len(pts)>len(matched[key]):
                    matched[key] = edge.points[(along >= -20.) & (along <= reach+8.), ::-1]
            if not matched:
                continue
            route = join_corner(center, tr, x, s, side, reach)
            candidate = Branch(float(s), local[:,::-1], list(matched.items()), route)
            if label not in found or len(local)>len(found[label].points):
                found[label] = candidate
    if not found:
        return {}
    first = min(branch.distance for branch in found.values())
    return {key:b for key,b in found.items() if b.distance-first < 6}


def road_gap(left, right, s):
    """Width across the road, not along the image row, so a tilted car reads the same."""
    slope = (left.slope(s)+right.slope(s))/2
    return (right.x(s)-left.x(s))/math.sqrt(1+slope*slope)


def beside(edge, side, half):
    """Centreline parallel to one border. side=+1 when the border is on the left."""
    slope = edge.slope(edge.points[:, 1])
    norm = np.sqrt(1+slope*slope)
    points = edge.points + side*half*np.column_stack((1/norm, -slope/norm))
    return fit(points)


def border_corner(solid, valid, center, width, offset):
    """Find a corner from the border tape alone: a line closing the road ahead.

    Each side must be seen as open or closed. An unseen side returns None, so a
    T-junction is never mistaken for a single bend.
    """
    if center is None:
        return None
    sideways = [(offset+32-v, 32-u) for v, u in slices(solid.T, 0, True, step=10)]
    last = float(center.points[-1, 1])
    lines = windows(sideways, 5., 1.45, 5)
    for line in sorted(lines, key=lambda t: float(np.median(t.points[:, 0]))):
        far = float(np.median(line.points[:, 0]))
        for _ in range(3):
            anchor = min(far, last)
            lean = float(center.slope(anchor))
            x = float(center.x(anchor)+lean*(far-anchor))
            far = float(line.x(x))
        slope = float(line.slope(x))
        lo, hi = line.points[:, 1].min(), line.points[:, 1].max()
        # A bent centre stripe reaches 12 cm sideways. The border runs far longer.
        if (hi-lo < 16 or abs(x) > 20 or abs(lean) > .7 or abs(slope+lean) > .35
                or not lo-2 <= x <= hi+2 or not offset < far < offset+64):
            continue
        norm = math.sqrt(1+lean*lean)
        ahead = np.array([lean, 1.])/norm
        right = np.array([1., -lean])/norm
        middle = np.array([x, far]) - ahead*width/2
        paths = []
        for side, label in ((-1, 'LEFT'), (1, 'RIGHT')):
            # Is there border tape across the side opening? Skip its middle, where
            # the centre dashes of the outgoing road lie.
            seen = blocked = 0
            for step in (-7., -5., -3.5, 3.5, 5.):
                row = [middle+ahead*step+right*side*(width/2+d) for d in np.arange(-5., 5.1, .5)]
                px = [(round(SIZE/2+SCALE*p[0]), round(SIZE-SCALE*(p[1]-offset))) for p in row]
                px = [(u, v) for u, v in px if 0 <= u < SIZE and 0 <= v < SIZE and valid[v, u]]
                if len(px) >= 16:
                    seen += 1
                    blocked += any(solid[v, u] for u, v in px)
            if seen < 4:
                return None
            reach = side*((hi if side > 0 else lo)-x)
            if blocked <= 1 and reach > width/2+3:
                paths.append(label)
            elif blocked < 3:
                return None
        if paths and middle[1] > offset-5:
            return dict(distance=round(float(middle[1]), 2), paths=paths, routes={})
    return None


def recovery_hint(dots, cross, near):
    """Direction only. Oblique marks cannot by themselves start a turn."""
    points = list(set(dots + [(x,s) for s,x in cross]))
    if not 2 <= len(points) <= 24:
        return None
    best = None
    for x,s in points:
        if s > near+13:
            continue
        for u,t in points:
            if t-s < 2 or not 4 <= math.hypot(u-x,t-s) <= 15:
                continue
            aim = x+.45*(u-x)
            if abs(aim)<2.5:
                continue
            rank = s+.4*abs(aim)
            if best is None or rank<best[0]:
                best = rank, (1 if aim>0 else -1)
    return best[1] if best else None


class Lane:
    def __init__(self, view):
        self.offset = view.axle_offset_cm
        self.valid = cv2.erode(view.valid.astype('uint8'), np.ones((5, 5), np.uint8)).astype(bool)
        self.previous = None
        self.curve_at, self.curve_anchor = -100., None
        self.width = ROAD_WIDTH_CM
        self.seen = -100.

    def analyze(self, bev, now, wide=False, choice=None):
        mask = segment(bev, self.valid, wide)
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        solid, dots, cross = features(mask, self.offset, wide, contours, self.valid)
        near = self.offset+10
        prior = self.previous if now-self.seen < .45 else None
        anchor = prior.x(near) if prior else 0.
        margin = 3 if wide else 1.8
        chains = windows(dots, 16 if wide else 13, margin, 2)
        chains = [t for t in chains if t.points[0,1] < near+15
                  and abs(t.x(near)) < 23 and abs(t.slope(near)) < 1.6]
        dash = max(chains, key=lambda t: t.score-.025*abs(t.x(near)-anchor), default=None)
        borders = windows(slices(solid, self.offset, wide), 7, margin, 4)
        # A single strip that cuts across the camera may be the only cue
        # during the pivot. It supplies heading, never a fabricated centre.
        heading = None
        guide = None
        if wide and not dash:
            for edge in borders:
                x0,s0 = edge.points[0]
                x1,s1 = edge.points[-1]
                if s0 > near+6 or s1-s0 < 14 or abs(x0) > 19:
                    continue
                slope = (x1-x0)/(s1-s0)
                if not .24 <= abs(slope) <= 1.7 or abs(edge.slope(s0)-slope)>.45:
                    continue
                if guide is None or len(edge.points)>len(guide.points):
                    guide = edge
                    heading = round(math.degrees(math.atan(slope)),1)
        borders = [t for t in borders if t.points[0,1] < near+15 and abs(t.slope(near)) < 1.5]
        ref = dash.x(near) if dash else anchor
        left = right = None
        for sign in (-1, 1):
            pool = [t for t in borders if 5 < sign*(t.x(near)-ref) < 29
                    and (not dash or abs(t.slope(near)-dash.slope(near)) < .65)]
            selected = max(pool, key=lambda t: t.score-.02*abs(abs(t.x(near)-ref)
                           -self.width/2), default=None)
            if sign < 0:
                left = selected
            else:
                right = selected
        pair = None
        if left and right:
            gap = road_gap(left, right, near)
            far_gap = road_gap(left, right, near+10)
            mid = (left.x(near)+right.x(near))/2
            if (abs(gap-ROAD_WIDTH_CM) < ROAD_WIDTH_TOL_CM and abs(gap-far_gap) < gap*.28
                    and (not dash or abs(mid-ref) < .2*gap)):
                self.width = .8*self.width+.2*gap
                pair = Track((left.coeff+right.coeff)/2, min((left,right),
                             key=lambda t:t.points[-1,1]).points, min(left.score,right.score)*.82)
        # One isolated dash gives a weaker heading than two long borders.
        center = pair if pair and (not dash or pair.score > dash.score) else dash
        mode = 'LOST' if center is None else 'DASH' if center is dash else 'EDGES'
        if not center:
            # The road width is known, so one border is enough. Without a recent
            # track the car must already sit near the middle to tell the sides apart.
            singles = []
            for edge, side in ((left, 1), (right, -1)):
                single = beside(edge, side, self.width/2) if edge else None
                if single is None:
                    continue
                shift = abs(single.x(near)-anchor)
                if shift < (5 if prior else 8) and (prior or abs(single.slope(near)) < .45):
                    single.score = min(.55, .6*edge.score)
                    singles.append((shift, single))
            if singles:
                center, mode = min(singles, key=lambda v: v[0])[1], 'EDGE'
        if center and prior and abs(center.x(near)-anchor) > 8 and center.score < .65:
            center, mode = None, 'LOST'
        if center:
            if prior and abs(center.x(near)-anchor) < 4:
                center.coeff = .72*center.coeff+.28*prior.coeff
            self.previous, self.seen = center, now
        exits = branches(center or prior, cross, solid, self.offset)
        junction = None
        if exits:
            distance = min(b.distance for b in exits.values())
            labels = sorted(exits)
            if center and center.points[-1,1] > distance+8 and mode != 'EDGE':
                labels.append('STRAIGHT')
            junction = dict(distance=round(distance,2), paths=labels,
                            routes={k:b.route.round(2).tolist() for k,b in exits.items()})
        else:
            junction = border_corner(solid, self.valid, center or prior, self.width, self.offset)
        # Never replace an intersection with multiple choices or a conflicting sign.
        recent = self.curve_anchor if now-self.curve_at < .45 else None
        curve = stripe_curve(contours, self.offset, dots, cross, recent)
        if curve and dash and dash.points[-1,1] > curve.start+8 and not junction:
            curve = None
        if not junction and not curve:
            curve = dash_curve(dash, dots, cross)
        curve_info = None
        if curve:
            label = 'RIGHT' if curve.side > 0 else 'LEFT'
            if (choice and choice != label) or (junction and junction['paths'] != [label]):
                curve = None
        if curve:
            if curve.anchor:
                self.curve_anchor, self.curve_at = curve.anchor, now
            # Preserve the longitudinal track for the next frame. Only the
            # controller and overlay use the parametric continuation.
            if center is None or mode == 'EDGE':
                first = curve.points[0]
                start_idx = int(np.argmin(abs(curve.points[:,1]-curve.start)))
                last = curve.points[min(len(curve.points)-1,start_idx+4)]
                entry = fit([first,last])
                if entry and abs(entry.slope(curve.start))<1.5:
                    center,mode = entry,'CURVE'
            if center:
                center = replace(center,curve=curve)
            curve_info = dict(direction=label, start=round(curve.start,2),
                              angle=round(curve.angle,1), tight=curve.corner is not None)
            if curve.corner and not junction:
                junction = dict(distance=round(curve.corner,2), paths=[label], routes={})
        debug = bev.copy()
        for t, color in ((left,(255,160,35)), (right,(60,225,60)), (dash,(0,215,255))):
            if t:
                for x,s in t.points:
                    u,v = self.pixel(x,s)
                    cv2.rectangle(debug,(u-10,v-7),(u+10,v+7),color,1)
        selected = choice or (labels[0] if exits and len(labels)==1 else None)
        if curve:
            pts = [self.pixel(*p) for p in curve.route]
            cv2.polylines(debug,[np.int32(pts)],False,(70,235,255),2)
            for i in range(0,len(pts)-1,9):
                u,v = pts[i]
                dx,dy = pts[i+1][0]-u,pts[i+1][1]-v
                angle = math.degrees(math.atan2(dy,dx))
                box = cv2.boxPoints(((u,v),(10,14),angle))
                cv2.polylines(debug,[np.int32(box)],True,(0,165,255),1)
        elif center:
            end = exits[selected].route[0,1] if selected in exits else center.points[-1,1]+2
            samples = np.arange(max(near-7,center.points[0,1]-4),end)
            pts = [self.pixel(center.x(s),s) for s in samples]
            if selected in exits:
                pts.append(self.pixel(*exits[selected].route[0]))
            if len(pts)>1:
                cv2.polylines(debug,[np.int32(pts)],False,(70,235,255),2)
        for label, branch in exits.items():
            color = (70,235,255) if label == selected else (255,190,120)
            for is_left, edge in branch.edges:
                for x,s in edge:
                    u,v = self.pixel(x,s)
                    cv2.rectangle(debug,(u-5,v-7),(u+5,v+7),
                                  (255,160,35) if is_left else (60,225,60),1)
            for x,s in branch.points:
                u,v = self.pixel(x,s)
                cv2.rectangle(debug,(u-9,v-6),(u+9,v+6),color,1)
            pts = [self.pixel(*p) for p in branch.route]
            cv2.polylines(debug,[np.int32(pts)],False,color,2)
        if not center and guide:
            pts = [self.pixel(x,s) for x,s in guide.points]
            cv2.arrowedLine(debug,pts[0],pts[-1],(240,190,45),2,tipLength=.14)
        hint = recovery_hint(dots,cross,near) if center is None else None
        return center, dict(source=mode, curve=curve_info, linked=len(dash.points) if dash else 0,
                            exit_dashes={k:len(b.points) for k,b in exits.items()},
                            left=bool(left), right=bool(right), junction=junction,
                            edge_heading=heading if center is None else None,
                            hint=hint, confidence=round(center.score,2) if center else 0.), debug

    def pixel(self, x, s):
        return round(160+SCALE*x), round(SIZE-SCALE*(s-self.offset))
