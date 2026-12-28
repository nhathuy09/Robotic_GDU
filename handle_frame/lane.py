"""Local road geometry. Coordinates are (right, forward) in cm from the axle."""
from dataclasses import dataclass, replace
from .corridor import beside, bends_of, border_tape, extend_arc, find, heading_of, road_surface, shift, crosses, side_road, way_out, turn_off, Corridor, Memory, STEP, WIDTHS
from .curves import Curve, stripe_curve, dash_curve
import math

import cv2
import numpy as np

from .perspective import SCALE, SIZE
from config import ROAD_WIDTH_CM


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


def hide_signs(bev, valid):
    """A sign stands above the ground plane: its face and backing hide the floor."""
    blue = cv2.inRange(cv2.cvtColor(bev, cv2.COLOR_BGR2HSV), (95,75,35), (135,255,255))
    if cv2.countNonZero(blue) > 80:
        valid = valid.copy()
        for part in cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            u,v,w,h = cv2.boundingRect(part)
            if w*h > 95 and cv2.contourArea(part) > .24*w*h:
                valid[:v+2*h+6, max(0,u-w//3):u+w+w//3+1] = False
    return valid


def segment(bev, valid, wide):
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


def crossing(solid, valid, center, width, offset):
    """Find a junction from the near corners, also when no line closes the road.

    The border on an open side turns 90 degrees outward half a road before the
    junction centre and starts again half a road after it. All three exits must then be seen as open or closed.
    """
    if center is None:
        return None
    sideways = [(offset+32-v, 32-u) for v, u in slices(solid.T, 0, True, step=10)]
    first, last = center.points[0, 1], center.points[-1, 1]
    found = []
    for line in windows(sideways, 5., 1.45, 3):
        s = float(np.median(line.points[:, 0]))
        anchor = min(max(s, first), last)
        lean = float(center.slope(anchor))
        x = float(center.x(anchor)+lean*(s-anchor))
        lo, hi = line.points[:, 1].min()-x, line.points[:, 1].max()-x
        # Lies wholly on one side, starts at the border and runs outward.
        inner, outer = (lo, hi) if lo+hi > 0 else (-hi, -lo)
        if (not width/2-6 < inner < width/2+7 or outer-inner < 5 or abs(lean) > .7
                or abs(line.slope(float(np.median(line.points[:, 1])))+lean) > .35):
            continue
        norm = math.sqrt(1+lean*lean)
        ahead, right = np.array([lean, 1.])/norm, np.array([1., -lean])/norm
        p = line.points[int(np.argmin(abs(line.points[:, 1]-x)))][::-1]
        # Near corners lie half a road before the centre, far corners half a road after.
        # A wrong guess lands between two closed borders and is rejected below.
        for shift in (width/2, -width/2):
            along = float((p-[x, s]) @ ahead) + shift
            found.append((s+shift, np.array([x, s])+ahead*along, ahead, right))
    for _, middle, ahead, right in sorted(found, key=lambda v: v[0]):
        if not offset < middle[1] < offset+52:
            continue
        paths, unknown = [], False
        for label, out, across in (('LEFT', -right, ahead), ('RIGHT', right, ahead),
                                   ('STRAIGHT', ahead, right)):
            seen = blocked = 0
            for step in (-7., -5., -3.5, 3.5, 5.):
                row = [middle+across*step+out*(width/2+d) for d in np.arange(-5., 5.1, .5)]
                px = [(round(SIZE/2+SCALE*p[0]), round(SIZE-SCALE*(p[1]-offset))) for p in row]
                px = [(u, v) for u, v in px if 0 <= u < SIZE and 0 <= v < SIZE and valid[v, u]]
                if len(px) >= 16:
                    seen += 1
                    blocked += any(solid[v, u] for u, v in px)
            if seen < 4 or blocked == 2:
                unknown = True
            elif blocked <= 1:
                paths.append(label)
        if not unknown and paths and paths != ['STRAIGHT']:
            return dict(distance=round(float(middle[1]), 2), paths=paths, routes={})
    return None


def square_heading(bev, mask):
    """Car yaw against the nearest road axis, degrees in (-45, 45], or None.

    Roads on the mat meet at right angles, so four times the edge angle is the
    same for every tape. Unlike integrated optical flow this does not drift.
    """
    gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)
    gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    gy = -cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    near_tape = cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0
    z = (gx+1j*gy)[near_tape]
    power = np.abs(z)
    z, power = z[power > 480], power[power > 480]
    if len(z) < 250:
        return None
    total = np.sum((z/power)**4)
    if abs(total) < .45*len(z):
        return None
    return round(math.degrees(np.angle(total))/4, 1)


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
        self.plan, self.plan_side, self.walked, self.unseen = None, 0, -100., 0.
        self.lead = np.zeros((0, 2))    # its first part, too close for the camera
        self.arc = False    # on the arc planned into a side road, until its borders show
        self.arc_turn = 0.  # radians turned towards the sign while holding it
        self.bent = 0.      # radians turned to the right since the road was last straight
        self.turn_in = None  # cm until the planned turn off begins
        self.last_side = 0  # way of the last side road taken
        self.turned = None  # sign obeyed by a planned arc that has just ended
        self.memory = Memory(self.offset)
        self.pivoting = False   # the car is turning on the spot at a square corner
        self.approach = False   # it is heading for one: that turn is already planned
        self.measured = False  # width comes from the borders, not from config

    def follow_road(self, now, choice, moved):
        """Centreline between the two borders as a Track, with the raw corridor."""
        side = {'LEFT': -1, 'RIGHT': 1}.get(choice, 0)
        self.turned = self.turn_in = None
        if now-self.walked > .45 or moved is None or self.pivoting:
            self.plan = None    # too old, or no telling where it lies now
            self.lead = np.zeros((0, 2))
            self.arc = False
        prior = None
        if self.plan is not None:
            if moved:
                self.plan, self.lead = shift(self.plan, moved), shift(self.lead, moved)
                self.unseen += max(0., moved[0])
            # Start where the last centreline passes just in front of the car.
            # A planned arc ends sideways, so there count the distance, not only forward.
            far = np.hypot(*self.plan.T) if self.arc else self.plan[:, 1]
            ahead = np.flatnonzero(far >= self.offset+7)
            cut = max(0, ahead[0]-1) if len(ahead) else 0
            # The wheels still have to drive the part that the camera no longer needs.
            self.lead = np.vstack((self.lead, self.plan[:cut]))
            self.lead = self.lead[self.lead[:, 1] > 0]
            self.plan = self.plan[cut:] if len(ahead) else None
        if self.plan is not None and len(self.plan) >= 4:
            heading = heading_of(self.plan[:4])
            prior = float(self.plan[0, 0]), float(self.plan[0, 1]), max(-1.2, min(1.2, heading))
        turning = (moved is not None and side and self.plan_side == side and prior is not None
                   and self.unseen < (130 if self.arc else 95) and len(self.plan) >= 7)
        if turning and self.arc and self.arc_turn < .6:
            road = None     # the borders in view still belong to the road being left
        else:
            road = find(self.memory, self.width, side, prior, not turning, self.measured,
                        choice == 'STRAIGHT', bends_of(self.plan) if turning and self.arc else None)
            if road and self.measured and moved is not None and (
                    prior is None and self.beyond(road)
                    or road.both >= 4 and abs(road.width-self.width) > .1*self.width):
                # Not the road the car is on: it lies elsewhere or its width jumped.
                road = None
        if (not side and prior is not None and self.measured and choice is None
                and road is not None and road.blocked):
            # No sign, and a line closes the way ahead: take the only road left.
            road = way_out(self.memory, prior, self.width, self.last_side) or road

        def beside_plan(road):
            # Halfway round a bend a new road has to begin beside the plan or right
            # before the car: another one often runs straight on there.
            return (side*self.bent < .3 or abs(road.points[0, 0]) < .15*self.width or
                    np.hypot(*(self.plan-road.points[0]).T).min() < .15*self.width)

        if road is None and turning and not self.arc:
            # The old plan fits no border any more. Trust a road that is plainly in view.
            ahead = find(self.memory, self.width, side, None, True, self.measured)
            if ahead and beside_plan(ahead) and not self.beyond(ahead):
                if (ahead.hits >= 12 and not ahead.blocked
                        and abs(heading_of(ahead.points[:5])) < .7):
                    road, turning = ahead, False
                elif self.unseen > 6 and ahead.hits >= 8 and not ahead.blocked:
                    road = ahead    # the planned bend leads nowhere
        if self.arc and moved:
            self.arc_turn += side*math.radians(moved[1])
        if moved:
            self.bent += math.radians(moved[1])
        else:
            self.bent = 0.
        if (road and road.hits >= 12 and abs(road.angle) < 10 and not road.cut
                and abs(heading_of(road.points[:9])) < .14):
            self.bent = 0.
        fresh = (self.arc and side*self.bent > 1. and road is not None and road.both >= 6
                 and not road.cut)   # both borders of the new road
        if self.arc and not fresh and side*self.bent > .9:
            # Nearly round: the new road should lie ahead, so measure it from scratch.
            ahead = find(self.memory, self.width, 0, None)
            if (ahead and ahead.both >= 7 and not ahead.blocked
                    and abs(ahead.width-self.width) < .15*self.width):
                road, fresh = ahead, True
        if turning and not fresh:
            # Keep the planned bend when the camera now shows only the other road.
            bend = side*(heading_of(self.plan[-4:])-heading_of(self.plan[:4]))
            got = side*(heading_of(road.points[-4:])-heading_of(self.plan[:4])) if road else -9.
            other = bend > .3 and got < bend-.3
            if road and road.hits >= 8 and not self.arc and crosses(self.memory, self.plan):
                other = False   # that plan cannot be right
            if road and road.cut and road.hits < 8 and bend > .3 and side*self.bent < .3:
                other = True    # a scrap of border round the inner corner
            if road is None or (other and (self.arc or road.both < 6)) or (
                    self.arc and (road.cut or road.hits < 8 or self.arc_turn+bend < 1.2)):
                road = Corridor(self.plan, side*math.degrees(bend), 0, 6, self.width, True, False)
                if self.arc and bend < .3 and self.arc_turn < 2.4:
                    # Not on the new road yet: turn on until its borders show.
                    road.points = extend_arc(self.plan, side, .7)
                    road.angle = math.degrees(.7)
                return self.as_track(road, now, side, fresh=False)
        search = (side and not self.arc and not self.pivoting and not self.approach
                  and self.measured and prior is not None and abs(self.bent) < .3)

        def no_bend(road):
            return road is None or (-20 if road.both >= 8 else -60) < side*road.angle < 20
        if search and no_bend(road):
            true = beside(self.memory, prior[:2], prior[2], self.width, side)
            if true and (abs(true[0]-prior[0]) > 1.5 or abs(true[2]-prior[2]) > .04):
                # The plan has drifted off the middle: walk again from where the road is.
                again = find(self.memory, self.width, side, true, not turning, self.measured)
                if again and not again.cut and not again.blocked:
                    road, prior = again, true
        if search and no_bend(road):
            # Nothing bends the way of the sign: look for the side road it means.
            middle = side_road(self.memory, prior[:2], prior[2], self.width, side)
            if middle is not None:
                line, begin = turn_off(prior[:2], prior[2], middle, self.width, side)
                self.turn_in = begin+math.hypot(*prior[:2])
                if begin < 10:      # the wheels are steered this far ahead
                    self.arc, self.arc_turn = True, 0.
                    road = Corridor(line, side*90., 0, 8, self.width, True, False)
                    return self.as_track(road, now, side)
        if (not side and moved is not None and road and road.fork and prior is not None
                and self.plan_side == 0 and self.unseen < 75 and len(self.plan) >= 7):
            # Straight on across a fork: hold the line planned before it opened.
            line = heading_of(self.plan[:9])
            drift = abs(heading_of(road.points[-6:])-line)
            straight = abs(heading_of(self.plan[-6:])-line) < .12
            if straight and drift > .16 and road.both < 6:
                far = self.plan[0]+np.arange(0., 60., STEP)[:, None]*[math.sin(line), math.cos(line)]
                way = None
                if choice is None and crosses(self.memory, far[:25]):
                    way = way_out(self.memory, prior, self.width, self.last_side)
                if way is None:
                    road = Corridor(far, 0., 0, 8, self.width, True, False)
                    return self.as_track(road, now, side, fresh=False)
                road = way
        if road is None and moved is not None and prior is not None and self.unseen < 75:
            # Borders out of sight for a moment: stay on the line planned before.
            line = heading_of(self.plan[-4:])
            more = self.plan[-1]+np.arange(1, 9)[:, None]*STEP*[math.sin(line), math.cos(line)]
            points = np.vstack((self.plan, more)) if len(self.plan) < 14 else self.plan
            road = Corridor(points, math.degrees(line-heading_of(points[:4])), 0, 6, self.width,
                            False, False)
            return self.as_track(road, now, self.plan_side, fresh=False)
        if road is None:
            return None, None
        if road.both >= 4:
            self.width = min(WIDTHS[1], max(WIDTHS[0], road.width))
            self.measured = True
        if self.arc:
            # Done once the road ahead no longer bends the way of the sign.
            rest = side*(heading_of(road.points[-4:])-heading_of(road.points[:4]))
            if fresh or not turning or rest < .3 and self.arc_turn > 1.:
                if turning:
                    self.turned, self.last_side = choice, side
                self.arc, self.arc_turn = False, 0.
        if side and road.cut and not self.arc:
            # A square junction turns the road by 90 degrees in all.
            until = math.pi/2-max(0., side*self.bent+side*heading_of(road.points[:4]))
            road.points = extend_arc(road.points, side, max(.5, until))
            road.angle = math.degrees(heading_of(road.points[-4:])-heading_of(road.points[:4]))
        return self.as_track(road, now, side)

    def beyond(self, road):
        """The car cannot stand on this road: it runs past outside its borders."""
        x, s = road.points[0]
        heading = heading_of(road.points[:4])
        return abs(x*math.cos(heading)-s*math.sin(heading)) > .45*self.width

    def as_track(self, road, now, side, fresh=True):
        points = road.points
        track = fit(points[:max(5, min(len(points), 9))])
        if track is None:
            # Nearly sideways: x(s) cannot describe it, but the route still can.
            slope = max(-1.5, min(1.5, math.tan(max(-1.2, min(1.2, heading_of(points[:4]))))))
            track = Track(np.array([0., slope, points[0, 0]-slope*points[0, 1]]), points[:5], .5)
        self.plan, self.plan_side, self.walked = points, side, now
        if fresh:
            self.unseen = 0.
        track.score = min(1., .35+.02*road.hits+.015*road.both)
        route = np.vstack((self.lead, points))
        angle = abs(road.angle)
        if self.arc:    # count the part under the car as well
            angle = max(angle, abs(math.degrees(heading_of(route[-4:])-heading_of(route[:4]))))
        track.curve = Curve(1 if road.angle > 0 else -1, float(points[0, 1]), angle, points, route)
        return track, road

    def analyze(self, bev, now, wide=False, choice=None, moved=None):
        """moved: (forward cm, right yaw deg) since the last frame, None if unknown."""
        shown = hide_signs(bev, self.valid)
        bev, floor = road_surface(bev, self.valid)
        mask = segment(bev, shown, wide)
        # Tape belongs to the road only when it touches the floor the car stands on.
        mask[cv2.dilate(floor, np.ones((35, 35), np.uint8)) == 0] = 0
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        self.memory.update(*border_tape(mask, contours, shown), moved)
        lane, road = self.follow_road(now, choice, moved)
        side = {'LEFT': -1, 'RIGHT': 1}.get(choice, 0)
        if road and (self.arc or not road.blocked and (
                moved is not None and (self.measured or not road.fork))):
            return self.on_road(bev, lane, road, now, mask)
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
        # Without borders on both sides only a real row of dashes counts as a road.
        # Single edges are never trusted here: they are often objects beside it.
        if dash and (len(dash.points) < 3 or np.ptp(dash.points[:, 1]) < 9):
            dash = None
        center, mode = (dash, 'DASH') if dash else (None, 'LOST')
        if lane:
            center, mode = lane, 'EDGES' if road.both >= 4 else 'EDGE'
        if center and not road and prior and abs(center.x(near)-anchor) > 8 and center.score < .65:
            center, mode = None, 'LOST'
        if center:
            if not road and prior and abs(center.x(near)-anchor) < 4:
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
            if junction is None:
                junction = crossing(solid, self.valid, center or prior, self.width, self.offset)
        if road and junction and self.passes(road, junction, choice):
            junction = None
        if road and junction and not road.blocked and choice not in junction['paths']:
            junction = None  # The road goes on: only a sign makes the car leave it.
        if road and junction and not road.blocked and choice == 'STRAIGHT':
            junction = None
        # Never replace an intersection with multiple choices or a conflicting sign.
        recent = self.curve_anchor if now-self.curve_at < .45 else None
        # The borders already show a bend: no need to look for a centre stripe.
        curve = None if road and not road.blocked and not junction else stripe_curve(
            contours, self.offset, dots, cross, recent)
        if road and not junction and (road.fork or not road.blocked and abs(road.angle) > 20):
            curve = None  # The borders themselves show where the road goes.
        if curve and dash and dash.points[-1,1] > curve.start+8 and not junction:
            curve = None
        if not junction and not curve and not road:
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
        if road and not curve_info and abs(road.angle) > 18:
            curve_info = dict(direction='RIGHT' if road.angle > 0 else 'LEFT',
                              start=round(float(road.points[0, 1]), 2),
                              angle=round(abs(road.angle), 1), tight=False)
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
        elif road:
            cv2.polylines(debug,[np.int32([self.pixel(*p) for p in road.points])],False,(70,235,255),2)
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
                            square=square_heading(bev, mask),
                            fork=bool(road and road.fork), width=round(self.width, 1),
                            edge_heading=heading if center is None else None,
                            hint=hint, confidence=round(center.score,2) if center else 0.), debug

    def on_road(self, bev, lane, road, now, mask):
        """Both borders lead on: no need to look for corners or centre stripes."""
        self.previous, self.seen = lane, now
        debug = bev.copy()
        half = road.width/2
        pts = road.points
        way = np.gradient(pts, axis=0)
        way /= np.maximum(np.linalg.norm(way, axis=1), .01)[:, None]
        out = np.column_stack((way[:, 1], -way[:, 0]))*half
        for line, color in ((pts, (70, 235, 255)), (pts-out, (255, 160, 35)), (pts+out, (60, 225, 60))):
            cv2.polylines(debug, [np.int32([self.pixel(*p) for p in line])], False, color, 2)
        curve = dict(direction='RIGHT' if road.angle > 0 else 'LEFT', start=round(self.bend_at(pts), 1),
                     angle=round(abs(road.angle), 1), tight=False) if abs(road.angle) > 18 else None
        return lane, dict(source='EDGES' if road.both >= 4 else 'EDGE', curve=curve, linked=0,
                          exit_dashes={}, left=True, right=True, junction=None,
                          square=square_heading(bev, mask) if self.pivoting or self.approach else None,
                          fork=road.fork, width=round(self.width, 1), edge_heading=None, hint=None,
                          confidence=round(lane.score, 2)), debug

    def bend_at(self, points):
        """Distance along the road, from the axle, to where the bend begins."""
        steps = np.diff(points, axis=0)
        turn = np.abs(np.unwrap(np.arctan2(steps[:, 0], steps[:, 1])))
        turn = np.abs(turn-turn[0])
        first = int(np.argmax(turn > .12)) if (turn > .12).any() else len(turn)
        return float(np.hypot(*points[0])+STEP*first)

    def passes(self, road, junction, choice):
        """The borders lead through this junction, so no pivot is needed."""
        length = STEP*(len(road.points)-1)
        beyond = length+self.offset+9-junction['distance']
        turned = 'RIGHT' if road.angle > 0 else 'LEFT'
        if abs(road.angle) > 20:
            return (choice or turned) == turned and not road.blocked
        return (choice in (None, 'STRAIGHT') and 'STRAIGHT' in junction['paths']
                and not road.blocked and beyond > 8)

    def pixel(self, x, s):
        return round(160+SCALE*x), round(SIZE-SCALE*(s-self.offset))
