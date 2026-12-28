"""Walk along the inside of the road, from the car outwards, between its two borders.

Only the first border met on each side counts, so nothing beyond the road can be
picked up. At a fork the walk keeps to the border on the side the sign asks for.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .perspective import SCALE, SIZE

STEP = 2.       # cm along the road
FINE = .8       # cm between samples across the road, a third of the tape
ACROSS = .4
COAST = 26      # steps without any border, enough to cross a three-way fork
WIDTHS = (16., 90.)  # any road between these widths is measured, never assumed
FAR = 48.       # cm searched to each side when measuring from scratch


def road_surface(bev, valid):
    """Return (bev for tape search, floor connected to the car).

    The floor right in front of the car gives the colour of the road. A dark road
    with light lines is inverted, so the rest of the code always sees dark tape.
    """
    full = valid
    small = cv2.resize(bev, None, fx=.5, fy=.5, interpolation=cv2.INTER_NEAREST)
    valid = valid[::2, ::2]
    rows = np.flatnonzero(valid.any(axis=1))
    empty = np.zeros(full.shape, np.uint8)
    if not len(rows):
        return bev, empty
    bottom = rows[-1]
    zone = np.zeros_like(valid)
    zone[max(0, bottom-35):bottom+1, SIZE//4-27:SIZE//4+27] = True
    zone &= valid
    if zone.sum() < 75:
        return bev, empty
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.int16)
    light = lab[:, :, 0]
    if np.median(light[zone]) < 105:
        bev = 255-bev
        bev[~full] = 0
        small = cv2.resize(bev, None, fx=.5, fy=.5, interpolation=cv2.INTER_NEAREST)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.int16)
        light = lab[:, :, 0]
    colour = np.median(lab[zone & (light >= np.median(light[zone])-12)], axis=0)
    floor = (valid & (light > colour[0]-45) & (np.abs(lab[:, :, 1]-colour[1]) < 11)
             & (np.abs(lab[:, :, 2]-colour[2]) < 13)).astype(np.uint8)
    floor = cv2.morphologyEx(floor, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(floor, connectivity=4)
    touching = np.bincount(labels[zone], minlength=len(stats))
    touching[0] = 0
    keep = touching > 15
    floor = keep[labels].astype(np.uint8)
    return bev, cv2.resize(floor, full.shape[::-1], interpolation=cv2.INTER_NEAREST)


def border_tape(mask, contours, valid):
    """Split tape into borders and centre dashes by length.

    Returns (borders, seen). A short piece cut by the edge of the view could be
    either, so it is marked 2 in `seen` instead of guessed. Seen is 1, unseen 0.
    """
    borders, unsure = np.zeros_like(mask), np.zeros_like(mask)
    inner = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8), borderValue=0)
    for contour in contours:
        thin, length = sorted(cv2.minAreaRect(contour)[1])
        points = contour[:, 0]
        cropped = (inner[points[:, 1], points[:, 0]] == 0).any()
        # Dashes are thin. A cropped corner of tape is a border however little of it shows.
        if length > 95 or cropped and thin > 24 and cv2.contourArea(contour) < .7*thin*length:
            cv2.drawContours(borders, [contour], -1, 255, -1)
            continue
        if cropped:
            cv2.drawContours(unsure, [contour], -1, 1, -1)
    borders &= mask
    return borders, valid.astype(np.uint8)*(1+(unsure > 0))


@dataclass
class Corridor:
    points: np.ndarray      # centreline, (right, forward) cm, in travel order
    angle: float            # total change of heading, degrees, right positive
    both: int               # steps with a border on both sides, one road apart
    hits: int               # steps with at least one usable border
    width: float
    fork: bool              # the road opens or splits within view
    blocked: bool           # a line closes the road ahead
    cut: bool = False       # the chosen border bent out of sight


class Memory:
    """Tape seen a moment ago, moved with the car, for the parts the camera has left.

    In a bend the inner border leaves the narrow view long before the car has
    turned. The canvas reaches 48 cm to each side and 16 cm behind the view.
    """
    WIDE, TALL, SIDE = 480, 400, 80

    def __init__(self, offset):
        self.offset = offset
        self.clear()

    def clear(self):
        self.tape = np.zeros((self.TALL, self.WIDE), np.uint8)
        self.known = np.zeros((self.TALL, self.WIDE), np.uint8)

    def update(self, tape, seen, moved):
        """moved: (forward cm, yaw deg to the right) since the last frame, or None."""
        if moved is None:
            self.clear()
        else:
            ds, yaw = moved[0], math.radians(moved[1])
            c, s = math.cos(yaw), math.sin(yaw)
            u0, v0 = self.WIDE/2, SIZE+SCALE*self.offset  # the axle
            step = SCALE*ds
            # Image v grows backwards, so a right turn moves the floor to the left.
            matrix = np.array([[c, s, u0-c*u0-s*(v0-step)], [-s, c, v0+s*u0-c*(v0-step)]])
            size = (self.WIDE, self.TALL)
            self.tape = cv2.warpAffine(self.tape, matrix, size, flags=cv2.INTER_NEAREST)
            self.known = cv2.warpAffine(self.known, matrix, size, flags=cv2.INTER_NEAREST)
        view = np.s_[:SIZE, self.SIDE:self.SIDE+SIZE]
        sure = seen == 1
        self.tape[view][sure] = tape[sure]
        self.known[view][sure] = 1
        # Doubtful tape changes nothing that was seen before, it is only noted as bit 2.
        self.known[view][seen == 2] |= 2


class Walker:
    def __init__(self, memory):
        self.tape, self.known, self.offset = memory.tape, memory.known, memory.offset
        self.tall, self.wide = self.tape.shape
        # 0 floor, 1 tape, 2 unseen, as bytes for quick single lookups.
        self.seen = self.known & 1
        self.grid = np.where(self.seen, self.tape > 0, 2).astype(np.uint8).tobytes()

    def read(self, x, s):
        """1 tape, 0 floor, -1 outside the view."""
        u = np.rint(self.wide/2+SCALE*x).astype(int)
        v = np.rint(SIZE-SCALE*(s-self.offset)).astype(int)
        inside = (u >= 0) & (u < self.wide) & (v >= 0) & (v < self.tall)
        u, v = np.where(inside, u, 0), np.where(inside, v, 0)
        return np.where(inside & (self.seen[v, u] == 1), (self.tape[v, u] > 0).astype(int), -1)

    def cell(self, x, s):
        u, v = int(self.wide/2+SCALE*x+.5), int(SIZE-SCALE*(s-self.offset)+.5)
        if 0 <= u < self.wide and 0 <= v < self.tall:
            return self.grid[v*self.wide+u]
        return 2

    def doubtful(self, x, s):
        u, v = int(self.wide/2+SCALE*x+.5), int(SIZE-SCALE*(s-self.offset)+.5)
        return 0 <= u < self.wide and 0 <= v < self.tall and self.known[v, u] > 1

    def border(self, x, s, nx, ns, half, reach=None):
        """Distance to the first tape along (nx, ns), None if absent, nan if unseen."""
        reach = reach or .45*half+2
        d, far = max(3., half-reach), half+reach
        du, dv = SCALE*nx, -SCALE*ns
        u0, v0 = self.wide/2+SCALE*x+.5, SIZE-SCALE*(s-self.offset)+.5
        grid, wide, tall = self.grid, self.wide, self.tall
        start, floor, count = None, 0, 0
        while d < far:
            u, v = int(u0+du*d), int(v0+dv*d)
            value = grid[v*wide+u] if 0 <= u < wide and 0 <= v < tall else 2
            if value == 1:
                if start is None:
                    start = d
                last = d
            elif start is not None:
                if last-start >= .7:
                    break
                start = None
            count += 1
            floor += value == 0
            d += ACROSS
        if start is None or last-start < .7:
            return None if floor > .8*count else math.nan
        # A thick blob is not border tape: trust only its inner edge.
        return start+min((last-start)/2, 1.4)

    def walk(self, x, s, heading, width, side=0, strict=False, steps=32, guide=None):
        """side: -1 keeps to the left border, +1 to the right one, 0 goes on.

        strict: a sign says straight on, so never follow a border that bends away.
        guide: heading change per step of the bend planned before, followed where no
        border is in sight.
        """
        half = width/2
        points, spans = [(x, s)], []
        both = hits = quiet = open_steps = 0
        supported, start = 0, None
        blocked = cut = False
        begin = heading
        for i in range(steps):
            turned = abs(heading-begin)
            planned = guide is not None and i < len(guide)
            dx, ds = math.sin(heading), math.cos(heading)
            x, s = x+STEP*dx, s+STEP*ds
            ahead = [self.cell(x+2*dx+ds*k, s+2*ds-dx*k) for k in range(-5, 6)]
            if ahead.count(1) >= 9:
                blocked = True
                break
            if ahead.count(2) >= 9 and s > self.offset+20:
                break
            left = self.border(x, s, -ds, dx, half)
            right = self.border(x, s, ds, -dx, half)
            seen = [v is not None and not math.isnan(v) for v in (left, right)]
            error, steer = None, 1.
            gap = left+right if all(seen) else None
            fits = gap is not None and abs(gap-width) < 1.5+.09*width
            if fits and side and gap > width+1.:
                fits = False  # The road is opening: stay with the chosen border.
            opening = gap is not None and not side and gap > width+1.2
            if opening:
                # One side leaves: keep to the straighter one. Both leave: straight on.
                a, b = half-left, right-half
                error = (a+b)/2 if abs(abs(a)-abs(b)) < .8 else min(a, b, key=abs)
                error = max(-.5, min(.5, error))
                if not fits and min(abs(a), abs(b)) > 1.5:
                    error = 0.
            elif fits:
                both += 1
                spans.append(gap)
                width += .1*(gap-width)  # The road may widen or narrow on the way.
                half = width/2
                error = (right-left)/2
            elif side and seen[(side+1)//2]:
                error = half-left if side < 0 else right-half
            elif (side and not planned and (left if side < 0 else right) is not None and turned > .2
                  and not (seen[(1-side)//2]
                           and side*(half-left if side > 0 else right-half) > -.4)):
                # The chosen border bends out of sight and the other one does not
                # follow the bend, so it belongs to another road.
                cut = True
                break
            elif gap is not None:
                error = 0.      # Opening on both sides: straight on.
            elif seen[0] or seen[1]:
                error = half-left if seen[0] else right-half
                if side and error*side < -.1:
                    # The other border leaves the way the sign points: hold on until
                    # the chosen border comes into view.
                    error, steer = 0., 0.
                if not side:
                    away = error < 0 if seen[0] else error > 0
                    if away and (strict or (right if seen[0] else left) is None):
                        # No border closes in from the other side, so this may be a fork.
                        # Without a sign go straight on instead of following it.
                        error, steer = max(-.05, min(.05, error)), 0.
                    error = max(-1.2, min(1.2, error))
            if (left is None or right is None or (gap is not None and not fits)):
                open_steps += 1
            if planned and (error is None or steer == 0.):
                heading += guide[i]
                supported = i+1
            if error is None:
                quiet += 1
                if quiet > COAST:
                    break
            else:
                quiet = 0
                hits += 1
                x, s = x+ds*error*.6, s-dx*error*.6
                heading += steer*max(-.17, min(.17, .22*error/STEP))
                if start is None and hits == 3:
                    start = heading
                supported = i+1
            points.append((x, s))
        points = np.array(points[:supported+1])
        if start is None or len(points) < 5:
            return None
        ends = points[-1]-points[-4]
        first = points[min(4, len(points)-1)]-points[0]
        turn = math.degrees(math.atan2(*ends)-math.atan2(*first))
        return Corridor(points, turn, both, hits,
                        float(np.median(spans)) if len(spans) >= 3 else width,
                        open_steps >= 5, blocked, cut)


def heading_of(points):
    delta = points[-1]-points[0]
    return math.atan2(delta[0], delta[1])


def beside(memory, start, heading, width, side, reach=70.):
    """Start and heading of the centreline along the straight border opposite `side`.

    A plan held while the border on `side` was missing may lean or lie off the
    middle; the other border shows where the road is. None if it is not straight.
    """
    walker, half = Walker(memory), width/2
    dx, ds = math.sin(heading), math.cos(heading)
    across = []
    for i in range(int(reach/STEP)):
        edge = walker.border(start[0]+dx*i*STEP, start[1]+ds*i*STEP, -side*ds, side*dx, half)
        if edge is not None and not math.isnan(edge):
            across.append((i*STEP, edge-half))
    # Leave out the far end while a bend begins there.
    while len(across) >= 10:
        along, off = np.array(across).T
        slope, first = np.polyfit(along, off, 1)
        if np.abs(slope*along+first-off).max() < .6:
            if abs(slope) > .25 or abs(first) > .3*width:
                return None
            return (float(start[0]-side*ds*first), float(start[1]+side*dx*first),
                    float(heading-side*math.atan(slope)))
        across = across[:-3]
    return None


def side_road(memory, start, heading, width, side, reach=70.):
    """Distance from `start` to the middle of an opening in this border, or None.

    Half a width past its near edge, or before its far edge if that comes first:
    rounded corners hide where the near edge really begins.

    The floor has to be visible: a border out of sight is not an opening.
    """
    walker, half = Walker(memory), width/2
    dx, ds = math.sin(heading), math.cos(heading)
    run, middle, doubtful, inside = 0, None, 0, 0
    for i in range(int(reach/STEP)):
        x, s = start[0]+dx*i*STEP, start[1]+ds*i*STEP
        # A border running along the middle: the planned line leans, so nothing can be
        # said about its sides. A line that closes the road is only a step or two long.
        inside += any(walker.cell(x+ds*a, s-dx*a) == 1 for a in np.arange(-.3*width, .3*width, 1.3))
        if inside >= 6:
            return None
        if walker.cell(x, s) == 1 and walker.cell(x+3*ds, s-3*dx) == 1 and walker.cell(x-3*ds, s+3*dx) == 1:
            break       # a line closes the road
        if run or middle is not None:
            # Tape in line with the border further on: it is only missing for a while.
            line = any(walker.doubtful(x+side*ds*a, s-side*dx*a) for a in np.arange(half-5, half+5, .8))
            doubtful = doubtful+1 if line else 0
            if doubtful >= 4:
                return None
        # Only where the border should be: the narrow view shows no more than that.
        edge = walker.border(x, s, side*ds, -side*dx, half, .2*half+2)
        if doubtful and edge is not None and math.isnan(edge):
            return None     # that tape is cut off by the view: a few cm more will tell
        if edge is None:
            run += 1
            if run == 6:
                middle = (i-5)*STEP+half
        else:
            if middle is not None and not math.isnan(edge):
                # The far corner of a side road has an arm leading away from here.
                # Without one the border is only missing for a while.
                away = [walker.cell(x+side*ds*(edge+a)+dx*b, s-side*dx*(edge+a)+ds*b)
                        for a in (5.5, 7., 8.5, 10.) for b in np.arange(-8., 14., 1.)]
                if away.count(1) < 6 and away.count(0) > .5*len(away):
                    return None
                return min(middle, max(middle-half, i*STEP-half))
            run = 0
    return middle


def turn_off(start, heading, distance, width, side):
    """Line into a side road whose centre crosses `distance` ahead: straight, quarter circle.

    Returns (points, distance to where the turn begins).
    """
    radius = .8*width
    begin = distance-radius
    line = [(0., d) for d in np.arange(0., max(begin, 0.)+.1, STEP)]
    first = line[-1][1]
    radius = max(.5*width, min(radius, distance-first))
    for a in np.arange(STEP/radius, math.pi/2+.01, STEP/radius):
        line.append((side*radius*(1-math.cos(a)), first+radius*math.sin(a)))
    line = np.array(line)
    c, s = math.cos(heading), math.sin(heading)
    return np.column_stack((start[0]+line[:, 0]*c+line[:, 1]*s,
                            start[1]-line[:, 0]*s+line[:, 1]*c)), begin


def bends_of(points):
    """Heading change at every step of a planned line."""
    d = np.diff(points, axis=0)
    heading = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
    return np.clip(np.r_[0., np.diff(heading)], -.17, .17).tolist()


def extend_arc(points, side, until=math.pi/2):
    """Continue the measured bend as a circle once its border has left the view."""
    if len(points) < 8:
        return points
    tail = points[-9:]
    first, last = heading_of(tail[:4]), heading_of(tail[-4:])
    bend = (last-first)/(np.linalg.norm(tail[-2]-tail[1])+1e-6)
    bend = side*min(1/20., max(1/60., side*bend))
    heading, total = last, abs(last-heading_of(points[:4]))
    out = [points[-1]]
    while total < until and len(out) < 48:
        heading += bend*STEP
        total += abs(bend)*STEP
        out.append(out[-1]+STEP*np.array([math.sin(heading), math.cos(heading)]))
    return np.vstack((points, out[1:])) if len(out) > 1 else points


def shift(points, moved):
    """The same floor points seen after the car has moved."""
    ds, yaw = moved[0], math.radians(moved[1])
    c, s = math.cos(yaw), math.sin(yaw)
    x, y = points[:, 0], points[:, 1]-ds
    return np.column_stack((x*c-y*s, x*s+y*c))


def measure(walker, offset):
    """x to the left border, y to the right one: the centre is halfway between.

    No road width is assumed. Several rows must agree on x+y, for one heading
    and one bend, so it also works when the car stands in a curve.
    """
    along = np.arange(0., 41., 3.5)
    d = np.arange(2., FAR, FINE)[None]
    best = None
    for bend in (0., -1/42., 1/42.):
        if best:
            break
        for heading in (0., -.25, .25, -.55, .55):
            h = heading+bend*along
            x = 9*math.sin(heading)+np.r_[0, np.cumsum(np.sin(h[:-1])*3.5)]
            s = offset+9*math.cos(heading)+np.r_[0, np.cumsum(np.cos(h[:-1])*3.5)]
            dx, ds = np.sin(h)[:, None], np.cos(h)[:, None]
            sides = []
            for sign in (-1, 1):
                row = walker.read(x[:, None]+sign*ds*d, s[:, None]-sign*dx*d)
                tape = row == 1
                first = np.argmax(tape, axis=1)
                # The floor must be visible all the way to the border.
                hidden = np.cumsum(row == -1, axis=1)[np.arange(len(row)), first] > 2
                sides.append(np.where(tape.any(axis=1) & ~hidden, d[0, first]+1.35, np.nan))
            left, right = sides
            ok = np.isfinite(left) & np.isfinite(right)
            if ok.sum() < 4:
                continue
            gap = left+right
            width = float(np.median(gap[ok]))
            ok &= np.abs(gap-width) < 1.2+.04*width
            if ok.sum() < 4 or not WIDTHS[0] <= width <= WIDTHS[1]:
                continue
            slope, base = np.polyfit(along[ok], (right-left)[ok]/2, 1)
            off = float(np.abs((right-left)[ok]/2-slope*along[ok]-base).mean())
            rank = (ok.sum()-6*abs(slope)-2*abs(heading)-.05*abs(base)-(1.5 if bend else 0)-2*off)
            if best is None or rank > best[0]:
                c, n = math.cos(heading), math.sin(heading)
                best = (rank, float(x[0]+c*base), float(s[0]-n*base),
                        heading+math.atan(slope), width)
    return best[1:] if best else None


def find(memory, width, side, prior, search=True, known=False, strict=False, guide=None):
    """Continue from the previous frame, or measure the road again when lost."""
    walker = Walker(memory)
    if prior is not None:
        found = walker.walk(*prior, width, side, strict, guide=guide)
        if strict and (found is None or found.fork):
            # Straight on past a side road: the border that stays straight leads.
            sides = [walker.walk(*prior, width, k) for k in (-1, 1)]
            sides = [w for w in sides if w and w.hits >= 9 and not w.cut and abs(w.angle) < 11]
            if sides:
                found = max(sides, key=lambda w: w.hits-.4*abs(w.angle))
                found.fork = True
                return found
        if found and found.hits >= (4 if found.cut else 6):
            return found
    start = measure(walker, memory.offset) if search else None
    if start:
        return walker.walk(*start, side, strict)
    if not (search and known):
        return None
    # The width was measured before, so a single border is enough to go on.
    walks = [walker.walk(0., memory.offset+9, h, width, side, strict) for h in (0., -.35, .35)]
    walks = [w for w in walks if w and w.hits >= 8 and not w.blocked
             and np.linalg.norm(w.points[3]-[0., memory.offset+9]) < 12]
    return max(walks, key=lambda w: w.hits, default=None)


def crosses(memory, points):
    """True when a planned line runs over a border that is in view."""
    steps = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    at = np.arange(0., steps[-1], .7)
    x, s = np.interp(at, steps, points[:, 0]), np.interp(at, steps, points[:, 1])
    u = np.rint(memory.WIDE/2+SCALE*x).astype(int)
    v = np.rint(SIZE-SCALE*(s-memory.offset)).astype(int)
    ok = (u >= 0) & (u < memory.WIDE) & (v >= 0) & (v < memory.TALL)
    return int((memory.tape[v[ok], u[ok]] > 0).sum()) >= 3


def way_out(memory, prior, width, favour=0):
    """The road that follows one of the borders where straight on is closed, or None."""
    walker = Walker(memory)
    ways = []
    for side in (-1, 1):
        way = walker.walk(*prior, width, side)
        if way and way.hits >= 8 and not way.blocked and side*way.angle > 10:
            ways.append((way.hits+4*(side == favour), way))
    return max(ways, key=lambda w: w[0])[1] if ways else None
