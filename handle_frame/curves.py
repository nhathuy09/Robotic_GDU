"""Track a bent centre stripe or a chain of rotating dashes in BEV centimetres."""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .perspective import SCALE, SIZE


@dataclass
class Curve:
    side: int
    start: float
    angle: float
    points: np.ndarray
    route: np.ndarray
    corner: float | None = None
    anchor: tuple | None = None


def spline(points):
    """Cubic Hermite interpolation in travel order, including horizontal tangents."""
    delta = np.diff(points, axis=0)
    spans = np.linalg.norm(delta,axis=1)[:,None]
    unit = delta / np.maximum(spans, .001)
    tangent = np.vstack((unit[0], (unit[:-1]+unit[1:])/2, unit[-1]))
    t = np.arange(6)[None,:,None]/6
    result = (points[:-1,None] + t*t*(3-2*t)*delta[:,None] +
              spans[:,None]*t*(1-t)*((1-t)*tangent[:-1,None]-t*tangent[1:,None]))
    return np.vstack((result.reshape(-1,2),points[-1]))


def arc_samples(contour, offset):
    """Follow the ridge in chord order, re-centering each window on the tangent."""
    u,v,w,h = cv2.boundingRect(contour)
    tile = np.zeros((h,w), np.uint8)
    cv2.drawContours(tile,[contour],-1,1,-1,offset=(-u,-v))
    rows,cols = np.nonzero(tile)
    xy = np.column_stack((cols+u-SIZE/2, SIZE-v-rows))
    _,vec = cv2.PCACompute(xy.astype(np.float32),mean=None)
    axis = vec[0] if vec[0,1]>0 else -vec[0]
    along = xy @ axis
    bins = np.linspace(along.min(),along.max()+.01,8)
    pts = np.array([xy[(along>=a)&(along<b)].mean(axis=0) for a,b in zip(bins,bins[1:])])
    # Re-sample perpendicular to the local tangent to reduce bias at the tips.
    for i in range(1,len(pts)-1):
        tangent = pts[i+1]-pts[i-1]
        tangent /= max(.001, np.linalg.norm(tangent))
        delta = xy-pts[i]
        keep = (np.abs(delta @ tangent)<2.5) & (np.sum(delta*delta,axis=1)<64)
        if keep.any():
            pts[i] = xy[keep].mean(axis=0)
    return pts / SCALE + [0,offset]


def heading(delta):
    return math.degrees(math.atan2(*delta))


def extend(origin, angle, dots, count, gap=16):
    """Rotate the next search window with the centreline. Limit gaps and heading changes."""
    result = []
    for _ in range(count):
        a = math.radians(angle)
        u,v = math.sin(a), math.cos(a)
        best = None
        for point in dots:
            x,s = point[0]-origin[0], point[1]-origin[1]
            along, across = x*u+s*v, x*v-s*u
            if not 3.2 < along < gap or abs(across) > .8+.4*along:
                continue
            cost = abs(across)+.21*along
            if best is None or cost < best[0]:
                best = cost, point, heading((x,s))
        if best is None:
            break
        _,origin,angle = best
        result.append(origin)
    return result


def stripe_curve(contours, offset, dots, cross, prior=None):
    """Require a coherent sweep of tangents plus adjacent centre markings."""
    if (not cross and len(dots)<2 and not prior) or len(cross)>32 or len(dots)>40:
        return None
    outgoing = [(x,s) for s,x in cross]
    best, best_rank = None, -1
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 95 <= area <= 1400:
            continue
        (u,v),dims,_ = cv2.minAreaRect(contour)
        width,length = sorted(dims)
        # The mat's corner stripe has two 12 cm arms: about 89 x 40 px when flat.
        if not (32 <= length <= 105 and 8 <= width <= 48 and
                3.5 <= area/length <= 13.5 and width < .56*length and abs(u-SIZE/2)<110):
            continue
        arc = arc_samples(contour, offset)
        directions = np.degrees(np.arctan2(*(arc[2:]-arc[:-2]).T))
        change = directions[-1]-directions[0]
        side = 1 if change>0 else -1
        if not (25 < abs(change) < 104 and abs(directions[0])<40 and
                40 < side*directions[-1] < 118 and min(side*np.diff(directions))>-6):
            continue
        # The end bins lie inside the stroke. Continue their tangent to the next dash.
        # A stripe that already shows the whole bend has straight arms: nothing to add.
        rest = min(1., max(0., (90-abs(change))/25))
        entry = directions[0]-.3*change*rest
        exit_angle = directions[-1]+.35*change*rest
        tail = extend(arc[-1],exit_angle,outgoing,3)
        head = extend(arc[0],entry+180,dots,6,gap=19)
        tracked = (prior is not None and side==prior[0] and
                   abs(arc[0,0]-prior[1])<5 and -10 < arc[0,1]-prior[2] < 3)
        if not tracked and not tail and (len(head)<2 or abs(change)>50):
            continue
        if not tracked and not head and (len(tail)<2 or arc[0,1]>offset+31):
            continue
        if head:
            entry = heading(arc[0]-head[0])
        if tail:
            exit_angle = heading(tail[0]-arc[-1])
        angle = side*(exit_angle-entry)
        if not (26 < angle < 120 and abs(entry)<43 and 42 < side*exit_angle < 125):
            continue
        if not head and not tracked and side*exit_angle < 58:
            continue
        points = np.array([*reversed(head), *arc, *tail])
        if points[0,1] > offset+31 or abs(points[0,0])>18:
            continue
        corner = None
        if angle >= 66 and tail and (head or len(tail)>=2):
            # Intersection of the entry and exit tangents. The old axle trigger
            # still owns the pivot when this tight bend slips under the camera.
            m = math.tan(math.radians(entry))
            n = 1/math.tan(math.radians(exit_angle))
            dx,ds = arc[-1]-arc[0]
            reach = (ds-n*dx)/(1-n*m)
            if 2 < reach < 16:
                corner = float(arc[0,1]+reach)
        rank = 3*int(tracked)+min(len(head),2)+min(len(tail),2)-abs(arc[0,0])/25
        if rank > best_rank:
            anchor = (side,*arc[0]) if len(head)+len(tail)>=2 else None
            best = Curve(side,float(arc[0,1]),float(angle),points,spline(points),corner,anchor)
            best_rank = rank
    return best


def dash_curve(dash, dots, cross):
    """Extend the near track through gentle bends made entirely of short dashes."""
    if not dash or len(dash.points)<2 or len(dots)+len(cross)>45:
        return None
    a,b = dash.points[:2]
    if math.dist(a,b)<3.5:
        return None
    first = heading(b-a)
    tail = extend(b,first,dots,7)
    if len(tail)<2:
        return None
    pts = np.array([a,b,*tail])
    angles = np.degrees(np.arctan2(*np.diff(pts,axis=0).T))
    change = angles[-1]-first
    side = 1 if change>0 else -1
    if not (22 < abs(change) < 65 and min(side*np.diff(angles)) > -6
            and max(abs(np.diff(angles))) < .8*abs(change)
            and max(abs(angles))<78 and np.ptp(pts[:,1])>=14):
        return None
    return Curve(side,float(b[1]),float(abs(change)),pts,spline(pts))
