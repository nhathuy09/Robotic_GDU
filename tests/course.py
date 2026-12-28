"""The 6 x 4 m competition map, driven in simulation through the real camera pose.

    venv/bin/python -B -m tests.course [tape|asphalt] [dashes 0/1] [legs] [seconds per frame] [road width]

No camera, serial or motors. World units are cm, x right and y up on the map.
"""
import math
import sys
import time

import cv2
import numpy as np

from config import PICTURES_DIR
from handle_frame.lane import Lane
from handle_frame.motion import Motion
from handle_frame.perspective import Perspective
from handle_frame.sign_detector import SignDetector
from handle_frame.sign_gate import SignGate
from send_control.guidance import Guidance

PX, EDGE, OFFSET, TILT = 5, 60., 10., 14.
FILES = dict(LEFT='left.jpg', RIGHT='right.jpg', STRAIGHT='forward.jpg')
# Clicked corners of an A4 sheet, 20 cm ahead of the axle, on the real car. That camera
# looked 37 degrees down and never saw a roadside sign: TILT raises it (degrees).
POINTS = np.float32([[166.8, 139.4], [544., 138.7], [633.7, 312.5], [96., 321.6]])
CAMERA = np.array([[670., 0, 320], [0, 670, 240], [0, 0, 1]])


def camera():
    floor = np.float32([[-15, 41, 0], [15, 41, 0], [15, 20, 0], [-15, 20, 0]])
    _, turns, shifts, errors = cv2.solvePnPGeneric(floor, POINTS, CAMERA, None, flags=cv2.SOLVEPNP_IPPE)
    best = int(np.argmin(errors))
    turn, shift = cv2.solvePnPRefineLM(floor, POINTS, CAMERA, None, turns[best], shifts[best])
    a = math.radians(TILT)
    up = np.array([[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]])
    project = CAMERA@up@np.hstack((cv2.Rodrigues(turn)[0], shift))
    near = 15+OFFSET
    sheet = np.array([[-15, near+21, 0, 1], [15, near+21, 0, 1], [15, near, 0, 1], [-15, near, 0, 1.]])
    seen = sheet@project.T
    return project, Perspective((0, 640, 480, False), (seen[:, :2]/seen[:, 2:]).tolist(), OFFSET, 21.)


PROJECT, VIEW = camera()


def arc(cx, cy, r, a, b, n=16):
    return [(cx+r*math.cos(math.radians(t)), cy+r*math.sin(math.radians(t))) for t in np.linspace(a, b, n)]


R = 41.
A = [(196, -50), (196, 95), *arc(168, 95, 28, 0, 90), (131, 123), *arc(131, 164, R, 270, 180), (90, 255),
     *arc(131, 255, R, 180, 90), (155, 296)]
TOP = [(155, 296), (404, 296)]
UP = [(155, 296), *arc(159, 337, R, 270, 360), *arc(241, 337, R, 180, 90), *arc(322, 337, R, 90, 0),
      *arc(404, 337, R, 180, 270)]
DOWN = [(x, 592-y) for x, y in UP]
B = [(404, 296), (508, 296), *arc(508, 255, R, 90, 0), (549, 164), *arc(508, 164, R, 0, -90), (476, 123)]
SHORT = [(476, 123), (283, 123)]
LOOP = [(476, 123), *arc(475, 82, R, 90, 180), *arc(393, 82, R, 0, -90), *arc(367, 82, R, 270, 180),
        *arc(285, 82, R, 0, 90), (283, 123)]
END = [(283, 123), *arc(283, 82, R, 90, 180), (242, -50)]
STUBS = [[(196, 95), (196, 166)], [(90, 181), (141, 181)], [(508, 296), (584, 296)], [(549, 164), (549, 55)]]
ROADS = [A, TOP, UP, DOWN, B, SHORT, LOOP, END]
# x, y and the heading of the cars the sign faces (degrees clockwise from +y)
SIGNS = dict(N1=(225, 75, 0), N2=(119, 150, 0), N3=(119, 235, 0), N4=(500, 266, 90), N5=(520, 180, 180),
             N6=(497, 94, 270))
# start x, y, heading, signs, road to follow, finish, seconds, sign obeyed before the start
LEGS = {
    'N1': (196, 5, 0, dict(N1='LEFT'), A, (90, 170), 18, None),
    'N3L': (90, 150, 0, dict(N3='LEFT'), A+UP, (241, 378), 20, None),
    'N3T': (90, 150, 0, dict(N3='STRAIGHT'), A+TOP, (250, 296), 18, None),
    'N3P': (90, 150, 0, dict(N3='RIGHT'), A+DOWN, (241, 214), 20, None),
    'endL': (280, 378, 90, {}, UP+B, (450, 296), 15, ''),
    'endP': (280, 214, 90, {}, DOWN+B, (450, 296), 15, ''),
    'N4': (400, 296, 90, dict(N4='RIGHT'), TOP+B, (549, 215), 14, 'STRAIGHT'),
    'N45': (400, 296, 90, dict(N4='RIGHT', N5='RIGHT'), TOP+B, (490, 123), 24, 'STRAIGHT'),
    'N5': (549, 260, 180, dict(N5='RIGHT'), B, (490, 123), 13, ''),
    'N6T': (549, 260, 180, dict(N5='RIGHT', N6='STRAIGHT'), B+SHORT, (330, 123), 24, ''),
    'N6L': (549, 260, 180, dict(N5='RIGHT', N6='LEFT'), B+LOOP, (380, 41), 24, ''),
    'finL': (380, 41, 270, {}, LOOP+END, (242, 30), 18, 'LEFT'),
    'finT': (345, 123, 270, {}, SHORT+END, (242, 30), 13, 'STRAIGHT')}


def world(style='tape', dashes=True, clutter=True, width=40.):
    """tape: black lines on a light floor. asphalt: light lines on a dark road."""
    h, w = int((400+2*EDGE)*PX), int((600+2*EDGE)*PX)

    def px(points):
        return np.int32(((np.array(points, float)+EDGE)*PX).round())

    road = np.zeros((h, w), np.uint8)
    for path in ROADS+STUBS:
        cv2.polylines(road, [px(path)], False, 255, round(width*PX))
    for (ax, ay), (bx, by) in STUBS:   # square dead ends
        d = np.array([bx-ax, by-ay])/math.hypot(bx-ax, by-ay)
        n, end = np.array([-d[1], d[0]])*(width/2+5), np.array([bx, by])
        cv2.fillPoly(road, [px([end+n, end-n, end-n+d*(width/2+4), end+n+d*(width/2+4)])], 0)
    line, floor, out = (45, 215, 205) if style == 'tape' else (238, 58, 175)
    img = np.full((h, w, 3), out, np.uint8)
    img[road > 0] = floor
    if clutter:
        rng, away = np.random.default_rng(5), cv2.distanceTransform(255-road, cv2.DIST_L2, 3)
        colours = [(35, 35, 35), (40, 42, 60), (150, 90, 40), (60, 110, 70), (240, 240, 240)]
        for _ in range(420):
            x, y, size = int(rng.integers(w)), int(rng.integers(h)), int(rng.integers(15, 90))
            shape = (size, size*float(rng.uniform(.12, 1))), float(rng.uniform(0, 180))
            colour = colours[int(rng.integers(5))]
            if away[y, x] > size*.75+30:
                cv2.fillPoly(img, [np.int32(cv2.boxPoints(((x, y), *shape)))], colour)
    border = np.zeros_like(road)
    cv2.drawContours(border, cv2.findContours(road, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0], -1, 255,
                     round(2.7*PX))
    a, b = px([(549-width/2-9, 186), (549-width/2+6, 231)])   # 45 cm of missing border
    border[a[1]:b[1], a[0]:b[0]] = 0
    img[border > 0] = line
    if dashes:
        for path in ROADS:
            p = np.array(path, float)
            along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            for start in np.arange(4, along[-1]-6, 18):
                s = np.linspace(start, min(start+9, along[-1]), 6)
                dash = np.c_[np.interp(s, along, p[:, 0]), np.interp(s, along, p[:, 1])]
                cv2.polylines(img, [px(dash)], False, (line,)*3, round(1.9*PX))
    return img


def render(floor, x, y, yaw, sign, noise):
    c, s = math.cos(yaw), math.sin(yaw)
    to_car = np.array([[c, -s, -(c*x-s*y)], [s, c, -(s*x+c*y)], [0, 0, 1.]])
    pixels = np.array([[1/PX, 0, -EDGE], [0, 1/PX, -EDGE], [0, 0, 1]])
    img = cv2.warpPerspective(floor, PROJECT[:, [0, 1, 3]]@to_car@pixels, (640, 480),
                              borderValue=(150, 165, 180))
    if sign:
        picture, sx, sy, facing = sign
        ct, st = math.cos(facing), -math.sin(facing)
        quad = []
        for u, z in ((-4.5, 10), (4.5, 10), (4.5, 1), (-4.5, 1)):
            car = to_car@np.array([sx+u*ct, sy+u*st, 1.])
            quad.append(PROJECT@np.array([car[0], car[1], z, 1.]))
        quad = np.array(quad)
        if (quad[:, 2] > 8).all():
            quad = (quad[:, :2]/quad[:, 2:]).astype(np.float32)
            warp = cv2.getPerspectiveTransform(np.float32([[0, 0], [256, 0], [256, 256], [0, 256]]), quad)
            mask = cv2.warpPerspective(np.full((256, 256), 255, np.uint8), warp, (640, 480)) > 127
            img[mask] = cv2.warpPerspective(picture, warp, (640, 480))[mask]
    return cv2.add(cv2.GaussianBlur(img, (3, 3), 0), noise, dtype=cv2.CV_8U)


def off_road(x, y, path):
    p = np.array(path, float)
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > .5]]
    a, d = p[:-1], np.diff(p, axis=0)
    t = np.clip((([x, y]-a)*d).sum(1)/(d*d).sum(1), 0, 1)
    return float(np.min(np.linalg.norm(a+t[:, None]*d-[x, y], axis=1)))


def drive(name, style='tape', dashes=True, dt=.05, width=40., speed=1., delay=.1, watch=None,
          friction=None):
    """Return (reached, largest deviation in cm, trace). delay: image to wheels, seconds.

    friction: (PWM below which a rolling wheel stops, PWM needed to start it again).
    """
    x, y, yaw, wanted, path, goal, seconds, before = LEGS[name]
    yaw, floor = math.radians(yaw), world(style, dashes, width=width)
    rng = np.random.default_rng(3)
    noises = [np.repeat(rng.normal(0, 4, (480, 640, 1)), 3, 2).round().astype(np.int16) for _ in range(4)]
    signs = [(cv2.resize(cv2.imread(str(PICTURES_DIR/FILES[label])), (256, 256), interpolation=cv2.INTER_AREA),
              SIGNS[n][0]+(width-40)/2*math.cos(math.radians(SIGNS[n][2])),
              SIGNS[n][1]-(width-40)/2*math.sin(math.radians(SIGNS[n][2])), math.radians(SIGNS[n][2]))
             for n, label in wanted.items()]
    lane, motion, reader, gate, pilot = Lane(VIEW), Motion(VIEW), SignDetector(), SignGate(VIEW), Guidance(OFFSET)
    if before is not None:   # already rolling on a road it has measured, '' without a sign
        gate.active = before or None
        lane.width, lane.measured = width, True
    queue, trace, worst, missed, wide = [(0, 0)]*round(delay/dt), [], 0., 0, -1.
    rolling = [False, False]
    for i in range(int(seconds/dt/speed)):
        now = 1+i*dt
        sign = next((s for s in signs if (s[1]-x)*math.sin(yaw)+(s[2]-y)*math.cos(yaw) > 12
                     and math.cos(yaw-s[3]) > .35), None)
        frame = render(floor, x, y, yaw, sign, noises[i % 4])
        bev = VIEW.warp(frame)
        if missed >= 3 or pilot.lost or now-pilot.align_at < .6:
            wide = now+.35
        flow = motion.measure(bev, now, pilot.side, pilot.pair[0]*pilot.pair[1] < 0, *pilot.expected_turn())
        moved = flow or pilot.expected_motion(dt)
        lane.pivoting, lane.approach = pilot.pose is not None, pilot.distance is not None
        road, obs, debug = lane.analyze(bev, now, now < wide, gate.active or pilot.choice, moved)
        missed = 0 if road else missed+1
        if lane.turned:
            gate.consume(lane.turned)
        reader._last_update = time.monotonic()
        confirmed = reader.update(frame, dt)
        active = gate.update(reader.last_label, reader.last_bbox, confirmed, moved, dt, lane.width/2,
                             obs['junction'])
        queue.append(pilot.step(road, obs, active, now, flow, 176))
        left, right = queue.pop(0)
        if pilot.consume:
            reader.reset_with_cooldown(completed_turn=True)
            gate.consume(pilot.turned)
        if friction:
            pair = [left, right]
            for k, power in enumerate(pair):
                rolling[k] = abs(power) >= friction[0 if rolling[k] else 1]
            left, right = (p if r else 0 for p, r in zip(pair, rolling))
        # Loaded straight measurement: 65/70 gives 21 cm/s.
        a, b = (left+5*(left > 0))*.3*speed, right*.3*speed
        turn, step = (a-b)/12*dt, (a+b)/2*dt
        x += step*math.sin(yaw+turn/2)
        y += step*math.cos(yaw+turn/2)
        yaw += turn
        off = off_road(x, y, path)
        worst = max(worst, off)
        trace.append((i, round(x), round(y), round(math.degrees(yaw)) % 360, pilot.state, obs['source'],
                      round(off, 1), active, obs['width']))
        if watch:
            watch(i, frame, debug)
        if math.hypot(x-goal[0], y-goal[1]) < 14:
            return True, round(worst, 1), trace
        if off > 26:
            break
    return False, round(worst, 1), trace


def brief(trace):
    out = []
    for t in trace:
        if not out or (out[-1][4], out[-1][7]) != (t[4], t[7]):
            out.append(t)
    return ' '.join(f'{t[4]}@{t[1]},{t[2]}/{t[3]}/e{t[6]}/{(t[7] or "-")[0]}' for t in out)


def _job(job):
    return job, drive(*job)


if __name__ == '__main__':
    from multiprocessing import Pool
    cv2.setNumThreads(1)
    arg = sys.argv[1:]+['']*5
    names = arg[2].split(',') if arg[2] else list(LEGS)
    jobs = [(n, arg[0] or 'tape', arg[1] != '0', float(arg[3] or .05), float(arg[4] or 40)) for n in names]
    with Pool(3) as pool:
        for job, (reached, worst, trace) in pool.imap_unordered(_job, jobs):
            good = reached and worst < 10
            print('OK  ' if good else 'WIDE' if reached else 'FAIL', *job, 'err', worst,
                  '' if good else '\n     '+brief(trace)[:900], flush=True)
