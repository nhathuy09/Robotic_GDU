"""Differential drive. Right is positive, distances in cm, times in seconds."""
from collections import deque
from statistics import median
from .pwm import launch_pair
from config import (SIGN_CREEP_STOP_CM, SIGN_CREEP_MAX_SEC, WHEEL_MIN_PWM, WHEEL_RESTART_PWM,
                    WHEEL_RESTART_SEC)
import math

TRACK = 12.
NOMINAL_SPEED = 21.  # measured straight at 65/70. Other speeds are estimates.
TURN_RADIUS = 12.  # Quarter circle through the junction, tangent to both centrelines.
TURN_LOOKAHEAD = 9.
TURN_MAX_SEC = 3.
CM_PER_PWM = NOMINAL_SPEED/67.5
SPIN_START = 140
SPIN_START_SEC = .15
SPIN_HOLD = 112
SPIN_FINE = 100


def clamp(v, limit):
    return max(-limit, min(limit, v))


def branch_target(route, length):
    """Walk the joined polyline in travel order, including near-horizontal exits."""
    for i, (x, s) in enumerate(route):
        if math.hypot(x,s) >= length:
            if not i:
                return None
            x0,s0 = route[i-1]
            dx,ds = x-x0,s-s0
            a = dx*dx+ds*ds
            b = x0*dx+s0*ds
            c = x0*x0+s0*s0-length*length
            t = (math.sqrt(max(0., b*b-a*c))-b)/max(a,1e-9)
            return x0+t*dx, s0+t*ds
    # Do not chase the far end of a perpendicular branch before turn-in.
    return None


def pursue(path, speed, offset, route=None):
    curve = getattr(path, 'curve', None)
    if curve is not None:
        # Walk in arc order. A horizontal exit has multiple x for the same s.
        length = max(offset+5., 21+.48*speed-min(7.,curve.angle*.095))
        if math.hypot(*curve.route[0]) < 12 and curve.angle > 45:
            length = min(length, 18.)   # a tight bend known right up to the wheels
        target = branch_target(curve.route,length)
        if target is None:
            target = min(curve.route,key=lambda p: abs(math.hypot(*p)-length))
        x,s = map(float,target)
        return 2*x/(s*s+x*x), (round(x,2),round(s,2))
    # Choose a point on the measured span. Never extrapolate to the axle.
    near = max(offset+4, path.points[0, 1]-2)
    far = max(near, path.points[-1, 1]+1)
    desired = max(near, 21+.48*speed-160*abs(path.bend(near+6)))
    if route and route[0][1] >= near:
        # Use the curved entry only. The axle trigger owns the actual pivot.
        target = branch_target(route[:10], desired)
        if target:
            x,s = target
            return 2*x/(s*s+x*x), (round(x,2),round(s,2))
    length = min(far, desired)
    s = length
    for _ in range(4):
        x = path.x(s)
        s = max(near, math.sqrt(max(0., length**2-x*x)))
    x = float(path.x(s))
    return 2*x/(s*s+x*x), (round(x, 2), round(float(s), 2))


def wheels(level, balance, curvature, floor=WHEEL_MIN_PWM):
    """First-order speed/PWM model around the loaded straight measurement.

    Neither wheel goes below `floor`: a wheel that stops in a bend does not start
    again by itself. The difference between the wheels, so the turn rate, is kept.
    """
    ratio = clamp(curvature*TRACK/2, 1.)
    left = round(level*(1+ratio)) + min(balance, 0)
    right = round(level*(1-ratio)) - max(balance, 0)
    lift = max(0, floor-min(left, right)) if level >= floor else 0
    left, right = left+lift, right+lift
    return max(0,left), max(0,right)


def arc_route(side, radius=TURN_RADIUS):
    """Planned route in junction coordinates (right, forward), origin at its centre."""
    route = [(0., -60.), (0., -radius)]
    if not side:
        return [(0., -60.), (0., 80.)]
    for i in range(1, 13):
        a = math.pi/2*i/12
        route.append((side*radius*(1-math.cos(a)), radius*math.sin(a)-radius))
    return route+[(side*80., 0.)]


def look_ahead(route, x, y, reach):
    """Point `reach` cm further along the route than the point nearest the car."""
    best = None
    travelled = 0.
    for (ax, ay), (bx, by) in zip(route, route[1:]):
        dx, dy = bx-ax, by-ay
        size = math.hypot(dx, dy)
        t = min(1., max(0., ((x-ax)*dx+(y-ay)*dy)/size**2))
        gap = math.hypot(ax+t*dx-x, ay+t*dy-y)
        if best is None or gap < best[0]:
            best = gap, travelled+t*size
        travelled += size
    goal = best[1]+reach
    for (ax, ay), (bx, by) in zip(route, route[1:]):
        size = math.hypot(bx-ax, by-ay)
        if goal <= size:
            return ax+(bx-ax)*goal/size, ay+(by-ay)*goal/size
        goal -= size
    return route[-1]


class Guidance:
    def __init__(self, offset, level=70, balance=-5):
        self.offset, self.level, self.balance = offset, level, balance
        self.state = 'READY'
        self.pair = (0, 0)
        self.idle, self.kick = [None, None], [-1., -1.]  # per wheel: idle since, kick until
        self.errors = deque(maxlen=8)
        self.votes = deque(maxlen=5)
        self.lost = self.found = self.good = 0
        self.previous = self.started = None
        self.distance = self.choice = self.pending = None
        self.side = 0
        self.last_direction = 1
        self.yaw = self.steer = self.cool = 0.
        self.aim = None
        self.consume = False
        self.creep_at = None
        self.align_at = -100.
        self.exit_until = self.recheck_until = -100.
        self.exit_angles = deque(maxlen=5)
        self.recheck_frames = 0
        self.last_sign = -100.
        self.spin_started = -100.
        self.curve_votes = deque(maxlen=4)
        self.curve_side = 0
        self.curve_until = -100.
        self.spin_boost = False
        self.pose = None  # (x, y, yaw) against the junction centre while crossing it.
        self.unseen, self.turned = 0., None
        self.turn_at, self.boost, self.lead = -100., 1., 0.

    def emit(self, phase, pair, limit):
        if not phase.startswith(('GUIDE_', 'SCAN_')):
            self.spin_boost = False
        self.state = phase
        self.pair = self.restart([int(clamp(x, limit)) for x in pair], limit)
        return self.pair

    def restart(self, pair, limit):
        """Kick a wheel that has been standing still while the car was driving."""
        now, raised = self.previous or 0., [0, 0]
        for k, power in enumerate(pair):
            if abs(power) < WHEEL_MIN_PWM-5:
                if self.idle[k] is None:
                    self.idle[k] = now
                self.kick[k] = -1.
                continue
            if self.state.startswith('TURN_'):
                continue    # the planned arc allows for it: kick once it is over
            if self.idle[k] is not None and now-self.idle[k] >= .08:
                self.kick[k] = now+WHEEL_RESTART_SEC
            self.idle[k] = None
            if now < self.kick[k]:
                pair[k] = int(math.copysign(max(abs(power), min(limit, WHEEL_RESTART_PWM)), power))
                raised[k] = pair[k]-power
        # A kick on one wheel alone swings the car round: the other one takes half of it.
        if raised[0]*raised[1] == 0 and pair[0]*pair[1] > 0:
            pair = [int(clamp(power+other/2, limit)) for power, other in zip(pair, raised[::-1])]
        return tuple(pair)

    def pivot(self, phase, now, limit, fine):
        # Share a single kick across GUIDE and SCAN in the same direction.
        # Ignore brief dropouts to avoid repeated bursts from flickering detections.
        previous = self.pair[0] if self.pair[0]*self.pair[1] < 0 else 0
        if previous*self.spin <= 0 and now-self.spin_started >= .25:
            self.spin_started = now
        self.spin_boost = now-self.spin_started < SPIN_START_SEC
        power = SPIN_START if self.spin_boost else (SPIN_FINE if fine else SPIN_HOLD)
        label = phase + ('_RIGHT' if self.spin > 0 else '_LEFT')
        return self.emit(label, (power*self.spin, -power*self.spin), limit)

    def remember_curve(self, curve, now):
        side = (1 if curve['direction']=='RIGHT' else -1) if curve else 0
        self.curve_votes.append((side,now))
        if side and sum(d==side and now-t<.55 for d,t in self.curve_votes)>=3:
            self.curve_side = side
            self.curve_until = now+.85

    def search(self, now, limit, motion=None, hint=None, edge=None, scan_only=False):
        recent_curve = self.curve_side if now < self.curve_until else 0
        if not self.lost:
            self.lost_at = now
            recent = list(self.errors)[-3:]
            bias = median(recent) if recent else 0.
            self.direction = (1 if bias>0 else -1) if abs(bias)>.004 else self.last_direction
            if recent_curve:
                self.direction = recent_curve
            self.hints = deque(maxlen=3)
            self.headings = deque(maxlen=3)
            self.guide_since = None
            self.sweep = 0
            self.spin = self.direction
            self.sweep_at = now if scan_only else None
            self.hint_at = -100.
            self.recovery_yaw = 0.
        self.lost += 1
        elapsed = now-self.lost_at
        self.hints.append(hint or 0)
        self.headings.append(edge or 0.)
        if motion:
            self.recovery_yaw += motion[1]
        if self.errors and self.lost <= 5 and elapsed < .22:
            last = self.errors[-1]
            delta = last-self.errors[-2] if len(self.errors)>1 else 0.
            self.steer = clamp(last+.5*clamp(delta,.012), .075)
            if recent_curve and recent_curve*self.steer < 0:
                self.steer = 0.
            return self.emit('PREDICT', wheels(self.base,self.balance,self.steer),limit)

        # Confirm the same sloping boundary before overriding a sweep.
        angle = median(self.headings)
        if (len(self.headings)>=2 and edge and angle*edge>0 and abs(angle)>13
                and recent_curve*angle >= 0):
            if self.guide_since is None:
                self.guide_since = now
            if now-self.guide_since < .85:
                self.spin = 1 if angle>0 else -1
                self.sweep_at = now
                self.recovery_yaw = 0.
                return self.pivot('GUIDE', now, limit, fine=abs(angle)<=30)
        elif not angle:
            self.guide_since = None
        # Avoid advancing farther if the last measured target was already far off axis.
        severe = self.errors and abs(self.errors[-1]) > .022
        if self.sweep_at is None and elapsed < (.32 if severe else .65) and self.lost<=25:
            self.steer = self.direction*min(.14, max(.06,abs(self.steer))+.004)
            return self.emit('RECOVER',wheels(round(self.level*.58),self.balance,self.steer),limit)

        # A short first pass, then sweep through the original heading to a wider angle.
        if self.sweep_at is None:
            self.sweep_at = now
            self.recovery_yaw = 0.
        span = (18,32,46,58)[min(self.sweep,3)]
        timeout = (.30,.63,.88,1.05)[min(self.sweep,3)]
        consistent = hint and self.hints.count(hint)>=2 and recent_curve*hint>=0
        if consistent and hint != self.spin and now-self.hint_at > .38 and now-self.sweep_at > .15:
            self.spin = hint
            self.hint_at = self.sweep_at = now
        elif (now-self.sweep_at >= timeout or
              (now-self.sweep_at>.13 and self.spin*self.recovery_yaw >= span)):
            self.sweep += 1
            self.spin *= -1
            self.sweep_at = now
            if self.sweep % 2 == 0:
                self.recovery_yaw = clamp(self.recovery_yaw,span)
        self.steer = 0.
        return self.pivot('SCAN', now, limit, fine=consistent)

    def observe(self, junction, sign, now, ds):
        if now < self.cool:
            return
        if sign:
            self.pending, self.last_sign = sign, now
        elif now-self.last_sign > 1. and self.distance is None:
            self.pending = None
        if self.distance is not None:
            self.distance -= ds
            self.unseen += ds
        self.votes.append(junction)
        if junction:
            distance = junction['distance']
            related = [j for j in self.votes if j and abs(j['distance']-distance)<7]
            options = [label for label in ('LEFT','RIGHT','STRAIGHT')
                       if sum(label in j['paths'] for j in related)>=3]
            if options and (self.distance is None or abs(distance-self.distance)<15):
                self.distance = distance if self.distance is None else .6*self.distance+.4*distance
                self.options = options
                self.last_seen, self.unseen = now, 0.
        if self.distance is None:
            return
        # The side roads leave the view well before the turn. Remember the junction
        # over a travelled distance, so a slow car does not forget it.
        if self.distance > self.offset+23 and (now-self.last_seen > 4. or (
                now-self.last_seen > .65 and self.unseen > 16.)):
            self.distance = self.creep_at = None
            self.votes.clear()
            self.choice = None
            return
        # A road with a single way on is a bend, whatever the next sign says.
        self.choice = self.options[0] if len(self.options)==1 else (
            self.pending if self.pending in self.options else None)

    def finish(self, now):
        self.turned = self.choice
        self.distance = self.choice = self.pending = None
        self.votes.clear()
        self.errors.clear()
        self.side = self.lost = self.found = self.good = 0
        self.pose = None
        self.cool, self.steer = now+1., 0.
        self.creep_at = None
        self.curve_votes.clear()
        self.curve_until = -100.
        self.consume = True

    def exit_steering(self, k, obs, now):
        """Lead a growing bearing error only after a real turn, not a routine scan."""
        angles = self.exit_angles
        if (now >= self.exit_until or obs['source'] != 'DASH'
                or obs['linked'] < 2 or self.held_aim):
            angles.clear()
            return k
        x, s = self.aim
        bearing = math.atan2(x,s)
        if angles and (now-angles[-1][0] > .12 or abs(bearing-angles[-1][1]) > .18):
            angles.clear()
        angles.append((now,bearing))
        if len(angles) < 4 or abs(bearing) < .09:
            return k
        # The lookahead varies between 24 and 31 cm. Compare angles rather
        # than raw x so a change of radius alone cannot provoke steering.
        rates = [(b-a)/(tb-ta) for (ta,a),(tb,b) in zip(angles,list(angles)[1:])
                 if tb-ta > .01]
        if len(rates) < 3:
            return k
        rate = median(rates)
        if rate*bearing <= 0 or abs(rate) < .15 or abs(bearing) <= abs(angles[-2][1]):
            return k
        lead = clamp(.32*rate, .22)
        return 2*math.sin(bearing+lead)/math.hypot(x,s)

    def expected_turn(self):
        """Yaw rate (deg/s) and radius (cm) the wheels were told to make."""
        left, right = self.pair[0]-min(self.balance, 0), self.pair[1]+max(self.balance, 0)
        rate = abs(left-right)*CM_PER_PWM/TRACK
        return math.degrees(rate), min(200., (left+right)*CM_PER_PWM/2/max(rate, .01))

    def expected_motion(self, dt):
        """Forward cm and right yaw in degrees from the last command alone."""
        left, right = self.pair[0]-min(self.balance, 0), self.pair[1]+max(self.balance, 0)
        if not any(self.pair):
            return 0., 0.
        return (left+right)/2*CM_PER_PWM*dt, math.degrees((left-right)*CM_PER_PWM/TRACK)*dt

    def begin(self, path, now, square=None):
        """Plan the quarter circle from the measured distance and road heading."""
        x = yaw = 0.
        if path is not None:
            slope = float(path.slope(self.offset+10))
            if abs(slope) < .5:
                yaw = -math.degrees(math.atan(slope))
                x = clamp(-float(path.x(self.offset+10))+slope*(self.offset+10), 8.)
        if square is not None and abs(square) < 30:
            yaw = square    # the path may already curve into the turn
        self.side = {'RIGHT': 1, 'LEFT': -1}.get(self.choice, 0)
        self.pose = [x, -self.distance, yaw]
        self.turn_at, self.yaw, self.good, self.boost = now, 0., 0, 1.
        self.route = arc_route(self.side)

    def turn(self, path, obs, now, dt, motion, limit):
        """Track the planned route by dead reckoning, corrected by the square mat."""
        if self.pose is None:
            self.pose = [0., -TURN_RADIUS, 0.]
            self.route = arc_route(self.side)
        x, y, yaw = self.pose
        rate, _ = self.expected_turn()
        spin = math.copysign(rate, self.pair[0]-min(self.balance, 0)-self.pair[1]-max(self.balance, 0))
        expected = spin*dt
        moved = motion[1] if motion else expected
        ds = max(0., motion[0]) if motion else NOMINAL_SPEED*max(0, sum(self.pair)/2)/67.5*dt
        square = obs.get('square')
        turned = yaw+moved
        if square is not None:
            # The tape gives yaw modulo 90 degrees. The estimate picks the quadrant.
            error = (square-turned+45) % 90-45
            if abs(error) < 28:
                turned += .7*error
        middle = math.radians((yaw+turned)/2)
        x, y = x+ds*math.sin(middle), y+ds*math.cos(middle)
        # Push harder only when the measured rotation lags well behind the command.
        if dt and (square is not None or motion) and abs(expected) > 1.5:
            lagging = (turned-yaw)/expected < .45
            self.boost = min(1.35, self.boost+.03) if lagging else max(1., self.boost-.03)
        yaw = turned
        progress = self.side*yaw
        # Until the arc starts the junction may still be in view: keep correcting.
        junction = obs.get('junction')
        if junction and abs(yaw) < 20 and self.choice in junction['paths']:
            error = -junction['distance']-y
            if abs(error) < 8:
                y += .35*error
        if path is not None and abs(yaw) < 15 and y < -TURN_RADIUS-4 and obs['source'] != 'EDGE':
            slope = float(path.slope(self.offset+10))
            seen = slope*(self.offset+10)-float(path.x(self.offset+10))
            if abs(slope) < .4 and abs(seen-x) < 6:
                x += .3*(seen-x)
        self.pose = [x, y, yaw]
        self.yaw = progress if self.side else 0.
        self.distance = max(0., -y)
        lined_up = (path is not None and obs['source'] in ('DASH', 'EDGES')
                    and abs(path.slope(self.offset+10)) < .55
                    and abs(path.x(self.offset+10)) < 10)
        left_junction = progress >= 58 if self.side else y > 4
        self.good = self.good+1 if lined_up and left_junction else 0
        beyond = self.side*x > 32 if self.side else y > 34
        if (self.good >= 2 or beyond or progress > 125
                or now-self.turn_at >= TURN_MAX_SEC+max(0., self.lead)):
            turned_corner = bool(self.side)
            self.last_direction = self.side or self.last_direction
            self.finish(now)
            self.align_at = now
            if turned_corner:
                self.exit_until = now+3.5
            self.exit_angles.clear()
            self.recheck_until = -100.
            if path is None:
                return self.search(now,limit)
            self.steer = 0.
            return self.emit('ALIGN_EXIT', wheels(57,self.balance,0.),limit)
        gx, gy = look_ahead(self.route, x, y, TURN_LOOKAHEAD)
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        right, ahead = (gx-x)*c-(gy-y)*s, (gx-x)*s+(gy-y)*c
        self.aim = round(right, 2), round(ahead, 2)
        curvature = clamp(2*right/max(16., right*right+ahead*ahead), 1/7.)
        started = y > -TURN_RADIUS-.13*NOMINAL_SPEED*self.level/70
        if started and self.side:
            phase, level = 'TURN_'+self.choice, 70*self.boost
        else:
            phase, level = 'ADVANCE' if y < -TURN_RADIUS else 'CROSS', min(self.level, 64)
            curvature = clamp(curvature, .06)
        pair = wheels(level, self.balance, curvature, 0)    # a tight arc may stop the inner wheel
        age = now-self.started
        if age < .35:
            pair = launch_pair(pair, limit, self.balance, age, curvature*TRACK/2)
        return self.emit(phase, pair, limit)

    def step(self, path, obs, sign, now, motion, limit):
        self.consume = False
        if self.previous is None:
            self.started = self.previous = now
        dt = min(.2, max(0., now-self.previous))
        self.previous = now
        previous_aim, self.aim = self.aim, None
        was_held = getattr(self, 'held_aim', False)
        self.held_aim = False
        if self.state == 'READY' and not path:
            return self.emit('READY',(0,0),limit)
        if self.side or self.pose is not None:
            return self.turn(path,obs,now,dt,motion,limit)
        speed = NOMINAL_SPEED * self.level/70
        estimate = NOMINAL_SPEED*max(0,sum(self.pair)/2)/67.5
        ds = max(0.,motion[0]) if motion else dt*min(26,estimate)
        curve = obs.get('curve')
        self.remember_curve(curve,now)
        self.observe(obs['junction'], sign, now, ds)
        phase = 'FOLLOW'
        level = self.level
        if self.state == 'OBSERVE':
            self.started = now  # Leaving a standstill needs the launch pulse again.
        if self.distance is not None:
            phase = 'APPROACH'
            level = min(level,64)
            if (self.distance < self.offset+14 or path is None) and not self.choice:
                # The camera sees little vertically. A tall sign only drops into
                # view close up, so roll on slowly before stopping to observe.
                if self.creep_at is None:
                    self.creep_at = now
                if (self.pending or self.distance <= SIGN_CREEP_STOP_CM
                        or now-self.creep_at > SIGN_CREEP_MAX_SEC):
                    return self.emit('OBSERVE', (0,0), limit)
                phase, level = 'SEEK_SIGN', min(level,56)
                if path is None:
                    self.steer *= .65
                    return self.emit(phase,wheels(level,self.balance,self.steer),limit)
            # Commit once the junction is close, or as soon as the tape runs out.
            if self.choice and (self.distance < TURN_RADIUS+14 or
                                (path is None and self.distance < self.offset+45)):
                self.lead = (self.distance-TURN_RADIUS)/14
                self.begin(path, now, obs.get('square'))
                return self.turn(path,obs,now,0.,None,limit)
        if path is None:
            self.exit_angles.clear()
            # One promising exit observation may flicker before the next
            # measurement. Never repeat a spin pulse during this short gap.
            if (self.state == 'REACQUIRE' and now < self.recheck_until
                    and now < self.exit_until and self.recheck_frames > 0):
                self.recheck_frames -= 1
                return self.emit('REACQUIRE', self.pair, limit)
            self.found = 0
            return self.search(now, limit, motion, obs.get('hint'), obs.get('edge_heading'))
        self.recheck_frames = 0
        routes = (obs.get('junction') or {}).get('routes', {})
        k, self.aim = pursue(path, speed, self.offset, routes.get(self.choice))
        # A single contrary branch can be a fragmented inner edge. Retain
        # the last confirmed aim for one sample, never across a missing path.
        options = (obs.get('junction') or {}).get('paths', ())
        if (not was_held and previous_aim and self.choice and options and self.choice not in options
                and now < self.curve_until and abs(previous_aim[0]-self.aim[0]) > 8):
            self.aim = previous_aim
            x,s = previous_aim
            k = 2*x/(s*s+x*x)
            self.held_aim = True
        if self.lost:
            if self.found and abs(self.aim[0]-self.last_candidate)>5:
                self.found = 0
            self.last_candidate = self.aim[0]
            self.found += 1
            strong = obs['source']=='DASH' and obs['linked']>=3 and obs['confidence']>=.65
            needed = 1 if strong else (3 if obs['source']=='EDGE' else 2)
            if self.found < needed:
                if (now < self.exit_until and now > self.recheck_until+.5
                        and obs['source']=='DASH' and obs['linked']>=3
                        and obs['confidence']>=.50 and abs(self.aim[0])<=8):
                    self.recheck_until = now+.24
                    self.recheck_frames = 4
                # Cancel the scan immediately while confirming a weaker measurement.
                return self.emit('REACQUIRE',wheels(min(55,self.level), self.balance,
                                                    clamp(k,.055)),limit)
            self.lost = self.found = 0
            self.align_at = now
            self.errors.clear()
            self.steer = 0.
        if curve and self.distance is None:
            phase = 'CURVE_'+curve['direction']
        if now-self.align_at < .45:
            phase,level = 'ALIGN_EXIT',min(level,60)
        if obs['source']=='EDGE' or abs(path.bend(self.aim[1]))>.018:
            level = min(level,60)
        k = clamp(self.exit_steering(k,obs,now), .071)
        self.steer += clamp(.65*(k-self.steer), .028)
        if obs["source"] != "EDGE":
            self.errors.append(k)
        self.base = level
        pair = wheels(level,self.balance,self.steer)
        age = now-self.started
        if age < .35:
            pair = launch_pair(pair, limit, self.balance, age, self.steer*TRACK/2)
        return self.emit(phase,pair,limit)
