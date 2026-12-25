"""Differential drive. Right is positive, distances in cm, times in seconds."""
from collections import deque
from statistics import median
from .pwm import launch_pair
from config import SIGN_CREEP_STOP_CM, SIGN_CREEP_MAX_SEC
import math

TRACK = 12.
NOMINAL_SPEED = 21.  # measured straight at 65/70. Other speeds are estimates.
TURN_RADIUS = TRACK/2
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


def wheels(level, balance, curvature):
    # First-order speed/PWM model around the loaded straight measurement.
    ratio = clamp(curvature*TRACK/2, 1.)
    left = round(level*(1+ratio)) + min(balance, 0)
    right = round(level*(1-ratio)) - max(balance, 0)
    return max(0,left), max(0,right)


class Guidance:
    def __init__(self, offset, level=70, balance=-5):
        self.offset, self.level, self.balance = offset, level, balance
        self.state = 'READY'
        self.pair = (0, 0)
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
        self.advance_at = self.creep_at = None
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

    def emit(self, phase, pair, limit):
        if not phase.startswith(('GUIDE_', 'SCAN_')):
            self.spin_boost = False
        self.state = phase
        self.pair = tuple(int(clamp(x, limit)) for x in pair)
        return self.pair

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
        if self.advance_at is not None and self.choice:
            return
        self.votes.append(junction)
        if junction:
            distance = junction['distance']
            related = [j for j in self.votes if j and abs(j['distance']-distance)<7]
            options = [label for label in ('LEFT','RIGHT','STRAIGHT')
                       if sum(label in j['paths'] for j in related)>=3]
            if options and (self.distance is None or abs(distance-self.distance)<10):
                self.distance = distance if self.distance is None else .6*self.distance+.4*distance
                self.options = options
                self.last_seen = now
        if self.distance is None:
            return
        if self.distance > self.offset+23 and now-self.last_seen > .65:
            self.distance = self.creep_at = None
            self.votes.clear()
            self.choice = None
            return
        self.choice = (self.pending if self.pending in self.options else None) if self.pending else (
            self.options[0] if len(self.options)==1 else None)

    def finish(self, now):
        self.distance = self.choice = self.pending = None
        self.votes.clear()
        self.errors.clear()
        self.side = self.lost = self.found = self.good = 0
        self.cool, self.steer = now+1., 0.
        self.advance_at = self.creep_at = None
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

    def turn(self, path, obs, now, dt, motion, limit):
        if self.state.startswith('TURN_'):
            self.yaw += self.side*motion[1] if motion else 90*dt
        self.good = self.good+1 if (path and obs['source'] in ('DASH','EDGES')
            and abs(path.slope(self.offset+10)) < .55
            and abs(path.x(self.offset+10)) < 10 and self.yaw >= 48) else 0
        if self.good >= 2 or self.yaw >= 84 or now-self.turn_at >= 1.:
            self.last_direction = self.side
            self.finish(now)
            self.align_at = now
            self.exit_until = now+3.5
            self.exit_angles.clear()
            self.recheck_until = -100.
            if path is None:
                return self.search(now,limit)
            return self.emit('ALIGN_EXIT', wheels(57,self.balance,0.),limit)
        # Pure pursuit on an axle-tangent quarter circle. At R=track/2
        # the inner wheel is stationary and the outside command is 140.
        pair = wheels(70,0,self.side/TURN_RADIUS)
        return self.emit('TURN_'+self.choice,pair,limit)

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
        if self.side:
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
        if self.advance_at is not None and now-self.advance_at > 3.2:
            # No progress through the blind zone. Retire the old distance and
            # reacquire without adding another forward pulse or forcing a turn.
            self.last_direction = {'RIGHT':1, 'LEFT':-1}.get(self.choice,self.last_direction)
            self.finish(now)
            if path is None:
                return self.search(now,limit,motion,obs.get('hint'),obs.get('edge_heading'),scan_only=True)
            self.align_at = now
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
            if self.distance <= TURN_RADIUS+.13*speed and self.choice:
                if self.choice == 'STRAIGHT':
                    self.finish(now)
                else:
                    self.side = 1 if self.choice == 'RIGHT' else -1
                    self.turn_at, self.yaw = now, 0.
                    return self.turn(path,obs,now,0,None,limit)
            elif self.choice and (self.advance_at is not None or self.distance < self.offset+12 or
                                  (path is None and self.distance < self.offset+23)):
                if self.advance_at is None:
                    self.advance_at = now
                # Once the entrance is hidden, do not steer toward transverse dashes.
                self.steer *= .65
                pair = wheels(level,self.balance,self.steer)
                if now-self.started < .35:
                    pair = launch_pair(pair,limit,self.balance,now-self.started,self.steer*TRACK/2)
                return self.emit('ADVANCE',pair,limit)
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
