"""PD tracking in image space, with a speed envelope and bounded output slew."""
import numpy as np
import config as cfg


class PDFeedforwardController:
    def __init__(self, **kwargs):
        self.reset()

    def reset(self):
        self.previous = None
        self.derivative = 0.
        self.heading = self.curvature = 0.
        self.confidence = 1.
        self.output = None
        self.state = None

    def set_geometry(self, heading, curvature, confidence):
        self.heading, self.curvature, self.confidence = heading, curvature, confidence

    def compute_wheel_speeds(self, error, dt, state='FOLLOW_LANE', locked_sign=None, assist=False, bend=None):
        if not np.isfinite([error,dt,self.heading,self.curvature]).all() or state=='SAFE_STOP':
            self.reset()
            return 0., 0.
        if state != self.state:
            self.previous = None
            self.derivative = 0.
            self.state = state
        dt = float(np.clip(dt,.005,.15))
        derivative = 0. if self.previous is None else (error-self.previous)/dt
        self.previous = error
        self.derivative = .8*self.derivative + .2*derivative
        heading_gain = 1.0 if state=='ALIGN_EXIT' else cfg.PD_HEADING_GAIN
        steer = float(np.clip(cfg.PD_KP*error+cfg.PD_KD*self.derivative+
                              heading_gain*self.heading+cfg.PD_FF_GAIN*self.curvature,
                              -cfg.TRACK_STEER_LIMIT,cfg.TRACK_STEER_LIMIT))
        base = cfg.APPROACH_SPEED if state!='FOLLOW_LANE' or locked_sign or self.confidence<.65 else cfg.BASE_SPEED
        speed = max(cfg.MIN_SPEED, base*(1.-.5*abs(steer)))
        goal = np.clip([speed*(1+steer),speed*(1-steer)],0,cfg.MAX_WHEEL_SPEED)
        if self.output is None:
            self.output = np.zeros(2)
        fall = cfg.PD_SLEW_SPEED_PER_SEC*dt
        rise = cfg.PD_START_SLEW_SPEED_PER_SEC*dt if assist else fall
        self.output += np.clip(goal-self.output,-fall,rise)
        return tuple(float(x) for x in self.output)
