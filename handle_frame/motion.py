import cv2
import math
import numpy as np
from .perspective import SCALE, SIZE

RADIUS = 6.


class Motion:
    """Estimate relative floor motion on calibrated BEV, reject weak consensus."""
    def __init__(self, view):
        # Half size is precise enough (0.4 cm per pixel, tracked to a tenth of one).
        self.valid = cv2.erode(view.valid.astype('uint8'), np.ones((11,11),np.uint8))[::2, ::2].copy()
        self.pivot = (SIZE + SCALE*view.axle_offset_cm)/2
        self.prev = None

    def measure(self, bev, now, side, scanning=False, rate=91., radius=RADIUS):
        gray = cv2.cvtColor(cv2.resize(bev, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        prev, self.prev = self.prev, (gray, now)
        if prev is None:
            return None
        before, t = prev
        dt = now-t
        if not .015 < dt < .23:
            return None
        points = cv2.goodFeaturesToTrack(before, 50, .013, 5, mask=self.valid)
        if points is None or len(points)<6:
            return None
        params = dict(winSize=(13,13), maxLevel=2, criteria=(3,14,.03))
        guess = None
        if side:
            # Start the search from the turn the wheels were told to make.
            pivot = (SIZE/4+side*radius*SCALE/2, self.pivot)
            guess = cv2.transform(points, cv2.getRotationMatrix2D(pivot,side*rate*dt,1))
            params.update(flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        new, ok, err = cv2.calcOpticalFlowPyrLK(before,gray,points,guess,**params)
        back, rev, _ = cv2.calcOpticalFlowPyrLK(gray,before,new,points.copy() if side else None,**params)
        valid = (ok & rev).ravel().astype(bool) & (err.ravel()<23)
        valid &= np.linalg.norm((back-points).reshape(-1,2),axis=1)<.8
        a, b = points[valid,0], new[valid,0]
        if len(a)<6:
            return None
        mat, mask = cv2.estimateAffinePartial2D(a,b,ransacReprojThreshold=1.3,maxIters=120)
        if mat is None:
            return None
        idx = mask.ravel()>0
        a,b = a[idx],b[idx]
        if len(a)<max(6,.68*len(idx)) or np.linalg.norm(np.ptp(a,axis=0))<31:
            return None
        yaw = math.atan2(-mat[1,0], mat[0,0])
        if abs(math.hypot(*mat[0,:2])-1)>.048 or abs(math.degrees(yaw))>(195 if side or scanning else 65)*dt+1:
            return None
        # Remove rotation before measuring translation along the floor.
        dx = (a[:,0]-SIZE/4)*math.cos(yaw/2)+(a[:,1]-self.pivot)*math.sin(yaw/2)
        cm = float(np.median(b[:,1]-a[:,1]+2*dx*math.sin(yaw/2)))/(SCALE/2)
        if not side and not -1.0 <= cm <= dt*42+.5:
            return None
        return cm, math.degrees(yaw)
