"""Visual features only: dark markings, BEV, centre dashes and outer edges. No driving FSM."""
import cv2
import numpy as np
import config as cfg


class LaneFeatures:
    def __init__(self, frame_w=320, frame_h=240):
        self.frame_w, self.frame_h = frame_w, frame_h
        self.reset()

    def reset(self):
        self.searching = False
        self.state = "FOLLOW_LANE"
        self.stop_reason = None
        self.active_cmd = None
        self.timer = self.junction_timer = self.exit_timer = 0.
        self.lost = 0.
        self.good = 0
        top,bottom = getattr(cfg,"BEV_WIDTH_PRIOR",(.63,.79))
        slope = (bottom-top)/.60
        self.width_fit = np.array([0.,slope,top-.25*slope])
        self.width = bottom
        self.elapsed = 0.
        self.pair_at = None
        self.support_at = None
        self.outer_at = None
        self.dash_streak = 0
        self.dash_target = None
        self._local_dash = None
        self.dash_reference = None
        self.dash_anchor = None
        self.dash_candidate = None
        self.arc_track = None
        self.approach_hint = None
        self.corner_track = None
        self.outer_seed = None
        self.cross_upper = {}
        self.corner_rotated = False
        self.exit_candidate = None
        self.bend_side = None
        self.bend_at = -10.
        self.bend_frames = 0
        self.bend_since = None
        self.history = {}
        self.single_track = None
        self.width_initialized = False
        self.last_error = 0.
        self.last_heading = self.last_curvature = 0.
        self.prev_target_x = self.frame_w / 2
        self.last_debug = {}
        self.turn_evidence = False
        self._reset_geometry()
        self.driving = True
        self._matrix_shape = None
        self.smoothed = None

    def _reset_geometry(self):
        self.entry_votes = self.exit_votes = 0
        self.wait_side = None
        self.wait_start = self.wait_progress = None
        self.wait_depth = 0.
        self.turn_progress = self.peak_angle = 0.
        self.angle_origin = None
        self.angle_votes = 0
        self.approach_depth = 0.
        self.approach_progress = None
        self.exit_x = None
        self.entry_direction = None
        self.exit_edge_track = None
        self.align_best = None





    @staticmethod
    def _projection(points,h,w):
        src = np.float32(points) * np.float32((w-1,h-1))
        dst = np.float32(((0,0),(w-1,0),(w-1,h-1),(0,h-1)))
        matrix = cv2.getPerspectiveTransform(src,dst)
        visible = cv2.warpPerspective(np.full((h,w),255,np.uint8),matrix,(w,h))
        invalid = cv2.erode(visible,np.ones((5,5),np.uint8)) < 250
        return matrix,cv2.getPerspectiveTransform(dst,src),invalid

    def _warp(self, frame):
        h, w = frame.shape[:2]
        if self._matrix_shape != (h, w):
            near = getattr(cfg,"BEV_SRC",((.06,.30),(.94,.30),(1.08,.94),(-.08,.94)))
            far = getattr(cfg,"BEV_FAR_SRC",((.12,.18),(.88,.18),(1.14,.70),(-.14,.70)))
            self.matrix,self.inverse,self.invalid = self._projection(near,h,w)
            self.far_matrix,self.far_inverse,self.far_invalid = self._projection(far,h,w)
            # Keep the upper corners where a wide road exits the camera.
            # The two BEV crops are narrower than this source-image ROI.
            self.roi = np.zeros((h,w),np.uint8)
            polygon = np.array([[.005,.01],[.995,.01],[1.06,1.],[-.06,1.]])
            cv2.fillConvexPoly(self.roi,np.rint(polygon*(w-1,h-1)).astype(np.int32),255)
            self.paint_kernel = cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
            size = max(15,int(.14*w)|1)
            self.background_kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(size,size))
            for transform,invalid in ((self.matrix,self.invalid),(self.far_matrix,self.far_invalid)):
                invalid |= cv2.warpPerspective(self.roi,transform,(w,h)) < 250
            self._matrix_shape = (h,w)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.raw_gray = gray
        self.gray = cv2.GaussianBlur(gray, (5,5), 0)
        self.black = None
        self.contrast = None
        self.adaptive = None
        if getattr(cfg,"LANE_MARKING_DARK",True):
            # A broad shadow is dark but has little local contrast. Reject it
            # before the horizontal-bar test can label it a junction.
            diff = cv2.morphologyEx(self.gray,cv2.MORPH_BLACKHAT,self.background_kernel)
            self.contrast = cv2.compare(diff,cv2.convertScaleAbs(self.gray,alpha=.10,beta=7),cv2.CMP_GT)
            # A low-contrast grey strip in glare can be much brighter than
            # the global threshold. Keep local contrast, not the absolute HSV.
            local = cv2.adaptiveThreshold(self.gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,
                                          cv2.THRESH_BINARY_INV,max(15,int(.12*w)|1),7)
            local = cv2.bitwise_and(local,cv2.compare(diff,12,cv2.CMP_GT))
            local = cv2.morphologyEx(local,cv2.MORPH_OPEN,np.ones((2,4),np.uint8))
            self.adaptive = cv2.bitwise_and(local,self.roi)
            dark = cv2.inRange(cv2.cvtColor(frame,cv2.COLOR_BGR2HSV),(0,0,0),(179,50,65))
            # Discard hairline grout before expansion can turn it into tape.
            dark = cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((1,3),np.uint8))
            self.black = self._thicken(cv2.bitwise_and(dark,self.contrast))
        return self._mask(self.matrix,self.invalid)

    def _thicken(self,mask):
        # A single pixel of expansion rescues thin paint without closing dash gaps.
        return cv2.bitwise_and(cv2.dilate(cv2.bitwise_and(mask,self.roi),self.paint_kernel),self.roi)

    def _mask(self,matrix,invalid):
        h,w = self.gray.shape
        bird = cv2.warpPerspective(self.gray, matrix, (w,h))
        threshold, _ = cv2.threshold(bird, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        threshold = np.clip(threshold, 60, 195)
        if getattr(cfg, "LANE_MARKING_DARK", True):
            mask = (bird < threshold).astype(np.uint8)
            # Preserve narrow dark tape softened by the grey-image blur.
            dark = cv2.warpPerspective(self.black,matrix,(w,h),flags=cv2.INTER_NEAREST)
            local = cv2.warpPerspective(self.contrast,matrix,(w,h),flags=cv2.INTER_NEAREST)
            mask[local == 0] = 0
            mask[dark > 0] = 1
        else:
            mask = (bird > threshold).astype(np.uint8)
        # Homography may sample beyond the sensor. Missing pixels are never markings.
        mask[invalid] = 0
        # Exclude warp boundary pixels.
        mask[:, :3] = mask[:, -3:] = 0
        return mask

    @staticmethod
    def _scan_tracks(mask):
        """Follow runs across 15 bands, independent of any bottom histogram peak."""
        h,w = mask.shape
        levels = 15
        rows = ((np.arange(levels)+.5)*h/levels).astype(int)[::-1]
        # Pool a band around each row to avoid sampling the same dash gap
        # repeatedly. Continuity is checked on the original unpooled mask.
        dy = max(1,h//60)
        sample = mask[rows-dy]+mask[rows]+mask[rows+dy]
        sample += mask[rows-dy//2]+mask[rows+dy//2]
        transitions = np.diff(np.pad((sample>=2).astype(np.int8),((0,0),(1,1))),axis=1)
        idx,lo = np.where(transitions==1)
        hi = np.where(transitions==-1)[1]
        runs = [[] for _ in rows]
        for k,x0,x1 in zip(idx.tolist(),lo.tolist(),hi.tolist()):
            if max(3,.010*w) <= x1-x0 <= .125*w:
                runs[k].append(((x0+x1-1)*.5,x1-x0))
        tracks = []
        for k,band in enumerate(runs):
            if not band or len(band)>10:
                continue
            # Predict only within the current frame. Assign every run once.
            links = []
            for j,line in enumerate(tracks):
                last,x,span = line[-1]
                gap = k-last
                if gap>5:
                    continue
                velocity = 0.
                if len(line)>1:
                    pk,px,_ = line[-2]
                    velocity = max(-.06*w,min(.06*w,(x-px)/(last-pk)))
                for i,(u,b) in enumerate(band):
                    diff = abs(x+gap*velocity-u)
                    if diff <= w*(.045+.017*gap) and max(b,span)<=3*min(b,span):
                        links.append((diff+.20*abs(span-b)+.012*w*gap,j,i))
            used,assigned = set(),set()
            for _,j,i in sorted(links):
                if j not in used and i not in assigned:
                    tracks[j].append((k,*band[i]))
                    used.add(j)
                    assigned.add(i)
            for i,(u,b) in enumerate(band):
                if i not in assigned:
                    tracks.append([(k,u,b)])
        return [[(rows[k]/(h-1),x/(w-1)) for k,x,_ in line]
                for line in tracks if len(line)>=5]

    def _fit_track(self,mask,points):
        h,w = mask.shape
        p = np.asarray(points)
        if np.ptp(p[:,0]) < .40:
            return None
        fit = np.polyfit(p[:,0],p[:,1],2)
        keep = np.abs(np.polyval(fit,p[:,0])-p[:,1]) < .034
        if keep.sum() < 5 or np.ptp(p[keep,0]) < .40:
            return None
        if not keep.all():
            fit = np.polyfit(p[keep,0],p[keep,1],2)
        if np.max(np.abs(np.polyval(fit,p[keep,0])-p[keep,1])) > .035:
            return None
        # Measure marking continuity along the fitted curve. Dashed centre
        # markings can populate many windows but still have large vertical gaps.
        yy = np.arange(int(.12*h),h)
        xx = np.rint(np.polyval(fit,yy/(h-1))*(w-1)).astype(int)
        occupancy = np.zeros(len(yy),bool)
        for dx in range(-4,5):
            columns = xx+dx
            inside = (columns >= 0) & (columns < w)
            occupancy[inside] |= mask[yy[inside],columns[inside]] > 0
        coverage = float(occupancy.mean())
        padded = np.r_[True,occupancy,True]
        changes = np.flatnonzero(np.diff(padded.astype(int)))
        max_gap = max((b-a for a,b in changes.reshape(-1,2)),default=0)/h
        solid = coverage >= getattr(cfg,"BEV_SOLID_COVERAGE",.72) and max_gap < .18
        # Multiple regular gaps inside the observed span distinguish a
        # high-duty-cycle dashed stripe from a boundary clipped at the end.
        if sum(1 for a,b in changes.reshape(-1,2)
               if a>0 and b<len(yy) and b-a>=.045*h)>=2:
            solid = False
        if not solid:
            transitions = np.flatnonzero(np.diff(np.r_[0,occupancy,0])).reshape(-1,2)
            runs = [(a,b) for a,b in transitions if b-a >= .04*h]
            if not any(a2-b1 >= .055*h for (_,b1),(a2,_) in zip(runs,runs[1:])):
                return None  # a clipped solid boundary is not a centre dash
        return fit, float(keep.sum()/15), solid

    @staticmethod
    def _middle_mark(left,right,dashed):
        rows = [.30,.55,.80]
        mid = (left+right)*.5
        width = np.polyval(right-left,rows)
        aligned = [p for p in dashed if np.all(abs(np.polyval(p-mid,rows))<.15*width)]
        return aligned[0] if len(aligned)==1 else None

    def _find_edges(self,mask,far=False):
        candidates = []
        dashed = []
        for points in self._scan_tracks(mask):
            track = self._fit_track(mask,points)
            if track is not None:
                fit,score,solid = track
                if not solid:
                    dashed.append(fit)
                    continue
                if all(abs(np.polyval(fit,.85)-np.polyval(f,.85)) > .08 for f,s in candidates):
                    candidates.append((fit,score))
        candidates.sort(key=lambda item: np.polyval(item[0],.85))
        pair = None
        cost = float("inf")
        reference = self.prev_target_x / max(mask.shape[1]-1,1)
        for i,(lf,ls) in enumerate(candidates):
            for rf,rs in candidates[i+1:]:
                widths = np.polyval(rf-lf, [.25,.55,.85])
                if np.min(widths) < .32 or np.max(widths) > .94 or np.ptp(widths) > .22:
                    continue
                mid = np.polyval((lf+rf)/2,.85)
                if not far and self.width_initialized and widths[-1] < .68*self.width:
                    continue  # reject half-road pairs involving the centre stripe
                value = abs(mid-reference) + .5*abs(np.median(widths)-self.width)
                if self._middle_mark(lf,rf,dashed) is not None:
                    value -= .16
                if value < cost:
                    pair,cost = (lf,rf,min(ls,rs)),value
        return pair,candidates,dashed

    def _smooth_center(self,fit,source,dt):
        """Filter jitter within one projection, never synthesize a missing lane."""
        if self.smoothed is not None and 0 < dt < .16:
            previous,space = self.smoothed
            if space == source:
                jump = np.max(np.abs(np.polyval(fit-previous,[.35,.55,.80])))
                if jump < .10:
                    tau = .018 if jump>.035 or abs(fit[0])>.12 else .056
                    fit = previous + (1.-np.exp(-dt/tau))*(fit-previous)
        self.smoothed = fit.copy(),source
        return fit

    def _cross_path(self,mask):
        """Scan vertically for a side corridor. Never authorize a turn here."""
        h,w = mask.shape
        tracks = self._scan_tracks(mask.T)
        for side in ("LEFT","RIGHT"):
            columns = np.linspace(.08,.39,6) if side=="LEFT" else np.linspace(.61,.92,6)
            spans = []
            for track in tracks:
                pts = np.asarray(track)
                if pts[:,0].min()>columns[0]+.06 or pts[:,0].max()<columns[-1]-.06:
                    continue
                p = np.polyfit(pts[:,0],pts[:,1],1)
                if abs(p[0])<.40 and np.max(abs(np.polyval(p,pts[:,0])-pts[:,1]))<.045:
                    spans.append(np.polyval(p,columns))
            for i,a in enumerate(spans):
                for b in spans[i+1:]:
                    width = abs(b-a)
                    if width.min()>.33 and width.max()<.91 and np.ptp(width)<.10:
                        self.cross_upper[side]=np.float32(np.column_stack((columns*(w-1),np.minimum(a,b)*(h-1))))
                        yield side,np.int32(np.column_stack((columns*(w-1),(a+b)*.5*(h-1))))

    def _near_fit(self,fit):
        """Transfer a far boundary through the image to the near coordinate system."""
        scale = np.float32((self.frame_w-1,self.frame_h-1))
        y = np.linspace(.36,.97,12)
        pts = np.float32(np.column_stack((np.polyval(fit,y),y))) * scale
        mapped = cv2.perspectiveTransform(pts[None],self.matrix @ self.far_inverse)[0]/scale
        # Linear extrapolation avoids amplifying curvature outside the overlap.
        return np.r_[0.,np.polyfit(mapped[:,1],mapped[:,0],1)]

    def _learn(self,left,right):
        rows = np.array([.25,.55,.85])
        widths = np.polyval(right-left,rows)
        if widths.min() < .25 or widths.max() > 1.35 or np.ptp(widths) > .40:
            return
        if self.width_initialized and not .70*self.width <= widths[-1] <= 1.30*self.width:
            return
        slope = (widths[2]-widths[0])/.60
        profile = np.array([0.,slope,widths.mean()-.55*slope])
        alpha = .15 if self.width_initialized else 1.
        self.width_fit += alpha*(profile-self.width_fit)
        self.width = float(np.polyval(self.width_fit,.85))
        self.width_initialized = True
        self.pair_at = self.elapsed
        self.outer_at = self.elapsed
        self.dash_anchor = None
        self.support_at = None
        self.history = {"LEFT":(left,self.elapsed),"RIGHT":(right,self.elapsed)}

    def _single(self,candidates,dashed):
        # Predictions never refresh pair_at or the missing edge's timestamp.
        rows = np.array([.35,.55,.80])
        options = []
        for fit,score in candidates:
            if score < .7:
                continue
            for name,sign in (("LEFT",1),("RIGHT",-1)):
                center = fit + sign*self.width_fit/2
                prev = self.history.get(name)
                if prev is not None and self.elapsed-prev[1] <= .30:
                    distance = np.mean(np.abs(np.polyval(fit-prev[0],rows)))
                else:
                    distance = abs(np.polyval(center,.55)-self.prev_target_x/(self.frame_w-1))
                # A fragmented centre marking can corroborate a solid edge only.
                tolerance = min(.13,.18*self.width)
                support = any(np.max(np.abs(np.polyval(d-center,rows))) < tolerance for d in dashed)
                # A stripe close to a recently measured edge should keep its
                # identity even if the inferred centre crosses the image axis.
                other=self.history.get('RIGHT' if name=='LEFT' else 'LEFT')
                if other is not None and self.elapsed-other[1]<=cfg.EDGE_MEMORY_SEC:
                    opposite=np.max(abs(np.polyval(fit-other[0],rows)))
                    if opposite<.075 and not support:
                        continue
                cost = distance - .04*support - .03*score
                options.append((cost,name,fit,center,score,support))
        options.sort(key=lambda item:item[0])
        if not options or (len(options)>1 and options[1][0]-options[0][0] < .035):
            return None
        _,name,fit,center,score,support = options[0]
        # A current, geometrically fitted edge remains usable regardless
        # of how long the opposite edge has been absent.
        previous=self.history.get(name)
        if previous and 0 < self.elapsed-previous[1] < .10 and not support:
            gap=np.max(abs(np.polyval(fit-previous[0],rows)))
            if gap<.12:
                fit=.68*fit+.32*previous[0]
                center=fit+(1 if name=='LEFT' else -1)*self.width_fit/2
        self.history[name] = fit,self.elapsed
        return name,center,min(.64,.62*score+.04*support),support

    def _stable_edge(self,side,center,confidence,dt):
        if dt>=.16 or confidence<.53 and side is not None:
            self.single_track=None
            return 0
        if side is None or center is None:
            if self.single_track and self.elapsed-self.single_track[0]>.12:
                self.single_track=None
            return 0
        positions=np.polyval(center,[.35,.55,.8])
        if not np.isfinite(positions).all():
            self.single_track=None
            return 0
        previous=self.single_track
        stable=bool(previous and self.elapsed-previous[0]<.16 and side==previous[1]
                    and max(abs(positions-previous[2]))<.06)
        count=previous[3]+1 if stable else 1
        self.single_track=self.elapsed,side,positions,count
        return count

    def _outgoing_edge(self,candidates):
        """Track the expected outgoing edge only after verified turn rotation."""
        if (self.state not in ('TURN_LEFT','TURN_RIGHT','ALIGN_EXIT')
                or not self.corner_rotated or not self.turn_evidence
                or self.active_cmd not in ('LEFT','RIGHT')):
            self.exit_edge_track=None
            return None,False
        choices=[]
        rows=np.array([.35,.55,.85])
        for edge,score in candidates:
            if score<.82:continue
            positions=np.polyval(edge,rows)
            if not np.isfinite(positions).all():continue
            # Which edge remains visible depends on the vehicle's position
            # in the outgoing road. Resolve it from the current image.
            if -.45<positions[1]<.45:side='LEFT'
            elif .55<positions[1]<1.45:side='RIGHT'
            else:continue
            center=edge+(.5 if side=='LEFT' else -.5)*self.width_fit
            x=float(np.polyval(center,.55))
            slope=float(1.1*center[0]+center[1])
            if not -.06<x<1.06 or abs(slope)>1.5:continue
            choices.append((abs(x-.5),edge,center,score,positions,side))
        choices.sort(key=lambda a:a[0])
        if not choices or (len(choices)>1 and choices[1][0]-choices[0][0]<.08):
            self.exit_edge_track=None
            return None,False
        _,edge,center,score,positions,side=choices[0]
        prev=self.exit_edge_track
        stable=bool(prev and self.elapsed-prev[0]<.16 and prev[1]==side
                    and max(abs(positions-prev[2]))<.08)
        count=prev[3]+1 if stable else 1
        self.exit_edge_track=self.elapsed,side,positions,count
        return ((side,edge,center,min(.64,.62*score)) if count>=3 else None),True

    def _paint_segments(self):
        t,_ = cv2.threshold(self.gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        if getattr(cfg,"LANE_MARKING_DARK",True):
            mask = (self.gray <= np.clip(t,60,165)).astype(np.uint8)
            mask = cv2.bitwise_and(mask,self.contrast)
        else:
            mask = (self.gray > np.clip(t,90,195)).astype(np.uint8)
        self.paint = cv2.bitwise_and(mask,self.roi)
        return cv2.findContours(self.paint,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]

    def _outer_corner(self,boxes,foot,tip,right):
        """Require a connected outer stripe running both above and beside the arc."""
        h,w = self.gray.shape
        for (x,y,b,a),c in boxes:
            if b < .46*w or a < .36*h or y > tip[1]-.16*h:
                continue
            if (x > foot[0]-.16*w if right else x+b < foot[0]+.16*w):
                continue
            if not x < tip[0] < x+b or not y < foot[1] < y+a:
                continue
            if cv2.contourArea(c) > .28*b*a:
                continue
            # Filled contour support in both arms, independent of the arc itself.
            strip = np.zeros((a,b),np.uint8)
            cv2.drawContours(strip,[c],-1,1,cv2.FILLED,offset=(-x,-y))
            top = strip[:int(tip[1]-y-.10*h)]
            side = strip[:, :int(foot[0]-x-.10*w)] if right else strip[:, int(foot[0]-x+.10*w):]
            if (np.count_nonzero(top.sum(axis=0)>=.014*h) >= .40*w and
                    np.count_nonzero(side.sum(axis=1)>=.016*w) >= .30*h):
                return True
        return False

    def _bend(self,contours):
        """Validate a visible elbow against a dash, the outer corner or a recent fit."""
        h,w = self.gray.shape
        boxes = [(cv2.boundingRect(c),c) for c in contours if len(c)>=4]
        if len(boxes)>80:
            return None
        found = []
        for (x,y,b,a),c in boxes:
            # The same elbow appears taller near the axle. Allow a cropped
            # horizontal end only as a continuation of an actual tracked arc.
            depth = (y+.5*a)/h
            clipped = y+a >= h-1
            if not (.115*w <= b <= (.36+.14*depth)*w and .05*h <= a <= (.34+.19*depth)*h
                    and .82 <= b/a <= (4.4 if clipped else 3.2) and .018*h < y < .91*h
                    and .10 < cv2.contourArea(c)/(b*a) < (.56 if clipped else .42)):
                continue
            pts = c[:,0,:]
            foot = pts[pts[:,1] >= y+.78*a].mean(axis=0)
            if not np.isfinite(foot).all() or abs(foot[0]-x-b/2) < (.18 if clipped else .24)*b:
                continue
            right = foot[0] < x+b/2
            tip = pts[pts[:,0] >= x+.82*b if right else pts[:,0] <= x+.18*b].mean(axis=0)
            if tip[1] > y+(.42 if clipped else .32)*a or not .08*w < foot[0] < .92*w:
                continue
            # Both a straight diagonal and a corner of a rectangular object
            # must fail. The middle of the painted arc bows above the chord.
            middle = pts[(pts[:,0] >= x+.30*b)&(pts[:,0] <= x+.70*b)]
            if not len(middle) or middle[:,1].mean() > y+(.53 if clipped else .46)*a:
                continue
            direction = "RIGHT" if right else "LEFT"
            tracked = False
            if self.arc_track is not None:
                stamp,side,old_foot,old_tip = self.arc_track
                tracked = (direction == side and self.elapsed-stamp <= .16
                           and np.linalg.norm((foot-old_foot)/(w,h)) < .14
                           and np.linalg.norm((tip-old_tip)/(w,h)) < .14)
            neighbour = False
            for (u,v,bw,bh),other in boxes:
                if not (.018*w < bw < .22*w and .025*h < bh < .25*h
                        and cv2.contourArea(other) > .44*bw*bh):
                    continue
                below = (0 < v-y-a < .36*h and abs(u+bw/2-foot[0]) < .14*w
                         and bh >= .75*bw)
                beyond = (0 < (u-x-b if right else x-u-bw) < .35*w
                          and abs(v+bh/2-tip[1]) < .10*h and bw >= 1.6*bh)
                if below or beyond:
                    neighbour = True
                    break
            if tracked or (not clipped and y<.80*h and (neighbour or self._outer_corner(boxes,foot,tip,right))):
                found.append((direction,foot,tip,c))
        return found[0] if len(found)==1 else None

    def _arc_preview(self,foot,tip,stroke):
        """Fit the centre of the painted elbow in BEV, including its horizontal end."""
        h,w = self.gray.shape
        x,y,b,a = cv2.boundingRect(stroke)
        patch = np.zeros((a,b),np.uint8)
        cv2.drawContours(patch,[stroke],-1,1,cv2.FILLED,offset=(-x,-y))
        rows,cols = np.nonzero(patch)
        pixels = np.float32(np.vstack((foot,tip,np.column_stack((cols+x,rows+y)))))
        points = cv2.perspectiveTransform(pixels[None],self.matrix)[0]/(w-1,h-1)
        start,end = points[:2]
        chord = end-start
        if abs(chord[0]) < .06 or chord[1] > -.05:
            return None
        # Parameterize by progress along the chord, avoiding a vertical
        # x(y) fit as the road turns sideways. Fit only the perpendicular
        # displacement. Both ends are constrained to the observed stroke.
        normal = np.array([chord[1],-chord[0]])
        coords = (points[2:]-start) @ np.column_stack((chord,normal)) / (chord @ chord)
        t,offset = coords.T
        keep = (t>.05)&(t<.95)
        u = 4*t[keep]*(1-t[keep])
        if len(u)<12 or np.ptp(t[keep])<.65:
            return None
        bow = float(u @ offset[keep] / (u @ u))
        if not .045 < np.sign(chord[0])*bow < .48:
            return None
        ts = np.linspace(0.,1.,21)[:,None]
        path = start + ts*chord + 4*ts*(1-ts)*bow*normal
        # Heading along the entrance and signed tangent change over the arc.
        delta = path[13]-path[3]
        heading = float(np.clip(np.arctan2(delta[0],-delta[1]),-.9,.9))
        # Integrated curvature (signed tangent change), not inverse metres.
        turn_angle = float(2*np.arctan(4*bow))
        return path,heading,turn_angle

    def _fragmented_bend(self,contours):
        """Join short glare gaps only beside a real corner or a recent arc."""
        h,w = self.gray.shape
        tracked = self.arc_track is not None and self.elapsed-self.arc_track[0]<=.16
        if not tracked and not any(b>.46*w and a>.36*h and cv2.contourArea(c)<.28*a*b
                                   for c in contours for x,y,b,a in [cv2.boundingRect(c)]):
            return None
        size = max(5,int(w*.032)|1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
        joined = cv2.morphologyEx(self.paint,cv2.MORPH_CLOSE,kernel)
        strokes = cv2.findContours(joined,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        hint = self._bend(strokes)
        if hint is None:
            return None
        direction,foot,tip,c = hint
        if tracked and direction!=self.arc_track[1]:
            return None
        x,y,b,a = cv2.boundingRect(c)
        support = np.zeros((a,b),np.uint8)
        cv2.drawContours(support,[c],-1,1,cv2.FILLED,offset=(-x,-y))
        original = self.paint[y:y+a,x:x+b] & support
        if original.sum()<.65*support.sum() or np.count_nonzero(original.any(axis=0))<.75*b:
            return None
        if not tracked and self._arc_preview(foot,tip,c) is None:
            return None
        return hint

    def _exit_dash(self,contours,tip,direction):
        """Check a horizontal dash beyond a confirmed elbow using vertical scans."""
        h,w = self.gray.shape
        side = 1 if direction=="RIGHT" else -1
        matches = []
        for c in contours:
            x,y,b,a = cv2.boundingRect(c)
            if not (.07*w < b < .24*w and .024*h < a < .105*h and b>=2.1*a
                    and x>1 and y>2 and x+b<w-1 and cv2.contourArea(c)>.52*b*a):
                continue
            gap = side*((x if side>0 else x+b)-tip[0])
            if not .025*w<gap<.34*w or abs(y+.5*a-tip[1])>.08*h:
                continue
            columns = np.rint(np.linspace(x+.15*b,x+.85*b,7)).astype(int)
            lines = self.paint[y:y+a,columns]
            ok = lines.sum(axis=0)>.48*a
            if ok.sum()<5:
                continue
            mid = y+.5*(lines.argmax(axis=0)+a-1-lines[::-1].argmax(axis=0))
            if np.ptp(mid[ok])>.6*a:
                continue
            matches.append((np.median(columns[ok]),np.median(mid[ok])))
        return matches[0] if len(matches)==1 else None

    @staticmethod
    def _preview_row(left,right):
        # Move the target forward only when both measured boundaries bend
        # together. Linear fits, divergent branches and weak edges stay local.
        a,b = left[0],right[0]
        if a*b <= 0:
            return .55
        strength = np.clip((min(abs(a),abs(b))-.045)/.16,0.,1.)
        return float(.55-.15*strength)

    @staticmethod
    def ground_point(uv):
        corners=np.float32(cfg.GROUND_CORNERS)
        far,near=cfg.GROUND_DISTANCES_CM
        if not far>near>=0 or corners.shape!=(4,2) or not cv2.isContourConvex(corners):
            return None
        if cv2.pointPolygonTest(corners,tuple(map(float,uv)),False)<0:
            return None
        r=cfg.ROAD_WIDTH_CM/2
        transform=cv2.getPerspectiveTransform(corners,np.float32([[-r,far],[r,far],[r,near],[-r,near]]))
        x,y=cv2.perspectiveTransform(np.float32([[uv]]),transform)[0,0]
        return float(x),float(y+cfg.CAMERA_FORWARD_CM)

    def _diagonal(self,contours):
        # In a sideways view fit y(x), not x(y). This is a search cue only.
        h,w=self.paint.shape
        marks=[]
        for c in contours:
            x,y,b,a=cv2.boundingRect(c)
            if y<.32*h or not .07*w<b<.29*w or a<.04*h:
                continue
            _,(u,v),angle=cv2.minAreaRect(c)
            short,long=sorted((u,v))
            if not (.025*w<short<.10*w and 1.75< long/short <5.8):
                continue
            m=cv2.moments(c)
            if m['m00']<.60*short*long:
                continue
            angle=(angle+(90 if u>=v else 0))%180-90
            if 9<abs(angle)<49:
                marks.append((m['m10']/m['m00'],m['m01']/m['m00'],angle))
        if not 2<=len(marks)<=6:
            return None
        marks.sort()
        found=[]
        for i,(x,y,a) in enumerate(marks):
            for u,v,b in marks[i+1:]:
                if u-x<.22*w or max(y,v)<.74*h:
                    continue
                slope=(v-y)/(u-x)
                angle=np.degrees(np.arctan(slope))
                if not 12<abs(angle)<45 or max(abs(angle-a),abs(angle-b))>10:
                    continue
                # Look for a continuous outer stripe roughly parallel above the dashes.
                offsets=[]
                for col in np.linspace(.10*w,.90*w,11).astype(int):
                    ref=y+slope*(col-x)
                    lo=max(0,int(ref-.57*h))
                    hi=min(h,int(ref-.19*h))
                    if hi<=lo:continue
                    band=self.paint[lo:hi,col-2:col+3].sum(axis=1)>=3
                    edges=np.flatnonzero(np.diff(np.r_[False,band,False]))
                    runs=[ref-lo-(l+r)/2 for l,r in edges.reshape(-1,2)
                          if .014*h<=r-l<=.095*h]
                    if len(runs)==1:offsets.append(runs[0])
                if len(offsets)>=7 and np.ptp(offsets)<.19*h:
                    found.append(((round(x),round(y)),(round(u),round(v)),
                                  'RIGHT' if slope<0 else 'LEFT'))
        return found[0] if len(found)==1 else None

    def _dash_line(self,contours,oblique=False):
        """Group distinct paint segments before the BEV crop removes distant ones."""
        h,w = self.gray.shape
        segments = []
        for c in contours:
            x,y,b,a = cv2.boundingRect(c)
            clipped = y+a >= h-1 or y <= .015*h
            depth = (y+.5*a)/h
            # Perspective enlarges lower dashes, and oblique dashes have
            # wider boxes. Require a narrow painted stripe inside each box.
            if not (.019*w <= b <= (.083+.091*depth)*w
                    and .032*h <= a <= (.16+.22*depth)*h
                    and (.40 if clipped else .45 if oblique else .67) <= a/b <= 3.8
                    and x > 0 and x+b < w and y > 0):
                continue
            if b>.11*w and min(cv2.minAreaRect(c)[1]) > (.045+.074*depth)*w:
                continue
            m = cv2.moments(c)
            if m["m00"] < .47*a*b:
                if not oblique or m["m00"] < .32*a*b:
                    continue
                short,long=sorted(cv2.minAreaRect(c)[1])
                if short<3 or not 1.3*short<=long<=5*short or m["m00"]<.65*short*long:
                    continue
            segments.append((m["m10"]/m["m00"],m["m01"]/m["m00"],y,y+a,b))
        if not 2 <= len(segments) <= 12:
            return None
        segments.sort(key=lambda s:s[1])
        pixels = np.float32([s[:2] for s in segments])
        pts = cv2.perspectiveTransform(pixels[None],self.matrix)[0]/(w-1,h-1)
        xs,ys = pts.T
        groups = set()
        for i in range(len(pts)-1):
            for j in range(i+1,len(pts)):
                if ys[j]-ys[i] < .26 or ys[j] < .16:
                    continue
                slope = (xs[j]-xs[i])/(ys[j]-ys[i])
                if abs(slope) > (.98 if oblique else .55):
                    continue
                ids = tuple(np.flatnonzero(abs(xs-xs[i]-slope*(ys-ys[i])) < .036))
                # A broken reflection alongside the lowest dash can land on
                # the same line. Score coherent runs, not the whole column.
                runs = [[ids[0]]]
                for a,b in zip(ids,ids[1:]):
                    if (segments[b][2]-segments[a][3] < .024*h
                            or not .6 <= segments[b][4]/segments[a][4] <= 2.6):
                        runs.append([])
                    runs[-1].append(b)
                for run in runs:
                    if oblique:
                        # Require near, mid and far evidence on the same fitted stripe.
                        rows=pixels[run,1]/h
                        if (len(run)<3 or abs(slope)<.35 or rows[0]>.47
                                or rows[-1]<.67 or not np.any((rows[1:-1]>.39)&(rows[1:-1]<.80))
                                or rows[-1]-rows[0]<.30):
                            continue
                    if len(run)<2 or ys[run[-1]]-ys[run[0]]<.26:
                        continue
                    if len(run)==2 and (len(runs)>1 or ys[run[-1]]<.20):
                        continue
                    if len(run)>=3 and ys[run[-1]]<.16:
                        continue
                    groups.add(tuple(run))
        if not groups:
            return None
        longest = max(map(len,groups))
        best = [g for g in groups if len(g)==longest]
        if len(best)>1:
            # A clipped blob can form a second hypothesis sharing the same
            # upper dashes. Prefer the complete chain; reject parallel rows.
            full = [g for g in best if segments[g[-1]][3]<h-1]
            if (len(full)!=1 or len(full[0])<3 or
                    any(g[:-1]!=full[0][:-1] for g in best)):
                return None
            best = full
        ids = best[0]
        idx = list(ids)
        fit = np.r_[0.,np.polyfit(ys[idx],xs[idx],1)]
        target = np.polyval(fit,.55)
        if not .07 < target < .93:
            return None
        return fit,pixels[idx]

    def _partial_edges(self,center):
        """Verify clipped solid stripes beside a dash track in camera space."""
        h,w = self.gray.shape
        paint = self.paint
        if self.adaptive is not None:
            paint = cv2.bitwise_or(paint,self.adaptive)
        thick = self._thicken(paint)
        contours = cv2.findContours(thick,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        if len(contours)>80:
            return {}
        pts = np.float32([[[center[2]*(w-1),0],[(center[1]+center[2])*(w-1),h-1]]])
        first,last = cv2.perspectiveTransform(pts,self.inverse)[0]
        if last[1]-first[1]<.2*h:
            return {}
        slope = (last[0]-first[0])/(last[1]-first[1])
        edges = cv2.bitwise_and(cv2.Canny(self.gray,14,32),self.roi)
        # Both sides of one strip must have a brightness edge in the original.
        support = cv2.dilate(edges,np.ones((1,7),np.uint8))
        choices = {"LEFT":[],"RIGHT":[]}
        for c in contours:
            x,y,b,a = cv2.boundingRect(c)
            if a < .17*h or b > .50*w or b > 1.15*a or y > .52*h:
                continue
            strip = np.zeros((a,b),np.uint8)
            cv2.drawContours(strip,[c],-1,1,cv2.FILLED,offset=(-x,-y))
            # Count the original support before dilation. A seam can have
            # two sharp edges and still be much thinner than the tape.
            thickness = np.count_nonzero(strip & (paint[y:y+a,x:x+b]>0),axis=1)
            if np.median(thickness) < max(4,.021*w):
                continue
            rows = np.arange(0,a,2)
            lo = x+strip[rows].argmax(axis=1)
            hi = x+b-1-strip[rows,::-1].argmax(axis=1)
            rows += y
            keep = ((hi-lo >= .018*w)&(hi-lo <= .105*w)&(lo>1)&(hi<w-2)
                    &(support[rows,lo]>0)&(support[rows,hi]>0))
            # At the image limits the inner edge can still be measured.
            # Never count a sensor border itself as a paint edge.
            clipped = (((lo<=1)&(support[rows,hi]>0))|((hi>=w-2)&(support[rows,lo]>0)))
            clipped &= (hi-lo>=.014*w)&(hi-lo<=.09*w)
            if np.count_nonzero(keep)>=2:
                typical = np.median(hi[keep]-lo[keep])
                lo = np.where(clipped&(lo<=1),hi-typical,lo)
                hi = np.where(clipped&(hi>=w-2),lo+typical,hi)
                keep |= clipped
            yy = rows[keep]
            if len(yy)<9 or np.ptp(yy)<.14*h or len(yy)<.32*np.ptp(yy):
                continue
            xx = (lo[keep]+hi[keep])*.5
            p = np.polyfit(yy,xx,1)
            residual = float(np.mean(abs(np.polyval(p,yy)-xx))/w)
            if residual > .018:
                continue
            # Evaluate the painted centre and the edge at the SAME image rows.
            # The fitted centre is linear in BEV, hence also a line in the image.
            gap = (xx-first[0]-slope*(yy-first[1]))/w
            side = 1 if np.median(gap)>0 else -1
            spread = side*(p[0]-slope)
            if not .05 < spread < 1.25 or not np.all((side*gap>.20)&(side*gap<.54+.30*yy/h)):
                continue
            # Compare gaps at a common row. A nearby parallel lane must
            # not outrank the closest physically plausible stripe.
            distance = side*(np.polyval(p,.4*h)-first[0]-slope*(.4*h-first[1]))/w
            segment = np.int32(np.column_stack((np.polyval(p,yy),yy)))
            choices["RIGHT" if side>0 else "LEFT"].append((distance+residual,segment))
        result = {}
        for side,items in choices.items():
            items.sort(key=lambda item:item[0])
            if len(items)>1 and items[1][0]-items[0][0]<.055:
                return {}
            if items:
                result[side] = items[0][1]
        return result

    def _consistent_dashes(self,center,points):
        """Independent measurement needs a perspective-consistent chain over time."""
        h,w = self.gray.shape
        if len(points)<3 or np.ptp(points[:,1]) < .40*h:
            return False
        gaps = np.diff(points[:,1])
        if gaps.min()<.085*h or not np.all((gaps[1:]>.62*gaps[:-1]) & (gaps[1:]<3*gaps[:-1])):
            return False
        if gaps[-1]<1.30*gaps[0] or abs(center[1])>.42:
            return False
        target = np.polyval(center,.55)
        previous = self.dash_candidate
        count = 1
        if previous is not None:
            stamp,old,old_slope,streak = previous
            if (self.elapsed-stamp <= .12 and abs(target-old)<.07 and
                    abs(center[1]-old_slope)<.12):
                count = streak+1
        self.dash_candidate = self.elapsed,target,center[1],count
        return count>=2

    def _recent_outer(self):
        return (self.outer_at is not None and
                self.elapsed-self.outer_at <= getattr(cfg,"BEV_DASH_ONLY_SEC",1.))

    def _follow_segment(self,contours):
        """Slide a window along the last confirmed centre, using fresh paint only."""
        if self.dash_reference is None:
            return None
        stamp,fit=self.dash_reference
        if not 0 < self.elapsed-stamp <= .24:
            return None
        h,w=self.gray.shape
        hits=[]
        for c in contours:
            x,y,b,a=cv2.boundingRect(c)
            if not (.025*w<=b<=.13*w and .06*h<=a<=.31*h and
                    1.05<=a/b<=3.6 and y>.32*h and y+a<h-1 and 0<x<w-b):
                continue
            m=cv2.moments(c)
            if m['m00']<.60*a*b:
                continue
            point=np.float32([[m['m10']/m['m00'],m['m01']/m['m00']]])
            u,v=cv2.perspectiveTransform(point[None],self.matrix)[0,0]/(w-1,h-1)
            delta=u-np.polyval(fit,v)
            if .15<v<1.1 and abs(delta)<.085:
                hits.append((fit+[0.,0.,delta],point,None,None,{}))
        return hits[0] if len(hits)==1 else None

    def _dash_match(self,candidates,contours):
        line = self._dash_line(contours)
        if line is None:
            return None
        center,points = line
        rows=np.array([.35,.55,.8])
        matches=[]
        for fit,score in candidates:
            gap=np.polyval(center-fit,rows)/np.polyval(self.width_fit,rows)
            if score>=.7 and np.all((abs(gap)>.27)&(abs(gap)<.74)) and np.ptp(gap)<.24:
                matches.append(("LEFT" if gap[1]>0 else "RIGHT",fit))
        side,edge=matches[0] if len(matches)==1 else (None,None)
        partial=self._partial_edges(center) if not matches else {}
        return center,points,side,edge,partial

    def _lane_dashes(self,candidates,contours,junction):
        return self._dash_match(candidates,contours)

    def _after_dash(self,candidates):
        # Bridge the gap between painted segments using live edge displacement.
        if self.dash_anchor is None:
            return None
        stamp,name,last_edge,last_center = self.dash_anchor
        if self.elapsed-stamp > .55:
            return None
        matches = [fit for fit,score in candidates if score >= .7
                   and np.max(abs(np.polyval(fit-last_edge,[.35,.55,.8]))) < .14]
        if len(matches)!=1:
            return None
        edge = matches[0]
        self.history[name] = edge,self.elapsed
        self.outer_at = self.elapsed
        return name,edge,last_center + (edge-last_edge)

    def _track_outer_stripe(self,side,tip):
        """Use column runs first, then a line fit independent of image angle."""
        self.outer_source = None
        self.outer_quality = 0.
        previous = self.corner_track
        result = self._track_outer_columns(side,tip)
        guide=self.outer_seed
        if guide is not None and previous is None and result is not None:
            delta=guide[-1]-guide[0]
            normal=np.array([-delta[1],delta[0]])/max(1.,np.linalg.norm(delta))
            if abs(np.dot(np.mean(result[2],axis=0)-guide[0],normal))>.08*self.gray.shape[0]:
                result=None
                self.corner_track=None
        if result is not None:
            self.outer_source = 'COLUMNS'
            self.outer_quality = 1.
            return result
        if previous and (self.elapsed-previous[0]>.16 or (side and side!=previous[1])):
            previous = None
        if previous is None and tip is None:
            return None
        side = side or previous[1]
        sign = 1 if side=='RIGHT' else -1
        h,w = self.gray.shape
        # The adaptive mask retains tape softened by glare. Require many
        # contiguous cross sections to reject isolated marks and floor joints.
        paint = cv2.bitwise_or(self.paint, self.adaptive) if self.adaptive is not None else self.paint
        lines = cv2.HoughLinesP(paint,1,np.pi/180,threshold=24,
                               minLineLength=round(.27*w),maxLineGap=round(.035*w))
        if lines is None:
            return None
        options = []
        if previous:
            _,_,slope,base,streak = previous
            angle0 = np.arctan(slope)
        else:
            angle0,streak = 0.,0
            if guide is not None:
                vector=guide[-1]-guide[0]
                angle0=float(np.arctan2(vector[1],vector[0]))
        candidates = sorted(lines.reshape(-1,4),key=lambda a:-np.hypot(a[2]-a[0],a[3]-a[1]))[:48]
        hypotheses=[]
        for line in candidates:
            start,end = line[:2].astype(float),line[2:].astype(float)
            if end[0]<start[0]:start,end=end,start
            delta = end-start
            length = np.linalg.norm(delta)
            theta = np.arctan2(delta[1],delta[0])
            angle = -sign*theta
            if not -.32<angle<1.52 or abs(theta-angle0)>(.25 if previous else .29):
                continue
            if previous:
                middle = (start+end)*.5
                displacement = abs(middle[1]-slope*middle[0]-base)/np.hypot(1.,slope)
                if displacement>.13*h:continue
            else:
                middle = (start+end)*.5
                if guide is not None:
                    normal=np.array([-np.sin(angle0),np.cos(angle0)])
                    if abs(np.dot(middle-guide[0],normal))>.08*h:continue
                elif (not tip[1]-.78*h<middle[1]<tip[1]-.105*h
                      or sign*(middle[0]-w*.5)<-.25*w):continue
                displacement = 0.
            # Hough returns many lines through the same thick stripe. Bound
            # expensive cross-section fits and skip duplicate hypotheses.
            offset=float((start[1]+end[1] - np.tan(theta)*(start[0]+end[0]))*.5*np.cos(theta))
            if any(abs(theta-a)<.045 and abs(offset-b)<5. for a,b in hypotheses):
                continue
            if len(hypotheses)>=6:break
            hypotheses.append((theta,offset))
            vector = delta/length
            normal = np.array([-vector[1],vector[0]])
            steps = np.arange(-18,19)
            along = np.linspace(0.,1.,27)
            points = start+along[:,None]*delta
            probes = np.rint(points[:,None,:]+steps[None,:,None]*normal).astype(int)
            xx,yy = probes[:,:,0],probes[:,:,1]
            inside = (xx>=0)&(xx<w)&(yy>=0)&(yy<h)
            values = paint[np.clip(yy,0,h-1),np.clip(xx,0,w-1)]>0
            values &= inside
            changes=np.diff(np.pad(values.astype(np.int8),((0,0),(1,1))),axis=1)
            indexes,lo=np.where(changes==1)
            hi=np.where(changes==-1)[1]
            offsets=(lo+hi-1)*.5-18
            good=(lo>0)&(hi<len(steps))&(hi-lo>=3)&(hi-lo<=29)&(abs(offsets)<=9)
            indexes,offsets,thickness=indexes[good],offsets[good],(hi-lo)[good]
            order=np.lexsort((abs(offsets),indexes))
            _,first=np.unique(indexes[order],return_index=True)
            chosen=order[first]
            valid_indices=indexes[chosen]
            centers=points[valid_indices]+offsets[chosen,None]*normal
            thickness=thickness[chosen]
            if len(centers)<22 or max(np.diff(valid_indices),default=0)>3:
                continue
            # Expansion in the paint mask must not turn one-pixel grout into
            # tape. Check physical support again on the unblurred image.
            levels=self.raw_gray[np.clip(yy,0,h-1),np.clip(xx,0,w-1)].astype(float)
            background=np.partition(levels,29,axis=1)[:,29]
            dark=levels < background[:,None]-np.maximum(12.,background*.10)[:,None]
            raw_width=np.sum(dark&inside,axis=1)
            if np.count_nonzero((raw_width>=2)&(raw_width<=29))<22:
                continue
            centers=np.float32(centers)
            vx,vy,x0,y0=cv2.fitLine(centers,cv2.DIST_HUBER,0,.01,.01).ravel()
            if vx<0:vx,vy=-vx,-vy
            if abs(vx)<.05:continue
            residual=abs((centers[:,0]-x0)*vy-(centers[:,1]-y0)*vx)
            if np.quantile(residual,.9)>2.5 or np.std(thickness)>5:
                continue
            slope=float(vy/vx)
            base=float(y0-slope*x0)
            angle=float(-sign*np.arctan(slope))
            if abs(np.arctan(slope)-theta)>.08:continue
            span=float(np.ptp(centers@np.array([vx,vy])))
            if span<(.27 if previous else .34)*w:continue
            cost=(abs(np.arctan(slope)-angle0)*1.7 + displacement/h
                  +float(np.mean(residual))*.02-span/w*.12)
            options.append((cost,slope,base,angle,centers))
        if not options:
            return None
        _,slope,base,angle,points=min(options,key=lambda a:a[0])
        self.corner_track=self.elapsed,side,slope,base,streak+1
        self.outer_source='LINE'
        self.outer_quality=len(points)/27.
        if streak<1:return None
        ends=points[[0,-1]]
        return side,angle,np.rint(ends).astype(np.int32)

    def _track_outer_columns(self,side,tip):
        """Track the far arm of the L through rotation. Never infer a centre from it."""
        h,w = self.gray.shape
        prev = self.corner_track
        if prev and (self.elapsed-prev[0]>.16 or (side and side!=prev[1])):
            prev = self.corner_track = None
        if not prev and tip is None:
            return None
        side = side or prev[1]
        sign = 1 if side=='RIGHT' else -1
        # Sample a fresh set of paint runs down 36 columns. Seed above a
        # verified elbow, then search a narrow band around the previous line.
        xx = np.linspace(.035,.965,36)*(w-1)
        runs = np.diff(np.pad(self.paint[:,np.rint(xx).astype(int)],((1,1),(0,0))).astype(np.int8),axis=0)
        col,start = np.where(runs.T==1)
        stop = np.where(runs.T==-1)[1]
        x,y = xx[col],(start+stop-1)*.5
        thickness = stop-start
        if prev:
            _,_,slope,base,streak = prev
            dist = abs(y-slope*x-base)/np.hypot(1.,slope)
            keep = dist<.165*h
        else:
            slope,streak = 0.,0
            keep = (y<tip[1]-.145*h)&(y>tip[1]-.72*h)&(sign*(x-w*.5)>-.20*w)
        keep &= (start>2)&(stop<h-1)&(thickness>=.021*h)&(thickness<.16*h*np.hypot(1.,slope))
        x,y,thickness = x[keep],y[keep],thickness[keep]
        if len(x)<9:
            return None
        # Robust line fit ignores the upright leg of the L and stray dashes.
        vx,vy,x0,y0 = cv2.fitLine(np.float32(np.column_stack((x,y))),cv2.DIST_HUBER,0,.01,.01).ravel()
        if abs(vx)<.31:
            return None
        good = abs((x-x0)*vy-(y-y0)*vx)<.024*h
        x,y = x[good],y[good]
        if len(x)<9 or np.max(np.diff(x))>.10*w:
            return None
        m,b = np.polyfit(x,y,1)
        angle = -sign*np.arctan(m)
        thick = np.median(thickness[good])/np.hypot(1.,m)
        if (not .021*h<=thick<=.12*h or np.ptp(x)*np.hypot(1.,m)<.43*w or
                not -.30<angle<1.28 or (not prev and abs(angle)>.28)):
            return None
        if prev:
            # Compare at the middle of the observed segment, not at x=0:
            # an oblique stripe may intersect the left axis outside the frame.
            displacement = abs((m-slope)*np.median(x)+b-base)/np.hypot(1.,slope)
            if abs(np.arctan(m)-np.arctan(slope))>.24 or displacement>.145*h:
                return None
        self.corner_track = self.elapsed,side,m,b,streak+1
        if streak<1:
            return None
        ends = np.array([x.min(),x.max()])
        return side,float(angle),np.rint(np.column_stack((ends,m*ends+b))).astype(np.int32)

    def _entrance_line(self,hint,contours):
        """Aim along the incoming dashes until the elbow reaches the near crop."""
        if hint is None:
            return None
        _,foot,_,_ = hint
        h,w = self.gray.shape
        line = self._dash_line(contours)
        if line is None:
            return None
        center,points = line
        if points[0,1]<foot[1] or points[-1,1]<.5*h:
            return None
        u,v = cv2.perspectiveTransform(np.float32([[foot]]),self.matrix)[0,0]/(w-1,h-1)
        if abs(np.polyval(center,v)-u)>.12 or abs(center[1])>.42:
            return None
        partial = self._partial_edges(center)
        if not partial:
            if (self.dash_target is None or not self._recent_outer() or
                    abs(np.polyval(center,.55)-self.dash_target)>.06):
                return None
        return center,points,None,None,partial

    @staticmethod
    def _edge_bend(fit):
        if fit is None or not np.isfinite(fit).all():
            return None, 0., 0.
        near,far=.88,.30
        slope=2*fit[0]*near+fit[1]
        heading=-np.arctan(slope)
        rows=np.linspace(.80,far,16)
        change=-np.arctan(2*fit[0]*rows+fit[1])-heading
        deviation=np.polyval(fit,far)-(np.polyval(fit,near)+slope*(far-near))
        if abs(change[-1])<.24 or abs(deviation)<.07 or change[-1]*deviation<=0:
            return None, 0., float(change[-1])
        starts=np.flatnonzero(abs(change)>=.12)
        depth=float(rows[starts[0]]) if len(starts) else 0.
        return ('RIGHT' if change[-1]>0 else 'LEFT'),depth,float(change[-1])

    def step(self, frame_bgr, locked_sign, dt, draw_overlay=True):
        self.elapsed += max(0.,float(dt))
        dt = max(0., min(float(dt), .5))
        h,w = frame_bgr.shape[:2]
        self.frame_w,self.frame_h = w,h
        mask = self._warp(frame_bgr)
        pair,candidates,dashed = self._find_edges(mask)
        center_marks = dashed
        # For wide lanes near the vehicle, both borders may only be visible
        # further up. Never use a single far edge to trigger or finish a turn.
        far_pair = None
        if pair is None and self.state in ("FOLLOW_LANE","APPROACH_SIGN"):
            upper,_,far_dashes = self._find_edges(self._mask(self.far_matrix,self.far_invalid),far=True)
            if upper is not None and upper[2] >= .8:
                left,right = np.polyval(upper[0],.55),np.polyval(upper[1],.55)
                if left < .40 and right > .60 and right-left >= .50:
                    far_pair = upper
                    center_marks = far_dashes
            if not far_pair and candidates and not dashed:
                dashed = [self._near_fit(d) for d in far_dashes]
        horizontal = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((1,max(15,w//6)),np.uint8))
        band = horizontal[int(.38*h):int(.90*h)]
        junction = int(np.count_nonzero(np.count_nonzero(band, axis=1) >= .38*w)) >= 2
        cross_rows = np.flatnonzero(np.count_nonzero(band, axis=1) >= .38*w)
        runs = np.split(cross_rows, np.flatnonzero(np.diff(cross_rows) > 1) + 1)
        depths = [(float(np.median(run)) + int(.38*h))/h
                  for run in runs if len(run) >= 2]
        junction_depth = max(depths, default=0.)
        # Search the whole frame for a distant elbow even while both local
        # edges are clear. Small marks can slow the car but never commit a turn.
        contours = self._paint_segments()
        hint = self._bend(contours)
        if not hint and not (pair or far_pair):
            hint = self._fragmented_bend(contours)
        bend = None
        arc = None
        if hint and not (pair or far_pair):
            _,by,bw,bh = cv2.boundingRect(hint[3])
            if bw >= .15*w and bh >= .085*h and by > .14*h:
                bend = hint
        if bend:
            direction,foot,tip,stroke = bend
            if direction != self.bend_side or self.elapsed-self.bend_at > .18:
                self.bend_frames = 0
                self.bend_since = self.elapsed
                # An incoming, edge-verified dash line and the same elbow
                # just above the near crop already supply the first vote.
                if self.approach_hint is not None:
                    stamp,old_side,old_foot = self.approach_hint
                    if (direction==old_side and self.elapsed-stamp<.10
                            and np.linalg.norm((foot-old_foot)/(w,h))<.10):
                        self.bend_frames = 1
            self.bend_frames += 1
            self.bend_side,self.bend_at = direction,self.elapsed
        elif pair or far_pair or self.elapsed-self.bend_at > .65:
            self.bend_side,self.bend_frames,self.bend_since = None,0,None
        confirmed_bend = self.bend_frames >= 2
        exit_dash = None
        if confirmed_bend and bend:
            # A weak fit must not erase the conflict or sign timeout guards.
            arc = self._arc_preview(foot,tip,stroke)
            if arc is not None:
                self.arc_track = self.elapsed,direction,foot,tip
                exit_dash = self._exit_dash(contours,tip,direction)
        if pair or far_pair:
            self.arc_track = None
        seed = arc is not None and self.bend_frames>=2 and foot[1]>.35*h
        stripe = None
        preview_row = .55
        confidence = 0.
        center = None
        observed = None
        supported = False
        dash_points = None
        partial = {}
        bridge = None
        dash_ready = False
        strong = False
        fused = False
        entrance = None
        if hint and not (arc or pair or far_pair):
            entrance = self._entrance_line(hint,contours)
        self.approach_hint = (self.elapsed,hint[0],hint[1]) if entrance else None
        # Learn road width only from two observed outer boundaries.
        if pair or far_pair:
            pl,pr,pc=pair or far_pair
            if pc>=.8 and not junction:
                if far_pair:self._learn(self._near_fit(pl),self._near_fit(pr))
                else:self._learn(pl,pr)
        match=entrance or self._dash_match(candidates,contours)
        if (match is None and not pair and not far_pair and arc is None
                and not junction and not hint and self.state in ('FOLLOW_LANE','ALIGN_EXIT','RECOVER_EXIT')):
            chain=self._dash_line(contours,oblique=True)
            if chain is not None:
                match=(*chain,None,None,{})
        previous_local=getattr(self,'_local_dash',None)
        self._local_dash=None
        # At the exit, glare may leave only local contrast on the centre stripe.
        if (match is None and arc is None and not (pair or far_pair or hint or junction)
                and self.adaptive is not None and self.state in
                ('TURN_LEFT','TURN_RIGHT','RECOVER_EXIT','ALIGN_EXIT')):
            local=cv2.findContours(self.adaptive,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
            chain=self._dash_line(local)
            if chain is not None:
                fit,points=chain
                if len(points)>=3 or (points[-1,1]>.62*h and points[0,1]<.72*h):
                    self._local_dash=(self.elapsed,fit)
                    if (previous_local and 0 < self.elapsed-previous_local[0] <= .12
                            and max(abs(np.polyval(fit-previous_local[1],[.50,.80])))<.16):
                        match=(fit,points,None,None,{})
        close_arc=arc is not None and foot[1]/h>=getattr(cfg,"CURVE_ENTRY_DEPTH",.54)
        if close_arc or junction or self.state in ('TURN_LEFT','TURN_RIGHT','RECOVER_EXIT'):
            self.dash_reference=None
        elif match is not None and len(match[1])>=2:
            self.dash_reference=self.elapsed,match[0].copy()
        elif match is None and not (pair or far_pair or arc):
            match=self._follow_segment(contours)
        if close_arc:
            confidence=.60
            pair=far_pair=None
        elif match is not None:
            arc=None
            pair=far_pair=None
            center,dash_points,observed,edge,partial=match
            target=float(np.polyval(center,.55))
            self.dash_target=target
            self.dash_streak+=1
            dash_ready=True
            supported=bool(observed or partial)
            confidence=.76 if supported else .60
            lf,rf=center-self.width_fit/2,center+self.width_fit/2
            if observed:
                self.outer_at=self.support_at=self.elapsed
                self.dash_anchor=self.elapsed,observed,edge,center
                self.history[observed]=edge,self.elapsed
                if observed=="LEFT":lf=edge
                else:rf=edge
        elif pair or far_pair:
            arc=None
            lf,rf,confidence=pair or far_pair
            center=(lf+rf)/2
            preview_row=self._preview_row(lf,rf)
        elif arc is not None:
            confidence=.60
        elif candidates and (bridge := self._after_dash(candidates)) is not None:
            observed,edge,center = bridge
            confidence = .56
            lf = edge if observed=="LEFT" else center-self.width_fit/2
            rf = edge if observed=="RIGHT" else center+self.width_fit/2
        elif candidates:
            result = self._single(candidates,dashed)
            if result:
                observed,center,confidence,supported = result
                lf,rf = center-self.width_fit/2,center+self.width_fit/2
                if self.pair_at is not None:
                    self.outer_at = self.elapsed
        on_dash = dash_points is not None
        single_exit=False
        exit_pending=False
        if pair is None and far_pair is None and not on_dash and arc is None:
            outgoing,exit_pending=self._outgoing_edge(candidates)
            if outgoing is not None:
                observed,edge,center,confidence=outgoing
                lf,rf=center-self.width_fit/2,center+self.width_fit/2
                if observed=='LEFT':lf=edge
                else:rf=edge
                single_exit=True
                exit_pending=False
        else:
            self.exit_edge_track=None
        if not on_dash:
            self.dash_target = None
            self.dash_streak = 0
        single_frames=self._stable_edge(observed,center,confidence,dt) if not (pair or far_pair or on_dash or arc is not None) else 0
        if pair or far_pair or on_dash or arc is not None:
            self.single_track=None
        single_ready=bool(observed and center is not None and confidence>=.40)
        valid = (center is not None or arc is not None) and confidence >= .40
        if valid:
            self.lost = 0.
        else:
            self.lost += dt
            if self.lost >= .20:
                # The outgoing road may have a completely different pose.
                # Keep the calibrated width but drop the old edge identities.
                self.dash_anchor = self.pair_at = self.support_at = self.outer_at = None
                self.history.clear()
        dash_preview = False
        self.cross_upper={}
        exits = dict(self._cross_path(mask)) if junction else {}
        branch=self.active_cmd or locked_sign
        self.outer_seed=None
        if branch in self.cross_upper:
            self.outer_seed=cv2.perspectiveTransform(self.cross_upper[branch][None],self.inverse)[0]
            track_side=branch
            track_tip=np.mean(self.outer_seed,axis=0)+np.array([0.,.30*h])
        else:
            track_side=direction if seed else None
            track_tip=tip if seed else None
        stripe=self._track_outer_stripe(track_side,track_tip)
        if (pair or far_pair or on_dash) and self.state not in ('TURN_LEFT','TURN_RIGHT') and self.outer_seed is None:
            stripe = self.corner_track = None
        if self.corner_track is None and self.active_cmd is None:
            self.corner_rotated = False
        if valid and center is not None and not junction and self.state in ("FOLLOW_LANE","APPROACH_SIGN"):
            center = self._smooth_center(center,"far" if far_pair else "near",dt)
        else:
            self.smoothed = None
        turn_done = False
        depth = float(bend[1][1]/h) if bend is not None else 0.
        exit_observed = self.state == "ALIGN_EXIT" and self.exit_x is not None
        preview = None
        if valid:
            if arc is not None:
                path,heading,curvature = arc
                # Use the same BEV lookahead across sources. Do not jump to
                # the outgoing dash when it appears/disappears at the border.
                row = getattr(cfg, 'TRACK_LOOKAHEAD_ROW', .60)
                index = int(np.argmin(abs(path[:,1]-row)))
                preview = path[index].copy()
                tangent = path[min(len(path)-1,index+2)]-path[max(0,index-2)]
                heading = float(np.clip(np.arctan2(tangent[0],-tangent[1]),-.9,.9))
                target = float(preview[0])
            else:
                preview_row = getattr(cfg, 'TRACK_LOOKAHEAD_ROW', .60) if not far_pair else preview_row
                target = float(np.polyval(center,preview_row))
                preview = np.array([target,preview_row])
                slope = 2*center[0]*preview_row+center[1]
                heading = float(np.clip(-np.arctan(slope),-.9,.9))
                curvature = float(np.clip(2*center[0]/(1+slope*slope)**1.5,-2,2))
            error = float(np.clip((target-.5)*2,-1,1))
            self.last_error,self.last_heading,self.last_curvature = error,heading,curvature
        else:
            error,heading,curvature = self.last_error,self.last_heading,self.last_curvature
            if not self.driving:
                error = heading = curvature = 0.
        side = -1 if self.state == "TURN_LEFT" else 1 if self.state == "TURN_RIGHT" else 0
        # Keep the visual gate on the measurement even when the motor
        # command is forced into a signed turn by the state machine.
        self.prev_target_x = (np.clip(target,0,1) if valid else .5)*(w-1)
        # Only current outer-stripe observations may support an already
        # committed, matching turn. They never arm, start or finish one.
        edge_guide = bool(stripe and not valid and side and self.turn_evidence
                          and stripe[0]==self.active_cmd and locked_sign in (None,self.active_cmd))
        left_px = round(np.polyval(lf,.85)*(w-1)) if center is not None else None
        right_px = round(np.polyval(rf,.85)*(w-1)) if center is not None else None
        offset_cm = None
        if valid and center is not None and not partial:
            offset_cm = float((target-.5)*getattr(cfg,"ROAD_WIDTH_CM",30.)
                              / max(.1,np.polyval(rf-lf,preview_row)))
        ground=None
        if (valid and preview is not None and not far_pair and cfg.GROUND_CORNERS is not None
                and cfg.GROUND_DISTANCES_CM is not None):
            # Reproject the BEV target to the ground, origin at the drive axle.
            uv=cv2.perspectiveTransform(np.float32([[preview]])*(np.float32([w-1,h-1])),self.inverse)[0,0]/(w-1,h-1)
            ground=self.ground_point(uv)
        debug = dict(ground_cm=ground,l_near=left_px, r_near=right_px,offset_cm_est=offset_cm,stop_reason=self.stop_reason,
                     single_ready=single_ready,single_frames=single_frames,
                     exit_single=single_exit,exit_edge_pending=exit_pending,
                     depth=depth,exit_votes=self.exit_votes,entry_votes=self.entry_votes,
                     rotated=self.corner_rotated,turn_elapsed=self.timer,
                     angle_origin=self.angle_origin,rotation_progress=self.peak_angle,
                     no_progress=self.timer-self.turn_progress,
                     corner_edge=stripe[0] if stripe else None,turn_guidance=edge_guide,
                     corner_angle=stripe[1] if stripe else None,
                     outer_source=self.outer_source,outer_quality=self.outer_quality,
                     scan_bands=15, fused=fused, side_exits=tuple(exits),
                     exit_dash=direction if exit_dash is not None else None,
                     w_near=right_px-left_px if center is not None else 0,
                     w_far=round(np.polyval(rf-lf,.25)*(w-1)) if center is not None else 0,
                     near_valid=valid and not far_pair,far_valid=valid,
                     target_x=int(self.prev_target_x),dash_x=round(target*(w-1)) if on_dash else None,
                     dash_active=on_dash,dash_ready=dash_ready,dash_preview=dash_preview,
                     partial_sides=tuple(partial),
                     dash_segments=len(dash_points) if on_dash else 0,confidence=confidence,
                     preview=tuple(map(float,preview)) if valid else None,
                     heading=heading,curvature=curvature,measured=valid,junction=junction,
                     junction_depth=junction_depth,
                     bend=self.bend_side if confirmed_bend else None,
                     curve_hint=hint[0] if hint else None,
                     curve_visible=arc is not None,
                     inferred=bool(observed or on_dash or bend),observed_side=observed,dash_support=supported,
                     far_pair=far_pair is not None,dashed_count=len(dashed))
        visible_fit=(lf if observed=="LEFT" else rf if observed=="RIGHT" else
                     center if pair else None)
        edge_side,edge_depth,edge_angle=self._edge_bend(visible_fit if valid else None)
        debug.update(edge_bend_side=edge_side,edge_bend_depth=edge_depth,edge_bend_angle=edge_angle)
        debug["source"]=("CURVE" if arc is not None else
                         "DASH_EDGE" if on_dash and (observed or partial) else
                         "DASH" if on_dash else
                         "PAIR" if pair or far_pair else
                         "EDGE" if observed and center is not None else "NONE")
        diagonal=self._diagonal(contours) if not valid and not junction and self.paint is not None else None
        if diagonal:
            debug['diagonal']=diagonal[2]
            if draw_overlay:
                cv2.line(frame_bgr,diagonal[0],diagonal[1],(255,200,0),2)
        debug["path_available"]=bool(valid)
        self.last_debug = debug
        if draw_overlay:
            inv = self.far_inverse if far_pair is not None else self.inverse
            def unwarp(points):
                pts = np.float32(np.asarray(points)*(w-1,h-1))
                return np.rint(cv2.perspectiveTransform(pts[None],inv)[0]).astype(np.int32)
            yy=np.linspace(.12, .98, 35)
            def project(fit):
                return unwarp(np.column_stack((np.polyval(fit,yy),yy)))
            if stripe:
                cv2.polylines(frame_bgr,[stripe[2]],False,(235,190,35),2)
            if arc is not None:
                cv2.drawContours(frame_bgr,[stroke],-1,(30,210,245),1)
                cv2.polylines(frame_bgr,[unwarp(path)],False,(80,80,240),2)
                if exit_dash is not None:
                    endpoint = tuple(np.rint(exit_dash).astype(int))
                    cv2.line(frame_bgr,tuple(np.rint(tip).astype(int)),endpoint,(80,80,240),1)
                    cv2.circle(frame_bgr,endpoint,3,(255,240,40),-1)
            elif center is not None:
                green,amber = (80,200,80),(0,190,240)
                if not partial:
                    left,right = project(lf),project(rf)
                    overlay = frame_bgr.copy()
                    cv2.fillPoly(overlay,[np.vstack((left,right[::-1]))],amber if debug["inferred"] else green)
                    cv2.addWeighted(overlay,.16,frame_bgr,.84,0,frame_bgr)
                    cv2.polylines(frame_bgr,[left],False,green if pair or far_pair or observed=="LEFT" else amber,2)
                    cv2.polylines(frame_bgr,[right],False,green if pair or far_pair or observed=="RIGHT" else amber,2)
                cv2.polylines(frame_bgr,[project(center)],False,(80,80,240),2)
                if on_dash:
                    for segment in partial.values():
                        cv2.polylines(frame_bgr,[segment],False,green,2)
                    for point in dash_points:
                        cv2.circle(frame_bgr,tuple(point.astype(int)),3,(255,240,40),-1)
            if valid:
                aim,axis = map(tuple,unwarp([preview,(.5,preview[1])]))
                cv2.line(frame_bgr,axis,aim,(245,245,245),1)
                cv2.circle(frame_bgr,axis,6,(60,240,80),2)
                cv2.circle(frame_bgr,aim,3,(30,30,255),-1)
            for path_px in exits.values():
                path_img = cv2.perspectiveTransform(path_px.astype(np.float32)[None],self.inverse)[0]
                cv2.polylines(frame_bgr,[np.int32(path_img)],False,(245,210,50),2)
            label = "MEASURED" if valid else "LOST"
            if fused and not on_dash:
                label = "L+C+R"
            if observed:
                label = observed + (" ONLY" if valid else " PREVIEW")
                if single_ready:label='FOLLOW '+observed+' EDGE'
            if on_dash:
                label = "DASH" + ("+"+observed if observed else " ONLY")
                if dash_preview:
                    label = "DASH PREVIEW"
                if partial:
                    label = "DASH+ROI " + ("L/R" if len(partial)==2 else next(iter(partial)))
            if far_pair is not None:
                label = "MEASURED FAR"
            if junction and not valid:
                label = "CORNER / "+(locked_sign or "WAIT")
            elif confirmed_bend:
                action = locked_sign or ("AUTO" if getattr(cfg,"AUTO_FOLLOW_CONFIRMED_BEND",False) else "WAIT")
                label = "BEND "+self.bend_side+" / "+action
            if self.state == "SAFE_STOP":
                label = "STOP"
            elif single_exit:
                label = 'ALIGN '+observed+' EDGE'
            elif self.state in ("WAIT_SIGN","ALIGN_EXIT"):
                label = self.state
            elif stripe and not valid:
                label = "EDGE 90 "+stripe[0]+" / NO CENTER"
            if diagonal:
                label='DIAGONAL '+diagonal[2]
            line = f"BEV {confidence:.2f} {label}"
            if offset_cm is not None:
                line += f" ~{offset_cm:+.1f}cm"
            cv2.putText(frame_bgr,line,(6,h-10),cv2.FONT_HERSHEY_SIMPLEX,.38,(25,35,25),3)
            cv2.putText(frame_bgr,line,(6,h-10),cv2.FONT_HERSHEY_SIMPLEX,.38,(194,229,235),1)
        return error,self.state,turn_done,debug
