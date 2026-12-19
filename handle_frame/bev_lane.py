"""Route decisions from current lane features. Motor ownership stays in the worker."""
from collections import deque
import cv2
import numpy as np
import config as cfg
from handle_frame.lane_features import LaneFeatures


class LaneNavigator:
    def __init__(self, frame_w=320, frame_h=240):
        self.features = LaneFeatures(frame_w, frame_h)
        self.reset()

    def __getattr__(self, name):
        # Keep geometry access used by camera tools and calibration fixtures.
        return getattr(self.features, name)

    def reset(self):
        self.features.reset()
        self.state = 'FOLLOW_LANE'
        self.driving = False
        self._capture = None
        self.searching = False
        self._exit_dash = None
        self.elapsed = self.timer = 0.
        self._turn_started_at = None
        self.active_cmd = None
        self.active_sign = None
        self.pending_signs = deque(maxlen=8)
        self.sign_history = deque(maxlen=32)
        self._seen_sign = None
        self._sign_clear = 0.
        self._sign_id = 0
        self._entry_votes = self._exit_votes = 0
        self._samples = deque(maxlen=24)
        self._clock = 0.
        self._decision_since = None
        self._decision_key = None
        self._entry_timer = 0.
        self._align_timer = 0.
        self.angle_origin = None
        self.peak_angle = 0.
        self.corner_rotated = False
        self._edge_side = None
        self._edge_votes = 0
        self._path = None
        self._accepted_path = None
        self._path_at = -10.
        self._candidate = None
        self._candidate_votes = 0
        self._exit_stable_sec = 0.
        self.turn_from_search=False
        self._heading_excursion = 0.
        self._return_frames = 0
        self.last_debug = {}
        self.stop_reason = None

    def set_driving(self, enabled):
        enabled = bool(enabled)
        if enabled and not self.driving and self.pending_signs:
            self.pending_signs[0]['attempt_at'] = round(self.elapsed, 3)
        if self.driving and not enabled:
            self._samples.clear()
            self._decision_since = None
            if self.active_sign is not None and self.active_sign.get('origin')!='geometry':
                self.active_sign['status'] = 'queued'
                self.pending_signs.appendleft(self.active_sign)
            self.active_sign = self.active_cmd = None
            self.timer = 0.
            self._turn_started_at = None
            self._entry_timer = 0.
            self._align_timer = 0.
            self.state = 'FOLLOW_LANE'
            self._entry_votes = self._exit_votes = 0
            self._edge_votes = 0
            self._edge_side = None
            self.searching = False
        self.driving = enabled

    def _expire_signs(self):
        ttl = float(getattr(cfg, 'SIGN_QUEUE_TTL_SEC', 12.0))
        if ttl <= 0 or not self.pending_signs:
            return
        kept = deque(maxlen=self.pending_signs.maxlen)
        expired = False
        for entry in self.pending_signs:
            if self.elapsed - entry.get('seen_at', self.elapsed) > ttl:
                entry['status'] = 'expired'
                entry['expired_at'] = round(self.elapsed, 3)
                if self._seen_sign == entry['direction']:
                    self._seen_sign = None
                expired = True
            else:
                kept.append(entry)
        if expired:
            self.pending_signs = kept
            if not self.pending_signs:
                self._entry_votes = 0
                self._entry_timer = 0.

    def _remember_sign(self, sign, dt):
        self._expire_signs()
        if sign not in ('LEFT', 'RIGHT', 'STRAIGHT'):
            self._sign_clear += dt
            if self._sign_clear >= .5:
                self._seen_sign = None
            return
        self._sign_clear = 0.
        if sign == self._seen_sign:
            return
        self._seen_sign = sign
        if self.active_cmd == sign or (self.pending_signs and self.pending_signs[-1]['direction'] == sign):
            return
        # The current sign detector holds one physical sign through a turn.
        # A repeat after cooldown is accepted as a new encounter.
        self._sign_id += 1
        entry = dict(id=self._sign_id, direction=sign, seen_at=round(self.elapsed, 3),
                     attempt_at=round(self.elapsed, 3), status='queued')
        self.pending_signs.append(entry)
        self.sign_history.append(entry)

    def recovery_sign(self):
        """Read routing memory without re-enqueuing or consuming another sign."""
        if self.active_sign is not None:
            return dict(self.active_sign)
        if self.pending_signs:
            return dict(self.pending_signs[0])
        if self.sign_history:
            return dict(self.sign_history[-1])
        return None

    def _finish_turn(self):
        if self.active_sign is not None:
            self.active_sign['status'] = 'done'
            self.active_sign['used_at'] = round(self.elapsed, 3)
        self.active_sign = self.active_cmd = None
        self.timer = 0.
        self._turn_started_at = None
        self._entry_timer = 0.
        self._align_timer = 0.
        self.state = 'FOLLOW_LANE'
        self._entry_votes = self._exit_votes = 0
        self.angle_origin = None
        self.peak_angle = 0.
        self.corner_rotated = False

    def _track_path(self, error, dbg, dt):
        """Reject isolated target jumps; adopt persistent new geometry gradually."""
        raw=np.array([error,dbg.get('heading',0.),dbg.get('curvature',0.)],float)
        source=(dbg.get('source','UNKNOWN'),dbg.get('observed_side'))
        dbg.update(raw_error=float(error),raw_heading=float(raw[1]),target_switch=False,
                   target_pending=False,target_held=False)
        # A broken centre stripe may disappear for a frame during rotation.
        turning = self.state in ('TURN_LEFT','TURN_RIGHT')
        # During a pivot the centre moves rapidly across the camera.
        # Count the same stripe even if the supporting edge changes sides.
        sign=1 if self.state=='TURN_RIGHT' else -1
        late=self.timer>=(.55 if self.turn_from_search else cfg.TURN_PIVOT_MAX_SEC)
        if (turning and self.timer>=.36 and (self.corner_rotated or late)
                and source[0] in ('DASH','DASH_EDGE')
                and dbg.get('path_available',dbg.get('measured'))
                and not dbg.get('junction') and not dbg.get('curve_visible')
                and np.isfinite(raw).all() and abs(error)<.80 and abs(raw[1])<.45):
            last=self._exit_dash
            votes=1
            if last and 0 < self.elapsed-last[0] <= .15 and abs(raw[1]-last[1][1])<.18:
                travel=sign*(last[1][0]-error)
                if .025<travel<.25:
                    votes=last[2]+1
                if ((self.corner_rotated and abs(error)<.60 and abs(last[1][0])<.60
                     and abs(travel)<.14) or (late and votes>=3 and abs(error)<.32)):
                    dbg['exit_dash_confirmed']=dbg['target_switch']=True
                    self._accepted_path=self._path=None
            self._exit_dash=(self.elapsed,raw.copy(),votes)
            dbg['exit_candidate']=True
        elif not turning or dbg.get('path_available') or dbg.get('junction'):
            self._exit_dash=None
        if not dbg.get('path_available',dbg.get('measured')) or not np.isfinite(raw).all():
            self._candidate=None
            self._candidate_votes=0
            return error
        previous=self._path
        reference=self._accepted_path if self._accepted_path is not None else previous
        conflict=reference is not None and (abs(raw[0]-reference[0])>.24 or abs(raw[1]-reference[1])>.35)
        if conflict:
            consistent=(self._candidate is not None and source==self._candidate[0]
                        and abs(raw[0]-self._candidate[1][0])<.12
                        and abs(raw[1]-self._candidate[1][1])<.18)
            self._candidate_votes=self._candidate_votes+1 if consistent else 1
            self._candidate=(source,raw.copy())
            dbg['target_pending']=True
            if self._candidate_votes<3:
                if self.elapsed-self._path_at<=.12:
                    raw=previous.copy()
                    dbg['target_held']=True
                else:
                    dbg['path_available']=dbg['measured']=False
                    return float(previous[0])
            else:
                dbg['target_switch']=True
                dbg['target_pending']=False
                self._candidate=None
                self._candidate_votes=0
                self._path_at=self.elapsed
        else:
            self._candidate=None
            self._candidate_votes=0
            self._path_at=self.elapsed
        if not dbg['target_held']:
            self._accepted_path=raw.copy()
        if previous is not None:
            limits=np.array([2.0,2.5,6.])*min(dt,.1)
            raw=previous+np.clip(raw-previous,-limits,limits)
        self._path=raw.copy()
        dbg.update(heading=float(raw[1]),curvature=float(raw[2]),filtered_error=float(raw[0]))
        return float(raw[0])

    def _capture_exit(self,error,dbg,valid):
        # Shared camera/FSM decision. Missing frames never count as observations.
        if not self.searching or self.state not in ('ALIGN_EXIT','RECOVER_EXIT','FOLLOW_LANE','APPROACH_SIGN'):
            self._capture=None
            return False
        source=dbg.get('source')
        side=dbg.get('observed_side')
        heading=dbg.get('heading',0.)
        if (dbg.get('target_pending') or dbg.get('target_held') or dbg.get('bend')
                or dbg.get('curve_visible') or dbg.get('edge_bend_confirmed')
                or dbg.get('side_exits') or dbg.get('block_reason')=='dark_scene'):
            self._capture=None
            return False
        if not valid or source=='NONE':
            return False
        pair=source in ('PAIR','DASH_EDGE')
        edge=(source=='EDGE' and side in ('LEFT','RIGHT') and self.state in ('RECOVER_EXIT','ALIGN_EXIT'))
        far=(source=='DASH_EDGE' and self.state in ('RECOVER_EXIT','ALIGN_EXIT')
             and .55<=abs(error)<.82 and abs(heading)<.25 and not dbg.get('junction'))
        if not (far or (pair and abs(error)<.55 and abs(heading)<.45) or
                (edge and abs(error)<.32 and abs(heading)<.28)):
            self._capture=None
            return False
        key=('far',1 if error>0 else -1) if far else 'PAIR' if pair else side
        last=self._capture
        start,count=self.elapsed,1
        if (last and key==last[0] and 0<self.elapsed-last[1]<=(.10 if pair else .15)
                and self.elapsed-last[2]<=.30 and abs(error-last[3])<.12 and abs(heading-last[4])<.15):
            start,count=last[2],last[5]+1
        self._capture=(key,self.elapsed,start,error,heading,count)
        if far:
            dbg['far_candidate']=True
            return count>=3
        return count >= (2 if pair else 4)

    def _route(self, error, dbg, dt):
        """No perception timeout disables a run. Loss is handled by active search."""
        self._expire_signs()
        dbg['route_blocked'] = False
        dbg['safety_stop'] = False
        valid = bool(dbg.get('path_available', dbg.get('measured')))
        edge_side=dbg.get('edge_bend_side')
        self._edge_votes=self._edge_votes+1 if edge_side and edge_side==self._edge_side else (1 if edge_side else 0)
        self._edge_side=edge_side
        edge_confirmed=self._edge_votes>=3
        cue = bool(dbg.get('curve_hint') or dbg.get('bend') or dbg.get('junction') or edge_side)
        dbg['edge_bend_confirmed']=edge_confirmed
        if not self.driving:
            self.state = 'APPROACH_SIGN' if self.pending_signs or cue else 'FOLLOW_LANE'
            return False, False
        if self._capture_exit(error,dbg,valid):
            self._capture=None
            dbg['road_captured']=True
            if self.state in ('RECOVER_EXIT','ALIGN_EXIT'):
                self.state='ALIGN_EXIT'
                self._align_timer=0.
                self._exit_votes=0
                return False,False
        if self.active_cmd is None:
            self.state = 'APPROACH_SIGN' if self.pending_signs or cue else 'FOLLOW_LANE'
            curve_depth = cfg.TURN_CURVE_ENTRY_DEPTH
            bend_depth = cfg.TURN_EDGE_ENTRY_DEPTH
            next_sign = self.pending_signs[0]['direction'] if self.pending_signs else None
            # Presence requests slowdown; position and direction permit a turn.
            near_cross = bool(dbg.get('junction') and
                              dbg.get('junction_depth', 0.) >= cfg.JUNCTION_ENTRY_DEPTH)
            near_curve = bool(next_sign in ('LEFT','RIGHT') and
                              dbg.get('bend') == next_sign and
                              dbg.get('depth', 0.) >= curve_depth)
            near_edge = bool(next_sign in ('LEFT','RIGHT') and edge_confirmed and
                             edge_side == next_sign and
                             dbg.get('edge_bend_depth', 0.) >= bend_depth)
            self._clock += max(0.,dt)
            exits = set(dbg.get('side_exits', ()))
            bends = set()
            if dbg.get('depth',0.) >= curve_depth and dbg.get('bend'):
                bends.add(dbg['bend'])
            if edge_confirmed and dbg.get('edge_bend_depth',0.) >= bend_depth:
                bends.add(edge_side)
            conflict = bool((near_cross and exits and next_sign in ('LEFT','RIGHT') and next_sign not in exits)
                            or (bends and next_sign in ('LEFT','RIGHT') and next_sign not in bends
                                and not (near_cross and next_sign in exits)))
            near = bool(near_cross or bends)
            close = bool(next_sign and not conflict and (near_cross or near_curve or near_edge))
            # Unsigned turns require a single close, consistent bend, never a fork.
            bend=dbg.get('bend')
            geometric=(not next_sign and bend in ('LEFT','RIGHT') and bends=={bend}
                       and not dbg.get('junction') and not exits-{bend}
                       and edge_side in (None,'',bend)
                       and not dbg.get('target_held') and dbg.get('source')=='CURVE')
            if geometric:
                close=True
            key = self.pending_signs[0]['id'] if next_sign else ('bend',bend) if geometric else None
            if key != self._decision_key or conflict:
                self._samples.clear()
                self._decision_key = key
            while self._samples and self._clock-self._samples[0][0] > cfg.ENTRY_WINDOW_SEC:
                self._samples.popleft()
            if close and 0 < dt < cfg.MOTOR_FRAME_TIMEOUT:
                self._samples.append((self._clock,min(dt,.04)))
            self._entry_votes = len(self._samples)
            self._entry_timer = sum(t for _,t in self._samples)
            reason = ('conflict' if conflict else 'cross' if near_cross else
                      'curve' if bends else 'waiting_near')
            dbg.update(entry_near=near,entry_reason=reason,entry_count=self._entry_votes,
                       entry_evidence_sec=self._entry_timer)
            if near:
                self.state='DECIDE_TURN'
                if self._decision_since is None:
                    self._decision_since=self._clock
                ambiguous = conflict or (not next_sign and (near_cross or len(bends)>1))
                if ambiguous and self._clock-self._decision_since >= cfg.DECIDE_GRACE_SEC:
                    dbg['block_reason']='conflict' if conflict else 'unknown_branch'
                    return False, True
            else:
                self._decision_since=None
            if geometric and (self._entry_votes < 4 or dbg.get('depth',0.) < .69):
                return False,False
            # Collect votes during approach, wait for the painted elbow to reach the car.
            if near_curve and not near_cross and dbg.get('depth',0.) < cfg.SIGNED_ELBOW_DEPTH:
                dbg['entry_reason']='waiting_elbow'
                return False,False
            if (close and self._entry_votes >= cfg.ENTRY_MIN_FRAMES and
                    self._entry_timer + 1e-9 >= cfg.JUNCTION_CONFIRM_SEC):
                self._samples.clear()
                self._decision_since=None
                if geometric:
                    dbg['entry_reason']='single_bend'
                    self.active_sign=dict(direction=bend,origin='geometry',attempt_at=self.elapsed)
                else:
                    self.active_sign = self.pending_signs.popleft()
                self.active_sign['status'] = 'executing'
                self.active_cmd = self.active_sign['direction']
                self.state = {'LEFT':'TURN_LEFT', 'RIGHT':'TURN_RIGHT', 'STRAIGHT':'GO_STRAIGHT'}[self.active_cmd]
                self.timer = 0.
                self.turn_from_search=bool(self.searching and dbg.get("junction") and self.active_cmd in ("LEFT","RIGHT"))
                self._turn_started_at = self.elapsed
                self._exit_dash=None
                self._align_timer = 0.
                self._exit_stable_sec=0.
                self._heading_excursion=abs(dbg.get('heading',0.))
                self._return_frames=0
                self.angle_origin = dbg.get('corner_angle')
                self.peak_angle = 0.
                self._entry_votes = 0
                self._entry_timer = 0.
                self._exit_votes = 0
            return False, False

        if not self.searching:
            self.timer += dt
        angle = dbg.get('corner_angle')
        if angle is not None and dbg.get('corner_edge') == self.active_cmd:
            if self.angle_origin is None:
                self.angle_origin = angle
            self.peak_angle = max(self.peak_angle, angle - self.angle_origin)
            self.corner_rotated = self.peak_angle >= .35
        heading=abs(dbg.get('heading',0.))
        if valid and not dbg.get('target_held'):
            self._heading_excursion=max(self._heading_excursion,heading)
        # A diagonal outer stripe alone can still be the incoming road.
        edge_ready = (dbg.get('source')!='EDGE' or self.active_cmd=='STRAIGHT'
                      or (heading<.45 and abs(error)<.45))
        clear_exit = (edge_ready and valid and not dbg.get('target_pending') and not dbg.get('target_held') and not edge_confirmed and not dbg.get('junction') and not dbg.get('curve_visible')
                      and abs(dbg.get('heading', 0.)) < .65 and abs(error) < .75)
        if self.state in ('TURN_LEFT', 'TURN_RIGHT', 'GO_STRAIGHT'):
            progressed=(self.active_cmd=='STRAIGHT' or self.corner_rotated or
                        (self._heading_excursion>=.30 and abs(dbg.get('heading',0.))<.22))
            self._exit_stable_sec=self._exit_stable_sec+dt if clear_exit and progressed and self.timer>=.36 else 0.
            # Release the pivot as the outgoing boundary straightens.
            # Alignment still requires the normal centred-road confirmation.
            returning=(edge_ready and self.active_cmd in ('LEFT','RIGHT') and valid and self.timer>=.36
                       and not any(dbg.get(k) for k in ('target_pending','target_held','junction','curve_visible'))
                       and (dbg.get('source')=='PAIR' or
                            (dbg.get('source')=='EDGE' and dbg.get('observed_side')==self.active_cmd))
                       and abs(error)<.65 and self._heading_excursion>=.45
                       and heading<.8 and heading<=self._heading_excursion-.10)
            self._return_frames=self._return_frames+1 if returning else 0
            if self._exit_stable_sec >= .24 or self._return_frames>=3 or (valid and dbg.get('exit_dash_confirmed')):
                self.state = 'ALIGN_EXIT'
                self._path=self._accepted_path=self._candidate=None
                self._candidate_votes=0
                self._return_frames=0
                self._align_timer = 0.
                self._exit_votes = 0
            elif self.timer >= cfg.TURN_PIVOT_MAX_SEC:
                # Time is not evidence of rotation. Keep the committed route
                # and use bounded pulses while waiting for visual progress.
                dbg['turn_unconfirmed'] = True
        if self.state == 'RECOVER_EXIT':
            # The incoming curve can still be visible after a stalled turn.
            outgoing=(clear_exit and dbg.get('source') in ('PAIR','EDGE','DASH','DASH_EDGE')
                      and abs(error)<.65 and not dbg.get('bend'))
            self._exit_votes=self._exit_votes+1 if outgoing else 0
            if self._exit_votes < cfg.LANE_SEARCH_REACQUIRE_FRAMES:
                return False, not outgoing
            self.state='ALIGN_EXIT'
            self._align_timer=0.
            self._exit_votes=0
        if self.state == 'ALIGN_EXIT':
            if not self.searching:
                self._align_timer += dt
            aligned = (clear_exit and abs(error) < .22 and abs(dbg.get('heading', 0.)) < .28)
            self._exit_votes = self._exit_votes + 1 if aligned else 0
            if self._exit_votes >= 8:
                self._finish_turn()
                return True, not valid
            if self._align_timer >= float(getattr(cfg, 'ALIGN_EXIT_MAX_SEC', 1.50)):
                self._align_timer = 0.
                if not valid:
                    return False, True
                if not clear_exit:
                    self.state='RECOVER_EXIT'
                    self._exit_votes=0
                    return False,True
        if (self.state in ('TURN_LEFT','TURN_RIGHT','GO_STRAIGHT') and self._turn_started_at is not None and
                self.elapsed - self._turn_started_at >= (.95 if self.turn_from_search and not self.corner_rotated else cfg.MAX_EXEC_SEC)):
            # End a blind pivot. Reacquire with alternating sweeps, then align.
            self.state='RECOVER_EXIT'
            self._turn_started_at=None
            self._align_timer=0.
            self._exit_votes=0
            dbg['block_reason']='pivot_timeout'
            return False, True
        return False, False

    def step(self, frame_bgr, locked_sign, dt, draw_overlay=True):
        dt = float(np.clip(dt, 0., .5))
        self.elapsed += dt
        self._remember_sign(locked_sign, dt)
        p = self.features
        p.state = 'APPROACH_SIGN' if self.state=='DECIDE_TURN' else self.state
        p.active_cmd, p.driving = self.active_cmd, self.driving
        p.corner_rotated = self.corner_rotated
        p.turn_evidence = self.active_cmd is not None
        p.timer = self.timer
        sign = self.active_cmd or (self.pending_signs[0]['direction'] if self.pending_signs else None)
        # Dark tape on bright flooring. Reject clutter before adding overlays.
        # Furniture and shadows can cover most of the upper image in a turn.
        # Only flag persistent darkness when the road ROI also lacks detail.
        h,w = frame_bgr.shape[:2]
        roi = frame_bgr[int(.42*h):int(.91*h):2, int(.05*w):int(.95*w):2]
        gray = cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
        off_road = (np.mean(gray < 45) > .96 or
                    (gray.mean() < 85 and gray.std() < 9))
        error, _, _, dbg = p.step(frame_bgr, sign, dt, draw_overlay)
        dbg = dict(dbg)
        weak_edge = dbg.get('source')=='EDGE' and abs(error)>.70
        if off_road or weak_edge:
            dbg.update(path_available=False,measured=False,source='NONE',
                       block_reason='dark_scene' if off_road else 'edge_outside')
            if off_road:
                dbg.update(junction=False,bend=None,edge_bend_side=None,curve_hint=None)
        if self.searching and not dbg.get('path_available'):
            self._accepted_path=self._path=None
        error = self._track_path(error,dbg,dt)
        done, search = self._route(error, dbg, dt)
        dbg.update(request_search=search, stop_reason=None, rotated=self.corner_rotated,
                   rotation_progress=self.peak_angle, turn_elapsed=self.timer,
                   exit_votes=self._exit_votes, entry_votes=self._entry_votes,
                   sign_queue=[e['direction'] for e in self.pending_signs],
                   active_sign=self.active_cmd,
                   sign_history=[dict(e) for e in self.sign_history])
        self.last_debug = dbg
        if draw_overlay:
            cv2.putText(frame_bgr, self.state, (6, 32), cv2.FONT_HERSHEY_SIMPLEX,
                        .38, (194, 229, 235), 1)
        return error, self.state, done, dbg
