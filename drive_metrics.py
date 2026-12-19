"""Offline metrics. No serial access or motor commands."""
import csv
import hashlib
import json
import math
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding='utf8')


def new_run(root, kind, settings):
    import config
    now = datetime.now(timezone.utc)
    folder = root/'runs'/(now.strftime('%Y%m%dT%H%M%S_%fZ_')+kind)
    folder.mkdir(parents=True)
    files = [root/'config.py', root/'main.py', root/'app.py']
    for sub in ('handle_frame', 'send_control'):
        files.extend((root/sub).glob('*.py'))
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in files if p.is_file()}
    values = {k:v for k,v in vars(config).items() if k.isupper()
              and not re.search('TOKEN|SECRET|PASSWORD|KEY', k)}
    write_json(folder/'config.json', dict(settings=settings, config=values, sha256=hashes))
    return folder


def measure(rows):
    times, pending, pairs = Counter(), {}, Counter()
    dt, missed, pinned, follow, opposite = [], 0, 0, 0, 0
    previous = ''
    for row in rows:
        m = re.match(r'\$M,(\d+),(-?\d+),(-?\d+)\*', row['command'])
        if m:
            seq, left, right = map(int, m.groups())
            pending[seq] = (left,right)
        key = row['feedback_seq']
        if key and int(key) in pending and row['duty_left'] and row['duty_right']:
            cmd = pending.pop(int(key))
            for label, value, duty in zip(('L','R'),cmd,(row['duty_left'],row['duty_right'])):
                if value:
                    pairs[f'{label} {value} -> {duty}'] += 1
        if not row.get('frame_dt'):
            continue
        state = row['state']
        step = float(row['frame_dt'])
        times[state] += step
        dt.append(step)
        missed += row['block_reason']=='pivot_timeout' and previous!='pivot_timeout'
        previous = row['block_reason']
        if m and state=='FOLLOW_LANE' and row['error']:
            e = float(row['error'])
            follow += 1
            pinned += abs(e)>.2 and min(left,right)<=55
        if m and row['lock'] in ('RIGHT','LEFT') and row['speed_phase'].startswith('SEARCH_'):
            opposite += (left-right)*(1 if row['lock']=='RIGHT' else -1)<0
    result = dict(matched_pwm=dict(pairs),matched_wheel_samples=sum(pairs.values()))
    if dt:
        result.update(seconds_by_state={k:round(v,3) for k,v in times.items()},
                      search_pct=round(100*times['SEARCH_LANE']/sum(dt),2),
                      pivot_timeouts=missed, follow_frames=follow, low_inner_high_error_frames=pinned,
                      search_opposite_lock_frames=opposite, p95_ms=round(sorted(dt)[math.ceil(.95*len(dt))-1]*1000,2))
    return result


def summarize(path):
    with path.open(encoding='utf8') as fp:
        data=measure(csv.DictReader(fp))
    write_json(path.parent/'summary.json', data)
    return data


def archive(root,path,frames,settings):
    folder=new_run(root,'drive',settings)
    shutil.copyfile(path,folder/'drive.csv')
    if frames:
        shutil.copyfile(path.with_suffix('.npz'),folder/'frames.npz')
    summarize(folder/'drive.csv')
    return folder


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description='Read saved telemetry without opening serial.')
    p.add_argument('path',type=Path)
    p.add_argument('--cm',type=float,help='Measured straight travel in cm')
    p.add_argument('--seconds',type=float,help='Measured motion duration, excluding STOP')
    p.add_argument('--yaw',type=float,help='Measured yaw in degrees, positive right')
    args=p.parse_args()
    with args.path.open(encoding='utf8') as fp:
        result=measure(csv.DictReader(fp))
    if args.cm is not None or args.yaw is not None:
        if not args.seconds or args.seconds<=0:
            p.error('Provide positive --seconds')
        if args.cm is not None:
            result['measured_cm_s']=args.cm/args.seconds
        if args.yaw is not None:
            result['measured_deg_s']=args.yaw/args.seconds
    print(json.dumps(result,indent=2))
