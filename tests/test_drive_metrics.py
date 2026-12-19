import csv
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from handle_frame.telemetry_log import save_pulse, save_drive
from drive_metrics import measure


class TestDriveMetrics(unittest.TestCase):
    def test_delay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[(0.,'$M,7,115,0*00',6,0,0,2),(.05,'$M,8,40,0*00',7,157,0,1),
                  (.10,'$M,9,40,0*00',7,157,0,1)]
            save_pulse(root,'left',115,rows,.1).result()
            data=json.loads(next(root.glob('runs/*/summary.json')).read_text())
            self.assertEqual(data['matched_pwm'],{'L 115 -> 157':1})

    def test_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            frame=np.zeros((5,5,3),np.uint8)
            for i in range(2):
                save_drive(root/'last_drive.csv',[],.5,'stop',[(.4,frame)] if i==0 else [],dict(i=i)).result()
            self.assertEqual(len(list(root.glob('runs/*/frames.npz'))),1)
            self.assertEqual(len(list(root.glob('runs/*/drive.csv'))),2)
            self.assertEqual(len(list(root.glob('runs/*/config.json'))),2)

    def test_score(self):
        row=dict(command='$M,9,115,52*00',feedback_seq='',state='FOLLOW_LANE',
                 frame_dt='.04',error='.3',lock='',block_reason='')
        search=dict(row,state='SEARCH_LANE',frame_dt='.08',block_reason='pivot_timeout')
        result=measure([row,search,search])
        self.assertEqual(result['search_pct'],80)
        self.assertEqual(result['pivot_timeouts'],1)
        self.assertEqual(result['low_inner_high_error_frames'],1)
