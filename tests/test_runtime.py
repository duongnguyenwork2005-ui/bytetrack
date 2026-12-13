"""Behavioral smoke tests; no dataset or detector weights required."""
from pathlib import Path
from contextlib import ExitStack
import os,sys,subprocess,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ['BYTETRACK_BACKEND']='ultralytics'
os.environ['YOLO_CONFIG_DIR']=str(ROOT/'.cache')
(ROOT/'.cache/Ultralytics').mkdir(parents=True,exist_ok=True)
import run_tracking as rt
from particle.gaussian import installed as gaussian

class Sequence:
    orig_shape=(480,640)
    def iter_frames(self):
        for i in range(1,13):
            boxes=np.empty((0,6),dtype=np.float32) if i in [5,6] else np.array([[100+2*i,100,180+2*i,150,.9,2]],dtype=np.float32)
            yield i,(i-1)/25,False,boxes

class RuntimeTests(unittest.TestCase):
    def run_filter(self,mode):
        if mode=='pf':
            native=ROOT/'src/particle/native'/('kernel.dll' if os.name=='nt' else 'kernel.so')
            if not native.exists():
                run=subprocess.run([sys.executable,str(native.parent/'build.py')],capture_output=True,text=True)
                if run.returncode:self.skipTest('PF needs a C compiler; see README')
        cfg=rt.load_tracker_cfg(ROOT/'configs'/(mode+'.yaml'))
        with ExitStack() as ctx:
            ctx.enter_context(gaussian())
            if mode=='pf':
                from particle.confidence import installed
                ctx.enter_context(installed())
            first=rt.track_video(Sequence(),cfg,1/25,'steps',seed=7,video='synthetic')
            second=rt.track_video(Sequence(),cfg,1/25,'steps',seed=7,video='synthetic')
        mot,cls,timing=first
        self.assertEqual(len(timing),12)
        self.assertEqual(timing.n_dets.tolist()[4:6],[0,0])
        self.assertFalse(mot.empty)
        self.assertTrue(np.isfinite(mot.to_numpy(float)).all())
        self.assertFalse(mot.duplicated(['frame','id']).any())
        self.assertEqual(set(mot.id),{1})
        self.assertTrue(mot.equals(second[0]))
        self.assertTrue(cls.equals(second[1]))
    def test_kf(self):self.run_filter('kf')
    def test_ekf(self):self.run_filter('ekf')
    def test_ukf(self):self.run_filter('ukf')
    def test_pf(self):self.run_filter('pf')
if __name__=='__main__':unittest.main()
