"""YOLO + ByteTrack command-line application for KF, EKF, UKF and PF."""
from pathlib import Path
from contextlib import ExitStack
import argparse,sys,os,subprocess,time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('BYTETRACK_BACKEND','ultralytics')
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'.cache'))
(Path(os.environ['YOLO_CONFIG_DIR'])/'Ultralytics').mkdir(parents=True,exist_ok=True)

def main():
    p=argparse.ArgumentParser(description='Track vehicles with YOLO and ByteTrack: KF / EKF / UKF / PF')
    p.add_argument('--source',required=True,help='Video file or image directory')
    p.add_argument('--weights',help='YOLO .pt weights; default downloads YOLOv8n COCO on first use')
    p.add_argument('--filter',choices=['kf','ekf','ukf','pf'],default='kf')
    p.add_argument('--frames',type=int,help='Maximum frames; omit to process the whole input')
    p.add_argument('--fps',type=float,help='Required for an image directory')
    p.add_argument('--device',default='auto',help='auto, cpu or CUDA device index')
    p.add_argument('--classes',nargs='+',type=int,help='Raw class IDs; default infers vehicle IDs from checkpoint names')
    p.add_argument('--conf-min',type=float,choices=[0.10,0.25],default=0.25,help='Detection prefilter; 0.10 enables the low-score association stage')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--output',help='Output directory (default: a new outputs/run_TIMESTAMP folder)')
    p.add_argument('--no-show',action='store_true')
    a=p.parse_args()
    source=Path(a.source).resolve()
    if not source.exists():p.error('Input does not exist: '+str(source))
    if a.frames is not None and a.frames<=0:p.error('--frames must be positive')
    if source.is_dir() and (a.fps is None or a.fps<=0):p.error('Image directories require --fps > 0')
    import torch
    if a.weights:
        weights=Path(a.weights).resolve()
        if not weights.is_file():p.error('Weights do not exist: '+str(weights))
    else:
        weights=ROOT/'models/yolov8n.pt';weights.parent.mkdir(exist_ok=True)
        if not weights.exists():
            from ultralytics import YOLO
            previous=Path.cwd()
            try:
                os.chdir(weights.parent);YOLO('yolov8n.pt')
            finally:os.chdir(previous)
    if a.classes is None:
        from ultralytics import YOLO
        probe=YOLO(str(weights))
        names=probe.names
        names=names if isinstance(names,dict) else dict(enumerate(names))
        vehicles={'car','truck','bus','motorcycle','bicycle','motorbike'}
        a.classes=sorted(int(k) for k,v in names.items() if str(v).lower() in vehicles)
        del probe
        if not a.classes:p.error('No vehicle class names found; specify --classes explicitly')
    if a.filter=='pf':
        native=ROOT/'src/particle/native'/('kernel.dll' if os.name=='nt' else 'kernel.so')
        if not native.exists():
            print('Building PF float64 kernel. Windows requires Visual Studio C++ Build Tools; Linux requires a C compiler.',flush=True)
            subprocess.run([sys.executable,str(native.parent/'build.py')],check=True)
    import track_video_file
    from particle.gaussian import installed as gaussian
    output=Path(a.output).resolve() if a.output else ROOT/'outputs'/('run_'+time.strftime('%Y%m%d_%H%M%S'))
    if output.exists():p.error('Output already exists; choose a new directory')
    device=('0' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    sys.argv=['track_video_file.py','--source',str(source),'--model',str(weights),'--tracker-yaml',str(ROOT/'configs'/(a.filter+'.yaml')),
        '--device',device,'--conf-min',str(a.conf_min),'--det-conf','0.05','--max-det','300','--track-buffer-sec','1.2',
        '--elapsed-mode','steps','--seed',str(a.seed),'--out',str(output),'--save-video','--classes',*[str(c) for c in a.classes]]
    if a.frames:sys.argv+=['--max-frames',str(a.frames)]
    if a.fps:sys.argv+=['--fps',str(a.fps)]
    if not a.no_show:sys.argv+=['--show']
    with ExitStack() as context:
        context.enter_context(gaussian())
        if a.filter=='pf':
            from particle.confidence import installed as particle
            context.enter_context(particle())
        return track_video_file.main()
if __name__=='__main__':raise SystemExit(main())
