"""Windows video picker; delegates processing to the public CLI."""
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog

def main():
    root = Path(__file__).resolve().parents[1]
    window = tk.Tk()
    window.withdraw()
    try:
        source = filedialog.askopenfilename(title='Choose a traffic video', filetypes=[('Video', '*.mp4 *.avi *.mov *.mkv'), ('All files', '*.*')])
    finally:
        window.destroy()
    if not source:
        print('No video selected.')
        return 0
    mode = input('Filter [kf/ekf/ukf/pf], Enter = kf: ').strip().lower() or 'kf'
    if mode not in ('kf', 'ekf', 'ukf', 'pf'):
        raise SystemExit('Choose kf, ekf, ukf or pf.')
    model = root / 'models/yolov8n_mixed5_interp50.pt'
    if not model.is_file():
        subprocess.run([sys.executable, str(root / 'scripts/download_assets.py'), '--model'], check=True)
    return subprocess.call([sys.executable, str(root / 'app.py'), '--source', source, '--weights', str(model), '--filter', mode, '--conf-min', '0.10', '--frames', '300'], cwd=root)

if __name__ == '__main__':
    raise SystemExit(main())
