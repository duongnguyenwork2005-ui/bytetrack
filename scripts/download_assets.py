"""Download published thesis assets with SHA256 verification (Python stdlib)."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import urllib.request

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--model', action='store_true', help='Download only the mixed5 checkpoint')
    group.add_argument('--all', action='store_true', help='Download all release assets')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'publication/assets.json').read_text(encoding='utf-8'))
    for item in manifest['assets']:
        if args.model and item['name'] != 'yolov8n_mixed5_interp50.pt':
            continue
        target = ROOT / item['local_path']
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() == item['sha256']:
                print('Already verified:', target)
                continue
            raise SystemExit('Existing file has a different SHA256; move it aside first: ' + str(target))
        temp = target.with_name(target.name + '.download')
        request = urllib.request.Request(item['url'], headers={'User-Agent': 'ByteTrack-thesis/1.0'})
        digest = hashlib.sha256()
        size = 0
        try:
            print('Downloading:', item['name'], flush=True)
            with urllib.request.urlopen(request, timeout=120) as response, temp.open('wb') as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    size += len(chunk)
                    output.write(chunk)
            if digest.hexdigest() != item['sha256'] or size != item['size']:
                raise RuntimeError('Download verification failed: ' + item['name'])
            os.replace(temp, target)
            print('Verified:', target, flush=True)
        finally:
            temp.unlink(missing_ok=True)

if __name__ == '__main__':
    main()
