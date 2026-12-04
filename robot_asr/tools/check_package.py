"""Verify published source and optional complete checkpoint fingerprints."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def check(path, entry):
    if not path.is_file() or path.stat().st_size != entry['size'] or sha256(path) != entry['sha256']:
        raise SystemExit('File missing or differs from published fingerprint: ' + str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, help='Also verify all checkpoint files, including the 4.08 GB weight')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'config/package_manifest.json').read_text(encoding='utf-8'))
    for name, entry in manifest['files'].items():
        check(ROOT / name, entry)
    print('Package fingerprints verified:', len(manifest['files']), 'files')
    if args.model_dir:
        model = json.loads((ROOT / 'config/model_manifest.json').read_text(encoding='utf-8'))
        for name, entry in model['files'].items():
            check(args.model_dir / name, entry)
        print('Full medical checkpoint verified:', len(model['files']), 'files')


if __name__ == '__main__':
    main()
