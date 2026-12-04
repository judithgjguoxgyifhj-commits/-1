"""Upload a complete WAV once; export text and segment JSON."""
import argparse
import json
import os
from pathlib import Path
import time

import requests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('audio', type=Path)
    p.add_argument('--base', default='http://127.0.0.1:18086')
    p.add_argument('--token-file', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--request-key', required=True)
    p.add_argument('--sync', action='store_true', help='Wait for result in the upload request')
    args = p.parse_args()
    token = args.token_file.read_text().strip() if args.token_file else os.environ['ASR_API_TOKEN']
    session = requests.Session()
    session.trust_env = False
    session.headers.update({'Authorization': 'Bearer ' + token, 'Idempotency-Key': args.request_key})
    args.output.mkdir(parents=True, exist_ok=True)
    base = args.base.rstrip('/')
    endpoint = '/v1/audio/transcriptions' if args.sync else '/v1/audio/transcriptions/jobs'
    with args.audio.open('rb') as audio:
        response = session.post(base + endpoint, data=audio,
                                headers={'Content-Type': 'audio/wav'}, timeout=3700 if args.sync else 120)
    response.raise_for_status()
    value = response.json()
    if not args.sync:
        (args.output / 'job.json').write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
        deadline = time.monotonic() + 7200
        while value['state'] in ['queued', 'running']:
            if time.monotonic() > deadline:
                raise RuntimeError('Polling timed out; saved job.json can be queried without resubmitting')
            print(value['state'], value.get('completed_segments', 0), flush=True)
            time.sleep(2)
            response = session.get(base + value['links']['status'], timeout=30)
            response.raise_for_status()
            value = response.json()
        if value['state'] != 'done':
            raise RuntimeError(value)
        response = session.get(base + value['links']['result'], timeout=30)
        response.raise_for_status()
        value = response.json()
    assert value['complete'] is True
    (args.output / 'transcription.json').write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    (args.output / '转写文本.txt').write_text(value['text'] + '\n', encoding='utf-8')
    print('Saved', value['id'], len(value['segments']), 'segments to', args.output)


if __name__ == '__main__':
    main()
