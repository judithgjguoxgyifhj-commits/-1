"""Transcribe a user recording in bounded chunks through the deployed ASR API."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import wave
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('audio', type=Path)
p.add_argument('--output-dir', type=Path, required=True)
p.add_argument('--api-url', default='http://10.12.43.173:18080')
p.add_argument('--chunk-seconds', type=int, default=18)
a = p.parse_args()
source = a.audio.read_bytes()
with wave.open(io.BytesIO(source), 'rb') as stream:
    channels, width, rate, frames, *_ = stream.getparams()
    if channels != 1 or width != 2 or rate != 16000:
        raise RuntimeError('This client expects mono PCM16 16 kHz WAV')
    pcm = stream.readframes(frames)
audio = np.frombuffer(pcm, dtype='<i2')
a.output_dir.mkdir(parents=True, exist_ok=True)
session = requests.Session()
session.trust_env = False
health = session.get(a.api_url+'/health', timeout=15)
health.raise_for_status()
headers = {'Authorization': 'Bearer '+(ROOT/'.api_token').read_text().strip()}
report = {'source': str(a.audio), 'source_sha256': hashlib.sha256(source).hexdigest(),
          'duration_seconds': frames/rate, 'health': health.json(),
          'language': 'Chinese', 'segments': [], 'complete': False}
offset = 0
while offset < len(audio):
    if len(audio)-offset <= a.chunk_seconds*rate:
        end = len(audio)
    else:
        # Match the <=20 s training window and cut near a quiet boundary.
        candidates = range(offset+(a.chunk_seconds-5)*rate, offset+a.chunk_seconds*rate, rate//20)
        end = min(candidates, key=lambda i: np.mean(audio[i-rate//20:i+rate//20].astype(np.float32)**2))
    payload = io.BytesIO()
    with wave.open(payload, 'wb') as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(pcm[offset*2:end*2])
    response = session.post(a.api_url+'/v1/audio/transcriptions', headers=headers,
        files={'file': ('segment.wav', payload.getvalue(), 'audio/wav')},
        data={'model': 'qwen3-asr', 'language': 'zh'}, timeout=600)
    response.raise_for_status()
    result = response.json()
    segment = {'start_seconds': round(offset/rate, 3), 'end_seconds': round(end/rate, 3),
               'text': result['text'], 'runtime': result['runtime']}
    report['segments'].append(segment)
    (a.output_dir/'transcription.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(segment, ensure_ascii=True), flush=True)
    offset = end
report['complete'] = True
report['text'] = '\n\n'.join(row['text'] for row in report['segments'])
(a.output_dir/'transcription.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
(a.output_dir/'转写文本.txt').write_text(report['text']+'\n', encoding='utf-8')
print('TRANSCRIPTION COMPLETE', flush=True)
