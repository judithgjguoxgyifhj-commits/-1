"""HTTP contract and golden boundary tests using an actual client subprocess."""
import hashlib
import io
import json
import os
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import unittest
import wave

from fastapi.testclient import TestClient

from app import Settings, create_app

BASE = Path(__file__).resolve().parent.parent


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        scripts = self.root / 'client/scripts'
        scripts.mkdir(parents=True)
        shutil.copyfile(Path(__file__).parent / 'upstream_client/scripts/transcribe_recording.py', scripts / 'transcribe_recording.py')
        self.token = self.root / 'client/.api_token'
        self.token.write_text('test-token')
        self.calls, self.fail_at = [], None
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ready":true,"model":"medical-model"}')

            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
                message = BytesParser(policy=default).parsebytes(
                    ('Content-Type: ' + self.headers['Content-Type'] + '\r\nMIME-Version: 1.0\r\n\r\n').encode() + body)
                audio = next(part.get_payload(decode=True) for part in message.iter_parts()
                             if part.get_param('name', header='content-disposition') == 'file')
                owner.calls.append(audio)
                failed = len(owner.calls) == owner.fail_at
                self.send_response(500 if failed else 200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'text': f'片段{len(owner.calls)}',
                    'runtime': 'single_cuda_bf16'}).encode())

        self.upstream = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=self.upstream.serve_forever, daemon=True).start()
        cfg = Settings(root=self.root / 'data', token_file=self.token,
                       client=scripts / 'transcribe_recording.py', python=sys.executable,
                       upstream=f'http://127.0.0.1:{self.upstream.server_port}')
        self.app = create_app(cfg)
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.headers = {'Authorization': 'Bearer test-token', 'Content-Type': 'audio/wav'}

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.upstream.shutdown()
        self.upstream.server_close()
        self.temp.cleanup()

    def wav(self, seconds=1, channels=1):
        b = io.BytesIO()
        with wave.open(b, 'wb') as w:
            w.setparams((channels, 2, 16000, 0, 'NONE', ''))
            w.writeframes(b'\x01\x00' * int(16000 * seconds * channels))
        return b.getvalue()

    def wait_done(self, job):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            value = self.client.get(job['links']['status'], headers=self.headers).json()
            if value['state'] not in ['queued', 'running']:
                return value
            time.sleep(.05)
        self.fail('Test job did not finish')

    def test_whole_recording_matches_saved_23_boundaries_and_pcm(self):
        folder = Path(os.environ.get('ASR_TEST_FIXTURE', BASE / 'deliveries/independent_asr_20261125_184814'))
        if not (folder / 'original.wav').exists():
            self.skipTest('Optional historical audio fixture is not distributed with the package')
        audio = (folder / 'original.wav').read_bytes()
        expected = json.loads((folder / 'evidence/output/transcription.json').read_text(encoding='utf-8'))
        response = self.client.post('/v1/audio/transcriptions', content=audio, headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertTrue(result['complete'])
        self.assertEqual(result['source_sha256'], hashlib.sha256(audio).hexdigest())
        self.assertEqual([[s['start_seconds'], s['end_seconds']] for s in result['segments']],
                         [[s['start_seconds'], s['end_seconds']] for s in expected['segments']])
        self.assertEqual(result['text'], '\n\n'.join('片段' + str(i) for i in range(1, 24)))
        with wave.open(io.BytesIO(audio)) as w:
            original_pcm = w.readframes(w.getnframes())
        pcms = []
        for chunk in self.calls:
            with wave.open(io.BytesIO(chunk)) as w:
                self.assertLessEqual(w.getnframes(), 18 * 16000)
                pcms.append(w.readframes(w.getnframes()))
        self.assertEqual(b''.join(pcms), original_pcm)
        self.assertNotIn('source', result)

    def test_multipart_async_idempotency_and_text(self):
        headers = {'Authorization': 'Bearer test-token', 'Idempotency-Key': 'visit-1'}
        audio = self.wav()
        response = self.client.post('/v1/audio/transcriptions/jobs', headers=headers,
                                    files={'file': ('input.wav', audio, 'audio/wav')})
        self.assertEqual(response.status_code, 202, response.text)
        job = response.json()
        self.assertEqual(self.wait_done(job)['state'], 'done')
        repeat = self.client.post('/v1/audio/transcriptions/jobs', headers=headers,
                                  files={'file': ('input.wav', audio, 'audio/wav')})
        self.assertEqual(repeat.json()['id'], job['id'])
        self.assertEqual(len(self.calls), 1)
        conflict = self.client.post('/v1/audio/transcriptions/jobs', headers=headers,
                                    files={'file': ('input.wav', self.wav(2), 'audio/wav')})
        self.assertEqual(conflict.status_code, 409)
        self.assertEqual(self.client.get(job['links']['text'], headers=headers).text, '片段1\n')

    def test_upstream_failure_does_not_publish_partial_as_complete(self):
        self.fail_at = 2
        response = self.client.post('/v1/audio/transcriptions/jobs', headers=self.headers, content=self.wav(30))
        job = response.json()
        state = self.wait_done(job)
        self.assertEqual(state['state'], 'failed')
        self.assertFalse(state['complete'])
        self.assertEqual(state['completed_segments'], 1)
        self.assertEqual(self.client.get(job['links']['result'], headers=self.headers).status_code, 502)

    def test_auth_and_invalid_audio_are_rejected_before_inference(self):
        self.assertEqual(self.client.post('/v1/audio/transcriptions', content=self.wav()).status_code, 401)
        for audio in [b'invalid', self.wav(channels=2), self.wav()[:-100], self.wav(0.05)]:
            response = self.client.post('/v1/audio/transcriptions', headers=self.headers, content=audio)
            self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(self.calls, [])


if __name__ == '__main__':
    unittest.main()
