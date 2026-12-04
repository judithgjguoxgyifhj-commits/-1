"""Whole-recording HTTP facade around the verified original 18-second client."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
import time
import wave
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass

import requests
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

HERE = Path(__file__).resolve().parent
CLIENT_SHA = 'b3253c7cb61e2bc611d1f34ca560304a139e905f773c9499f81b27f601bb866c'
JOB_RE = re.compile(r'long_[0-9a-f]{24}')
KEY_RE = re.compile(r'[A-Za-z0-9._:-]{1,128}')
UPLOAD_SCHEMA = {
    'requestBody': {
        'required': True,
        'content': {
            'audio/wav': {'schema': {'type': 'string', 'format': 'binary'}},
            'multipart/form-data': {
                'schema': {
                    'type': 'object', 'required': ['file'],
                    'properties': {'file': {'type': 'string', 'format': 'binary'}},
                },
            },
        },
    },
}


@dataclass
class Settings:
    root: Path
    token_file: Path
    client: Path
    python: str = sys.executable
    upstream: str = 'http://127.0.0.1:18083'
    model: str = 'medical-model'
    max_bytes: int = 60 * 1024**2
    timeout: int = 3600
    queue_limit: int = 16

    @classmethod
    def from_env(cls):
        return cls(root=Path(os.getenv('LONG_ASR_DATA', HERE / 'data')).resolve(),
                   token_file=Path(os.environ['LONG_ASR_TOKEN_FILE']).resolve(),
                   client=Path(os.getenv('LONG_ASR_CLIENT', HERE / 'upstream_client/scripts/transcribe_recording.py')).absolute(),
                   upstream=os.getenv('LONG_ASR_UPSTREAM', 'http://127.0.0.1:18083').rstrip('/'),
                   timeout=int(os.getenv('LONG_ASR_TIMEOUT', '3600')))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


class Engine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.token = cfg.token_file.read_text(encoding='utf-8').strip()
        if not self.token:
            raise RuntimeError('Empty service token')
        if hashlib.sha256(cfg.client.read_bytes()).hexdigest() != CLIENT_SHA:
            raise RuntimeError('Original transcription client hash differs')
        client_token = cfg.client.parent.parent / '.api_token'
        if not secrets.compare_digest(client_token.read_text().strip(), self.token):
            raise RuntimeError('Client token and service token differ')
        cfg.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='long-asr')
        self.pending: dict[str, Future] = {}
        self.closed = False
        # Persisted jobs survive restarts; interrupted inference is never silently replayed.
        for p in cfg.root.glob('long_*/state.json'):
            value = read_json(p)
            if value['state'] in ['queued', 'running']:
                value.update(state='interrupted', error='Service restarted during transcription', updated_at=time.time())
                write_json(p, value)

    def folder(self, job_id):
        if not JOB_RE.fullmatch(job_id):
            raise HTTPException(404, 'Job not found')
        p = self.cfg.root / job_id
        if not (p / 'state.json').exists():
            raise HTTPException(404, 'Job not found')
        return p

    def get(self, job_id):
        with self.lock:
            p = self.folder(job_id)
            value = read_json(p / 'state.json')
        result = p / 'output/transcription.json'
        if result.exists():
            try:
                partial = read_json(result)
                segments = partial.get('segments', [])
                value['completed_segments'] = len(segments)
                value['through_seconds'] = segments[-1]['end_seconds'] if segments else 0
            except (json.JSONDecodeError, OSError):
                pass  # The original client saves progress in place.
        return value

    def update(self, job_id, **changes):
        with self.lock:
            p = self.folder(job_id) / 'state.json'
            state = read_json(p)
            state.update(changes, updated_at=time.time())
            write_json(p, state)

    def health(self):
        session = requests.Session()
        session.trust_env = False
        try:
            response = session.get(self.cfg.upstream + '/health', timeout=5)
            response.raise_for_status()
            value = response.json()
            return bool(value.get('ready') and value.get('model') == self.cfg.model)
        except (requests.RequestException, ValueError):
            return False
        finally:
            session.close()

    def validate_audio(self, audio):
        if len(audio) > self.cfg.max_bytes:
            raise HTTPException(413, 'Audio exceeds 60 MiB')
        try:
            with wave.open(io.BytesIO(audio), 'rb') as stream:
                if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getcomptype()) != (1, 2, 16000, 'NONE'):
                    raise ValueError('Expected mono PCM16 16000 Hz WAV')
                frames = stream.getnframes()
                if not 1600 <= frames <= 1800 * 16000:
                    raise ValueError('Audio duration must be 0.1 to 1800 seconds')
                if len(stream.readframes(frames)) != frames * 2:
                    raise ValueError('Truncated WAV data')
            return frames / 16000
        except (wave.Error, EOFError, ValueError) as exc:
            raise HTTPException(422, str(exc) or 'Invalid WAV') from None

    def submit(self, audio, key):
        duration = self.validate_audio(audio)
        sha = hashlib.sha256(audio).hexdigest()
        if key is not None and not KEY_RE.fullmatch(key):
            raise HTTPException(422, 'Invalid Idempotency-Key')
        with self.lock:
            if self.closed:
                raise HTTPException(503, 'Service is stopping')
            self.pending = {k: f for k, f in self.pending.items() if not f.done()}
            index = self.cfg.root / ('key_' + hashlib.sha256(key.encode()).hexdigest() + '.json') if key else None
            if index and index.exists():
                prior = read_json(index)
                if prior['source_sha256'] != sha:
                    raise HTTPException(409, 'Idempotency-Key already used for different audio')
                return self.get(prior['id'])
            if len(self.pending) >= self.cfg.queue_limit:
                raise HTTPException(429, 'Transcription queue full')
            job_id = 'long_' + secrets.token_hex(12)
            folder = self.cfg.root / job_id
            folder.mkdir()
            (folder / 'input.wav').write_bytes(audio)
            state = {'id': job_id, 'state': 'queued', 'complete': False, 'error': None,
                     'created_at': time.time(), 'updated_at': time.time(),
                     'source_sha256': sha, 'duration_seconds': duration,
                     'chunk_seconds': 18, 'completed_segments': 0,
                     'links': {'status': f'/v1/audio/transcriptions/jobs/{job_id}',
                               'result': f'/v1/audio/transcriptions/jobs/{job_id}/result',
                               'text': f'/v1/audio/transcriptions/jobs/{job_id}/text'}}
            write_json(folder / 'state.json', state)
            if index:
                write_json(index, {'id': job_id, 'source_sha256': sha})
            self.pending[job_id] = self.pool.submit(self.run, job_id)
            return state

    def run(self, job_id):
        folder = self.folder(job_id)
        self.update(job_id, state='running', started_at=time.time())
        start = time.monotonic()
        try:
            if not self.health():
                raise RuntimeError('Upstream ASR is unavailable or model differs')
            command = [self.cfg.python, str(self.cfg.client), str(folder / 'input.wav'),
                       '--api-url', self.cfg.upstream, '--chunk-seconds', '18',
                       '--output-dir', str(folder / 'output')]
            with (folder / 'client.log').open('w', encoding='utf-8') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=self.cfg.timeout)
            result = read_json(folder / 'output/transcription.json')
            if result.get('complete') is not True or not isinstance(result.get('text'), str):
                raise RuntimeError('Incomplete transcription result')
            if result['source_sha256'] != self.get(job_id)['source_sha256']:
                raise RuntimeError('Audio hash differs')
            if hashlib.sha256(self.cfg.client.read_bytes()).hexdigest() != CLIENT_SHA:
                raise RuntimeError('Original client changed')
            if not result.get('segments') or any(s.get('runtime') != 'single_cuda_bf16' for s in result['segments']):
                raise RuntimeError('ASR runtime differs from verified BF16 service')
            self.update(job_id, state='done', complete=True, completed_segments=len(result['segments']),
                        request_seconds=round(time.monotonic() - start, 3), finished_at=time.time())
        except subprocess.TimeoutExpired:
            self.update(job_id, state='failed', error='Transcription timed out; partial output is not a complete result')
        except subprocess.CalledProcessError:
            self.update(job_id, state='failed', error='Upstream transcription failed; inspect server-local client.log')
        except Exception as exc:
            self.update(job_id, state='failed', error=str(exc)[:400])

    def result(self, job_id):
        state = self.get(job_id)
        if state['state'] != 'done':
            raise HTTPException(409 if state['state'] in ['queued', 'running'] else 502,
                                {'id': job_id, 'state': state['state'], 'error': state['error']})
        result = read_json(self.folder(job_id) / 'output/transcription.json')
        # Internal paths are not useful to callers. Text and timestamps stay unchanged.
        result.pop('source', None)
        result.update(id=job_id, model=self.cfg.model, chunk_seconds=18,
                      request_seconds=state['request_seconds'])
        return result

    def stop(self):
        with self.lock:
            self.closed = True
            for job_id, future in self.pending.items():
                if future.cancel():
                    self.update(job_id, state='interrupted', error='Service stopped before transcription started')
        self.pool.shutdown(wait=True, cancel_futures=True)


def create_app(cfg=None):
    cfg = cfg or Settings.from_env()
    engine = Engine(cfg)

    @asynccontextmanager
    async def lifespan(app):
        yield
        engine.stop()

    app = FastAPI(title='完整录音18秒分段转写接口', version='1.0.0', lifespan=lifespan)
    app.state.engine = engine

    def auth(credentials: HTTPAuthorizationCredentials | None = Depends(HTTPBearer(auto_error=False))):
        if credentials is None or not secrets.compare_digest(credentials.credentials, engine.token):
            raise HTTPException(401, 'Invalid API token')

    async def audio_body(request):
        # Bound raw and multipart requests before decoding the form.
        chunks, size = [], 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > cfg.max_bytes + 1024**2:
                raise HTTPException(413, 'Upload exceeds size limit')
            chunks.append(chunk)
        body = b''.join(chunks)
        content_type = request.headers.get('content-type', '').split(';', 1)[0].lower()
        if content_type == 'multipart/form-data':
            # Replay the bounded body through Starlette's public form parser.
            sent = False
            async def receive():
                nonlocal sent
                if sent:
                    return {'type': 'http.request', 'body': b'', 'more_body': False}
                sent = True
                return {'type': 'http.request', 'body': body, 'more_body': False}
            form_request = Request(request.scope, receive)
            async with form_request.form(max_files=1, max_fields=4) as form:
                file = form.get('file')
                if file is None or not hasattr(file, 'read'):
                    raise HTTPException(422, 'Multipart field file is required')
                if form.get('language', 'zh') not in ['zh', 'Chinese', '']:
                    raise HTTPException(422, 'Only Chinese is supported by this pipeline')
                if form.get('response_format', 'json') != 'json':
                    raise HTTPException(422, 'Use response_format=json; download plain text from the job text endpoint')
                return await file.read(cfg.max_bytes + 1)
        if content_type not in ['audio/wav', 'audio/x-wav', 'application/octet-stream']:
            raise HTTPException(415, 'Upload WAV bytes or multipart field file')
        return body

    @app.get('/health')
    def health():
        return {'service': 'long-recording-asr', 'alive': True, 'version': '1.0.0',
                'chunk_seconds': 18, 'upstream_readiness_checked': False}

    @app.get('/v1/services', dependencies=[Depends(auth)])
    def services():
        return {'ready': engine.health(), 'model': cfg.model, 'chunk_seconds': 18}

    @app.post('/v1/audio/transcriptions', dependencies=[Depends(auth)], openapi_extra=UPLOAD_SCHEMA)
    async def transcribe(request: Request, idempotency_key: str | None = Header(None)):
        import asyncio
        job = engine.submit(await audio_body(request), idempotency_key)
        request.state.job_id = job['id']
        while engine.get(job['id'])['state'] in ['queued', 'running']:
            await asyncio.sleep(.25)
        return engine.result(job['id'])

    @app.post('/v1/audio/transcriptions/jobs', status_code=202, dependencies=[Depends(auth)], openapi_extra=UPLOAD_SCHEMA)
    async def submit(request: Request, idempotency_key: str | None = Header(None)):
        return engine.submit(await audio_body(request), idempotency_key)

    @app.get('/v1/audio/transcriptions/jobs/{job_id}', dependencies=[Depends(auth)])
    def status(job_id: str):
        return engine.get(job_id)

    @app.get('/v1/audio/transcriptions/jobs/{job_id}/result', dependencies=[Depends(auth)])
    def result(job_id: str):
        return engine.result(job_id)

    @app.get('/v1/audio/transcriptions/jobs/{job_id}/text', response_class=PlainTextResponse,
             dependencies=[Depends(auth)])
    def text(job_id: str):
        return engine.result(job_id)['text'] + '\n'

    return app
