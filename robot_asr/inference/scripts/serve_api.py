"""OpenAI-compatible transcription endpoint for the base or a full SFT checkpoint."""
import io, os, pathlib, secrets, threading
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from asr_runtime import load_asr

ROOT=pathlib.Path(__file__).resolve().parents[1]
MODEL=os.environ.get('ASR_MODEL_PATH',str(ROOT/'models/Qwen3-ASR-1.7B'))
TOKEN_FILE=ROOT/'.api_token'
if not TOKEN_FILE.exists():
    fd=os.open(TOKEN_FILE,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w') as f:f.write(secrets.token_urlsafe(32))
TOKEN=TOKEN_FILE.read_text().strip()
app=FastAPI(title='Medical Qwen3-ASR')
lock=threading.Lock();asr=None

@app.on_event('startup')
def startup():
    global asr
    asr=load_asr(MODEL)

@app.get('/health')
def health():return {'ready':asr is not None,'model':pathlib.Path(MODEL).name}

@app.post('/v1/audio/transcriptions')
def transcribe(file:UploadFile=File(...),model:str=Form('qwen3-asr'),language:str=Form('zh'),
               response_format:str=Form('json'),authorization:str=Header('')):
    if not secrets.compare_digest(authorization,'Bearer '+TOKEN):raise HTTPException(401,'Invalid API token')
    if language not in ['zh','Chinese','']:raise HTTPException(400,'Use zh, Chinese, or empty language')
    if response_format not in ['json','text']:raise HTTPException(400,'Use json or text response_format')
    data=file.file.read(25*1024*1024+1)
    if len(data)>25*1024*1024:raise HTTPException(413,'Audio exceeds 25 MiB')
    try:
        audio,sr=sf.read(io.BytesIO(data),dtype='float32',always_2d=True)
        if len(audio)/sr>120:raise ValueError('Audio exceeds 120 seconds; split long recordings first')
        audio=audio.mean(axis=1)
        if not len(audio) or not np.isfinite(audio).all():raise ValueError('Empty or invalid audio')
    except Exception as e:raise HTTPException(400,str(e))
    with lock:
        result=asr.transcribe(audio=(audio,sr),language='Chinese' if language else None,context='')[0]
    if response_format=='text':return PlainTextResponse(result.text)
    return {'text':result.text,'language':result.language,'model':pathlib.Path(MODEL).name,'runtime':asr.runtime}
