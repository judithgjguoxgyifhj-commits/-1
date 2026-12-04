"""Bind the original client to the robot token and check its existing backend."""
import importlib.metadata
import os
from pathlib import Path
import socket
import sys

import requests

ROOT = Path(__file__).resolve().parent.parent


def main():
    if sys.version_info[:3] != (3, 11, 18):
        raise SystemExit('Use the robot medicalRobot Python 3.11.18 interpreter')
    for name in ('numpy', 'python-multipart', 'fastapi', 'uvicorn', 'requests'):
        version = importlib.metadata.version(name)
        if name in ('numpy', 'python-multipart'):
            expected = {'numpy': '1.26.4', 'python-multipart': '0.0.20'}[name]
            if version != expected:
                raise SystemExit(f'{name}: expected {expected}, got {version}; install robot overlay')
        print(name, version)
    token = Path(os.environ['LONG_ASR_TOKEN_FILE']).resolve(strict=True)
    if not token.read_text().strip():
        raise SystemExit('Robot token file is empty')
    target = ROOT / 'api/upstream_client/.api_token'
    if target.exists() or target.is_symlink():
        if not target.is_symlink() or target.resolve() != token:
            raise SystemExit('Client token binding already exists and differs: ' + str(target))
    else:
        target.symlink_to(token)
    upstream = os.environ.get('LONG_ASR_UPSTREAM', 'http://127.0.0.1:18083').rstrip('/')
    with requests.Session() as session:
        session.trust_env = False
        response = session.get(upstream + '/health', timeout=10)
        response.raise_for_status()
        health = response.json()
    if not health.get('ready') or health.get('model') != 'medical-model':
        raise SystemExit('Expected ready medical-model backend on 18083; got ' + str(health))
    host = os.environ.get('LONG_ASR_HOST', '0.0.0.0')
    port = int(os.environ.get('LONG_ASR_PORT', '18086'))
    with socket.socket() as probe:
        probe.bind((host, port))
    print('Robot backend ready; token linked; API port available:', port)


if __name__ == '__main__':
    main()
