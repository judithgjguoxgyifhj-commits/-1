#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CONFIG=${ROBOT_ASR_CONFIG:-$ROOT/.env}
if [ -f "$CONFIG" ]; then
    set -a
    . "$CONFIG"
    set +a
fi
export ROBOT_PYTHON=${ROBOT_PYTHON:-/home/wwxq/miniconda3/envs/medicalRobot/bin/python}
export LONG_ASR_TOKEN_FILE=${LONG_ASR_TOKEN_FILE:-/home/wwxq/asr_migration_20261120/web_sft_service_20261123/sources/.api_token}
export LONG_ASR_UPSTREAM=${LONG_ASR_UPSTREAM:-http://127.0.0.1:18083}
export LONG_ASR_DATA=${LONG_ASR_DATA:-$ROOT/data}
export LONG_ASR_TIMEOUT=${LONG_ASR_TIMEOUT:-3600}
export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT/python_deps${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"
"$ROBOT_PYTHON" tools/check_package.py
"$ROBOT_PYTHON" tools/prepare_robot.py
exec "$ROBOT_PYTHON" -m uvicorn api.app:create_app --factory \
    --host "${LONG_ASR_HOST:-0.0.0.0}" --port "${LONG_ASR_PORT:-18086}" --workers 1
