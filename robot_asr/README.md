# 机器人完整录音转写接口（18086）

调用方一次上传完整 WAV，即可获得医疗微调 ASR 的全文和分段时间。对外调用 `18086`；分段与合并均在机器人侧完成。

```text
完整录音
  → 18086 接收并保存任务
  → 服务内的原版客户端按 18 秒上限切分
     每段起点后 13～不足 18 秒之间，每 50ms 比较一次前后各 50ms 的均方能量
  → 各段串行调用机器人本机 18083 医疗微调 ASR
  → 按原顺序用两个换行连接文字
  → 18086 返回完整结果、分段时间及音频 SHA-256
```

这里的“原版客户端”是 18086 服务内部调用 18083 的程序。外部 HTTP 调用者不必自行切分。不是固定 18 秒硬切，也没有进行 VAD、降噪、增强、声纹识别、逐字对齐或 LLM 纠错。尾段不超过 18 秒时整体保留，全部音频连续覆盖。

## 本次发布范围

按“只上传机器人配置”的要求，仓库提供机器人接口代码、原版模型加载代码、完整模型配置/分词器快照、依赖版本、Docker 后端配置及部署文档。**4,076,191,640 字节的 `model.safetensors` 不在 Git 中**，使用机器人现有的 `checkpoint-332`；仓库中的 `model_metadata` 不能单独推理。

默认模型位置：

```text
/home/wwxq/asr_migration_20261120/models/Qwen3-ASR-1.7B-medical-step332/checkpoint-332
```

权重 SHA-256：`fd0c1d0a1ac0ad351978dd0eebd480aac3d95192e7a874e96edd6c6af8efdc31`。完整模型目录每个文件的大小与哈希在 [model_manifest.json](config/model_manifest.json)。新机器人须另外取得完整 checkpoint 并校验；不能仅克隆仓库就宣称具备全部模型。

## 现有机器人上启动

以下操作由你在机器人终端执行。本次整理/发布代码没有登录或改动机器人。

```bash
git clone --branch codex/robot-asr-api-20261126 https://gitee.com/dong-gaoxiang/medical-robot-voice-recognition.git
cd medical-robot-voice-recognition/robot_asr
cp config/robot.env.example .env
```

`.env` 使用机器人已有路径，若实际路径不同先修改。原始配置固定为：

| 项目 | 配置 |
|---|---|
| 对外接口解释器 | `/home/wwxq/miniconda3/envs/medicalRobot/bin/python`，Python 3.11.18 |
| 对外接口 / 底层模型 | `0.0.0.0:18086` / `127.0.0.1:18083` |
| ASR | Qwen3-ASR-1.7B 医疗全参数 SFT，checkpoint-332 |
| 推理实现 | qwen-asr 0.0.6 / Transformers 4.57.6 |
| 生成配置 | 单 GPU BF16、SDPA、batch 1、max_new_tokens 512 |
| 语言 / 上下文 | Chinese / 空字符串 |

先检查底层服务和完整模型：

```bash
curl --fail http://127.0.0.1:18083/health
/home/wwxq/miniconda3/envs/medicalRobot/bin/python tools/check_package.py \
  --model-dir /home/wwxq/asr_migration_20261120/models/Qwen3-ASR-1.7B-medical-step332/checkpoint-332
```

`health` 应含 `ready: true`、`model: medical-model`。健康标签不等同于权重证明，所以另行检查模型哈希。`18083` 必须确实使用对应模型和本仓库同指纹加载代码。

按原机器人方式，将两个专用依赖安装至本目录，不改 conda 环境的安装包：

```bash
/home/wwxq/miniconda3/envs/medicalRobot/bin/python -m pip install \
  --only-binary=:all: --no-deps --target ./python_deps \
  -r requirements-robot-overlay.txt
sh start_robot.sh
```

FastAPI、Uvicorn、requests 由 `medicalRobot` 现有环境提供；启动器会检查 Python 版本、专用依赖、原脚本指纹、18083 就绪和 18086 端口，并为原客户端建立令牌文件链接。令牌沿用已有文件，不在仓库或终端打印。

若 `18086` 已被原接口占用，应直接使用原接口，或由你核对并停止旧接口后再启动本包。不要同时启动两份，不要为升级此接口停止 18083 模型。详细后台运行和可选 Docker 后端重建见 [机器人部署说明](docs/部署与维护.md)。

## 一次调用获得全文

输入：16 kHz、单声道、PCM16 WAV；0.1 秒～30 分钟；文件不超过 60 MiB。MP3/M4A 需先转换，不能只改扩展名。接口使用 Bearer 认证。

推荐使用随包客户端：只上传一次，默认异步提交、自动轮询并下载结果。

```bash
/home/wwxq/miniconda3/envs/medicalRobot/bin/python api/client.py /绝对路径/完整录音.wav \
  --base http://127.0.0.1:18086 \
  --token-file /home/wwxq/asr_migration_20261120/web_sft_service_20261123/sources/.api_token \
  --request-key recording-test-001 \
  --output ./output/recording-test-001
```

输出为 `transcription.json` 和 `转写文本.txt`，异步调用另保存 `job.json`。重新推理使用新的 `--request-key`；同 key 同音频返回原任务，避免重复计算。客户端不加载模型、不切分。

也可以直接同步调用：

```python
import json
from pathlib import Path
import requests

token_file = Path('/home/wwxq/asr_migration_20261120/web_sft_service_20261123/sources/.api_token')
with requests.Session() as session:
    session.trust_env = False
    with open('/绝对路径/完整录音.wav', 'rb') as audio:
        response = session.post(
            'http://127.0.0.1:18086/v1/audio/transcriptions',
            headers={'Authorization': 'Bearer ' + token_file.read_text().strip(),
                     'Idempotency-Key': 'recording-test-002'},
            files={'file': ('recording.wav', audio, 'audio/wav')},
            timeout=3700,
        )
    response.raise_for_status()
    result = response.json()
    assert result['complete'] is True
    Path('result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    Path('转写文本.txt').write_text(result['text'] + '\n', encoding='utf-8')
    print(result['text'])
```

从其他电脑调用时，将 `127.0.0.1` 改为机器人实际 IP，例如 `172.27.66.155`，并在调用电脑安全配置同一令牌。机器人 IP 可能变化，部署时以实际地址为准。

## API 与返回值

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/health` | 检查 18086 存活，不代表模型就绪 |
| GET | `/v1/services` | 检查 18083 就绪及模型标签，需认证 |
| POST | `/v1/audio/transcriptions` | 完整 WAV，同步返回 JSON |
| POST | `/v1/audio/transcriptions/jobs` | 完整 WAV，异步返回 202 和任务 ID |
| GET | `/v1/audio/transcriptions/jobs/{id}` | 状态与已完成片段数 |
| GET | `/v1/audio/transcriptions/jobs/{id}/result` | 完整 JSON |
| GET | `/v1/audio/transcriptions/jobs/{id}/text` | 纯文字 |
| GET | `/docs` | 交互文档，Authorize 填写令牌 |

上传支持 multipart 的 `file` 字段，或 `Content-Type: audio/wav` 的原始请求体。可选表单 `language=zh`、`response_format=json`。请求里的 `model` 不切换权重。

完整返回包含 `id`、`complete`、`text`、`segments`、`duration_seconds`、`source_sha256`、`model`、`language`、`chunk_seconds`、`request_seconds`。`segments` 各项为 `start_seconds`、`end_seconds`、`text`、`runtime`。时间为音频切点；`runtime` 必须为 `single_cuda_bf16`，CPU 结果会被本接口拒绝。

异步状态依次为 `queued → running → done`；异常为 `failed` 或 `interrupted`。失败时不将已有部分转写冒充完整结果。任务最多接受 16 个执行中/排队请求，超出返回 429；同 key 不同音频返回 409。默认任务超时 3600 秒，原客户端每个片段请求超时 600 秒。

## 验证与复现范围

历史机器人真实验收中，一条 360.233 秒录音全部 23 段完成；18086 与原版客户端直接调用 18083 的切点和文字一致。详见 [验证说明](docs/验证说明.md)。本次发布对新打包目录执行接口回归和文件完整性验证，未重新连接机器人做新一轮 GPU 验收。

相同流程和模型并不保证在其他硬件/精度/依赖环境下逐字一致；此包固定机器人 BF16 分支，未包含 Windows CPU 配置。仓库不包含真实患者录音、真实转写、现有令牌、conda 环境或机器人 Docker 镜像文件。

三份官方 Python wheel 保留原文件，其他依赖与机器人 GPU 镜像仍需已有环境或另外准备，`wheelhouse` 不是完整离线安装包。第三方声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
