# 第三方组件与模型说明

`wheelhouse` 中的 qwen-asr 0.0.6、Transformers 4.57.6、accelerate 1.12.0 为原复现包保留的 wheel，文件未改动，均带有各自的 Apache 2.0 许可文本。安装时遵守 wheel 内 LICENSE 及组件声明。

- Qwen3-ASR：<https://github.com/Qwen/Qwen3-ASR>
- Transformers：<https://github.com/huggingface/transformers>
- Accelerate：<https://github.com/huggingface/accelerate>

医疗模型为项目已有的 Qwen3-ASR-1.7B 全参数 SFT checkpoint-332。此仓库仅保留原模型配置/分词器文件与哈希，未上传权重或训练数据；这些配置文件仍受其原有授权条款约束。本仓库不额外授予模型或医院数据的权利。

依赖 PyTorch、FastAPI、NumPy、soundfile、librosa、requests 等按各自授权使用。机器人 Docker 镜像、CUDA、PyTorch 和完整虚拟环境不在此发布包中。
