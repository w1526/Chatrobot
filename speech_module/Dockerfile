FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CHAT_IN_DOCKER=true

WORKDIR /app

ARG APT_MIRROR=https://mirrors.aliyun.com

RUN set -eux; \
    if [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then \
      sed -i \
        -e "s|http://archive.ubuntu.com/ubuntu|${APT_MIRROR}/ubuntu|g" \
        -e "s|http://security.ubuntu.com/ubuntu|${APT_MIRROR}/ubuntu|g" \
        /etc/apt/sources.list.d/ubuntu.sources; \
    else \
      sed -i \
        -e "s|http://archive.ubuntu.com/ubuntu|${APT_MIRROR}/ubuntu|g" \
        -e "s|http://security.ubuntu.com/ubuntu|${APT_MIRROR}/ubuntu|g" \
        /etc/apt/sources.list; \
    fi; \
    apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip ffmpeg curl sox libsndfile1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.2.2+cu121 \
    torchaudio==2.2.2+cu121 \
    torchvision==0.17.2+cu121

RUN python3 -m pip install --no-cache-dir \
    -i https://pypi.tuna.tsinghua.edu.cn/simple \
    "numpy<2" \
    fastapi \
    "uvicorn[standard]" \
    python-multipart \
    pydantic \
    requests \
    dashscope \
    soundfile \
    qwen-asr==0.0.6 \
    funasr>=1.0.0 \
    modelscope>=1.11.0 \
    transformers==4.57.6 \
    accelerate==1.12.0 \
    sentencepiece \
    librosa \
    sox \
    onnxruntime \
    einops

EXPOSE 8001

CMD ["python3", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]
