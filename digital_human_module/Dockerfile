FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DIGITAL_HUMAN_ENABLED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video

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
    && apt-get install -y --no-install-recommends python3 python3-pip ffmpeg curl git build-essential ninja-build \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir fastapi "uvicorn[standard]" pydantic requests python-multipart

COPY requirements-flashhead.txt /tmp/requirements-flashhead.txt
COPY requirements-musetalk.txt /tmp/requirements-musetalk.txt
ARG INSTALL_FLASHHEAD_DEPS=1
ARG INSTALL_MUSETALK_DEPS=1
ARG FLASHHEAD_TORCH_VERSION=2.7.1
ARG FLASHHEAD_TORCHVISION_VERSION=0.22.1
ARG FLASHHEAD_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
ARG FLASHHEAD_PIP_RETRIES=10
ARG FLASHHEAD_PIP_TIMEOUT=180
RUN if [ "$INSTALL_FLASHHEAD_DEPS" = "1" ]; then \
      python3 -m pip install --no-cache-dir --retries "$FLASHHEAD_PIP_RETRIES" --timeout "$FLASHHEAD_PIP_TIMEOUT" \
        "torch==$FLASHHEAD_TORCH_VERSION" "torchvision==$FLASHHEAD_TORCHVISION_VERSION" \
        --index-url "$FLASHHEAD_TORCH_INDEX_URL" ; \
    fi
RUN if [ "$INSTALL_FLASHHEAD_DEPS" = "1" ]; then \
      python3 -m pip install --no-cache-dir --retries "$FLASHHEAD_PIP_RETRIES" --timeout "$FLASHHEAD_PIP_TIMEOUT" \
        --extra-index-url "$FLASHHEAD_TORCH_INDEX_URL" \
        -r /tmp/requirements-flashhead.txt ; \
    fi
RUN if [ "$INSTALL_MUSETALK_DEPS" = "1" ]; then \
      python3 -m pip install --no-cache-dir --retries "$FLASHHEAD_PIP_RETRIES" --timeout "$FLASHHEAD_PIP_TIMEOUT" \
        --extra-index-url "$FLASHHEAD_TORCH_INDEX_URL" \
        -r /tmp/requirements-musetalk.txt ; \
    fi

EXPOSE 8003

CMD ["python3", "-m", "uvicorn", "vision_server:app", "--host", "0.0.0.0", "--port", "8003"]
