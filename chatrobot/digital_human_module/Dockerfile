FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DIGITAL_HUMAN_ENABLED=0

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip ffmpeg curl git \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir fastapi "uvicorn[standard]" pydantic requests

EXPOSE 8003

CMD ["python3", "-m", "uvicorn", "vision_server:app", "--host", "0.0.0.0", "--port", "8003"]
