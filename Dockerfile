FROM python:3.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/data/hf-cache \
    TRANSFORMERS_CACHE=/data/hf-cache \
    OMP_NUM_THREADS=3 \
    MKL_NUM_THREADS=3 \
    OPENBLAS_NUM_THREADS=1 \
    CUDA_VISIBLE_DEVICES=""

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git curl ca-certificates build-essential pkg-config \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1 libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip setuptools wheel

# Official MuseTalk stack, CPU-only PyTorch.
RUN pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install \
    diffusers==0.30.2 accelerate==0.28.0 numpy==1.23.5 \
    opencv-python==4.9.0.80 soundfile==0.12.1 transformers==4.39.2 \
    huggingface_hub==0.30.2 librosa==0.11.0 einops==0.8.1 \
    gdown requests "imageio[ffmpeg]" omegaconf ffmpeg-python moviepy \
    tqdm scipy scikit-image onnxruntime

RUN pip install mmengine==0.10.7
RUN pip install mmcv==2.0.1 -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.0.0/index.html
# Chumpy 0.70's legacy setup.py imports pip; install without PEP 517 isolation.
RUN pip install --no-build-isolation chumpy==0.70
RUN pip install mmdet==3.1.0 mmpose==1.1.0

WORKDIR /app
COPY app/requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt
# MMEngine/MMPose still imports pkg_resources; setuptools removed it in newer releases.
RUN pip install setuptools==80.9.0

EXPOSE 8890
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8890", "--ssl-keyfile", "/certs/key.pem", "--ssl-certfile", "/certs/cert.pem"]
