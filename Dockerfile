FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 
    PYTHONDONTWRITEBYTECODE=1 
    HF_HOME=/opt/hf_cache

# System ffmpeg for compressed audio (WebM/Opus, MP3, M4A) and libsndfile1 for WAV/FLAC/OGG.
RUN apt-get update && apt-get install -y --no-install-recommends 
    ffmpeg 
    libsndfile1 
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-download public ONNX weights and cache INT8 VoxLingua107 during image build
# so container startup needs no runtime downloads or quantization work.
RUN python -c "from app.service.inference import resolve_model_path, resolve_language_assets; print('Gender:', resolve_model_path()); print('Language:', resolve_language_assets())"

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
