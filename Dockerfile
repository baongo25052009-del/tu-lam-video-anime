FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    STATE_DIR=/tmp/anime-state \
    JOBS_ROOT=/tmp/anime-jobs \
    HF_HOME=/tmp/hf-cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg aria2 curl git fonts-dejavu-core libsndfile1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt
ENV PATH="/home/user/.local/bin:${PATH}"

COPY --chown=user . .
RUN mkdir -p /tmp/anime-state /tmp/anime-jobs /tmp/hf-cache

EXPOSE 7860
CMD ["python3", "-m", "uvicorn", "web_app:app", "--host", "0.0.0.0", "--port", "7860"]
