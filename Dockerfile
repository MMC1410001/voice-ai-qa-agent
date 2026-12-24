# syntax=docker/dockerfile:1

FROM python:3.11-slim

# -----------------------------
# Environment
# -----------------------------
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# -----------------------------
# Install system deps needed for PyAV + PyAudio
# -----------------------------
RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    pkg-config \
    ffmpeg \
    libavcodec-dev \
    libavdevice-dev \
    libavfilter-dev \
    libavformat-dev \
    libavutil-dev \
    libswresample-dev \
    libswscale-dev \
    portaudio19-dev \
    libffi-dev \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------
# Create non‑root user
# -----------------------------
ARG UID=10001
RUN useradd -m -u ${UID} -s /usr/sbin/nologin appuser

USER appuser
WORKDIR /home/appuser

# -----------------------------
# Install Python dependencies
# -----------------------------
COPY requirements.txt .

RUN pip install --upgrade pip setuptools wheel cython && \
    pip install --no-cache-dir -r requirements.txt

# -----------------------------
# Copy application code
# -----------------------------
COPY . .

# -----------------------------
# Expose port & start app
# -----------------------------
EXPOSE 8091
ENTRYPOINT ["python", "server.py", "start"]
