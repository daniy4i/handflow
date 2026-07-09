FROM python:3.11-slim

# libgl1-mesa-glx was removed from Debian (renamed to libgl1) starting
# with trixie, which python:3.11-slim now tracks — using the old name
# silently breaks the build with no installation candidate.
RUN apt-get update && apt-get install -y \
    libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Best-effort at build time: bakes the model into the image if
# MODEL_PTH_URL / MODEL_SCALER_URL / MODEL_LABEL_ENCODER_URL are available
# as build-time env vars (Railway build args, `docker build --build-arg`
# piped into ENV, etc.). Does NOT fail the build if they aren't set yet —
# an image should be buildable in CI before deploy secrets exist. The
# runtime CMD below is what actually enforces the artifacts exist before
# the server starts.
RUN python model/download_model.py || echo "[docker] Model artifacts not available at build time — will retry at container start"

EXPOSE 8000
CMD ["sh", "-c", "python model/download_model.py && uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
