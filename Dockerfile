# Hallucination Detection and Verification System: container image (works on Hugging Face Spaces, Railway, Render, Fly.io, any Docker host)
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:${PATH}"
WORKDIR /home/user/app

# CPU-only PyTorch is far smaller than the default build, then everything else
COPY --chown=user backend/requirements.txt backend/requirements.txt
RUN pip install --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --user -r backend/requirements.txt

COPY --chown=user . .
WORKDIR /home/user/app/backend

# Bake the AI models into the image so visitors never wait for a download
RUN python download_models.py
ENV HF_HUB_OFFLINE=1

# Measure the real models once and store the best decision thresholds (skipped quietly if Wikipedia is unreachable during the build)
RUN python tests/tune.py || echo 'Calibration skipped'

EXPOSE 7860
CMD ["sh", "-c", "python -m uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
