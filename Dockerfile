FROM python:3.12-slim
WORKDIR /app
# RDKit wheels need a couple of X/render libs even when headless
RUN apt-get update && apt-get install -y --no-install-recommends libxrender1 libxext6 && rm -rf /var/lib/apt/lists/*
# CPU-only PyTorch keeps the image ~1 GB smaller than the default CUDA build
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src/baseline.py src/score_preds.py src/pom_torch.py src/shape3d.py src/__init__.py ./src/
# api/ holds the app, the demo page (api/static), the Chemprop ensemble (api/models/chemprop) and its assets
COPY api/ ./api/
COPY data/label_taxonomy.csv ./data/
ENV OMP_NUM_THREADS=2 MODEL_KIND=auto
ENV FEEDBACK_DB=/var/lib/odour-space/feedback.sqlite3
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
