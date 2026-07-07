FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    gcc g++ git curl \
    && rm -rf /var/lib/apt/lists/*

# ── Core dependencies first (needed by everything else) ──────────────────────
RUN pip install --no-cache-dir \
    click==8.4.2 \
    pydantic==2.13.4 \
    pydantic-core==2.46.4 \
    numpy==1.26.4 \
    setuptools \
    packaging

# ── PyTorch CPU ───────────────────────────────────────────────────────────────
RUN pip install --no-cache-dir \
    torch==2.11.0 \
    --index-url https://download.pytorch.org/whl/cpu

# ── spaCy ecosystem (order matters) ──────────────────────────────────────────
RUN pip install --no-cache-dir \
    "spacy==3.7.5" \
    thinc \
    confection \
    spacy-legacy \
    spacy-loggers

RUN pip install --no-cache-dir medspacy --no-deps
RUN pip install --no-cache-dir pysbd
RUN pip install --no-cache-dir medspacy-quickumls
RUN pip install --no-cache-dir "PyRuSH==1.0.13"
RUN pip install --no-cache-dir "scispacy==0.5.4" --no-deps
RUN pip install --no-cache-dir nmslib-metabrainz pysimstring

# ── NLP / ML stack ────────────────────────────────────────────────────────────
RUN pip install --no-cache-dir \
    transformers==5.12.1 \
    tokenizers==0.22.2 \
    huggingface-hub \
    safetensors \
    datasets \
    scikit-learn \
    scipy==1.13.1 \
    pandas \
    matplotlib \
    seaborn

# ── Explainability ────────────────────────────────────────────────────────────
RUN pip install --no-cache-dir shap --no-deps
RUN pip install --no-cache-dir lime

# ── API / Web ─────────────────────────────────────────────────────────────────
RUN pip install --no-cache-dir \
    fastapi==0.138.0 \
    uvicorn \
    streamlit \
    python-multipart

# ── MLflow ────────────────────────────────────────────────────────────────────
RUN pip install --no-cache-dir mlflow

# ── Misc utilities ────────────────────────────────────────────────────────────
RUN pip install --no-cache-dir \
    loguru \
    requests \
    PyYAML \
    tqdm \
    filelock \
    sympy \
    networkx \
    regex \
    jsonschema \
    pytz \
    python-dateutil \
    six \
    certifi \
    charset-normalizer \
    idna \
    urllib3 \
    fsspec \
    aiohttp \
    multidict \
    yarl \
    frozenlist \
    attrs \
    anyio \
    h11 \
    httpx \
    httpcore \
    starlette \
    ruff \
    pytest

# ── Re-pin numpy (some packages may have tried to upgrade it) ─────────────────
RUN pip install --no-cache-dir "numpy==1.26.4" --force-reinstall

# ── scispaCy models ───────────────────────────────────────────────────────────
RUN pip install --no-cache-dir \
    https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_md-0.5.4.tar.gz \
    https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_bc5cdr_md-0.5.4.tar.gz

# ── Application code ──────────────────────────────────────────────────────────
COPY src/ ./src/
COPY models/ ./models/

RUN mkdir -p outputs/explanations results

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Copy entrypoint script
COPY download_models.py .
CMD ["sh", "-c", "python download_models.py && python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 1"]

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

