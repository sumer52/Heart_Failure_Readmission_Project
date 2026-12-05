FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_PROJECT_ROOT=/app \
    HOME=/tmp

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-runtime.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements-runtime.txt
COPY --chown=10001:10001 api ./api
COPY --chown=10001:10001 app ./app
COPY --chown=10001:10001 .streamlit ./.streamlit
COPY --chown=10001:10001 src ./src
COPY --chown=10001:10001 configs ./configs
COPY --chown=10001:10001 docs ./docs
COPY --chown=10001:10001 reports ./reports
COPY --chown=10001:10001 README.md ./README.md
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/models /tmp \
    && chown -R 10001:10001 /app /tmp
USER 10001:10001
EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
