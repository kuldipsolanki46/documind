FROM python:3.12-slim
WORKDIR /app
ARG SEMANTIC=0
COPY requirements*.txt ./
RUN if [ "$SEMANTIC" = "1" ]; then pip install --no-cache-dir -r requirements-semantic.txt; else pip install --no-cache-dir -r requirements.txt; fi
RUN useradd -m app && mkdir -p /app/data && chown app:app /app/data
COPY documind documind
COPY static static
COPY sample sample
USER app
EXPOSE 8000
CMD ["uvicorn","documind.api:app","--host","0.0.0.0","--port","8000"]
