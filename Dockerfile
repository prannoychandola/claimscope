FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
COPY requirements-hosted.txt .
RUN pip install --no-cache-dir -r requirements-hosted.txt
COPY retrieval.py hosted_retrieval.py ./
COPY scripts/prepare_hosted_data.py ./scripts/
RUN ORT_THREADS=3 python scripts/prepare_hosted_data.py --directory /app/hosted-data
COPY hosted_app.py ./
COPY hosted_web ./hosted_web
COPY web/review.js ./web/review.js
COPY benchmarks ./benchmarks
RUN useradd --create-home --uid 10001 claims
USER claims
ENV ORT_THREADS=1 CLAIMSCOPE_DATA_DIR=/app/hosted-data
EXPOSE 10000
CMD ["gunicorn","--bind","0.0.0.0:10000","--workers","1","--threads","2","--timeout","90","hosted_app:create_app()"]
