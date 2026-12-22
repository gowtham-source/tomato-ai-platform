FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/opt/hf
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# bake the static embedding model into the image (no download on the hot path / cold start)
RUN python -c "from model2vec import StaticModel; StaticModel.from_pretrained('minishlab/potion-base-8M')"
COPY tomato ./tomato
COPY agent ./agent
COPY loadtest ./loadtest
COPY tests ./tests
ENV TOMATO_DB=/app/data/tomato.db PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "uvicorn tomato.app:app --host 0.0.0.0 --port ${PORT} --no-access-log --timeout-keep-alive 75"]
