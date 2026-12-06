FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 GRADIO_ANALYTICS_ENABLED=False PORT=8080
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY app/requirements.txt .
RUN pip install -r requirements.txt && rm -rf /root/.cache
COPY app/app.py app/onnx_core.py ./
COPY site/model ./model
COPY app/samples ./samples
EXPOSE 8080
CMD ["python", "app.py"]
