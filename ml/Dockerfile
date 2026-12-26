FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /work
COPY ml/requirements.txt ml/requirements.txt
RUN pip install --no-cache-dir -r ml/requirements.txt
ENV PYTHONUNBUFFERED=1 HF_HOME=/data/hf
CMD ["python", "-m", "ml.training.train", "--help"]
