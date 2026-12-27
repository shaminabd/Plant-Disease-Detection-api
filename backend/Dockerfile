FROM python:3.13-slim
WORKDIR /srv
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r backend/requirements.txt
COPY backend backend
COPY knowledge-base knowledge-base
RUN chmod +x backend/entrypoint.sh && useradd --create-home app && mkdir -p /cache && chown app /cache
USER app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HOME=/cache
EXPOSE 8000
CMD ["backend/entrypoint.sh"]
