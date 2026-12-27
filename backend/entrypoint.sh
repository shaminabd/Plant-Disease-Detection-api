#!/bin/sh
set -e
python -m alembic -c backend/alembic.ini upgrade head
python -m backend.app.recommendation.indexer || echo "WARNING: the knowledge base was not indexed" >&2
exec uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
