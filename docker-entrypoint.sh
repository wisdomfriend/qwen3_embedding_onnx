#!/bin/bash
set -e

# 
PORT=${PORT:-8080}
HOST=${HOST:-0.0.0.0}
WORKERS=${WORKERS:-1}
LIMIT_CONCURRENCY=${LIMIT_CONCURRENCY:-1000}

#  Uvicorn 
export UVICORN_LIMIT_CONCURRENCY=$LIMIT_CONCURRENCY

echo "Starting Qwen3 Embedding Service..."
echo "Port: $PORT"
echo "Host: $HOST"
echo "Workers: $WORKERS"
echo "Limit Concurrency: $LIMIT_CONCURRENCY"

# 
if [ -z "$MODEL_PATH" ]; then
    echo "Warning: MODEL_PATH not set, using default"
fi

if [ -z "$TOKENIZER_PATH" ]; then
    echo "Warning: TOKENIZER_PATH not set, using default"
fi


# 
echo "Starting with gunicorn (production mode, $WORKERS workers)..."
exec gunicorn -w "$WORKERS" \
    -k uvicorn.workers.UvicornWorker \
    --bind "$HOST:$PORT" \
    --timeout 300 \
    --access-logfile - \
    --error-logfile - \
    app.main:app


