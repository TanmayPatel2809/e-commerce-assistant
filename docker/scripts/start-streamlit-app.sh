#!/usr/bin/env bash
set -euo pipefail

cd /app/e-commerce

exec streamlit run \
    --server.address "${STREAMLIT_HOST:-0.0.0.0}" \
    --server.port "${STREAMLIT_PORT:-8080}" \
    streamlit_app.py