#!/bin/sh
set -eu

mkdir -p "${ARGUS_STORAGE_DIR:-/app/ml}" \
    /tmp/nginx_client_body \
    /tmp/nginx_proxy \
    /tmp/nginx_fastcgi \
    /tmp/nginx_uwsgi \
    /tmp/nginx_scgi

uvicorn voiceops_api:app --host 0.0.0.0 --port 8000 &
streamlit run app.py --server.port=8501 --server.address=0.0.0.0 &
exec nginx -c /app/docker/nginx.conf -g "daemon off;"
