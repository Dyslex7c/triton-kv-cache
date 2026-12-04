#!/bin/bash
cd "$(dirname "$0")" || exit 1
if curl -fsS --max-time 2 http://127.0.0.1:8787/api/state | grep -q '"tasks"'; then
  open http://127.0.0.1:8787/
else
  exec python3 dashboard.py --open
fi
