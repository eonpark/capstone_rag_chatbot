#!/bin/bash
cd /home/ubuntu/rag-service
source ~/.bashrc
export $(grep -v '^#' .env | xargs)

while true; do
  echo "[$(date '+%F %T')] starting uvicorn..." >> app.log
  uvicorn main:app --host 0.0.0.0 --port 8000 >> app.log 2>&1
  echo "[$(date '+%F %T')] crashed, restarting in 2s" >> app.log
  sleep 2
done