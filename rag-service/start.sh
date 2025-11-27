#!/bin/bash
export OPENAI_API_KEY=""
uvicorn main:app --host 0.0.0.0 --port 8000