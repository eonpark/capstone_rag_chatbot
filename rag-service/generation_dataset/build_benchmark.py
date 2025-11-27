#!/usr/bin/env python3
# build_benchmark_bulk_level_auto_lang.py

import json, os, time, uuid
from pathlib import Path
from typing import Dict, List

import openai
from dotenv import load_dotenv
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_exponential_jitter

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")
MODEL = "gpt-4o"
LEVEL_COUNTS = {"easy": 30, "medium": 30, "hard": 40}

SYSTEM_PROMPT = """
You are BenchBuilder-GPT, an expert benchmark author.
Create minimal, single-file bug tasks that evaluate an LLM's debugging skill.

Return JSON with EXACTLY these keys:
id, language, topic, sub_topic, level, description,
buggy_code, answer_code, explanation

Rules:
• language: pick the single language or file type that is MOST SUITABLE for the bug
  (e.g., Dockerfile for container bugs, Bash for CI scripts, Java for concurrency).
• buggy_code ≤ 40 LOC AND MUST still contain the bug (compile or runtime failure).
• answer_code is the MINIMUM change that fixes the bug.
• level: "easy" (≤2-line fix), "medium" (few-line refactor), "hard" (algorithmic or multi-concept).
• description: 1-2 sentence user-facing task statement.
• explanation: ≤120 words.
• Output pure JSON only – no markdown, no extra keys.
"""

TOPICS: Dict[str, List[str]] = {
    "syntax_type":   ["parser_error", "type_mismatch", "undefined_variable"],
    "logic":         ["boundary_overflow", "loop_condition", "wrong_return"],
    "concurrency":   ["deadlock", "missing_lock", "atomicity"],
    "api_compat":    ["deprecated_api", "version_mismatch", "arg_order"],
    "data_pipeline": ["schema_drift", "csv_parquet_null", "null_handling"],
    "devops":        ["docker_dependency", "ci_path_error", "file_permission"],
    "multi_module":  ["circular_import", "namespace_conflict", "missing_build_dep"],
}

USER_TMPL = (
    "Create ONE {level} benchmark task for\n"
    'TOPIC = "{topic}"\n'
    'SUB_TOPIC = "{sub}"\n\n'
    "Remember: output JSON ONLY."
)

@retry(wait=wait_exponential_jitter(initial=1, max=20),
       stop=stop_after_attempt(5))
def call_gpt(topic: str, sub: str, level: str) -> dict:
    resp = openai.ChatCompletion.create(
        model=MODEL,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": USER_TMPL.format(topic=topic, sub=sub, level=level)}
        ],
        temperature=0.4,
        max_tokens=700,
    )
    return json.loads(resp.choices[0].message.content)

OUT_PATH = Path("tasks.jsonl")
OUT_PATH.unlink(missing_ok=True)

def append_json(obj: dict):
    with OUT_PATH.open("a", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
        f.write("\n")

def main():
    for topic, subs in TOPICS.items():
        for sub in subs:
            for level, n in LEVEL_COUNTS.items():
                bar = tqdm(range(n), desc=f"{topic}/{sub}/{level}")
                for _ in bar:
                    try:
                        task = call_gpt(topic, sub, level)
                    except Exception as e:
                        bar.write(f"[ERROR] {e} → skip")
                        continue

                    # 보강
                    task["id"] = task.get("id") or f"{topic}_{sub}_{level}_{uuid.uuid4().hex[:8]}"
                    task["topic"] = topic
                    task["sub_topic"] = sub
                    task["level"] = level
                    append_json(task)
                    time.sleep(0.22)        # 5 req/s 이하

    total = sum(LEVEL_COUNTS.values()) * sum(len(v) for v in TOPICS.values())
    print(f"\n✅ completed → {OUT_PATH.resolve()}  (≈ {total:,} tasks)")

if __name__ == "__main__":
    main()
