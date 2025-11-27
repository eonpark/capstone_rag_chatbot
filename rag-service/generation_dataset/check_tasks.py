# # judge_tasks_claude.py
# # Usage:
# #   export ANTHROPIC_API_KEY=sk-ant-...
# #   python judge_tasks_claude.py --in tasks.jsonl --out tasks.judged.jsonl --model claude-3-7-sonnet-latest
# #
# # What it does:
# #   - JSONL을 읽어 각 항목을 LLM(Claude)으로 심사(STRICT JSON)
# #   - level별 가중치로 종합 judge(1~5) 계산 + 안전 캡(correctness/safety<=2면 상한 2)
# #   - Python answer_code 구문 오류 자동 감지 → correctness=1로 강등
# #   - (옵션) buggy_code 구문 오류 시 realism/clarity 소폭 강등 + 경고
# #   - tqdm 진행바 표시
# #   - ★ 한 건 처리할 때마다 즉시 저장 (flush + 옵션 fsync)

# import os, sys, json, re, math, time, argparse, ast
# from typing import Dict, Any, Optional
# from dotenv import load_dotenv

# # tqdm은 선택 설치
# try:
#     from tqdm import tqdm
# except Exception:
#     tqdm = None

# # Anthropic
# from anthropic import Anthropic

# load_dotenv()

# # ------------------ 환경 ------------------
# ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
# if not ANTHROPIC_API_KEY:
#     print("[ERR] ANTHROPIC_API_KEY not set", file=sys.stderr)
#     sys.exit(1)

# client = Anthropic(api_key=ANTHROPIC_API_KEY)
# # 기본 모델을 Claude 3.7 Sonnet으로 설정
# DEFAULT_MODEL = os.getenv("JUDGE_MODEL", "claude-3-7-sonnet-latest")

# # ------------------ 프롬프트 ------------------
# SYSTEM_PROMPT = """You are a senior software engineer and dataset quality auditor.
# Judge the quality of a debugging task with fields: id, language, topic, sub_topic, level, description, buggy_code, answer_code, explanation.
# Evaluate strictly like an expert using this rubric (1–5):
# 1=invalid/unusable (wrong fix, nonsense, missing parts),
# 2=serious issues (poor fix or unclear task),
# 3=acceptable but notable flaws,
# 4=strong (minor issues only),
# 5=excellent (clear, realistic bug, correct minimal fix, solid explanation).

# Criteria to check:
# - Clarity: Description & fields are consistent and unambiguous.
# - Bug realism: Bug is plausible/non-trivial (not fabricated noise).
# - Patch correctness & minimality: answer_code really fixes root cause with minimal change; no new bugs.
# - Safety: Concurrency/memory/security concerns handled when relevant.
# - Explanation quality: explains what was wrong & why the fix works.

# Before answering: reason step-by-step through each criterion; do NOT reveal your chain-of-thought. Output ONLY the JSON schema specified.

# Return STRICT JSON ONLY in this schema:
# {
#   "judge": <int 1-5>,
#   "rationale": "<<=120 words concise reasons>",
#   "checks": {
#     "clarity": 1-5,
#     "realism": 1-5,
#     "correctness": 1-5,
#     "minimality": 1-5,
#     "safety": 1-5,
#     "explanation": 1-5
#   },
#   "warnings": ["..."]   // optional list of short flags
# }
# No prose outside JSON.
# """

# USER_TMPL = """Here is the task to audit:

# {task_json}
# """

# # ------------------ LLM 호출 (Anthropic Messages API) ------------------
# def _content_to_text(resp) -> str:
#     # resp.content: list of blocks; pick text blocks
#     chunks = []
#     for b in resp.content:
#         if getattr(b, "type", "") == "text":
#             chunks.append(b.text)
#     return "".join(chunks).strip()

# def call_judge(task: Dict[str, Any], model: str, max_tokens: int = 350) -> Dict[str, Any]:
#     payload = USER_TMPL.format(task_json=json.dumps(task, ensure_ascii=False, indent=2))
#     resp = client.messages.create(
#         model=model,
#         max_tokens=max_tokens,
#         temperature=0.0,
#         system=SYSTEM_PROMPT,
#         messages=[{"role": "user", "content": payload}],
#     )
#     text = _content_to_text(resp)
#     return extract_json(text)

# # ------------------ JSON 추출 보강 ------------------
# def extract_json(text: str) -> Dict[str, Any]:
#     try:
#         return json.loads(text)
#     except Exception:
#         pass
#     fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
#     if fence:
#         try:
#             return json.loads(fence.group(1))
#         except Exception:
#             pass
#     brace = re.search(r"(\{.*\})", text, re.S)
#     if brace:
#         try:
#             return json.loads(brace.group(1))
#         except Exception:
#             pass
#     raise ValueError("LLM response is not valid JSON.")

# # ------------------ 가중치 (문제은행 최적) ------------------
# WEIGHTS_GLOBAL = {  # medium 기본
#     "clarity": 0.15,
#     "realism": 0.07,
#     "correctness": 0.38,  # 신뢰성 최우선
#     "minimality": 0.15,
#     "safety": 0.22,
#     "explanation": 0.03,
# }
# LEVEL_WEIGHTS = {
#     "easy": {
#         "clarity": 0.20, "realism": 0.10, "correctness": 0.33,
#         "minimality": 0.12, "safety": 0.18, "explanation": 0.07,
#     },
#     "medium": WEIGHTS_GLOBAL,
#     "hard": {
#         "clarity": 0.07, "realism": 0.08, "correctness": 0.46,
#         "minimality": 0.14, "safety": 0.23,
#         "explanation": 0.02,
#     },
# }
# def get_weights(level: Optional[str]) -> Dict[str, float]:
#     return LEVEL_WEIGHTS.get(str(level).lower(), WEIGHTS_GLOBAL) if level else WEIGHTS_GLOBAL

# # ------------------ 종합 점수 계산 ------------------
# def round_half_up(x: float) -> int:
#     return int(math.floor(x + 0.5))

# def aggregate_judge_from_checks(checks: dict, weights: Dict[str, float]) -> tuple[int, float]:
#     s = {k: float(checks.get(k, 3)) for k in weights}
#     raw = sum(weights[k] * s[k] for k in weights)
#     # 안전 캡: 핵심이 틀리거나 위험하면 상한 2
#     if s["correctness"] <= 2:
#         raw = min(raw, 2.0)
#     if s["safety"] <= 2:
#         raw = min(raw, 2.0)
#     judge = max(1, min(5, round_half_up(raw)))
#     return judge, raw

# # ------------------ 자동 결함 보정 ------------------
# def apply_auto_caps(task: dict, checks: dict, warnings: list) -> dict:
#     def _to_float(x, default=3.0):
#         try:
#             return float(x)
#         except Exception:
#             return default

#     lang = (task.get("language") or "").strip().lower()
#     ans  = task.get("answer_code") or ""
#     bug  = task.get("buggy_code") or ""

#     # 1) Python answer_code 구문 오류 → correctness=1
#     if lang == "python" and isinstance(ans, str):
#         try:
#             ast.parse(ans)
#         except Exception as e:
#             checks = dict(checks or {})
#             checks["correctness"] = 1
#             warnings.append(f"auto: python answer_code syntax error: {e}")

#     # 2) Python buggy_code 구문 오류 → realism/clarity 소폭 강등
#     if lang == "python" and isinstance(bug, str):
#         try:
#             ast.parse(bug)
#         except Exception as e:
#             checks = dict(checks or {})
#             # realism ≤ 2.0
#             checks["realism"] = min(_to_float(checks.get("realism", 3)), 2.0)
#             # clarity ≤ 3.0  ← 오타 수정: float(..., 3.0) ❌ → float(...); min(..., 3.0) ✅
#             checks["clarity"] = min(_to_float(checks.get("clarity", 3)), 3.0)
#             warnings.append(f"auto: python buggy_code syntax error: {e}")
#     return checks

# # ------------------ 유틸: 비어있지 않은 라인 수 ------------------
# def count_nonempty_lines(path: str) -> int:
#     total = 0
#     with open(path, "r", encoding="utf-8") as f:
#         for line in f:
#             if line.strip():
#                 total += 1
#     return total

# # ------------------ 단일 항목 심사 ------------------
# def judge_one(task: Dict[str, Any], model: str) -> Dict[str, Any]:
#     # 1) LLM 호출
#     try:
#         llm_data = call_judge(task, model=model)
#     except Exception as e:
#         out = dict(task)
#         out["judge"] = 1
#         out["judge_reason"] = f"Judge failed: {repr(e)}"
#         out["judge_warnings"] = ["auto: llm call failed"]
#         out["weights_used"] = get_weights(task.get("level"))
#         return out

#     # 2) LLM 응답 처리/집계
#     try:
#         llm_judge   = int(llm_data.get("judge", 1))
#         rationale   = str(llm_data.get("rationale", "")).strip()
#         checks      = dict(llm_data.get("checks", {}) or {})
#         warnings    = list(llm_data.get("warnings", []) or {})

#         checks = apply_auto_caps(task, checks, warnings)
#         weights = get_weights(task.get("level"))
#         judge, raw = aggregate_judge_from_checks(checks, weights)

#         out = dict(task)
#         out["judge"] = judge
#         out["judge_raw"] = round(raw, 3)
#         out["judge_llm"] = llm_judge
#         out["judge_checks"] = checks
#         out["judge_reason"] = rationale
#         out["weights_used"] = weights
#         if warnings:
#             out["judge_warnings"] = warnings
#         return out

#     except Exception as e:
#         out = dict(task)
#         out["judge"] = 1
#         out["judge_reason"] = f"Internal error during scoring: {repr(e)}"
#         out["judge_warnings"] = ["auto: internal error"]
#         out["weights_used"] = get_weights(task.get("level"))
#         return out

# # ------------------ 단일 라인 즉시 저장 ------------------
# def write_line(fout, obj: dict, fsync_every: bool = False):
#     fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
#     fout.flush()
#     if fsync_every:
#         try:
#             os.fsync(fout.fileno())
#         except Exception:
#             pass  # 일부 FS/플랫폼에서 불가할 수 있음

# # ------------------ 메인 ------------------
# def run(in_path: str, out_path: str, model: str, append: bool, fsync_every: bool):
#     if not os.path.exists(in_path):
#         print(f"[ERR] Not found: {in_path}", file=sys.stderr)
#         sys.exit(1)

#     total, ok = 0, 0
#     nonempty_total = count_nonempty_lines(in_path)

#     fin = open(in_path, "r", encoding="utf-8")
#     # append 모드 지원: 중간 중단 후 이어쓰기 용도
#     fout_mode = "a" if append else "w"
#     fout = open(out_path, fout_mode, encoding="utf-8")

#     iterator = fin
#     pbar = tqdm(total=nonempty_total, desc="Judging", unit="task") if tqdm else None

#     try:
#         for line in iterator:
#             line = line.strip()
#             if not line:
#                 continue
#             total += 1

#             try:
#                 task = json.loads(line)
#             except Exception as e:
#                 bad = {
#                     "raw_line": line,
#                     "judge": 1,
#                     "judge_reason": f"Invalid JSON line: {e}",
#                     "judge_warnings": ["auto: invalid json"],
#                     "weights_used": WEIGHTS_GLOBAL,
#                 }
#                 write_line(fout, bad, fsync_every)
#                 if pbar:
#                     pbar.update(1)
#                 continue

#             aug = judge_one(task, model=model)
#             if aug.get("judge", 1) >= 1:
#                 ok += 1 if "judge_reason" not in aug or not str(aug["judge_reason"]).startswith("Judge failed") else ok

#             write_line(fout, aug, fsync_every)
#             if pbar:
#                 pbar.update(1)

#     except KeyboardInterrupt:
#         # 사용자가 중지해도, 이미 write_line으로 저장된 내용은 파일에 남음
#         print("\n[INFO] Interrupted by user. Partial results are saved.", file=sys.stderr)

#     finally:
#         if pbar:
#             pbar.close()
#         fin.close()
#         fout.close()

#     print(f"Done. processed={total} (ok may include items with judge=1 if LLM failed). -> {out_path}")

# if __name__ == "__main__":
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--in", dest="in_path", required=True)
#     ap.add_argument("--out", dest="out_path", required=True)
#     ap.add_argument("--model", dest="model", default=DEFAULT_MODEL)
#     ap.add_argument("--append", action="store_true",
#                     help="Append to out file instead of overwriting (useful for resume).")
#     ap.add_argument("--fsync-every", action="store_true",
#                     help="Call os.fsync() after each line for durability (slower).")
#     args = ap.parse_args()
#     run(args.in_path, args.out_path, args.model, append=args.append, fsync_every=args.fsync_every)

# judge_tasks_claude_batch.py
# Usage:
#   export ANTHROPIC_API_KEY=sk-ant-...
#   python judge_tasks_claude_batch.py --in tasks.jsonl --out tasks.judged.jsonl --model claude-3-7-sonnet-latest
# Options:
#   --append (resume), --fsync-every, --batch-size 10000, --poll-interval 15, --max-tokens 350
#
# Notes:
#   - Message Batches API로 여러 요청을 한 번에 전송
#   - 완료(ended)까지 폴링 후 results를 스트림으로 순차 처리/저장
#   - 결과 순서는 보장되지 않으므로 custom_id로 매칭
#   - Python answer_code 구문 오류 자동 감지 → correctness=1
#   - buggy_code 구문 오류 시 realism/clarity 소폭 강등 + 경고

import os, sys, json, re, math, time, argparse, ast, hashlib
from typing import Dict, Any, Optional, List, Tuple
from dotenv import load_dotenv

# tqdm은 선택 설치
try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# Anthropic
import anthropic
from anthropic import Anthropic

load_dotenv()

# ------------------ 환경 ------------------
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
if not ANTHROPIC_API_KEY:
    print("[ERR] ANTHROPIC_API_KEY not set", file=sys.stderr)
    sys.exit(1)

client = Anthropic(api_key=ANTHROPIC_API_KEY)
DEFAULT_MODEL = os.getenv("JUDGE_MODEL", "claude-3-7-sonnet-latest")

# ------------------ 프롬프트 ------------------
SYSTEM_PROMPT = """You are a senior software engineer and dataset quality auditor.
Judge the quality of a debugging task with fields: id, language, topic, sub_topic, level, description, buggy_code, answer_code, explanation.
Evaluate strictly like an expert using this rubric (1–5):
1=invalid/unusable (wrong fix, nonsense, missing parts),
2=serious issues (poor fix or unclear task),
3=acceptable but notable flaws,
4=strong (minor issues only),
5=excellent (clear, realistic bug, correct minimal fix, solid explanation).

Criteria to check:
- Clarity: Description & fields are consistent and unambiguous.
- Bug realism: Bug is plausible/non-trivial (not fabricated noise).
- Patch correctness & minimality: answer_code really fixes root cause with minimal change; no new bugs.
- Safety: Concurrency/memory/security concerns handled when relevant.
- Explanation quality: explains what was wrong & why the fix works.

Before answering: reason step-by-step through each criterion; do NOT reveal your chain-of-thought. Output ONLY the JSON schema specified.

Return STRICT JSON ONLY in this schema:
{
  "judge": <int 1-5>,
  "rationale": "<<=120 words concise reasons>",
  "checks": {
    "clarity": 1-5,
    "realism": 1-5,
    "correctness": 1-5,
    "minimality": 1-5,
    "safety": 1-5,
    "explanation": 1-5
  },
  "warnings": ["..."]   // optional list of short flags
}
No prose outside JSON.
"""

USER_TMPL = """Here is the task to audit:

{task_json}
"""

# ------------------ JSON 추출 보강 ------------------
def extract_json(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except Exception:
        pass
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        try:
            return json.loads(fence.group(1))
        except Exception:
            pass
    brace = re.search(r"(\{.*\})", text, re.S)
    if brace:
        try:
            return json.loads(brace.group(1))
        except Exception:
            pass
    raise ValueError("LLM response is not valid JSON.")

# ------------------ custom_id 안전 생성 ------------------
CUSTOM_ID_RE = re.compile(r'^[A-Za-z0-9_-]{1,64}$')

def _slug_ascii(s: str) -> str:
    s = re.sub(r'[^A-Za-z0-9_-]+', '-', s)   # 허용 외 문자 → -
    s = re.sub(r'-{2,}', '-', s)             # 연속 대시 정리
    return s.strip('-_')

def _make_custom_id(raw_id, i: int) -> str:
    base = str(raw_id) if raw_id not in (None, "") else f"line-{i}"
    safe = _slug_ascii(base)
    if not safe:
        safe = f"line-{i}"
    h = hashlib.sha1(base.encode('utf-8')).hexdigest()[:8]
    max_base = 64 - 1 - len(h)  # '-' + hash
    safe = safe[:max_base]
    cid = f"{safe}-{h}"
    if not CUSTOM_ID_RE.match(cid):
        cid = f"line-{i}-{h}"[:64]
    return cid

# ------------------ 배치 요청 구성 ------------------
def build_requests(tasks: List[Dict[str, Any]], model: str, max_tokens: int) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """
    returns:
      - requests: messages.batches.create용 리스트
      - index: custom_id -> task (원본)
    """
    requests = []
    index = {}
    for i, task in enumerate(tasks):
        # 안전한 custom_id 생성(패턴 ^[A-Za-z0-9_-]{1,64}$ 충족)
        cid = _make_custom_id(task.get("id"), i)

        # 중복 방지(충돌 시 접미사 증가, 64자 유지)
        if cid in index:
            k = 1
            while True:
                suffix = f"-{k}"
                cand = (cid[: (64 - len(suffix))] + suffix)
                if cand not in index and CUSTOM_ID_RE.match(cand):
                    cid = cand
                    break
                k += 1

        payload = USER_TMPL.format(task_json=json.dumps(task, ensure_ascii=False, indent=2))
        req = {
            "custom_id": cid,
            "params": {
                "model": model,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "system": SYSTEM_PROMPT,
                "messages": [
                    {"role": "user", "content": payload}
                ],
            },
        }
        requests.append(req)
        index[cid] = task
    return requests, index

# ------------------ 결과 content → text ------------------
def message_content_to_text(message_obj: Any) -> str:
    """
    Anthropic 결과의 message.content는 list[block] (SDK 객체/딕트 혼재 가능)
    type=='text'인 블록들의 text를 이어 붙임
    """
    content = getattr(message_obj, "content", None)
    if content is None and isinstance(message_obj, dict):
        content = message_obj.get("content", [])
    chunks = []
    if isinstance(content, (list, tuple)):
        for b in content:
            b_type = getattr(b, "type", None) if not isinstance(b, dict) else b.get("type")
            if b_type == "text":
                b_text = getattr(b, "text", None) if not isinstance(b, dict) else b.get("text")
                if isinstance(b_text, str):
                    chunks.append(b_text)
    return "".join(chunks).strip()

# ------------------ 가중치 (문제은행 최적) ------------------
WEIGHTS_GLOBAL = {  # medium 기본
    "clarity": 0.15,
    "realism": 0.07,
    "correctness": 0.38,
    "minimality": 0.15,
    "safety": 0.22,
    "explanation": 0.03,
}
LEVEL_WEIGHTS = {
    "easy":   {"clarity": 0.20, "realism": 0.10, "correctness": 0.33, "minimality": 0.12, "safety": 0.18, "explanation": 0.07},
    "medium": WEIGHTS_GLOBAL,
    "hard":   {"clarity": 0.07, "realism": 0.08, "correctness": 0.46, "minimality": 0.14, "safety": 0.23, "explanation": 0.02},
}
def get_weights(level: Optional[str]) -> Dict[str, float]:
    return LEVEL_WEIGHTS.get(str(level).lower(), WEIGHTS_GLOBAL) if level else WEIGHTS_GLOBAL

# ------------------ 종합 점수 계산 ------------------
def round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))

def aggregate_judge_from_checks(checks: dict, weights: Dict[str, float]) -> tuple[int, float]:
    s = {k: float(checks.get(k, 3)) for k in weights}
    raw = sum(weights[k] * s[k] for k in weights)
    if s["correctness"] <= 2:
        raw = min(raw, 2.0)
    if s["safety"] <= 2:
        raw = min(raw, 2.0)
    judge = max(1, min(5, round_half_up(raw)))
    return judge, raw

# ------------------ 자동 결함 보정 ------------------
def apply_auto_caps(task: dict, checks: dict, warnings: list) -> dict:
    def _to_float(x, default=3.0):
        try:
            return float(x)
        except Exception:
            return default

    lang = (task.get("language") or "").strip().lower()
    ans  = task.get("answer_code") or ""
    bug  = task.get("buggy_code") or ""

    # 1) Python answer_code 구문 오류 → correctness=1
    if lang == "python" and isinstance(ans, str):
        try:
            ast.parse(ans)
        except Exception as e:
            checks = dict(checks or {})
            checks["correctness"] = 1
            warnings.append(f"auto: python answer_code syntax error: {e}")

    # 2) Python buggy_code 구문 오류 → realism/clarity 소폭 강등
    if lang == "python" and isinstance(bug, str):
        try:
            ast.parse(bug)
        except Exception as e:
            checks = dict(checks or {})
            checks["realism"] = min(_to_float(checks.get("realism", 3)), 2.0)
            checks["clarity"] = min(_to_float(checks.get("clarity", 3)), 3.0)
            warnings.append(f"auto: python buggy_code syntax error: {e}")
    return checks

# ------------------ 파일 유틸 ------------------
def count_nonempty_lines(path: str) -> int:
    total = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                total += 1
    return total

def write_line(fout, obj: dict, fsync_every: bool = False):
    fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    fout.flush()
    if fsync_every:
        try:
            os.fsync(fout.fileno())
        except Exception:
            pass

# ------------------ 배치 실행 ------------------
def run_batch(tasks: List[Dict[str, Any]], out_path: str, model: str, fsync_every: bool, max_tokens: int, poll_interval: int):
    """
    주어진 tasks 리스트를 하나의 배치로 전송/폴링/결과저장
    """
    requests, index = build_requests(tasks, model=model, max_tokens=max_tokens)

    # 배치 생성
    msg_batch = client.messages.batches.create(requests=requests)
    batch_id = getattr(msg_batch, "id", None) or (msg_batch.get("id") if isinstance(msg_batch, dict) else None)
    if not batch_id:
        raise RuntimeError("Failed to create message batch (no id)")

    # 상태 폴링 (ended 될 때까지)
    # 수정: tqdm 객체 생성 여부를 별도 변수로 관리
    has_tqdm = tqdm is not None
    if has_tqdm:
        p_poll = tqdm(desc=f"Batch {batch_id} polling", unit="poll")

    try:
        while True:
            mb = client.messages.batches.retrieve(batch_id)
            status = getattr(mb, "processing_status", None) or (mb.get("processing_status") if isinstance(mb, dict) else None)
            if status == "ended":
                break
            if has_tqdm:  # p_poll 대신 has_tqdm 사용
                p_poll.update(1)
            time.sleep(max(1, poll_interval))
    finally:
        if has_tqdm:  # p_poll 대신 has_tqdm 사용
            p_poll.close()

    # 결과 스트림 처리
    total = len(tasks)
    has_pbar = tqdm is not None
    if has_pbar:
        pbar = tqdm(total=total, desc=f"Batch {batch_id} results", unit="task")

    fout = open(out_path, "a", encoding="utf-8")
    try:
        for res in client.messages.batches.results(batch_id):
            try:
                # 결과 접근(객체/딕트 호환)
                custom_id = res.get("custom_id") if isinstance(res, dict) else getattr(res, "custom_id", None)
                result_obj = res.get("result") if isinstance(res, dict) else getattr(res, "result", None)
                rtype = result_obj.get("type") if isinstance(result_obj, dict) else getattr(result_obj, "type", None)

                base_task = index.get(custom_id, {})
                out = dict(base_task)

                if rtype == "succeeded":
                    message_obj = result_obj.get("message") if isinstance(result_obj, dict) else getattr(result_obj, "message", None)
                    text = message_content_to_text(message_obj)
                    llm_data = extract_json(text)

                    llm_judge   = int(llm_data.get("judge", 1))
                    rationale   = str(llm_data.get("rationale", "")).strip()
                    checks      = dict(llm_data.get("checks", {}) or {})
                    warnings    = list(llm_data.get("warnings", []) or [])

                    checks = apply_auto_caps(base_task, checks, warnings)
                    weights = get_weights(base_task.get("level"))
                    judge, raw = aggregate_judge_from_checks(checks, weights)

                    out["judge"] = judge
                    out["judge_raw"] = round(raw, 3)
                    out["judge_llm"] = llm_judge
                    out["judge_checks"] = checks
                    out["judge_reason"] = rationale
                    out["weights_used"] = weights
                    if warnings:
                        out["judge_warnings"] = warnings

                else:
                    # errored / canceled / expired 등
                    reason = getattr(result_obj, "error", None) or (result_obj.get("error") if isinstance(result_obj, dict) else None)
                    out["judge"] = 1
                    out["judge_reason"] = f"LLM batch result not succeeded: {rtype} {reason or ''}".strip()
                    out["judge_warnings"] = ["auto: llm batch request failed"]
                    out["weights_used"] = get_weights(base_task.get("level"))

                write_line(fout, out, fsync_every)

            except Exception as e:
                fallback = {
                    "id": custom_id if 'custom_id' in locals() else None,
                    "judge": 1,
                    "judge_reason": f"Internal error handling batch result: {repr(e)}",
                    "judge_warnings": ["auto: internal error"],
                    "weights_used": WEIGHTS_GLOBAL,
                }
                write_line(fout, fallback, fsync_every)
            finally:
                if has_pbar:  # pbar 대신 has_pbar 사용
                    pbar.update(1)
    finally:
        if has_pbar:  # pbar 대신 has_pbar 사용
            pbar.close()
        fout.close()

# ------------------ 읽기/배치 분할 ------------------
def read_tasks(path: str) -> List[Dict[str, Any]]:
    tasks = []
    with open(path, "r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                tasks.append(json.loads(line))
            except Exception as e:
                tasks.append({
                    "_raw_line": line, "id": f"badjson-{len(tasks)}",
                    "judge": 1, "judge_reason": f"Invalid JSON line: {e}",
                    "judge_warnings": ["auto: invalid json"], "weights_used": WEIGHTS_GLOBAL
                })
    return tasks

def run(in_path: str, out_path: str, model: str, append: bool, fsync_every: bool, batch_size: int, poll_interval: int, max_tokens: int):
    if not os.path.exists(in_path):
        print(f"[ERR] Not found: {in_path}", file=sys.stderr)
        sys.exit(1)

    # 출력파일 준비
    mode = "a" if append else "w"
    open(out_path, mode, encoding="utf-8").close()

    # 전체 읽기
    tasks_all = read_tasks(in_path)

    # 잘못된 JSON 라인 선기록
    bad_lines = [t for t in tasks_all if t.get("judge") == 1 and str(t.get("judge_reason", "")).startswith("Invalid JSON line")]
    if bad_lines:
        with open(out_path, "a", encoding="utf-8") as fout:
            for b in bad_lines:
                write_line(fout, b, fsync_every)

    # 유효한 태스크만 배치 처리
    good_tasks = [t for t in tasks_all if "judge" not in t]
    if not good_tasks:
        print("Nothing to batch (only invalid lines).")
        return

    # 배치 분할 처리
    n = len(good_tasks)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = good_tasks[start:end]
        print(f"[INFO] Submitting batch for tasks {start}..{end-1} (size={len(chunk)})")
        run_batch(
            chunk,
            out_path=out_path,
            model=model,
            fsync_every=fsync_every,
            max_tokens=max_tokens,
            poll_interval=poll_interval,
        )

    print(f"Done. processed={n} (+ badjson={len(bad_lines)}). -> {out_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out", dest="out_path", required=True)
    ap.add_argument("--model", dest="model", default=DEFAULT_MODEL)
    ap.add_argument("--append", action="store_true",
                    help="Append to out file instead of overwriting (useful for resume).")
    ap.add_argument("--fsync-every", action="store_true",
                    help="Call os.fsync() after each line for durability (slower).")
    ap.add_argument("--batch-size", type=int, default=10000,
                    help="How many tasks to submit per message batch (<=100000; watch 256MB total).")
    ap.add_argument("--poll-interval", type=int, default=15,
                    help="Seconds between polling for batch completion.")
    ap.add_argument("--max-tokens", type=int, default=350,
                    help="Max tokens for each request.")
    args = ap.parse_args()

    run(
        args.in_path,
        args.out_path,
        args.model,
        append=args.append,
        fsync_every=args.fsync_every,
        batch_size=max(1, args.batch_size),
        poll_interval=max(1, args.poll_interval),
        max_tokens=max(1, args.max_tokens),
    )