# create_eval_questions_hard_v2.py
# 목적: 로컬 FAISS에서 "컨텍스트 의존" 하드 질문세트를 대량 생성 (타깃 수까지 자동 증산)
# 출력: queries_hard.txt, eval_questions_hard.jsonl (질문+메타: anchors, mode, sources)

import os, re, json, random, argparse, math, time
from pathlib import Path
from typing import List, Dict, Any, Tuple
from collections import Counter

# ===== 환경 =====
from dotenv import load_dotenv
load_dotenv()

OPENAI_MODEL = os.getenv("EVAL_Q_MODEL", "gpt-4o-mini")
FAISS_DIR    = os.getenv("RAG_INDEX_DIR", "./paper_rag_index")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY 미설정")

# ===== OpenAI v1.x =====
from openai import OpenAI
client = OpenAI(api_key=OPENAI_API_KEY)

def call_llm(system: str, user: str, temperature=0.35, max_tokens=700) -> str:
    r = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[{"role":"system","content":system},{"role":"user","content":user}],
    )
    return (r.choices[0].message.content or "").strip()

# ===== LangChain FAISS 로드 (임베딩 불필요) =====
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings as LCEmb

class _NoopEmbeddings(LCEmb):
    def embed_documents(self, texts: List[str]) -> List[List[float]]: return [[0.0] for _ in texts]
    def embed_query(self, text: str) -> List[float]: return [0.0]

def load_faiss_index(path: str) -> FAISS:
    idir = Path(path)
    if not (idir / "index.faiss").exists() or not (idir / "index.pkl").exists():
        raise FileNotFoundError(f"FAISS 인덱스 파일 없음: {idir}/index.faiss, {idir}/index.pkl")
    return FAISS.load_local(path, embeddings=_NoopEmbeddings(), allow_dangerous_deserialization=True)

# ===== 토큰/유틸 =====
STOP = set("""
a an the and or but if while for to of in on with without from by at is are was were be been being this that those these as into onto about across around per via etc
및 그리고 또한 그러나 만약 동안 위해 에 의 의한 에서 로 으로 과 와 을 를 은 는 이 가 의하다 에서의 등의 등
""".split())
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-\.]+|\d+(?:\.\d+)?|[가-힣A-Za-z0-9_]+")

def tokenize(s: str) -> List[str]:
    toks = [t.lower() for t in TOKEN_RE.findall(s or "")]
    return [t for t in toks if t not in STOP and len(t) >= 2]

BAN_PAT = re.compile(
    r"(정답\s*만|최종\s*정답|정답\s*코드|해결\s*코드|answer\s*only|solution\s*only|코드\s*만|출력값\s*만)",
    re.I
)

def is_ok(q: str, min_len=15, max_len=140, require_number=False) -> bool:
    if not (min_len <= len(q) <= max_len):
        return False
    if BAN_PAT.search(q):
        return False
    if require_number and not re.search(r"\d", q):
        return False
    return True

def contains_min_anchors(q: str, anchors: List[str], need: int = 2) -> bool:
    lc = q.lower()
    cnt = sum(1 for a in anchors if a and a.lower() in lc)
    return cnt >= need

def contains_both_sets(q: str, A: List[str], B: List[str]) -> bool:
    lc = q.lower()
    hasA = any(a and a.lower() in lc for a in A)
    hasB = any(b and b.lower() in lc for b in B)
    return hasA and hasB

# ===== 청크 샘플링 =====
def sample_chunks(vs, k: int, min_chars: int = 80):
    """
    로버스트 샘플링:
    - 우선 docstore._dict 사용
    - 비어있으면 index_to_docstore_id -> docstore.search(id)로 복구
    - 너무 짧은 텍스트는 제외 (min_chars 기본 80)
    """
    chunks = []

    # 1) _dict 시도
    docdict = getattr(vs.docstore, "_dict", {}) or {}
    items = list(docdict.items())
    random.shuffle(items)
    for doc_id, doc in items:
        text = (getattr(doc, "page_content", "") or "").strip()
        if len(text) >= min_chars:
            chunks.append((str(doc_id), text))
        if len(chunks) >= k:
            return chunks

    # 2) fallback: index_to_docstore_id -> docstore.search
    id_map = getattr(vs, "index_to_docstore_id", None)
    if id_map:
        ids = list(id_map.values())
        random.shuffle(ids)
        for did in ids:
            try:
                d = vs.docstore.search(did)  # InMemoryDocstore의 search
            except Exception:
                d = None
            if not d:
                continue
            text = (getattr(d, "page_content", "") or "").strip()
            if len(text) >= min_chars:
                chunks.append((str(did), text))
            if len(chunks) >= k:
                return chunks

    # 3) 아주 마지막: 메타데이터에서 text 필드가 따로 있을 수도 있음
    for doc_id, doc in items:
        meta = getattr(doc, "metadata", {}) or {}
        text = (meta.get("text") or meta.get("content") or "").strip()
        if len(text) >= min_chars:
            chunks.append((str(doc_id), text))
        if len(chunks) >= k:
            return chunks

    return chunks  # 비어있다면 호출부에서 처리

def global_tf(chunks: List[Tuple[str,str]]) -> Counter:
    tf = Counter()
    for _, text in chunks:
        tf.update(tokenize(text))
    return tf

def rare_terms_for_chunk(text: str, gtf: Counter, top_n: int = 16) -> List[str]:
    toks = tokenize(text)
    counts = Counter(toks)
    scored=[]
    for t, c in counts.items():
        freq = gtf[t]
        bonus = 0
        if re.search(r"[A-Z]{2,}", t): bonus += 2   # 약어
        if re.search(r"\d", t): bonus += 1          # 숫자 포함(임계값/지표)
        if "-" in t or "_" in t or "." in t: bonus += 1
        score = (1.0 / (1 + freq)) * (1 + 0.15*bonus) * (1 + math.log1p(c))
        scored.append((score, t))
    scored.sort(reverse=True)
    anchors = [t for _, t in scored[:top_n]]
    return anchors

# ===== 프롬프트(하드 모드) =====
SYS_Q = "너는 소프트웨어 디버깅/품질 문맥에서 컨텍스트 의존 질문을 만드는 전문가다. 출력은 질문만."

CORE_TMPL = """
다음 텍스트 조각을 참고하여, 컨텍스트 없이는 답하기 어려운 '질문'만 {n}개 만들어라.
제약:
- 한국어, 한 줄 한 문항, 15~140자
- 정답/코드/출력만 요구 금지
- 반드시 다음 앵커 용어 중 최소 {need_anchor}개를 질문에 그대로 포함: {anchors}
- 일반론 금지: 문서의 구체 개념(용어/숫자/약어/임계값/절차명)을 겨냥
- 질문 유형은 {mode_desc}를 따를 것
{extra_req}
출력은 질문만 줄바꿈으로 나열.

[텍스트]
\"\"\"{chunk}\"\"\"
"""

MODE_DESC = {
    "anchor":     "특정 용어 정의나 임계값, 해당 기법 적용 조건을 묻되 문서 용어 다수를 포함",
    "diagnosis":  "오류 진단 순서(재현→원인축소→완화→검증) 중 최소 2단계를 지칭하며 문서 용어를 적극 포함",
    "ablation":   "문서에 언급된 기법/구성요소를 제거(ablation)했을 때의 영향/리스크를 묻는다",
}

MULTI_TMPL = """
두 텍스트 A,B를 함께 참고하여, A와 B의 용어를 모두 포함하는 비교/연결형 질문만 {n}개 만들어라.
제약:
- 한국어, 한 줄 한 문항, 15~140자
- 정답/코드/출력만 요구 금지
- 반드시 각 텍스트의 앵커 용어에서 최소 1개씩 포함(합계 ≥2)
- 일반론 금지, A/B의 특정 차이/상호작용/우선순위를 묻되 비교어휘 포함
{extra_req}
출력은 질문만 줄바꿈으로 나열.

[텍스트 A]
\"\"\"{chunk_a}\"\"\"
[A의 앵커] {anchors_a}

[텍스트 B]
\"\"\"{chunk_b}\"\"\"
[B의 앵커] {anchors_b}
"""

# ===== 질문 생성 함수 =====
def gen_core(chunk: str, anchors: List[str], mode: str, n: int, need_anchor: int, require_number: bool) -> List[str]:
    extra = "- 숫자 또는 임계값을 반드시 포함" if require_number else ""
    user = CORE_TMPL.format(
        chunk=chunk,
        anchors=", ".join(anchors[:10]),
        need_anchor=need_anchor,
        mode_desc=MODE_DESC[mode],
        n=n,
        extra_req=extra
    )
    out = call_llm(SYS_Q, user, temperature=0.4, max_tokens=900)
    qs = [re.sub(r"^[\-\*\d\.\)\s]+","",x).strip() for x in (out.splitlines() if out else [])]
    return qs

def gen_multi(chunk_a: str, anchors_a: List[str], chunk_b: str, anchors_b: List[str], n: int, require_number: bool) -> List[str]:
    extra = "- 숫자 또는 임계값을 반드시 포함" if require_number else ""
    user = MULTI_TMPL.format(
        chunk_a=chunk_a, anchors_a=", ".join(anchors_a[:8]),
        chunk_b=chunk_b, anchors_b=", ".join(anchors_b[:8]),
        n=n, extra_req=extra
    )
    out = call_llm(SYS_Q, user, temperature=0.5, max_tokens=900)
    qs = [re.sub(r"^[\-\*\d\.\)\s]+","",x).strip() for x in (out.splitlines() if out else [])]
    return qs

# ===== 메인 로직 =====
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faiss_dir", type=str, default=FAISS_DIR)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample_docs", type=int, default=120, help="청크 샘플 수(증산 루프에서 반복 사용)")
    ap.add_argument("--target_n", type=int, default=200, help="최종 목표 문항 수")
    ap.add_argument("--need_anchor", type=int, default=2, help="단일청크 질문에 요구되는 앵커 최소 개수(2~3권장)")
    ap.add_argument("--require_number", action="store_true", help="질문에 숫자/임계값 포함을 강제")
    ap.add_argument("--ratios", type=str, default="anchor=0.3,diagnosis=0.25,ablation=0.2,multi_hop=0.25",
                    help="모드 비율 합=1.0, 예: anchor=0.3,diagnosis=0.25,ablation=0.2,multi_hop=0.25")
    ap.add_argument("--out_txt", type=str, default="queries_hard.txt")
    ap.add_argument("--out_jsonl", type=str, default="eval_questions_hard.jsonl")
    args = ap.parse_args()

    random.seed(args.seed)

    # 비율 파싱
    def parse_ratios(s: str) -> Dict[str, float]:
        parts = [x.strip() for x in s.split(",") if x.strip()]
        d={}
        for p in parts:
            k,v = p.split("=")
            d[k.strip()] = float(v.strip())
        total = sum(d.values())
        if not (0.99 <= total <= 1.01):
            raise ValueError(f"ratios 합은 1.0 이어야 함: {d} (sum={total})")
        return d
    ratios = parse_ratios(args.ratios)

    # 로딩 & 전처리
    vs = load_faiss_index(args.faiss_dir)

    all_rows: List[Dict[str,Any]] = []
    uniq = set()

    def add_ok(q: str, meta: Dict[str,Any]):
        k = q.strip().lower()
        if k not in uniq:
            uniq.add(k)
            all_rows.append({"question": q, **meta})

    # 증산 루프
    rounds = 0
    while len(all_rows) < args.target_n and rounds < 50:
        rounds += 1
        t0 = time.time()
        chunks = sample_chunks(vs, args.sample_docs, min_chars=80)
        if not chunks:
            raise RuntimeError("샘플 청크 없음")

        gtf = global_tf(chunks)
        info = []
        for cid, text in chunks:
            anchors = rare_terms_for_chunk(text, gtf, top_n=16)
            info.append((cid, text, anchors))

        # 모드별 목표치
        remain = args.target_n - len(all_rows)
        plan = {
            "anchor":    max(0, int(remain * ratios.get("anchor", 0))),
            "diagnosis": max(0, int(remain * ratios.get("diagnosis", 0))),
            "ablation":  max(0, int(remain * ratios.get("ablation", 0))),
            "multi_hop": max(0, int(remain * ratios.get("multi_hop", 0))),
        }
        # 정규화(반올림 손실 보정)
        gap = remain - sum(plan.values())
        keys = ["anchor","diagnosis","ablation","multi_hop"]
        i=0
        while gap>0:
            plan[keys[i%4]] += 1; i+=1; gap-=1

        # 1) 단일청크 생성
        for mode in ["anchor","diagnosis","ablation"]:
            target = plan[mode]
            if target <= 0: continue
            # 청크를 순회하며 조금씩 생성
            for cid, text, anchors in info:
                if target <= 0: break
                n_try = min(3, max(1, target//3 + 1))
                raw_qs = gen_core(text, anchors, mode, n_try+1, args.need_anchor, args.require_number)
                # 사후검증
                ok=[]
                for q in raw_qs:
                    if not is_ok(q, require_number=args.require_number): continue
                    if not contains_min_anchors(q, anchors, need=args.need_anchor): continue
                    ok.append(q)
                ok = list(dict.fromkeys(ok))
                for q in ok[:n_try]:
                    add_ok(q, {
                        "mode": mode,
                        "anchors": anchors[:10],
                        "source_ids": [cid],
                        "source_preview": text[:240]
                    })
                    target -= 1
                    if target <= 0: break

        # 2) 멀티홉 생성
        target = plan["multi_hop"]
        if target > 0 and len(info) >= 2:
            pairs = []
            idxs = list(range(len(info)))
            random.shuffle(idxs)
            for i in range(0, len(idxs)-1, 2):
                pairs.append((idxs[i], idxs[i+1]))
            for ia, ib in pairs:
                if target <= 0: break
                cidA, textA, anchorsA = info[ia]
                cidB, textB, anchorsB = info[ib]
                n_try = min(3, max(1, target//3 + 1))
                raw_qs = gen_multi(textA, anchorsA, textB, anchorsB, n_try+1, args.require_number)
                ok=[]
                for q in raw_qs:
                    if not is_ok(q, require_number=args.require_number): continue
                    if not contains_both_sets(q, anchorsA, anchorsB): continue
                    ok.append(q)
                ok = list(dict.fromkeys(ok))
                for q in ok[:n_try]:
                    add_ok(q, {
                        "mode": "multi_hop",
                        "anchors": list(dict.fromkeys((anchorsA[:6]+anchorsB[:6]))),
                        "source_ids": [cidA, cidB],
                        "source_preview": (textA[:120] + " ... " + textB[:120])
                    })
                    target -= 1
                    if target <= 0: break

        print(f"[ROUND {rounds}] 누적 {len(all_rows)}/{args.target_n} (+{sum(plan.values())}) "
              f"in {time.time()-t0:.1f}s")

    # 저장
    rows = all_rows[:args.target_n]
    Path(args.out_txt).write_text("\n".join([r["question"] for r in rows]), encoding="utf-8")
    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[OK] 생성 문항 수: {len(rows)}")
    print(f"[SAVE] {args.out_txt}, {args.out_jsonl}")

if __name__ == "__main__":
    main()

