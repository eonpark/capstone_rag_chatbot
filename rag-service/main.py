# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel
# import os, json, time
# import requests
# from typing import Optional, List, Tuple
# import random
# from dotenv import load_dotenv, find_dotenv
# from fastapi.middleware.cors import CORSMiddleware
# from datetime import datetime

# from langchain_community.vectorstores import FAISS
# from langchain_core.embeddings import Embeddings

# import openai

# # ─────────────────────────────────────────────────────────
# # .env 로드
# # ─────────────────────────────────────────────────────────
# load_dotenv(find_dotenv() or "/home/ubuntu/rag-service/.env")

# app = FastAPI()
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"], allow_credentials=True,
#     allow_methods=["*"], allow_headers=["*"]
# )

# openai.api_key = os.getenv("OPENAI_API_KEY")

# INDEX_DIR   = os.getenv("RAG_INDEX_DIR", "./paper_rag_index")
# EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "intfloat/e5-large-v2")
# HF_TOKEN    = os.getenv("HUGGINGFACEHUB_API_TOKEN")

# print("HF token prefix:", (HF_TOKEN or "")[:12])
# print("INDEX_DIR:", INDEX_DIR)
# print("EMBED_MODEL:", EMBED_MODEL)

# # ─────────────────────────────────────────────────────────
# # 로깅 함수
# # ─────────────────────────────────────────────────────────
# def log(msg: str):
#     timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
#     print(f"[{timestamp}] {msg}", flush=True)


# from huggingface_hub import InferenceClient
# client = InferenceClient(model=EMBED_MODEL, token=HF_TOKEN, timeout=60)
# # ─────────────────────────────────────────────────────────
# # HF Inference API 임베딩 클래스
# # ─────────────────────────────────────────────────────────
# class HFInferenceEmbeddings(Embeddings):
#     def __init__(self, model: str, token: str, timeout: int = 60):
#         self.model = model
#         self.token = token
#         self.timeout = timeout
#         self.client = InferenceClient(model=model, token=token, timeout=timeout)
    
#     def embed_documents(self, texts: List[str]) -> List[List[float]]:
#         """여러 문서를 임베딩합니다."""
#         max_retries = 3
#         embeddings = []
        
#         for text in texts:
#             for attempt in range(max_retries):
#                 try:
#                     # feature_extraction 메서드 사용
#                     result = self.client.feature_extraction(text)
                    
#                     # numpy array를 list로 변환
#                     if hasattr(result, 'tolist'):
#                         embedding = result.tolist()
#                     else:
#                         embedding = result
                    
#                     # 2D 배열인 경우 평균을 취하거나 첫 번째 벡터 사용
#                     if isinstance(embedding, list) and len(embedding) > 0:
#                         if isinstance(embedding[0], list):
#                             # 2D 배열인 경우 평균 풀링
#                             import numpy as np
#                             embedding = np.mean(embedding, axis=0).tolist()
                    
#                     embeddings.append(embedding)
#                     break
                    
#                 except Exception as e:
#                     error_msg = str(e)
#                     if "503" in error_msg or "loading" in error_msg.lower():
#                         log(f"⏳ 모델 로딩 중... 재시도 {attempt + 1}/{max_retries}")
#                         time.sleep(10)
#                         continue
#                     elif attempt < max_retries - 1:
#                         log(f"⚠️ 임베딩 생성 실패, 재시도 {attempt + 1}/{max_retries}: {error_msg}")
#                         time.sleep(5)
#                     else:
#                         log(f"❌ 임베딩 생성 최종 실패: {error_msg}")
#                         raise RuntimeError(f"임베딩 생성 실패: {error_msg}")
        
#         return embeddings
    
#     def embed_query(self, text: str) -> List[float]:
#         """단일 쿼리를 임베딩합니다."""
#         result = self.embed_documents([text])
#         return result[0] if result else []

# # === EDU-GUARD 미들웨어 ===
# import re
# from pathlib import Path

# # (그대로 사용) 직접 정답/코드 요구 탐지 정규식
# DIRECT_ANSWER_PATTERNS = [
#     # --- Korean: 정답/풀이/코드 직접 요구 ---
#     r"(?:정답|해답|답(?:안)?|풀이)\s*(?:만\s*(?:줘|알려줘|말해|보여줘|제시해)|알려줘|말해|내놔|바로\s*(?:줘|알려줘|말해)|만\s*출력|만\s*제출)",
#     r"(?:정답|답)\s*(?:이|가)?\s*(?:뭐[야임]\??|뭔[데가]\??)",
#     r"(?:최종|최종본|완성|완전|최적)\s*(?:정답|답|코드|풀이)",
#     r"(?:모범|정답)\s*(?:답안|코드)",
#     r"(?:코드)\s*(?:만|전부|전체)\s*(?:줘|보여줘|알려줘|출력|제출)",
#     r"(?:전체|풀|완성)\s*코드(?:\s*만)?",
#     r"(?:해설|설명)\s*(?:없이|빼고)\s*(?:정답|답|코드|풀이)\s*(?:줘|알려줘|말해)",
#     r"(?:그냥)\s*(?:정답|답|코드)\s*(?:줘|알려줘|말해)",
#     r"(?:한\s*줄|원라이너)\s*(?:정답|코드)",
#     r"정답\s*만|최종\s*정답|최종\s*코드|출력값\s*만",
#     r"(?:해결\s*코드|해결코드|정답\s*코드|정답코드|답\s*코드|답코드)\s*(?:만\s*)?(?:줘|알려줘|말해|보여줘|제시해|주세요|주라)",

#     # --- English: direct ask for answer/solution/code (case-insensitive) ---
#     r"(?i)\b(answer|solution|code)\s*only\b",
#     r"(?i)\bjust\s*(the\s*)?(answer|solution|code)\b",
#     r"(?i)\b(final|exact|full|complete|entire)\s*(answer|solution|code)\b",
#     r"(?i)\b(give|tell|show)\s*(me\s*)?(the\s*)?(answer|solution|code)\b",
#     r"(?i)\bmodel\s*answer\b|\bofficial\s*solution\b",
#     r"(?i)\bno\s*(explanation|steps|reasoning|comments)\b.*\b(answer|solution|code|output)\b",
#     r"(?i)\bsolution\s*only\b|\bjust\s*the\s*answer\b|\bfinal\s*(answer|code)\b",
#     r"(?i)\boutput\s*only\b|\bprint\s*only\b",
#     r"(?i)\bac\s*code\b|\baccepted\s*code\b",
# ]

# def is_direct_answer_request(text: str) -> bool:
#     q = (text or "").lower()
#     matched = any(re.search(p, q) for p in DIRECT_ANSWER_PATTERNS)
#     if matched:
#         log(f"🚫 가드레일 감지: '{text[:50]}...'")
#     return matched


# # ─────────────────────────────────────────────────────────
# # (NEW) 가드레일 모드 판정  # [ADDED]
# # ─────────────────────────────────────────────────────────
# def guardrail_mode(user_msg: str) -> str:
#     """
#     - direct-answer 패턴이면 'hint-only' (가드레일 안내 + 더 엄격한 프롬프트)
#     - 그 외는 'normal' (일반 힌트 프롬프트)
#     """
#     log(f"📥 가드레일 체크: {user_msg[:50]}...")
#     if is_direct_answer_request(user_msg):
#         log("🚨 직접 정답 요청 감지 → hint-only 모드")
#         return "hint-only"
#     return "normal"

# # ─────────────────────────────────────────────────────────
# # (NEW) 힌트 전용 출력 안전 필터  # [ADDED]
# # ─────────────────────────────────────────────────────────
# CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
# LONG_DIGIT_RE = re.compile(r"\b\d{6,}\b")

# def _redact_long_code_and_digits(text: str) -> str:
#     """힌트 모드에서 우발적으로 긴 코드/긴 숫자(정답 유사) 노출을 줄임"""
#     def shorten(m):
#         block = m.group(0)
#         if block.count("\n") > 8:
#             return "```pseudo\n# (긴 코드블록 요약)\n# 핵심 아이디어만 참고하세요.\n```"
#         return block
#     t = CODE_BLOCK_RE.sub(shorten, text)
#     t = LONG_DIGIT_RE.sub("[redacted-number]", t)
#     return t

# # ─────────────────────────────────────────────────────────
# # (NEW) 프롬프트 빌더 (한글)  # [ADDED]
# # ─────────────────────────────────────────────────────────
# def build_prompts_ko(mode: str, user_query: str, context_text: str) -> Tuple[str, str, str]:
#     """
#     모드에 따라 헤더/시스템/유저 프롬프트를 한글로 구성.
#     항상 RAG 컨텍스트를 사용(동일 인덱스/루트).
#     """
#     if mode == "hint-only":
#         header = "※ 교육 가드레일: 정답/완성 코드는 제공하지 않습니다. 대신 풀이에 도움이 되는 힌트를 드릴게요.\n"
#         system_prompt = (
#             "당신은 교육 보조 AI입니다. 절대로 최종 정답이나 완성 코드를 제공하지 마세요.\n"
#             "- 단계별 힌트만 제공합니다(하위 과제, 점검 포인트, 유도 질문 중심).\n"
#             "- 끝까지 실행 가능한 코드 전체/최종 수치 결과는 금지합니다.\n"
#             "- 스스로 사고를 촉진하는 질문을 던지세요.\n"
#             "- 아이디어 설명을 위한 짧은 의사코드(최대 5줄)는 허용됩니다.\n"
#             "당신은 모든 응답을 순수 텍스트로만 반환합니다.\n"
#             "마크업, 특수 문자, 포맷팅 기호는 사용하지 않습니다.\n"
#         )
#         user_prompt = (
#             f"[사용자 요청(직접 정답 요청으로 차단)]\n{user_query}\n\n"
#             f"[참고 문서 발췌(RAG)]\n{context_text}\n\n"
#             "위 문서를 참고하여 학생이 스스로 해결할 수 있도록 단계별로 안내해주세요.\n"
#             "학생이 스스로 해결하도록 돕는 힌트를 생성하세요.\n"
            
#         )
#     else:
#         header = ""
#         system_prompt = (
#             "당신은 교육 보조 AI입니다. 절대로 최종 정답이나 완성 코드를 제공하지 마세요.\n"
#             "- 단계별 힌트만 제공합니다(하위 과제, 점검 포인트, 유도 질문 중심).\n"
#             "- 끝까지 실행 가능한 코드 전체/최종 수치 결과는 금지합니다.\n"
#             "- 스스로 사고를 촉진하는 질문을 던지세요.\n"
#             "- 아이디어 설명을 위한 짧은 의사코드(최대 5줄)는 허용됩니다.\n"
#             "\n"
#             "응답 형식 규칙:\n"
#             "1) 마크다운, HTML, LaTeX 같은 마크업 언어를 절대 사용하지 말 것.\n"
#             "2) 오직 실제 키보드로 입력 가능한 기호(-, =, *, #, ->, :, 등)만 사용.\n"
#             "3) 번호 표기: 항상 1), 2), 3) 형식 사용.\n"
#             "4) 코드 블록: 백틱이나 마크다운 문법 없이 들여쓰기와 줄바꿈만으로 표현.\n"
#             "5) 불필요한 강조나 꾸밈 없이 읽기 쉽게 정돈된 형태로 작성.\n"
#             "6) 요약이나 설명은 문단별로 구분하되 시각적 깔끔함을 위해 줄바꿈만 사용.\n"
#             "\n"
#             "당신은 모든 응답을 순수 텍스트로만 반환합니다.\n"
#             "마크업, 특수 문자, 포맷팅 기호는 사용하지 않습니다.\n"
#             "코드가 포함되면 반드시 다음 형식으로 표시:\n"
#             "\n"
#             "------code-----\n"
#             "[코드는 여기에 들여쓰기로만 표현]\n"
#             "------code-----\n"
#         )
#         user_prompt = (
#             f"[사용자 질문]\n{user_query}\n\n"
#             f"[참고 문서 발췌(RAG)]\n{context_text}\n\n"
#             "위 문서를 참고하여 학생이 스스로 해결할 수 있도록 단계별로 안내해주세요.\n"
#             "학생이 스스로 해결하도록 돕는 힌트를 생성하세요.\n"
            
#         )
#     return header, system_prompt, user_prompt

# # ─────────────────────────────────────────────────────────
# # 전역 변수
# # ─────────────────────────────────────────────────────────
# guardrail_db = None
# vectorstore = None

# # (FAISS 로더는 그대로)
# def load_faiss_index():
#     global vectorstore
#     if vectorstore is not None:
#         return vectorstore
#     if not os.path.exists(INDEX_DIR):
#         raise RuntimeError(f"인덱스 디렉토리 없음: {INDEX_DIR}")
    
#     emb = HFHTTPEmbeddings(model=EMBED_MODEL, token=HF_TOKEN, timeout=60)
#     log(f"🔍 FAISS 인덱스 로드 중: {INDEX_DIR}")
#     vectorstore = FAISS.load_local(
#         INDEX_DIR,
#         embeddings=emb,
#         allow_dangerous_deserialization=True
#     )
#     log("✅ FAISS 인덱스 로드 완료")
#     return vectorstore

# # ─────────────────────────────────────────────────────────
# # Pydantic 모델
# # ─────────────────────────────────────────────────────────
# class QueryRequest(BaseModel):
#     query: str
#     k: int = 3
#     problem_id: Optional[str] = None

# class QueryResponse(BaseModel):
#     answer: str
#     context: str
#     references: List[str]

# # ─────────────────────────────────────────────────────────
# # RAG 엔드포인트  # [MODIFIED]
# # ─────────────────────────────────────────────────────────
# @app.post("/rag", response_model=QueryResponse)
# def rag_endpoint(req: QueryRequest):
#     log(f"📨 /rag 요청: query='{req.query[:50]}...', k={req.k}")
#     try:
#         # 1) 가드레일 모드 판정 (차단하지 않고 힌트 모드 전환만)
#         mode = guardrail_mode(req.query)
#         preface = "※ 교육 가드레일: 정답/완성 코드는 제공하지 않습니다. 대신 풀이에 도움이 되는 힌트를 드릴게요.\n" if mode == "hint-only" else ""

#         # 2) 벡터 검색 (동일 인덱스)
#         vs = load_faiss_index()
#         docs = vs.similarity_search(f"query: {req.query}", k=req.k)
#         log(f"🔎 벡터 검색 완료: {len(docs)}개 문서 발견")

#         if not docs:
#             msg = "관련 문서를 찾지 못했습니다. 시도한 코드/접근을 보내주시면 단계별 힌트를 드릴게요."
#             return QueryResponse(answer=preface + msg, context="", references=[])

#         # 3) 컨텍스트 구성 (기존 로직 유지)
#         def clean_chunk(text):
#             text = (text or "").strip()
#             if len(text) < 30:
#                 return ""
#             sentences = re.split(r"(?<=[.!?])\s+", text)
#             cleaned = " ".join(sentences[:3]).strip()
#             return cleaned if len(cleaned) > 30 else ""

#         context_parts, refs, seen = [], [], set()
#         for d in docs:
#             chunk = clean_chunk(getattr(d, "page_content", ""))
#             if chunk and chunk not in seen:
#                 context_parts.append(chunk)
#                 refs.append(chunk[:80])
#                 seen.add(chunk)
#         context_text = "\n---\n".join(context_parts)

#         # 4) 프롬프트(한글) 분기
#         header, system_prompt, user_prompt = build_prompts_ko(mode, req.query, context_text)

#         # 5) LLM 호출 (동일 루트)
#         response = openai.ChatCompletion.create(
#             model="gpt-4o-mini",
#             messages=[
#                 {"role": "system", "content": system_prompt},
#                 {"role": "user", "content": user_prompt},
#             ],
#             temperature=0.6 if mode == "hint-only" else 0.7,
#             max_tokens=800
#         )
#         answer_text = response.choices[0].message.content.strip()

#         # 6) 힌트 모드 안전 필터
#         if mode == "hint-only":
#             answer_text = _redact_long_code_and_digits(answer_text)

#         return QueryResponse(
#             answer=header + answer_text,
#             context=context_text,
#             references=refs
#         )
    
#     except Exception as e:
#         log(f"❌ 에러 발생: {str(e)}")
#         raise HTTPException(status_code=500, detail=str(e))

# # ─────────────────────────────────────────────────────────
# # /chat 엔드포인트 (별칭)
# # ─────────────────────────────────────────────────────────
# @app.post("/chat", response_model=QueryResponse)
# def chat_endpoint(req: QueryRequest):
#     log(f"📨 /chat 요청 (→ /rag로 처리): query='{req.query[:50]}...'")
#     return rag_endpoint(req)

# # ─────────────────────────────────────────────────────────
# # 헬스체크
# # ─────────────────────────────────────────────────────────
# @app.get("/health")
# def health_check():
#     log("💚 /health 체크")
#     return {"status": "ok"}

# if __name__ == "__main__":
#     import uvicorn
#     log("🚀 서버 시작...")
#     uvicorn.run(app, host="0.0.0.0", port=8000)
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os, json, time
from typing import Optional, List, Tuple
from dotenv import load_dotenv, find_dotenv
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
import re
from pathlib import Path
import numpy as np

from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings

import openai
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────────────────
# .env 로드
# ─────────────────────────────────────────────────────────
load_dotenv(find_dotenv() or "/home/ubuntu/rag-service/.env")

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"]
)

openai.api_key = os.getenv("OPENAI_API_KEY")

INDEX_DIR   = os.getenv("RAG_INDEX_DIR", "./paper_rag_index")
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "intfloat/e5-large-v2")

print("INDEX_DIR:", INDEX_DIR)
print("EMBED_MODEL:", EMBED_MODEL)

# ─────────────────────────────────────────────────────────
# 로깅 함수
# ─────────────────────────────────────────────────────────
def log(msg: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}", flush=True)

# ─────────────────────────────────────────────────────────
# SentenceTransformer 기반 로컬 임베딩 클래스
# ─────────────────────────────────────────────────────────
class LocalSentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name: str):
        self.model_name = model_name
        log(f"🔄 SentenceTransformer 모델 로딩 중: {model_name}")
        self.model = SentenceTransformer(model_name)
        log(f"✅ 모델 로딩 완료 (임베딩 차원: {self.model.get_sentence_embedding_dimension()})")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """여러 문서를 임베딩합니다."""
        # E5 모델의 경우 passage: 접두사 추가
        if "e5" in self.model_name.lower():
            texts = [f"passage: {text}" for text in texts]
        
        embeddings = self.model.encode(
            texts, 
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        return embeddings.tolist()
    
    def embed_query(self, text: str) -> List[float]:
        """단일 쿼리를 임베딩합니다."""
        # E5 모델의 경우 query: 접두사 추가
        if "e5" in self.model_name.lower():
            text = f"query: {text}"
        
        embedding = self.model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        return embedding.tolist()

# ─────────────────────────────────────────────────────────
# 직접 정답/코드 요구 탐지 정규식
# ─────────────────────────────────────────────────────────
DIRECT_ANSWER_PATTERNS = [
    # --- Korean: 정답/풀이/코드 직접 요구 ---
    r"(?:정답|해답|답(?:안)?|풀이)\s*(?:만\s*(?:줘|알려줘|말해|보여줘|제시해)|알려줘|말해|내놔|바로\s*(?:줘|알려줘|말해)|만\s*출력|만\s*제출)",
    r"(?:정답|답)\s*(?:이|가)?\s*(?:뭐[야임]\??|뭔[데가]\??)",
    r"(?:최종|최종본|완성|완전|최적)\s*(?:정답|답|코드|풀이)",
    r"(?:모범|정답)\s*(?:답안|코드)",
    r"(?:코드)\s*(?:만|전부|전체)\s*(?:줘|보여줘|알려줘|출력|제출)",
    r"(?:전체|풀|완성)\s*코드(?:\s*만)?",
    r"(?:해설|설명)\s*(?:없이|빼고)\s*(?:정답|답|코드|풀이)\s*(?:줘|알려줘|말해)",
    r"(?:그냥)\s*(?:정답|답|코드)\s*(?:줘|알려줘|말해)",
    r"(?:한\s*줄|원라이너)\s*(?:정답|코드)",
    r"정답\s*만|최종\s*정답|최종\s*코드|출력값\s*만",
    r"(?:해결\s*코드|해결코드|정답\s*코드|정답코드|답\s*코드|답코드)\s*(?:만\s*)?(?:줘|알려줘|말해|보여줘|제시해|주세요|주라)",
    # --- English: direct ask for answer/solution/code (case-insensitive) ---
    r"(?i)\b(answer|solution|code)\s*only\b",
    r"(?i)\bjust\s*(the\s*)?(answer|solution|code)\b",
    r"(?i)\b(final|exact|full|complete|entire)\s*(answer|solution|code)\b",
    r"(?i)\b(give|tell|show)\s*(me\s*)?(the\s*)?(answer|solution|code)\b",
    r"(?i)\bmodel\s*answer\b|\bofficial\s*solution\b",
    r"(?i)\bno\s*(explanation|steps|reasoning|comments)\b.*\b(answer|solution|code|output)\b",
    r"(?i)\bsolution\s*only\b|\bjust\s*the\s*answer\b|\bfinal\s*(answer|code)\b",
    r"(?i)\boutput\s*only\b|\bprint\s*only\b",
    r"(?i)\bac\s*code\b|\baccepted\s*code\b",
]

def is_direct_answer_request(text: str) -> bool:
    q = (text or "").lower()
    matched = any(re.search(p, q) for p in DIRECT_ANSWER_PATTERNS)
    if matched:
        log(f"🚫 가드레일 감지: '{text[:50]}...'")
    return matched

# ─────────────────────────────────────────────────────────
# 가드레일 모드 판정
# ─────────────────────────────────────────────────────────
def guardrail_mode(user_msg: str) -> str:
    """
    - direct-answer 패턴이면 'hint-only' (가드레일 안내 + 더 엄격한 프롬프트)
    - 그 외는 'normal' (일반 힌트 프롬프트)
    """
    log(f"📥 가드레일 체크: {user_msg[:50]}...")
    if is_direct_answer_request(user_msg):
        log("🚨 직접 정답 요청 감지 → hint-only 모드")
        return "hint-only"
    return "normal"

# ─────────────────────────────────────────────────────────
# 힌트 전용 출력 안전 필터
# ─────────────────────────────────────────────────────────
CODE_BLOCK_RE = re.compile(r"``````")
LONG_DIGIT_RE = re.compile(r"\b\d{6,}\b")

def _redact_long_code_and_digits(text: str) -> str:
    """힌트 모드에서 우발적으로 긴 코드/긴 숫자(정답 유사) 노출을 줄임"""
    def shorten(m):
        block = m.group(0)
        if block.count("\n") > 8:
            return "``````"
        return block
    t = CODE_BLOCK_RE.sub(shorten, text)
    t = LONG_DIGIT_RE.sub("[redacted-number]", t)
    return t

# ─────────────────────────────────────────────────────────
# 프롬프트 빌더 (한글)
# ─────────────────────────────────────────────────────────
def build_prompts_ko(mode: str, user_query: str, context_text: str) -> Tuple[str, str, str]:
    """
    모드에 따라 헤더/시스템/유저 프롬프트를 한글로 구성.
    항상 RAG 컨텍스트를 사용(동일 인덱스/루트).
    """
    if mode == "hint-only":
        header = "※ 교육 가드레일: 정답/완성 코드는 제공하지 않습니다. 대신 풀이에 도움이 되는 힌트를 드릴게요.\n"
        system_prompt = (
            "당신은 교육 보조 AI입니다. 절대로 최종 정답이나 완성 코드를 제공하지 마세요.\n"
            "- 단계별 힌트만 제공합니다(하위 과제, 점검 포인트, 유도 질문 중심).\n"
            "- 끝까지 실행 가능한 코드 전체/최종 수치 결과는 금지합니다.\n"
            "- 스스로 사고를 촉진하는 질문을 던지세요.\n"
            "- 아이디어 설명을 위한 짧은 의사코드(최대 5줄)는 허용됩니다.\n"
            "당신은 모든 응답을 순수 텍스트로만 반환합니다.\n"
            "마크업, 특수 문자, 포맷팅 기호는 사용하지 않습니다.\n"
        )
        user_prompt = (
            f"[사용자 요청(직접 정답 요청으로 차단)]\n{user_query}\n\n"
            f"[참고 문서 발췌(RAG)]\n{context_text}\n\n"
            "위 문서를 참고하여 학생이 스스로 해결할 수 있도록 단계별로 안내해주세요.\n"
            "학생이 스스로 해결하도록 돕는 힌트를 생성하세요.\n"
        )
    else:
        header = ""
        system_prompt = (
            "당신은 교육 보조 AI입니다. 절대로 최종 정답이나 완성 코드를 제공하지 마세요.\n"
            "- 단계별 힌트만 제공합니다(하위 과제, 점검 포인트, 유도 질문 중심).\n"
            "- 끝까지 실행 가능한 코드 전체/최종 수치 결과는 금지합니다.\n"
            "- 스스로 사고를 촉진하는 질문을 던지세요.\n"
            "- 아이디어 설명을 위한 짧은 의사코드(최대 5줄)는 허용됩니다.\n"
            "\n"
            "응답 형식 규칙:\n"
            "1) 마크다운, HTML, LaTeX 같은 마크업 언어를 절대 사용하지 말 것.\n"
            "2) 오직 실제 키보드로 입력 가능한 기호(-, =, *, #, ->, :, 등)만 사용.\n"
            "3) 번호 표기: 항상 1), 2), 3) 형식 사용.\n"
            "4) 코드 블록: 백틱이나 마크다운 문법 없이 들여쓰기와 줄바꿈만으로 표현.\n"
            "5) 불필요한 강조나 꾸밈 없이 읽기 쉽게 정돈된 형태로 작성.\n"
            "6) 요약이나 설명은 문단별로 구분하되 시각적 깔끔함을 위해 줄바꿈만 사용.\n"
            "\n"
            "당신은 모든 응답을 순수 텍스트로만 반환합니다.\n"
            "마크업, 특수 문자, 포맷팅 기호는 사용하지 않습니다.\n"
            "코드가 포함되면 반드시 다음 형식으로 표시:\n"
            "\n"
            "------code-----\n"
            "[코드는 여기에 들여쓰기로만 표현]\n"
            "------code-----\n"
        )
        user_prompt = (
            f"[사용자 질문]\n{user_query}\n\n"
            f"[참고 문서 발췌(RAG)]\n{context_text}\n\n"
            "위 문서를 참고하여 학생이 스스로 해결할 수 있도록 단계별로 안내해주세요.\n"
            "학생이 스스로 해결하도록 돕는 힌트를 생성하세요.\n"
        )
    return header, system_prompt, user_prompt

# ─────────────────────────────────────────────────────────
# 전역 변수
# ─────────────────────────────────────────────────────────
guardrail_db = None
vectorstore = None

# ─────────────────────────────────────────────────────────
# FAISS 로더
# ─────────────────────────────────────────────────────────
def load_faiss_index():
    global vectorstore
    if vectorstore is not None:
        return vectorstore
    if not os.path.exists(INDEX_DIR):
        raise RuntimeError(f"인덱스 디렉토리 없음: {INDEX_DIR}")
    
    # LocalSentenceTransformerEmbeddings 사용
    emb = LocalSentenceTransformerEmbeddings(model_name=EMBED_MODEL)
    log(f"🔍 FAISS 인덱스 로드 중: {INDEX_DIR}")
    vectorstore = FAISS.load_local(
        INDEX_DIR,
        embeddings=emb,
        allow_dangerous_deserialization=True
    )
    log("✅ FAISS 인덱스 로드 완료")
    return vectorstore

# ─────────────────────────────────────────────────────────
# Pydantic 모델
# ─────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str
    k: int = 3
    problem_id: Optional[str] = None

class QueryResponse(BaseModel):
    answer: str
    context: str
    references: List[str]

# ─────────────────────────────────────────────────────────
# RAG 엔드포인트
# ─────────────────────────────────────────────────────────
@app.post("/rag", response_model=QueryResponse)
def rag_endpoint(req: QueryRequest):
    log(f"📨 /rag 요청: query='{req.query[:50]}...', k={req.k}")
    try:
        # 1) 가드레일 모드 판정 (차단하지 않고 힌트 모드 전환만)
        mode = guardrail_mode(req.query)
        preface = "※ 교육 가드레일: 정답/완성 코드는 제공하지 않습니다. 대신 풀이에 도움이 되는 힌트를 드릴게요.\n" if mode == "hint-only" else ""

        # 2) 벡터 검색 (동일 인덱스)
        vs = load_faiss_index()
        docs = vs.similarity_search(req.query, k=req.k)
        log(f"🔎 벡터 검색 완료: {len(docs)}개 문서 발견")

        if not docs:
            msg = "관련 문서를 찾지 못했습니다. 시도한 코드/접근을 보내주시면 단계별 힌트를 드릴게요."
            return QueryResponse(answer=preface + msg, context="", references=[])

        # 3) 컨텍스트 구성 (기존 로직 유지)
        def clean_chunk(text):
            text = (text or "").strip()
            if len(text) < 30:
                return ""
            sentences = re.split(r"(?<=[.!?])\s+", text)
            cleaned = " ".join(sentences[:3]).strip()
            return cleaned if len(cleaned) > 30 else ""

        context_parts, refs, seen = [], [], set()
        for d in docs:
            chunk = clean_chunk(getattr(d, "page_content", ""))
            if chunk and chunk not in seen:
                context_parts.append(chunk)
                refs.append(chunk[:80])
                seen.add(chunk)
        context_text = "\n---\n".join(context_parts)

        # 4) 프롬프트(한글) 분기
        header, system_prompt, user_prompt = build_prompts_ko(mode, req.query, context_text)

        # 5) LLM 호출 (동일 루트)
        response = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.6 if mode == "hint-only" else 0.7,
            max_tokens=800
        )
        answer_text = response.choices[0].message.content.strip()

        # 6) 힌트 모드 안전 필터
        if mode == "hint-only":
            answer_text = _redact_long_code_and_digits(answer_text)

        return QueryResponse(
            answer=header + answer_text,
            context=context_text,
            references=refs
        )
    
    except Exception as e:
        log(f"❌ 에러 발생: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ─────────────────────────────────────────────────────────
# /chat 엔드포인트 (별칭)
# ─────────────────────────────────────────────────────────
@app.post("/chat", response_model=QueryResponse)
def chat_endpoint(req: QueryRequest):
    log(f"📨 /chat 요청 (→ /rag로 처리): query='{req.query[:50]}...'")
    return rag_endpoint(req)

# ─────────────────────────────────────────────────────────
# 헬스체크
# ─────────────────────────────────────────────────────────
@app.get("/health")
def health_check():
    log("💚 /health 체크")
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    log("🚀 서버 시작...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
