"""RAG 파이프라인 핵심 로직: 데이터 읽기, 검색(BM25/Dense/Hybrid), 생성, 채점."""
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path
import unicodedata
import urllib.request
from collections import Counter

import numpy as np

TOKEN_PATTERN = re.compile(r"[가-힣ㄱ-ㅎㅏ-ㅣA-Za-z0-9]+")
PROMPT = "질문에 답하세요. 관련 사실, 조건과 예외를 간결하게 적으세요."
METHOD_LABELS = {"bm25": "BM25", "dense": "Dense(임베딩)", "hybrid": "Hybrid(RRF)",
                 "closed_book": "근거 없음", "oracle": "정답 근거 제공"}


# ---------------------------------------------------------------- 파일 읽기
def _records(filename, text):
    """jsonl / json / csv / tsv 파일을 dict 목록으로 읽는다. 해당이 없으면 None."""
    name = filename.lower()
    text = text.lstrip("﻿")
    if name.endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if name.endswith(".json"):
        data = json.loads(text)
        if isinstance(data, dict):  # {"items": [...]} 같은 구조면 첫 번째 dict 목록 사용
            for value in data.values():
                if isinstance(value, list) and value and isinstance(value[0], dict):
                    return value
            return [data]
        return data
    if name.endswith(".csv") or name.endswith(".tsv"):
        delimiter = "\t" if name.endswith(".tsv") else ","
        return list(csv.DictReader(io.StringIO(text), delimiter=delimiter))
    return None


def _first(row, keys, default=None):
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return value
    return default


def split_plain_text(text, size=500):
    """일반 텍스트를 빈 줄 기준 문단으로 나누고 약 size자 단위로 묶는다."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buffer = [], ""
    for paragraph in paragraphs:
        if buffer and len(buffer) + len(paragraph) > size:
            chunks.append(buffer)
            buffer = ""
        buffer = (buffer + "\n\n" + paragraph).strip()
    if buffer:
        chunks.append(buffer)
    return chunks


def load_corpus(files):
    """files: [{filename, text}] -> 청크 목록 [{id, title, content, embed_text}]"""
    chunks = []
    for item in files:
        rows = _records(item["filename"], item["text"])
        stem = re.sub(r"\.[^.]+$", "", item["filename"])
        if rows is None:  # txt, md 등
            for i, part in enumerate(split_plain_text(item["text"]), 1):
                chunks.append({"id": f"{stem}-{i}", "title": stem, "content": part, "embed_text": part})
            continue
        for i, row in enumerate(rows, 1):
            if not isinstance(row, dict) or row.get("deleted") is True:
                continue
            content = _first(row, ["content", "text", "passage", "body", "contents", "document"])
            if not content:
                continue
            title = _first(row, ["provision_path", "title", "source", "name"], "")
            chunks.append({
                "id": str(_first(row, ["chunk_id", "id", "doc_id", "_id", "pid"], f"{stem}-{i}")),
                "title": str(title),
                "content": str(content),
                "embed_text": str(_first(row, ["embed_text"], (str(title) + "\n" + str(content)).strip())),
            })
    ids = [c["id"] for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("청크 ID가 중복됩니다. 파일마다 고유한 chunk_id를 넣어 주세요.")
    if not chunks:
        raise ValueError("읽을 수 있는 원본 텍스트가 없습니다.")
    return chunks


def _as_list(value):
    if value in (None, ""):
        return []
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("["):
            return json.loads(value)
        return [v.strip() for v in re.split(r"[|;]", value) if v.strip()]
    return list(value)


def load_eval(filename, text, chunks):
    """평가 데이터 -> [{qid, question, answer, key_facts, evidence_sets, rubric}]
    근거는 청크 ID(gold_evidence_sets / gold_chunk_ids) 또는 근거 문장(evidence_texts)으로 지정한다."""
    rows = _records(filename, text)
    if rows is None:
        raise ValueError("평가 데이터는 .jsonl, .json, .csv, .tsv 중 하나여야 합니다.")
    known = {c["id"] for c in chunks}
    items = []
    for i, row in enumerate(rows, 1):
        question = _first(row, ["question", "query", "질문"])
        if not question:
            continue
        sets = row.get("gold_evidence_sets")
        if isinstance(sets, str):
            sets = json.loads(sets)
        if not sets:
            ids = _as_list(_first(row, ["gold_chunk_ids", "evidence_ids", "chunk_ids", "gold_ids"]))
            sets = [ids] if ids else []
        sets = [[str(x) for x in s] for s in sets if s]
        # 근거를 문장으로 준 경우: 그 문장을 포함하는 청크를 필수 근거로 삼는다
        texts = _as_list(_first(row, ["evidence_texts", "required_evidence", "evidence"]))
        if not sets and texts:
            required = []
            for snippet in texts:
                key = _norm(snippet)
                match = [c["id"] for c in chunks if key and key in _norm(c["content"])]
                if match:
                    required.append(match[0])
            sets = [required] if required else []
        missing = sorted({cid for s in sets for cid in s} - known)
        items.append({
            "qid": str(_first(row, ["qid", "id", "question_id"], f"Q{i:04d}")),
            "question": str(question),
            "answer": str(_first(row, ["answer", "gold_answer", "reference", "정답"], "")),
            "key_facts": [str(x) for x in _as_list(row.get("key_facts"))],
            "evidence_sets": sets,
            "rubric": row.get("answer_rubric") if isinstance(row.get("answer_rubric"), dict) else {},
            "missing_ids": missing,
        })
    if not items:
        raise ValueError("question 열이 있는 문항을 찾지 못했습니다.")
    return items


# ---------------------------------------------------------------- 검색
def tokens(text):
    return TOKEN_PATTERN.findall(unicodedata.normalize("NFC", text).lower())


def _norm(text):
    text = unicodedata.normalize("NFC", str(text)).lower()
    return re.sub(r"[\s·・,.()\[\]「」『』\"'“”‘’]", "", text)


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.vectors = [Counter(tokens(t)) for t in texts]
        self.lengths = [sum(v.values()) for v in self.vectors]
        self.mean = sum(self.lengths) / max(len(self.lengths), 1)
        df = Counter(w for v in self.vectors for w in v)
        n = len(self.vectors)
        self.idf = {w: math.log(1 + (n - d + .5) / (d + .5)) for w, d in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query):
        words = set(tokens(query))
        out = np.zeros(len(self.vectors))
        for i, (counts, length) in enumerate(zip(self.vectors, self.lengths)):
            norm = self.k1 * (1 - self.b + self.b * length / self.mean)
            out[i] = sum(self.idf[w] * counts[w] * (self.k1 + 1) / (counts[w] + norm)
                         for w in words if w in counts)
        return out


def rank(scores):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def rrf(left, right, pool=20, constant=60):
    scores = Counter()
    for ranking in (left, right):
        for r, index in enumerate(ranking[:pool], 1):
            scores[index] += 1 / (constant + r)
    rest = [i for i in left if i not in scores]
    return sorted(scores, key=lambda i: (-scores[i], i)) + rest


# ---------------------------------------------------------------- 임베딩
class TfidfEmbedder:
    """설치 없이 돌아가는 데모용 임베딩(글자 2-gram TF-IDF). 실제 실험에는 쓰지 마세요."""
    name = "데모: 글자 2-gram TF-IDF"

    def fit(self, texts):
        grams = [self._grams(t) for t in texts]
        df = Counter(g for gs in grams for g in set(gs))
        self.vocab = {g: i for i, g in enumerate(df)}
        n = len(texts)
        self.idf = np.array([math.log((1 + n) / (1 + df[g])) + 1 for g in self.vocab])

    def _grams(self, text):
        t = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).lower())
        return [t[i:i + 2] for i in range(len(t) - 1)]

    def encode(self, texts, is_query=False):
        out = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for row, text in enumerate(texts):
            for g, c in Counter(self._grams(text)).items():
                j = self.vocab.get(g)
                if j is not None:
                    out[row, j] = c
        out *= self.idf
        return out


class SentenceTransformerEmbedder:
    def __init__(self, model, query_prefix="", doc_prefix="", device=None):
        from sentence_transformers import SentenceTransformer  # 필요할 때만 불러온다
        self.model = SentenceTransformer(model, device=device or None)
        self.name = model
        self.query_prefix, self.doc_prefix = query_prefix, doc_prefix

    def fit(self, texts):
        pass

    def encode(self, texts, is_query=False):
        prefix = self.query_prefix if is_query else self.doc_prefix
        return np.asarray(self.model.encode([prefix + t for t in texts], batch_size=16,
                                            show_progress_bar=False), dtype=np.float32)


class ApiEmbedder:
    """OpenAI 호환 /embeddings API (OpenAI, Ollama, LM Studio, vLLM 등)."""

    def __init__(self, base_url, model, api_key="", query_prefix="", doc_prefix=""):
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), model, api_key
        self.name = model
        self.query_prefix, self.doc_prefix = query_prefix, doc_prefix

    def fit(self, texts):
        pass

    def encode(self, texts, is_query=False):
        prefix = self.query_prefix if is_query else self.doc_prefix
        vectors = []
        for start in range(0, len(texts), 32):
            batch = [prefix + t for t in texts[start:start + 32]]
            data = post_json(self.base_url + "/embeddings", {"model": self.model, "input": batch}, self.api_key)
            vectors += [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]
        return np.asarray(vectors, dtype=np.float32)


def make_embedder(cfg):
    kind = cfg.get("type", "tfidf")
    if kind == "sentence_transformers":
        return SentenceTransformerEmbedder(cfg["model"], cfg.get("query_prefix", ""), cfg.get("doc_prefix", ""),
                                           cfg.get("device"))
    if kind == "api":
        return ApiEmbedder(cfg["base_url"], cfg["model"], cfg.get("api_key", ""),
                           cfg.get("query_prefix", ""), cfg.get("doc_prefix", ""))
    return TfidfEmbedder()


def l2(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class Index:
    """한 코퍼스 + 한 임베딩 모델에 대한 검색 색인."""

    def __init__(self, chunks, embed_cfg, cache_file=None):
        self.chunks = chunks
        texts = [c["embed_text"] for c in chunks]
        self.bm25 = BM25(texts)
        self.embedder = make_embedder(embed_cfg)
        self.embedder.fit(texts)
        # 실제 임베딩 모델은 계산이 오래 걸리므로 한 번 계산한 문서 벡터를 파일로 저장해 다시 쓴다
        use_cache = cache_file is not None and embed_cfg.get("type", "tfidf") != "tfidf"
        if use_cache and Path(cache_file).exists():
            self.doc_vectors = np.load(cache_file)
        else:
            self.doc_vectors = l2(self.embedder.encode(texts))
            if use_cache:
                Path(cache_file).parent.mkdir(exist_ok=True)
                np.save(cache_file, self.doc_vectors)

    def search_many(self, queries, methods):
        """질의 목록 -> 질의별 {method: [(chunk_index, score), ...전체 순위]}"""
        need_dense = bool({"dense", "hybrid"} & set(methods))
        dense_scores = None
        if need_dense:
            q = l2(self.embedder.encode(queries, is_query=True))
            dense_scores = q @ self.doc_vectors.T
        results = []
        for qi, query in enumerate(queries):
            out = {}
            bm = self.bm25.scores(query) if {"bm25", "hybrid"} & set(methods) else None
            bm_rank = rank(bm) if bm is not None else None
            de_rank = rank(dense_scores[qi]) if need_dense else None
            if "bm25" in methods:
                out["bm25"] = [(i, float(bm[i])) for i in bm_rank]
            if "dense" in methods:
                out["dense"] = [(i, float(dense_scores[qi][i])) for i in de_rank]
            if "hybrid" in methods:
                fused = rrf(bm_rank, de_rank)
                pos_b = {i: r for r, i in enumerate(bm_rank[:20], 1)}
                pos_d = {i: r for r, i in enumerate(de_rank[:20], 1)}
                out["hybrid"] = [(i, (1 / (60 + pos_b[i]) if i in pos_b else 0) +
                                  (1 / (60 + pos_d[i]) if i in pos_d else 0)) for i in fused]
            results.append(out)
        return results


def corpus_key(chunks, embed_cfg):
    cfg = {k: v for k, v in embed_cfg.items() if k != "api_key"}
    raw = json.dumps([[c["id"], c["embed_text"]] for c in chunks], ensure_ascii=False) + json.dumps(cfg, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


# ---------------------------------------------------------------- 언어 모델
def post_json(url, payload, api_key="", timeout=300):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    request = urllib.request.Request(url, json.dumps(payload).encode(), headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{url} 응답 {error.code}: {error.read().decode(errors='ignore')[:300]}")


_HF_CACHE = {}


def _hf_generate(model_id, messages, max_new_tokens):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if model_id not in _HF_CACHE:
        _HF_CACHE.clear()  # 메모리 절약: 한 번에 한 모델만 올린다
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None)
        _HF_CACHE[model_id] = (tokenizer, model)
    tokenizer, model = _HF_CACHE[model_id]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        output = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    return tokenizer.decode(output[0][encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def chat(model_cfg, messages, max_new_tokens=256):
    kind = model_cfg.get("type", "demo")
    if kind == "api":
        data = post_json(model_cfg["base_url"].rstrip("/") + "/chat/completions",
                         {"model": model_cfg["model"], "messages": messages,
                          "temperature": 0, "max_tokens": max_new_tokens},
                         model_cfg.get("api_key", ""))
        return (data["choices"][0]["message"].get("content") or "").strip()
    if kind == "hf":
        return _hf_generate(model_cfg["model"], messages, max_new_tokens)
    # 데모 모델: 첫 번째 근거의 앞부분을 그대로 돌려준다 (파이프라인 점검용)
    text = messages[-1]["content"]
    if "[검색 근거]" in text:
        context = text.split("[검색 근거]", 1)[1].split("[질문]", 1)[0].strip()
        first = context.split("\n\n")[0]
        return first[:300]
    return "근거가 제공되지 않아 답할 수 없습니다."


def make_messages(question, documents, system_prompt=PROMPT):
    if not documents:
        text = system_prompt + "\n외부 근거는 제공되지 않습니다. 기억하는 범위에서 답하고 불확실한 부분을 밝히세요."
    else:
        context = "\n\n".join((d["title"] + "\n" + d["content"]).strip() for d in documents)
        text = (system_prompt + "\n아래 근거만 사용하세요. 근거가 부족하면 그렇다고 밝히고, 사용한 근거의 출처를 인용하세요."
                + "\n\n[검색 근거]\n" + context)
    return [{"role": "user", "content": f"{text}\n\n[질문]\n{question}"}]


def rewrite_query(model_cfg, question):
    messages = [{"role": "user", "content":
                 "다음 질문을 문서 검색에 쓰기 좋은 한 줄 검색어로 바꾸세요. 핵심 용어를 빠뜨리지 말고, 검색어만 출력하세요.\n\n질문: " + question}]
    out = chat(model_cfg, messages, 64).strip().splitlines()
    return (out[0] if out else "") or question


# ---------------------------------------------------------------- 채점
def evidence_status(top_ids, evidence_sets):
    if not evidence_sets:
        return "unknown"
    top = set(top_ids)
    if any(set(s) <= top for s in evidence_sets):
        return "all"
    if top & set().union(*map(set, evidence_sets)):
        return "partial"
    return "none"


def token_f1(pred, gold):
    p, g = tokens(pred), tokens(gold)
    if not p or not g:
        return 0.0
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def rule_judge(item, answer):
    """규칙 채점. 인용형은 조·항 포함 여부, 그 외는 key_facts 전부 포함 여부, 둘 다 없으면 토큰 F1>=0.5."""
    na = _norm(answer)
    rubric = item.get("rubric") or {}
    if rubric.get("mode") == "citation" and rubric.get("required_citations"):
        ok = True
        for citation in rubric["required_citations"]:
            parts = re.findall(r"제\s*\d+\s*조(?:의\s*\d+)?|제\s*\d+\s*항", citation)
            ok = ok and all(_norm(p) in na for p in parts)
        return ok, "필수 조·항 인용 " + ("포함" if ok else "누락")
    if item.get("key_facts"):
        missing = [k for k in item["key_facts"] if _norm(k) not in na]
        return not missing, "핵심 사실 모두 포함" if not missing else "누락: " + ", ".join(missing)
    if item.get("answer"):
        f1 = token_f1(answer, item["answer"])
        return f1 >= 0.5, f"토큰 F1 {f1:.2f}"
    return False, "정답 정보 없음"


def llm_judge(judge_cfg, item, answer):
    criteria = "\n".join("- " + c for c in (item.get("rubric") or {}).get("criteria", []))
    prompt = (
        "당신은 RAG 답변 채점자입니다. 참고 정답과 비교해 모델 답변의 사실과 조건이 맞는지 판정하세요. "
        "표현이 달라도 의미가 같으면 정답입니다. 참고 정답에 없는 틀린 내용을 덧붙였거나 핵심이 빠지면 오답입니다.\n"
        + (f"채점 기준:\n{criteria}\n" if criteria else "")
        + f"\n[질문]\n{item['question']}\n\n[참고 정답]\n{item['answer']}\n"
        + (f"핵심 사실 힌트: {', '.join(item['key_facts'])}\n" if item.get("key_facts") else "")
        + f"\n[모델 답변]\n{answer}\n\n"
        + '다음 JSON 한 줄만 출력하세요: {"verdict": "정답" 또는 "오답", "reason": "한 문장"}')
    out = chat(judge_cfg, [{"role": "user", "content": prompt}], 128)
    match = re.search(r"\{.*\}", out, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    verdict = data.get("verdict") or ("오답" if "오답" in out else "정답" if "정답" in out else "오답")
    return verdict.strip() == "정답", data.get("reason", out[:120])
