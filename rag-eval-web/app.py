"""RAG 파이프라인 평가 웹 프로그램 (프로토타입).

실행:  python app.py   ->  브라우저에서 http://localhost:8000
같은 Wi-Fi의 아이폰에서는 http://<이 PC의 IP>:8000
"""
import json
import socket
import threading
import time
import traceback
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse

import rag_core as rc

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
app = FastAPI(title="RAG 평가 프로토타입")

STATE = {"corpus": None, "corpus_files": [], "eval": None, "eval_file": None}
INDEX_CACHE = {}
JOB = {"id": 0, "status": "idle", "message": "", "done": 0, "total": 0, "result": None,
       "error": None, "cancel": False, "kind": None, "started": None}
LOCK = threading.Lock()


# ---------------------------------------------------------------- 데이터 업로드
@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/state")
def state():
    corpus, ev = STATE["corpus"], STATE["eval"]
    return {
        "corpus": None if corpus is None else {"files": STATE["corpus_files"], "n": len(corpus),
                                               "sample": corpus[:3]},
        "eval": None if ev is None else {
            "file": STATE["eval_file"], "n": len(ev),
            "with_evidence": sum(1 for x in ev if x["evidence_sets"]),
            "with_answer": sum(1 for x in ev if x["answer"]),
            "missing_ids": sorted({m for x in ev for m in x["missing_ids"]})[:20],
            "sample": ev[:2]},
        "job": job_view(include_result=False),
    }


@app.post("/api/corpus")
def upload_corpus(body: dict):
    try:
        chunks = rc.load_corpus(body["files"])
    except Exception as error:
        raise HTTPException(400, f"원본 데이터를 읽지 못했습니다: {error}")
    STATE["corpus"] = chunks
    STATE["corpus_files"] = [f["filename"] for f in body["files"]]
    if STATE["eval"] is not None:  # 근거 ID 확인을 위해 평가 데이터 다시 연결
        STATE["eval"] = None
        STATE["eval_file"] = None
    return state()


@app.post("/api/eval")
def upload_eval(body: dict):
    if STATE["corpus"] is None:
        raise HTTPException(400, "원본 데이터를 먼저 올려 주세요.")
    try:
        STATE["eval"] = rc.load_eval(body["filename"], body["text"], STATE["corpus"])
        STATE["eval_file"] = body["filename"]
    except Exception as error:
        raise HTTPException(400, f"평가 데이터를 읽지 못했습니다: {error}")
    return state()


SAMPLES = {"corpus": "corpus.jsonl", "dev": "eval_dev_49.jsonl", "full": "eval_full_527.jsonl"}


@app.post("/api/sample")
def load_sample(body: dict):
    """data 폴더의 예시 데이터(방송심의 규정 코퍼스 + 평가 세트)를 불러온다."""
    folder = ROOT / "data"
    corpus = folder / SAMPLES["corpus"]
    if not corpus.exists():
        raise HTTPException(404, "예시 데이터가 없습니다. 이 저장소에는 데이터를 넣지 않았습니다. "
                                 "data 폴더에 corpus.jsonl(과 eval_dev_49.jsonl)을 넣거나, 3번 칸에서 원본 데이터를 직접 올려 주세요.")
    upload_corpus({"files": [{"filename": corpus.name, "text": corpus.read_text(encoding="utf-8")}]})
    which = body.get("eval")
    if which in ("dev", "full"):
        path = folder / SAMPLES[which]
        if path.exists():  # 평가 데이터가 없으면 원본 데이터만 불러와 프롬프트 모드로 쓴다
            upload_eval({"filename": path.name, "text": path.read_text(encoding="utf-8")})
    return state()


@app.delete("/api/eval")
def clear_eval():
    STATE["eval"], STATE["eval_file"] = None, None
    return state()


# ---------------------------------------------------------------- 작업 관리
def job_view(include_result=True):
    view = {k: JOB[k] for k in ("id", "status", "message", "done", "total", "error", "kind")}
    view["elapsed"] = round(time.time() - JOB["started"], 1) if JOB["started"] else 0
    if include_result:
        view["result"] = JOB["result"]
    return view


def start_job(kind, target, body):
    with LOCK:
        if JOB["status"] == "running":
            raise HTTPException(409, "이미 실행 중인 작업이 있습니다.")
        JOB.update(id=JOB["id"] + 1, status="running", message="준비 중", done=0, total=0, result=None,
                   error=None, cancel=False, kind=kind, started=time.time())

    def run():
        try:
            JOB["result"] = target(body)
            JOB["status"] = "cancelled" if JOB["cancel"] else "done"
            JOB["message"] = "중단됨 (중단 전까지의 결과)" if JOB["cancel"] else "완료"
        except Exception as error:
            traceback.print_exc()
            JOB["status"], JOB["error"] = "error", str(error)

    threading.Thread(target=run, daemon=True).start()
    return job_view(include_result=False)


@app.get("/api/job")
def job():
    return job_view()


@app.post("/api/job/cancel")
def cancel():
    JOB["cancel"] = True
    return job_view(include_result=False)


def get_index(embed_cfg):
    if STATE["corpus"] is None:
        raise ValueError("원본 데이터를 먼저 올려 주세요.")
    key = rc.corpus_key(STATE["corpus"], embed_cfg)
    if key not in INDEX_CACHE:
        JOB["message"] = f"임베딩 계산 중 (청크 {len(STATE['corpus']):,}개)…"
        INDEX_CACHE.clear()
        INDEX_CACHE[key] = rc.Index(STATE["corpus"], embed_cfg, ROOT / "cache" / f"emb_{key[:20]}.npy")
    return INDEX_CACHE[key]


def pick_models(body, names):
    by_name = {m["name"]: m for m in body.get("models", [])}
    missing = [n for n in names if n not in by_name]
    if missing:
        raise ValueError("등록되지 않은 모델: " + ", ".join(missing))
    return [by_name[n] for n in names]


def chunk_view(chunk, score=None, gold=False):
    out = {"id": chunk["id"], "title": chunk["title"], "content": chunk["content"][:600], "gold": gold}
    if score is not None:
        out["score"] = round(score, 4)
    return out


# ---------------------------------------------------------------- 프롬프트 모드
def run_ask(body):
    question = body["question"].strip()
    methods = body.get("methods") or ["dense"]
    k = int(body.get("top_k", 3))
    models = pick_models(body, body.get("gen_models", []))
    index = get_index(body["embedding"])
    query = question
    if body.get("rewrite_model"):
        JOB["message"] = "검색어 재작성 중"
        query = rc.rewrite_query(pick_models(body, [body["rewrite_model"]])[0], question)
    JOB["total"] = len(methods) * len(models) + 1
    JOB["message"] = "검색 중"
    ranking = index.search_many([query], methods)[0]
    JOB["done"] = 1
    retrieval = {}
    answers = []
    done_cache = {}  # 검색 방식이 달라도 찾은 근거가 같으면 답변을 다시 만들지 않는다
    for method in methods:
        top = ranking[method][:k]
        docs = [index.chunks[i] for i, _ in top]
        retrieval[method] = [chunk_view(index.chunks[i], s) for i, s in top]
        for model in models:
            if JOB["cancel"]:
                break
            JOB["message"] = f"{model['name']} · {rc.METHOD_LABELS[method]} 답변 생성 중"
            t0 = time.time()
            reuse_key = (model["name"], tuple(c["id"] for c in docs))
            if reuse_key in done_cache:
                text = done_cache[reuse_key]
            else:
                try:
                    text = rc.chat(model, rc.make_messages(question, docs, body.get("prompt") or rc.PROMPT))
                except Exception as error:
                    text = f"[오류] {error}"
                done_cache[reuse_key] = text
            answers.append({"model": model["name"], "method": method, "answer": text,
                            "latency": round(time.time() - t0, 2)})
            JOB["done"] += 1
    return {"mode": "ask", "question": question, "query": query, "top_k": k,
            "retrieval": retrieval, "answers": answers}


@app.post("/api/ask")
def ask(body: dict):
    if not body.get("question", "").strip():
        raise HTTPException(400, "질문을 입력해 주세요.")
    return start_job("ask", run_ask, body)


# ---------------------------------------------------------------- 평가 모드
def run_eval(body):
    items = STATE["eval"]
    if not items:
        raise ValueError("평가 데이터가 없습니다. 평가 데이터를 올리거나 '프롬프트로 바로 검색'을 쓰세요.")
    limit = int(body.get("limit") or 0)
    if limit:
        items = items[:limit]
    methods = body.get("methods") or ["dense"]
    extra = [c for c in body.get("extra_conditions", []) if c in ("closed_book", "oracle")]
    k = int(body.get("top_k", 3))
    models = pick_models(body, body.get("gen_models", []))
    judge_mode = body.get("judge", "rule")
    judge_cfg = pick_models(body, [body["judge_model"]])[0] if judge_mode == "llm" else None
    rewrite_cfg = pick_models(body, [body["rewrite_model"]])[0] if body.get("rewrite_model") else None
    prompt = body.get("prompt") or rc.PROMPT
    index = get_index(body["embedding"])
    id_to_idx = {c["id"]: i for i, c in enumerate(index.chunks)}
    conditions = methods + extra
    JOB["total"] = len(items) + len(items) * len(conditions) * len(models)

    # 1) 검색
    queries = []
    for n, item in enumerate(items, 1):
        if rewrite_cfg:
            JOB["message"] = f"검색어 재작성 {n}/{len(items)}"
            queries.append(rc.rewrite_query(rewrite_cfg, item["question"]))
        else:
            queries.append(item["question"])
    JOB["message"] = "검색 중"
    rankings = index.search_many(queries, methods)
    rows = []
    for item, query, ranking in zip(items, queries, rankings):
        gold_ids = {cid for s in item["evidence_sets"] for cid in s}
        row = {"qid": item["qid"], "question": item["question"], "query": query, "answer": item["answer"],
               "key_facts": item["key_facts"], "gold_ids": sorted(gold_ids), "retrieval": {}, "gen": []}
        for method in methods:
            order = [index.chunks[i]["id"] for i, _ in ranking[method]]
            top = order[:k]
            positions = {cid: r for r, cid in enumerate(order, 1)}
            first = min((positions.get(cid, 10 ** 9) for cid in gold_ids), default=10 ** 9)
            row["retrieval"][method] = {
                "status": rc.evidence_status(top, item["evidence_sets"]),
                "top": [chunk_view(index.chunks[i], s, index.chunks[i]["id"] in gold_ids)
                        for i, s in ranking[method][:k]],
                "first_gold_rank": first if first < 10 ** 9 else None,
            }
        if "oracle" in extra:
            best = min(item["evidence_sets"], key=len) if item["evidence_sets"] else []
            row["retrieval"]["oracle"] = {"status": "all" if best else "unknown",
                                          "top": [chunk_view(index.chunks[id_to_idx[c]], None, True)
                                                  for c in best if c in id_to_idx]}
        if "closed_book" in extra:
            row["retrieval"]["closed_book"] = {"status": "none" if gold_ids else "unknown", "top": []}
        rows.append(row)
        JOB["done"] += 1

    # 2) 생성 + 채점
    for row, item in zip(rows, items):
        for condition in conditions:
            ids = [d["id"] for d in row["retrieval"][condition]["top"]]
            docs = [index.chunks[id_to_idx[c]] for c in ids]
            messages = rc.make_messages(item["question"], docs, prompt)
            for model in models:
                if JOB["cancel"]:
                    return summarize(rows, methods, conditions, models, k, body, partial=True)
                JOB["message"] = f"{item['qid']} · {model['name']} · {rc.METHOD_LABELS[condition]}"
                t0 = time.time()
                error = None
                try:
                    answer = rc.chat(model, messages)
                except Exception as exc:
                    answer, error = "", str(exc)
                latency = time.time() - t0
                if error:
                    correct, reason = False, "생성 오류: " + error[:200]
                elif judge_cfg:
                    try:
                        correct, reason = rc.llm_judge(judge_cfg, item, answer)
                    except Exception as exc:
                        correct, reason = rc.rule_judge(item, answer)
                        reason = f"LLM 채점 실패로 규칙 채점: {reason} ({exc})"[:300]
                else:
                    correct, reason = rc.rule_judge(item, answer)
                row["gen"].append({"model": model["name"], "condition": condition, "answer": answer,
                                   "correct": correct, "reason": reason, "error": bool(error),
                                   "latency": round(latency, 2),
                                   "evidence": row["retrieval"][condition]["status"]})
                JOB["done"] += 1
    return summarize(rows, methods, conditions, models, k, body)


def summarize(rows, methods, conditions, models, k, body, partial=False):
    retrieval = []
    for method in methods:
        counts = {"all": 0, "partial": 0, "none": 0, "unknown": 0}
        rr = []
        for row in rows:
            r = row["retrieval"][method]
            counts[r["status"]] += 1
            if r["status"] != "unknown":
                rr.append(1 / r["first_gold_rank"] if r["first_gold_rank"] else 0)
        retrieval.append({"method": method, "label": rc.METHOD_LABELS[method], **counts,
                          "mrr": round(sum(rr) / len(rr), 4) if rr else None})
    answers = []
    for model in models:
        for condition in conditions:
            gens = [g for row in rows for g in row["gen"] if g["model"] == model["name"] and g["condition"] == condition]
            if not gens:
                continue
            by = {s: [g for g in gens if g["evidence"] == s] for s in ("all", "partial", "none")}
            wrong = [g for g in gens if not g["correct"]]
            answers.append({
                "model": model["name"], "condition": condition, "label": rc.METHOD_LABELS[condition],
                "n": len(gens), "correct": sum(g["correct"] for g in gens),
                "accuracy": sum(g["correct"] for g in gens) / len(gens),
                "errors": sum(g["error"] for g in gens),
                "by_evidence": {s: {"n": len(v), "correct": sum(g["correct"] for g in v)} for s, v in by.items()},
                # 오답이 어디서 시작됐는지: 근거를 다 찾았는데 틀림 = 답변 단계, 근거가 부족했고 틀림 = 검색 단계
                "wrong_answer_stage": sum(1 for g in wrong if g["evidence"] == "all"),
                "wrong_retrieval_stage": sum(1 for g in wrong if g["evidence"] in ("partial", "none")),
                "wrong_unknown": sum(1 for g in wrong if g["evidence"] == "unknown"),
                "mean_latency": round(sum(g["latency"] for g in gens) / len(gens), 2),
            })
    result = {"mode": "eval", "partial": partial, "top_k": k, "n": len(rows),
              "eval_file": STATE["eval_file"], "corpus_files": STATE["corpus_files"],
              "embedding": {k2: v for k2, v in body["embedding"].items() if k2 != "api_key"},
              "judge": body.get("judge", "rule"), "judge_model": body.get("judge_model"),
              "rewrite_model": body.get("rewrite_model"),
              "methods": methods, "conditions": conditions,
              "method_labels": rc.METHOD_LABELS, "models": [m["name"] for m in models],
              "retrieval": retrieval, "answers": answers, "rows": rows,
              "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"eval_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    result["saved_to"] = str(path)
    return result


@app.post("/api/run")
def run(body: dict):
    if not STATE["eval"]:
        raise HTTPException(400, "평가 데이터가 없습니다. 평가 데이터를 올리거나 '프롬프트로 바로 검색'을 쓰세요.")
    if not body.get("gen_models"):
        raise HTTPException(400, "답변을 생성할 언어 모델을 하나 이상 고르세요.")
    return start_job("eval", run_eval, body)


@app.get("/api/result.json")
def download():
    if not JOB["result"]:
        raise HTTPException(404, "결과가 없습니다.")
    return JSONResponse(JOB["result"], headers={"Content-Disposition": "attachment; filename=rag_result.json"})


def local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


if __name__ == "__main__":
    print("\n  RAG 평가 프로토타입")
    print("  이 PC:      http://localhost:8000")
    print(f"  아이폰(같은 Wi-Fi): http://{local_ip()}:8000\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
