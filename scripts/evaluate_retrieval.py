from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hullkg.retrieval import Retriever

DATA_FILE = ROOT / "data" / "kg_triples_reviewed.json"
EVAL_FILE = ROOT / "data" / "retrieval_eval.json"
INDEX_DIR = ROOT / "data" / "vector_index"
MODEL_DIR = ROOT / "models" / "bge-small-zh-v1.5"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_resources():
    triples = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    cases = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    manifest = json.loads((INDEX_DIR / "manifest.json").read_text(encoding="utf-8"))

    if sha256_file(DATA_FILE) != manifest["source_triples_sha256"]:
        raise RuntimeError("三元组数据变化，请重建向量索引")
    if sha256_file(INDEX_DIR / manifest["index_file"]) != manifest["index_sha256"]:
        raise RuntimeError("向量索引文件校验失败")

    vectors = np.load(INDEX_DIR / manifest["index_file"])
    model = SentenceTransformer(str(MODEL_DIR), device="cpu")
    index_to_key = {
        i: (t["head"], t["relation"], t["tail"]) for i, t in enumerate(triples)
    }
    return triples, cases, vectors, model, index_to_key


def keyword_ranking(retriever, question, size, index_to_key):
    result = retriever.ask(question, top_k=5, max_triples=size)
    key_to_index = {v: k for k, v in index_to_key.items()}
    return [
        key_to_index[(t["head"], t["relation"], t["tail"])]
        for t in result["triples"]
    ]


def rrf_fuse(keyword_rank, vector_rank, k=60):
    scores = {}
    for rank, idx in enumerate(keyword_rank, start=1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    for rank, idx in enumerate(vector_rank, start=1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


def score_ranking(ranking, expected, k=5):
    if not expected:
        return None
    top = ranking[:k]
    hits = len(set(top) & set(expected))
    recall = hits / len(expected)
    first = next((r for r, i in enumerate(top, 1) if i in expected), None)
    return {
        "hit@1": float(bool(ranking) and ranking[0] in expected),
        f"recall@{k}": recall,
        f"mrr@{k}": 1.0 / first if first else 0.0,
    }


def mean_metrics(rows, name, subset):
    values = [r[name] for r in rows if r["type"] in subset and r[name] is not None]
    return {
        key: round(float(np.mean([v[key] for v in values])), 4)
        for key in ("hit@1", "recall@5", "mrr@5")
    }


def main():
    triples, cases, vectors, model, index_to_key = load_resources()
    id_to_pos = {t.get("triple_id"): i for i, t in enumerate(triples)}
    retriever = Retriever(triples)
    records = []

    for case in cases:
        q = case["question"]
        expected = [id_to_pos[i] for i in case["expected_ids"]]
        kw_rank = keyword_ranking(retriever, q, len(triples), index_to_key)

        qvec = model.encode(
            [q], normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        scores = vectors @ qvec
        vec_rank = np.argsort(-scores, kind="stable").tolist()
        hybrid_rank = rrf_fuse(kw_rank, vec_rank)

        records.append({
            "id": case["id"], "type": case["type"], "question": q,
            "expected": expected,
            "top1_vector_score": float(scores[vec_rank[0]]),
            "keyword": score_ranking(kw_rank, expected),
            "vector": score_ranking(vec_rank, expected),
            "hybrid": score_ranking(hybrid_rank, expected),
            "_kw_rank": kw_rank, "_vec_rank": vec_rank, "_hybrid_rank": hybrid_rank,
        })

    for method in ("keyword", "vector", "hybrid"):
        print(f"\n== {method} ==")
        for label, subset in (("精确问法", {"exact"}), ("同义改写", {"paraphrase"}), ("全部可答", {"exact", "paraphrase"})):
            print(label, mean_metrics(records, method, subset))

    ans = [r for r in records if r["type"] != "unanswerable"]
    unans = [r for r in records if r["type"] == "unanswerable"]
    print("\n== 无答案问题 / 拒答门槛 ==")
    print("keyword coverage=%.3f, false_trigger=%.3f" % (
        sum(bool(r["_kw_rank"]) for r in ans) / len(ans),
        sum(bool(r["_kw_rank"]) for r in unans) / len(unans),
    ))
    for tau in (0.50, 0.55, 0.60, 0.65):
        print("tau=%.2f coverage=%.3f false_trigger=%.3f" % (
            tau,
            sum(r["top1_vector_score"] >= tau for r in ans) / len(ans),
            sum(r["top1_vector_score"] >= tau for r in unans) / len(unans),
        ))

    # 保存明细，方便逐题检查失败原因
    out = ROOT / "data" / "retrieval_eval_results.json"
    out.write_text(json.dumps([
        {k: v for k, v in r.items() if not k.startswith("_")} for r in records
    ], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nsaved:", out)


if __name__ == "__main__":
    main()