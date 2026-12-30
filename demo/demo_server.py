"""知识图谱演示：证据检索，并在配置 MaaS Key 后可按需生成回答。

Run:  python demo\\demo_server.py
Open: http://127.0.0.1:18200

若本地 BGE 模型与向量索引可用则默认使用向量召回；否则自动回退关键词检索。
只有点击“AI 回答”才会调用华为云 MaaS 的 openPangu-2.1-Pro。
"""
from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hullkg.data import RELATION_LABELS, entity_degree, graph_stats, load_runtime_triples  # noqa: E402
from hullkg.llm import LLMError, try_load_maas_client  # noqa: E402
from hullkg.rag_answer import RAGAnswerer  # noqa: E402
from hullkg.retrieval import Retriever  # noqa: E402
from hullkg.vector_retrieval import try_load_vector_retriever  # noqa: E402

TRIPLES = load_runtime_triples()
VECTOR_RETRIEVER, VECTOR_FALLBACK_REASON = try_load_vector_retriever(TRIPLES)
RETRIEVER = VECTOR_RETRIEVER if VECTOR_RETRIEVER is not None else Retriever(TRIPLES)
RETRIEVAL_MODE = "vector" if VECTOR_RETRIEVER is not None else "keyword"
MAAS_CLIENT, MAAS_FALLBACK_REASON = try_load_maas_client()
ANSWER_ENABLED = VECTOR_RETRIEVER is not None and MAAS_CLIENT is not None
ANSWERER = RAGAnswerer(VECTOR_RETRIEVER, MAAS_CLIENT) if ANSWER_ENABLED else None
DEGREE = entity_degree(TRIPLES)
DEMO_DIR = ROOT / "demo"


def graph_payload() -> dict:
    stats = graph_stats(TRIPLES)
    return {
        "nodes": [{"id": e, "degree": DEGREE[e]} for e in stats["unique_entities"]],
        "edges": [
            {
                "source": t["head"],
                "target": t["tail"],
                "relation": t["relation"],
                "label": RELATION_LABELS.get(t["relation"], t["relation"]),
                "confidence": t.get("confidence"),
            }
            for t in TRIPLES
        ],
        "stats": {
            "triples": stats["triples"],
            "entities": stats["entities"],
            "relations": stats["relations"],
            "relation_counts": stats["relation_counts"],
            "retrieval_mode": RETRIEVAL_MODE,
            "retrieval_threshold": getattr(VECTOR_RETRIEVER, "threshold", None),
            "answer_enabled": ANSWER_ENABLED,
            "answer_model": MAAS_CLIENT.config.model if MAAS_CLIENT is not None else None,
        },
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "HullKG-Demo/1.0"

    def log_message(self, fmt, *args):  # keep terminal output concise
        print("[demo]", fmt % args)

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send(200, (DEMO_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif parsed.path == "/api/graph":
            self._send(200, json.dumps(graph_payload(), ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
        elif parsed.path == "/api/health":
            payload = {
                "status": "ok",
                "mode": f"offline-{RETRIEVAL_MODE}",
                "answer_enabled": ANSWER_ENABLED,
            }
            self._send(200, json.dumps(payload).encode("utf-8"), "application/json")
        elif parsed.path == "/api/ask":
            params = parse_qs(parsed.query)
            q = params.get("q", [""])[0].strip()
            answer_requested = params.get("answer", ["0"])[0] == "1"
            if not q:
                self._send(400, json.dumps({"error": "缺少 q 参数"}, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
                return
            if len(q) > 200:
                self._send(400, json.dumps({"error": "问题过长，最多 200 字符"}, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
                return
            if answer_requested:
                if not ANSWER_ENABLED or ANSWERER is None:
                    self._send(
                        503,
                        json.dumps(
                            {"error": "生成回答需要本地BGE向量检索和华为云 MaaS API Key。"},
                            ensure_ascii=False,
                        ).encode("utf-8"),
                        "application/json; charset=utf-8",
                    )
                    return
                try:
                    result = ANSWERER.answer(q, top_k=5)
                except LLMError as exc:
                    self._send(
                        502,
                        json.dumps(
                            {"error": f"模型调用失败：{exc}"}, ensure_ascii=False
                        ).encode("utf-8"),
                        "application/json; charset=utf-8",
                    )
                    return
            elif isinstance(RETRIEVER, Retriever):
                result = RETRIEVER.ask(q, top_k=5, max_triples=5)
            else:
                result = RETRIEVER.ask(q, top_k=5)
            self._send(200, json.dumps(result, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
        else:
            self._send(404, b'{"error":"not found"}', "application/json")


def main() -> None:
    parser = argparse.ArgumentParser(description="船体工艺知识图谱 · 检索与AI回答演示")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18200)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"KG-RAG explorer: http://{args.host}:{args.port}")
    print(f"Retrieval: {RETRIEVAL_MODE}; versioned evidence search")
    if VECTOR_RETRIEVER is None:
        print(f"Vector fallback: {VECTOR_FALLBACK_REASON}")
    else:
        print(f"Vector model: {VECTOR_RETRIEVER.model_name}; threshold={VECTOR_RETRIEVER.threshold:.2f}")
    if ANSWER_ENABLED:
        print(f"Generation: {MAAS_CLIENT.config.model} (on demand, grounded)")
    else:
        print(f"Generation unavailable: {MAAS_FALLBACK_REASON or VECTOR_FALLBACK_REASON or 'BGE unavailable'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping demo server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
