"""本地 BGE 向量证据检索（可选依赖）。

索引由 ``scripts/build_vector_index.py`` 生成，默认使用
``BAAI/bge-small-zh-v1.5`` 的本地副本。模型不存在时调用方回退到
``hullkg.retrieval.Retriever``，不要求联网。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .data import load_triples

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "kg_triples_multi_agent.json"
INDEX_DIR = ROOT / "data" / "vector_index"
MODEL_DIR = ROOT / "models" / "bge-small-zh-v1.5"
DEFAULT_TOP_K = 5
DEFAULT_MIN_SCORE = 0.65


class VectorRetrievalUnavailable(RuntimeError):
    """缺少可选依赖、模型或索引，或本地资产校验失败。"""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validated_assets(data_file: Path, index_dir: Path, model_dir: Path):
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - depends on optional env
        raise VectorRetrievalUnavailable("缺少 numpy，无法使用向量检索") from exc

    manifest_path = index_dir / "manifest.json"
    if not manifest_path.exists():
        raise VectorRetrievalUnavailable(f"未找到向量索引清单：{manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise VectorRetrievalUnavailable("不支持的向量索引 schema_version")
    if _sha256_file(data_file) != manifest.get("source_triples_sha256"):
        raise VectorRetrievalUnavailable("三元组数据已变化，请重新生成向量索引")
    index_path = index_dir / manifest["index_file"]
    if not index_path.exists():
        raise VectorRetrievalUnavailable(f"未找到向量索引：{index_path}")
    if _sha256_file(index_path) != manifest.get("index_sha256"):
        raise VectorRetrievalUnavailable("向量索引文件哈希校验失败")
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise VectorRetrievalUnavailable(f"未找到本地向量模型：{model_dir}")
    if _sha256_file(config_path) != manifest.get("model_config_sha256"):
        raise VectorRetrievalUnavailable("当前向量模型与生成索引时不一致")

    vectors = np.load(index_path, allow_pickle=False)
    expected_shape = (int(manifest["count"]), int(manifest["dimension"]))
    if vectors.shape != expected_shape:
        raise VectorRetrievalUnavailable(f"向量维度异常：{vectors.shape} != {expected_shape}")
    if not np.isfinite(vectors).all():
        raise VectorRetrievalUnavailable("向量索引包含非有限数值")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
        raise VectorRetrievalUnavailable("向量未按约定进行 L2 归一化")
    texts_path = index_dir / "triple_texts.json"
    if texts_path.exists():
        texts = json.loads(texts_path.read_text(encoding="utf-8"))
        if len(texts) != expected_shape[0]:
            raise VectorRetrievalUnavailable("三元组文本映射数量与索引不一致")
    return manifest, vectors


class VectorRetriever:
    """三元组级向量召回，返回与关键词 ``Retriever.ask`` 兼容的证据结构。"""

    def __init__(
        self,
        triples: list[dict[str, Any]],
        vectors: Any,
        model: Any,
        *,
        threshold: float = DEFAULT_MIN_SCORE,
        model_name: str = "BAAI/bge-small-zh-v1.5",
    ) -> None:
        import numpy as np

        self.triples = triples
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.model = model
        self.threshold = float(threshold)
        self.model_name = model_name
        if self.vectors.ndim != 2 or len(self.vectors) != len(self.triples):
            raise ValueError("向量数量与三元组数量不一致")

    @classmethod
    def from_local_assets(
        cls,
        triples: list[dict[str, Any]] | None = None,
        *,
        data_file: Path = DATA_FILE,
        index_dir: Path = INDEX_DIR,
        model_dir: Path = MODEL_DIR,
        threshold: float = DEFAULT_MIN_SCORE,
    ) -> "VectorRetriever":
        manifest, vectors = _validated_assets(data_file, index_dir, model_dir)
        if triples is None:
            triples = load_triples(data_file)
        if len(triples) != int(manifest["count"]):
            raise VectorRetrievalUnavailable("当前三元组数量与向量索引不一致")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise VectorRetrievalUnavailable("缺少 sentence-transformers，无法加载向量模型") from exc
        try:
            model = SentenceTransformer(str(model_dir), device="cpu")
        except Exception as exc:  # pragma: no cover - depends on local model env
            raise VectorRetrievalUnavailable(f"加载本地向量模型失败：{type(exc).__name__}") from exc
        return cls(
            triples,
            vectors,
            model,
            threshold=threshold,
            model_name=str(manifest.get("model_name", "BAAI/bge-small-zh-v1.5")),
        )

    def _scores(self, question: str):
        import numpy as np

        query = self.model.encode(
            [question],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        query = np.asarray(query, dtype=np.float32)
        if query.ndim != 2 or query.shape[0] != 1 or query.shape[1] != self.vectors.shape[1]:
            raise ValueError("查询向量维度与索引不一致")
        return np.asarray(self.vectors @ query[0], dtype=np.float32)

    def ask(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        min_score: float | None = None,
        **_ignored: Any,
    ) -> dict[str, Any]:
        """Return top-k vector evidence, or abstain when top-1 is below threshold."""
        question = question.strip()
        threshold = self.threshold if min_score is None else float(min_score)
        top_k = max(1, min(int(top_k), len(self.triples)))
        meta = {
            "mode": "vector",
            "model": self.model_name,
            "top_k": top_k,
            "threshold": threshold,
            "top1_score": None,
            "abstained": True,
        }
        if not question:
            meta["reason"] = "empty_question"
            return {"question": question, "entities": [], "triples": [], "retrieval": meta}

        import numpy as np

        scores = self._scores(question)
        top1 = round(float(scores.max()), 6)
        meta["top1_score"] = top1
        # 阈值语义：top1 == threshold 时仍接收；低于阈值才拒答。
        if top1 < threshold:
            meta["reason"] = "below_threshold"
            return {"question": question, "entities": [], "triples": [], "retrieval": meta}

        order = np.argsort(-scores, kind="stable")[:top_k]
        evidence: list[dict[str, Any]] = []
        entity_scores: dict[str, float] = {}
        for rank, raw_index in enumerate(order, start=1):
            idx = int(raw_index)
            score = float(scores[idx])
            t = dict(self.triples[idx])
            t["retrieval_rank"] = rank
            t["retrieval_score"] = round(score, 6)
            evidence.append(t)
            for name in (t["head"], t["tail"]):
                entity_scores[name] = max(entity_scores.get(name, -1.0), score)
        entities = [
            {"name": name, "score": round(score, 6), "exact": False, "overlap": 0}
            for name, score in sorted(entity_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        meta["abstained"] = False
        return {"question": question, "entities": entities, "triples": evidence, "retrieval": meta}

    def retrieve_entities(self, question: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Compatibility helper: derive ranked entity candidates from vector evidence."""
        return self.ask(question, top_k=top_k, min_score=0.0)["entities"]


def try_load_vector_retriever(
    triples: list[dict[str, Any]] | None = None,
    **kwargs: Any,
) -> tuple[VectorRetriever | None, str | None]:
    """Load optional vector retriever; return (None, reason) instead of crashing."""
    try:
        return VectorRetriever.from_local_assets(triples, **kwargs), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
