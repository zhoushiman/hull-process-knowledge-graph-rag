from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "kg_triples_multi_agent.json"
MODEL_DIR = ROOT / "models" / "bge-small-zh-v1.5"
INDEX_DIR = ROOT / "data" / "vector_index"

REL_ZH = {
    "composes": "包含",
    "uses": "使用",
    "requires": "要求",
    "connects_to": "连接",
    "located_at": "位于",
    "performs": "执行",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    triples = json.loads(DATA_FILE.read_text(encoding="utf-8"))

    # 每条三元组对应一行文档：索引第 i 行 ↔ triples[i]
    docs = [
        f"{t['head']} {REL_ZH.get(t['relation'], t['relation'])} {t['tail']}。"
        for t in triples
    ]

    model = SentenceTransformer(str(MODEL_DIR), device="cpu")
    vectors = model.encode(
        docs,
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    vectors = np.asarray(vectors, dtype=np.float32)

    assert vectors.shape == (len(triples), 512), vectors.shape
    assert np.isfinite(vectors).all()

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    npy_path = INDEX_DIR / "triple_embeddings.npy"
    np.save(npy_path, vectors)

    (INDEX_DIR / "triple_texts.json").write_text(
        json.dumps(docs, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_name": "BAAI/bge-small-zh-v1.5",
        "model_config_sha256": sha256_file(MODEL_DIR / "config.json"),
        "source_triples_sha256": sha256_file(DATA_FILE),
        "count": len(triples),
        "dimension": int(vectors.shape[1]),
        "dtype": str(vectors.dtype),
        "normalized": True,
        "similarity": "cosine = dot product of normalized vectors",
        "index_file": npy_path.name,
        "index_sha256": sha256_file(npy_path),
    }
    (INDEX_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"rows={vectors.shape[0]}, dim={vectors.shape[1]}, dtype={vectors.dtype}")
    print(f"index: {npy_path} ({npy_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()