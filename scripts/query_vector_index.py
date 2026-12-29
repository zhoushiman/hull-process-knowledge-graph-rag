from pathlib import Path
import hashlib
import json

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "kg_triples_multi_agent.json"
INDEX_DIR = ROOT / "data" / "vector_index"
MODEL_DIR = ROOT / "models" / "bge-small-zh-v1.5"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_index():
    manifest = json.loads((INDEX_DIR / "manifest.json").read_text(encoding="utf-8"))
    index_path = INDEX_DIR / manifest["index_file"]

    # 防止数据或索引更新后仍使用旧向量
    if sha256_file(DATA_FILE) != manifest["source_triples_sha256"]:
        raise RuntimeError("三元组数据已变化，请重新生成向量索引")
    if sha256_file(index_path) != manifest["index_sha256"]:
        raise RuntimeError("向量索引文件校验失败")
    if sha256_file(MODEL_DIR / "config.json") != manifest["model_config_sha256"]:
        raise RuntimeError("当前模型与生成索引时的模型不一致")

    vectors = np.load(index_path)
    triples = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    if vectors.shape != (manifest["count"], manifest["dimension"]):
        raise RuntimeError("索引维度与清单不一致")
    return vectors, triples


def vector_search(model, vectors, triples, question, top_k=5):
    # 查询向量必须与文档向量采用相同归一化方式
    query_vector = model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0]
    scores = vectors @ query_vector
    order = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i]), triples[i]) for i in order]


def main():
    vectors, triples = load_index()
    model = SentenceTransformer(str(MODEL_DIR), device="cpu")

    questions = [
        "激光经纬仪有什么用途？",
        "哪些光学仪器用于校准船台基准线？",
        "哪些部件需要用到松紧螺丝？",
        "火星土壤的pH值是多少？",
    ]

    for question in questions:
        print("\n问题：" + question)
        for rank, (idx, score, t) in enumerate(
            vector_search(model, vectors, triples, question), start=1
        ):
            print(f"{rank}. {score:.4f} | [{idx}] {t['head']} {t['relation']} {t['tail']}")


if __name__ == "__main__":
    main()