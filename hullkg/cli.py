"""命令行查看离线召回证据：python -m hullkg.cli "激光经纬仪有什么用途？" """
from __future__ import annotations

import argparse
import json

from .data import graph_stats, load_triples
from .prompting import readable_triple
from .retrieval import Retriever


def main() -> None:
    parser = argparse.ArgumentParser(description="船体工艺知识图谱 · 离线证据检索")
    parser.add_argument("question", nargs="?", help="用自然语言描述要查询的工艺实体")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON")
    parser.add_argument("--stats", action="store_true", help="仅显示数据集统计")
    args = parser.parse_args()
    triples = load_triples()
    if args.stats:
        print(json.dumps(graph_stats(triples), ensure_ascii=False, indent=2))
        return
    if not args.question:
        parser.error("需要问题，或使用 --stats")
    result = Retriever(triples).ask(args.question)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    print("命中的图谱实体：")
    for e in result["entities"]:
        print(f"  - {e['name']}  score={e['score']:.4f}")
    print("\n可追溯的三元组证据：")
    if not result["triples"]:
        print("  未找到相关知识。")
    for i, t in enumerate(result["triples"], 1):
        print(f"  [{i}] {readable_triple(t)}  confidence={t['confidence']}")
    print("\n注：离线模式只检索证据，不生成自然语言答案。")


if __name__ == "__main__":
    main()
