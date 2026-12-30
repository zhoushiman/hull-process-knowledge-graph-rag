"""命令行查看召回证据或基于证据生成回答。"""
from __future__ import annotations

import argparse
import json
import sys

from .data import graph_stats, load_runtime_triples
from .llm import LLMConfig, LLMConfigurationError, LLMError, MaaSChatClient
from .prompting import readable_triple
from .rag_answer import RAGAnswerer
from .retrieval import Retriever
from .vector_retrieval import (
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    VectorRetrievalUnavailable,
    VectorRetriever,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="船体工艺知识图谱 · 证据检索与生成式问答")
    parser.add_argument("question", nargs="?", help="用自然语言描述要查询的工艺实体")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON")
    parser.add_argument("--stats", action="store_true", help="仅显示数据集统计")
    parser.add_argument(
        "--answer",
        action="store_true",
        help="在向量证据通过阈值后，调用 openPangu-2.1-Pro 生成带引用的回答",
    )
    parser.add_argument(
        "--retriever",
        choices=("auto", "vector", "keyword"),
        default="auto",
        help="auto：向量可用时默认用向量，否则回退关键词；默认 auto",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="返回证据数量，默认 5")
    parser.add_argument(
        "--min-score",
        type=float,
        default=DEFAULT_MIN_SCORE,
        help="向量最高分低于该阈值时拒答，默认 0.67",
    )
    args = parser.parse_args()
    triples = load_runtime_triples()
    if args.stats:
        print(json.dumps(graph_stats(triples), ensure_ascii=False, indent=2))
        return
    if not args.question:
        parser.error("需要问题，或使用 --stats")
    mode = args.retriever
    if args.answer and mode == "keyword":
        parser.error("--answer 需要向量检索，不能与 --retriever keyword 同时使用")
    llm_client = None
    if args.answer:
        try:
            llm_client = MaaSChatClient(LLMConfig.from_env())
        except LLMConfigurationError as exc:
            parser.error(str(exc))
    if mode == "keyword":
        retriever = Retriever(triples)
        result = retriever.ask(args.question, top_k=args.top_k, max_triples=args.top_k)
    else:
        try:
            retriever = VectorRetriever.from_local_assets(triples, threshold=args.min_score)
            if args.answer:
                try:
                    result = RAGAnswerer(retriever, llm_client).answer(
                        args.question, top_k=args.top_k
                    )
                except LLMError as exc:
                    print(f"模型调用失败：{exc}", file=sys.stderr)
                    raise SystemExit(2)
            else:
                result = retriever.ask(args.question, top_k=args.top_k)
        except VectorRetrievalUnavailable as exc:
            if mode == "vector" or args.answer:
                parser.error(f"向量检索不可用：{exc}")
            print(f"向量检索不可用，已回退关键词检索：{exc}", file=sys.stderr)
            retriever = Retriever(triples)
            result = retriever.ask(args.question, top_k=args.top_k, max_triples=args.top_k)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    retrieval = result.get("retrieval") or {"mode": "keyword", "abstained": False}
    if retrieval["mode"] == "vector":
        print(
            f"检索方式：本地向量（{retrieval['model']}）"
            f"　Top-1={retrieval['top1_score']:.4f}　阈值={retrieval['threshold']:.2f}"
        )
    else:
        print("检索方式：关键词回退")
    if retrieval.get("abstained"):
        suffix = "，不调用模型生成回答" if args.answer else ""
        print(
            f"证据不足：最高相似度 {retrieval['top1_score']:.4f} "
            f"低于阈值 {retrieval['threshold']:.2f}，不返回证据{suffix}。"
        )
        return
    print("关联的图谱实体：")
    for e in result["entities"]:
        print(f"  - {e['name']}  score={e['score']:.4f}")
    print("\n可追溯的三元组证据：")
    if not result["triples"]:
        print("  未找到相关知识。")
    for i, t in enumerate(result["triples"], 1):
        detail = (
            f"vector_score={t['retrieval_score']:.4f}"
            if "retrieval_score" in t
            else f"confidence={t['confidence']}"
        )
        print(f"  [{i}] {readable_triple(t)}  {detail}")
    if args.answer:
        generation = result.get("generation", {})
        if generation.get("status") == "refused":
            print("\n模型判断现有证据不足以回答：")
            print(result.get("answer") or "")
            print("\n注：本次没有可作为结论的回答；如问题重要，请人工核对证据。")
        elif result.get("answer"):
            print(f"\n生成回答（{generation.get('model') or 'openPangu'}）：")
            print(result["answer"])
            invalid = generation.get("invalid_citations", [])
            if generation.get("citations_present") and not invalid:
                print("\n引用校验：通过，引用编号均对应上方证据。")
            elif invalid:
                print(f"\n引用校验：发现无效编号 {invalid}，请核对证据。")
            else:
                print("\n引用校验：回答未包含 [编号] 引用。")
            print("注：回答仅基于以上证据生成。")
        else:
            print("\n模型未返回有效回答。")
    else:
        print("\n注：离线模式只检索证据，不生成自然语言答案。")


if __name__ == "__main__":
    main()
