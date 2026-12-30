"""Run the role-based multi-agent extraction workflow against Huawei MaaS.

Setup:
    copy .env.example .env
    # put MAAS_API_KEY in .env; .env is ignored by Git

Run:
    python scripts/run_multi_agent.py --check-config
    python scripts/run_multi_agent.py --input sample.txt --question "激光经纬仪有什么用途？"
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hullkg.agents import MultiAgentPipeline, split_text  # noqa: E402
from hullkg.llm import LLMConfigurationError, LLMConfig, LLMError, MaaSChatClient  # noqa: E402


def _run_id() -> str:
    return datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:6]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="华为云 MaaS openPangu 多角色 Agent：抽取 → 校验回传 → 合并 → 问答"
    )
    parser.add_argument("--input", help="教材文本文件路径；'-' 表示标准输入")
    parser.add_argument("--question", help="可选：对抽取结果提问，由 Query Agent 生成有证据的回答")
    parser.add_argument(
        "--output",
        default=str(ROOT / "docs" / "_local" / "agent_result.json"),
        help="结果 JSON 保存位置（默认 docs/_local/agent_result.json，已被 gitignore）",
    )
    parser.add_argument(
        "--trace",
        help="协作日志 JSONL 保存位置（默认 docs/_local/agent_traces/<run_id>.jsonl）",
    )
    parser.add_argument("--max-retries", type=int, default=2, help="校验失败后的最多重试次数")
    parser.add_argument("--max-tokens", type=int, default=2048, help="抽取响应最大输出 tokens")
    parser.add_argument("--temperature", type=float, default=0.2, help="抽取温度")
    parser.add_argument("--query-max-tokens", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-evidence", type=int, default=10)
    parser.add_argument("--chunk-chars", type=int, default=8000)
    parser.add_argument("--model", help="覆盖 MAAS_MODEL，默认使用 .env/环境变量")
    parser.add_argument("--check-config", action="store_true", help="只检查配置，不调用模型")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.max_retries < 0:
        parser.error("--max-retries 不能小于 0")
    for name in ("max_tokens", "query_max_tokens", "top_k", "max_evidence", "chunk_chars"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} 必须大于 0")
    if not 0 <= args.temperature <= 2:
        parser.error("--temperature 必须在 0 到 2 之间")
    try:
        config = LLMConfig.from_env(require_key=not args.check_config)
    except LLMConfigurationError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2
    if args.model:
        config = replace(config, model=args.model)
    if args.check_config:
        print("华为云 MaaS 配置检查")
        print(f"  API Key：{'已配置' if config.api_key else '未配置'}")
        print(f"  Base URL：{config.base_url}")
        print(f"  Model：{config.model}")
        print(f"  Thinking：{'开启' if config.enable_thinking else '关闭（抽取任务默认）'}")
        return 0 if config.api_key else 1
    if not args.input:
        print("缺少 --input；使用 --check-config 可单独检查配置。", file=sys.stderr)
        return 2

    if args.input == "-":
        text = sys.stdin.read()
    else:
        input_path = Path(args.input)
        if not input_path.is_file():
            print(f"找不到输入文件：{input_path}", file=sys.stderr)
            return 2
        text = input_path.read_text(encoding="utf-8-sig")
    if not split_text(text, args.chunk_chars):
        print("输入文本为空。", file=sys.stderr)
        return 2

    run_id = _run_id()
    trace_path = Path(args.trace) if args.trace else (
        ROOT / "docs" / "_local" / "agent_traces" / f"{run_id}.jsonl"
    )
    client = MaaSChatClient(config)
    pipeline = MultiAgentPipeline(
        client,
        trace_path=trace_path,
        max_retries=args.max_retries,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        query_max_tokens=args.query_max_tokens,
        top_k=args.top_k,
        max_evidence=args.max_evidence,
        chunk_chars=args.chunk_chars,
        run_id=run_id,
    )
    try:
        result = pipeline.run(text, question=args.question)
    except LLMError as exc:
        print(f"模型调用失败：{exc}", file=sys.stderr)
        print(f"协作日志：{trace_path}", file=sys.stderr)
        return 3
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result["model"] = config.model
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    stats = result["stats"]
    print(f"运行完成：{run_id}")
    print(f"  模型：{config.model}")
    print(f"  文本块：{stats['chunks']}")
    print(f"  抽取调用：{stats['extractor_calls']} 次；校验重试：{stats['retries']} 次")
    print(f"  通过校验候选：{stats['valid_candidates']}；合并后：{stats['merged_triples']}")
    print(f"  未解决文本块：{stats['unresolved_chunks']}")
    if args.question:
        print(f"  回答：{result['answer']}")
        print(f"  引用证据：{len(result['evidence'])} 条")
    print(f"  结果：{output_path}")
    print(f"  协作日志：{trace_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
