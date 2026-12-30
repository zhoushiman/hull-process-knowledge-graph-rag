"""Orchestrated multi-agent workflow for hull-process knowledge extraction.

Four role agents keep independent inbox/outbox state and exchange typed
messages:

* ExtractorAgent -> ValidatorAgent: candidate triples + raw text
* ValidatorAgent -> ExtractorAgent: validation issues (feedback loop)
* ValidatorAgent -> MergerAgent: accepted candidate triples
* MergerAgent -> orchestrator: merged triples
* QueryAgent -> orchestrator: grounded answer/evidence for a question

The workflow is deliberately narrow and observable. It is a role-based
multi-agent workflow, not an autonomous open-ended planner. Extraction and
answer generation use the injected chat model; validation and merging use
deterministic tools so every decision is reproducible.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from .llm import LLMResult
from .pipeline import (
    OBSERVED_RELATIONS,
    merge_across_chunks,
    normalize_candidates,
    normalize_entity_name,
    validate_triple,
)
from .prompting import build_rag_prompt
from .retrieval import Retriever

AGENT_RELATIONS = tuple(OBSERVED_RELATIONS)
RELATION_HINTS = {
    "composes": "组成/包含",
    "uses": "使用/借助",
    "requires": "要求/需要",
    "connects_to": "连接/关联",
    "located_at": "位于",
    "performs": "执行/实现",
}


class ChatModel(Protocol):
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> LLMResult: ...


class AgentProtocolError(RuntimeError):
    """An agent received a message outside its role contract."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class AgentMessage:
    run_id: str
    sender: str
    recipient: str
    kind: str
    content: str
    payload: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_utc_now)


@dataclass
class AgentState:
    run_id: str
    inbox: list[AgentMessage] = field(default_factory=list)
    outbox: list[AgentMessage] = field(default_factory=list)
    llm_calls: int = 0
    tokens: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def _trace_message_fields(message: AgentMessage) -> dict[str, Any]:
    """Small message summary for the collaboration log (no raw textbook text)."""
    payload = message.payload
    fields: dict[str, Any] = {
        "sender": message.sender,
        "recipient": message.recipient,
        "kind": message.kind,
        "summary": message.content,
    }
    for key in ("chunk_id", "attempt"):
        if key in payload:
            fields[key] = payload[key]
    for key, count_key in (
        ("candidates", "candidate_count"),
        ("triples", "triple_count"),
        ("issues", "issue_count"),
    ):
        if isinstance(payload.get(key), list):
            fields[count_key] = len(payload[key])
    return fields


class TraceRecorder:
    """Append-only JSONL collaboration trace, with an in-memory copy for tests."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self.events: list[dict[str, Any]] = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, event: str, **fields: Any) -> dict[str, Any]:
        entry = {"ts": _utc_now(), "event": event, **fields}
        self.events.append(entry)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def count(self, event: str) -> int:
        return sum(item["event"] == event for item in self.events)


class BaseAgent:
    role = "agent"
    allowed_senders: frozenset[str] = frozenset()

    def __init__(self, run_id: str, trace: TraceRecorder, client: ChatModel | None = None) -> None:
        self.state = AgentState(run_id=run_id)
        self.trace = trace
        self.client = client

    def receive(self, message: AgentMessage) -> None:
        if message.recipient != self.role:
            raise AgentProtocolError(
                f"{self.role} 收到发给 {message.recipient} 的消息 {message.kind}"
            )
        if message.run_id != self.state.run_id:
            raise AgentProtocolError(
                f"{self.role} 收到其他运行 {message.run_id} 的消息"
            )
        if self.allowed_senders and message.sender not in self.allowed_senders:
            raise AgentProtocolError(
                f"{self.role} 收到未授权发送者 {message.sender} 的消息 {message.kind}"
            )
        self.state.inbox.append(message)

    def _emit(
        self,
        recipient: str,
        kind: str,
        content: str,
        payload: dict[str, Any] | None = None,
    ) -> AgentMessage:
        message = AgentMessage(
            run_id=self.state.run_id,
            sender=self.role,
            recipient=recipient,
            kind=kind,
            content=content,
            payload={} if payload is None else payload,
        )
        self.state.outbox.append(message)
        self.trace.record(
            "message",
            run_id=self.state.run_id,
            **_trace_message_fields(message),
        )
        return message

    def _chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> LLMResult:
        if self.client is None:
            raise AgentProtocolError(f"{self.role} 未配置模型客户端")
        result = self.client.chat(messages, max_tokens=max_tokens, temperature=temperature)
        self.state.llm_calls += 1
        for key, value in result.usage.items():
            self.state.tokens[key] = self.state.tokens.get(key, 0) + int(value)
        self.trace.record(
            "llm_call",
            run_id=self.state.run_id,
            agent=self.role,
            model=result.model,
            latency_ms=result.latency_ms,
            usage=result.usage,
            max_tokens=max_tokens,
            temperature=temperature,
            finish_reason=result.finish_reason,
        )
        return result

    def _next_message(self, expected_kinds: set[str]) -> AgentMessage:
        cursor = int(self.state.metadata.get("inbox_cursor", 0))
        if cursor >= len(self.state.inbox):
            raise AgentProtocolError(f"{self.role} 尚未收到任务消息")
        message = self.state.inbox[cursor]
        if message.kind not in expected_kinds:
            raise AgentProtocolError(
                f"{self.role} 不能处理消息 {message.kind}，期望 {sorted(expected_kinds)}"
            )
        self.state.metadata["inbox_cursor"] = cursor + 1
        return message

    def act(self) -> AgentMessage | list[AgentMessage] | None:
        raise NotImplementedError


def extraction_instructions() -> str:
    relations = "\n".join(
        f"- {name}: {RELATION_HINTS[name]}" for name in AGENT_RELATIONS
    )
    return f"""你是船体总装工艺知识抽取 Agent。
从给定教材片段中抽取原文明确陈述的知识三元组。

只能使用以下六类关系：
{relations}

约束：
1. 每条三元组包含 head、relation、tail、confidence 四个字段。
2. confidence 取 0 到 1；只在原文直接支持时给出高置信度。
3. 实体尽量使用原文原词；不要补写原文没有的工序、工具或因果关系。
4. 只输出JSON数组，不要Markdown、解释或推理过程；没有明确事实时输出 []。

关系判定：
- composes：整体由部分构成、包含子类；设备配备、工具使用不要写成 composes。
- uses：工艺、方法或场所使用、配备、采用某设备、工具、材料或方法；如“船台 uses 大型吊车”“艏总段合拢 uses 松紧螺丝”。
- requires：必须满足的条件、精度、材料或前置工作。
- connects_to：两个结构或部件直接连接；工具通过 uses 关联到工序，不要把工具写成 connects_to 的主语。
- located_at：空间位置；距离、尺寸和间距不要写成 located_at。
- performs：工艺或方法执行某动作、实现某结果；施动者是工艺或方法，不是工具。
"""


def extraction_messages(text: str, feedback: dict[str, Any] | None = None) -> list[dict[str, str]]:
    user = f"""教材原文：
<<<
{text}
>>>

请输出三元组 JSON 数组。"""
    if feedback:
        user += f"""

上一轮结果没有通过校验，校验 Agent 的反馈如下：
{json.dumps(feedback, ensure_ascii=False)}

请逐项修正这些问题，再输出完整的 JSON 数组。不要解释修订过程。"""
    return [
        {"role": "system", "content": extraction_instructions()},
        {"role": "user", "content": user},
    ]


def parse_candidate_response(response: str) -> tuple[list[dict[str, Any]], str]:
    """Parse a model response and return (candidates, parse_error).

    The parser still tolerates Markdown fences and surrounding prose, but it
    uses ``json.JSONDecoder`` instead of guessing from a literal ``[]``.
    """
    if not isinstance(response, str):
        return [], "模型响应不是字符串"
    source = response.strip()
    fenced = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", source, flags=re.S | re.I)
    if fenced:
        source = fenced.group(1)
    start = source.find("[")
    if start < 0:
        return [], "模型响应中未找到 JSON 数组"
    try:
        rows, _ = json.JSONDecoder().raw_decode(source[start:])
    except (ValueError, TypeError):
        return [], "模型响应中的 JSON 数组无法解析"
    if not isinstance(rows, list):
        return [], "模型响应顶层不是 JSON 数组"
    non_objects = [row for row in rows if not isinstance(row, dict)]
    candidates = normalize_candidates([row for row in rows if isinstance(row, dict)])
    if non_objects:
        return candidates, f"JSON 数组中有 {len(non_objects)} 个元素不是对象"
    return candidates, ""


class ExtractorAgent(BaseAgent):
    role = "extractor"
    allowed_senders = frozenset({"orchestrator", "validator"})

    def __init__(
        self,
        run_id: str,
        trace: TraceRecorder,
        client: ChatModel,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.2,
    ) -> None:
        super().__init__(run_id, trace, client)
        self.max_tokens = max_tokens
        self.temperature = temperature

    def act(self) -> AgentMessage:
        request = self._next_message({"extract_request", "validation_feedback"})
        payload = request.payload
        text = str(payload["text"])
        chunk_id = int(payload["chunk_id"])
        attempt = int(payload.get("attempt", 1))
        feedback = None
        if request.kind == "validation_feedback":
            feedback = {
                "issues": payload.get("issues", []),
                "previous_candidates": payload.get("previous_candidates", []),
            }
        response = self._chat(
            extraction_messages(text, feedback),
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        candidates, parse_error = parse_candidate_response(response.text)
        self.state.metadata["last_candidates"] = candidates
        self.state.metadata["last_parse_error"] = parse_error
        return self._emit(
            "validator",
            "candidates",
            f"第 {chunk_id} 个文本块，第 {attempt} 次抽取返回 {len(candidates)} 条候选",
            {
                "chunk_id": chunk_id,
                "attempt": attempt,
                "text": text,
                "candidates": candidates,
                "parse_error": parse_error,
            },
        )


class ValidatorAgent(BaseAgent):
    role = "validator"
    allowed_senders = frozenset({"extractor"})

    def __init__(
        self,
        run_id: str,
        trace: TraceRecorder,
        *,
        allowed_relations: set[str] | None = None,
    ) -> None:
        super().__init__((run_id), trace)
        self.allowed_relations = set(AGENT_RELATIONS if allowed_relations is None else allowed_relations)
        self.state.metadata.update({"accepted": 0, "rejected": 0, "batches": 0})

    def act(self) -> list[AgentMessage]:
        request = self._next_message({"candidates"})
        payload = request.payload
        chunk_id = int(payload["chunk_id"])
        attempt = int(payload.get("attempt", 1))
        candidates = payload.get("candidates", [])
        issues: list[dict[str, Any]] = []
        accepted: list[dict[str, Any]] = []
        if payload.get("parse_error"):
            issues.append({"index": None, "reason": payload["parse_error"]})
        for index, triple in enumerate(candidates):
            ok, reason = validate_triple(triple, self.allowed_relations)
            if ok:
                accepted.append(triple)
            else:
                issues.append({"index": index, "reason": reason, "triple": triple})

        self.state.metadata["accepted"] += len(accepted)
        self.state.metadata["rejected"] += len(issues)
        self.state.metadata["batches"] += 1
        self.trace.record(
            "validation",
            run_id=self.state.run_id,
            agent=self.role,
            chunk_id=chunk_id,
            attempt=attempt,
            accepted=len(accepted),
            rejected=len(issues),
            issues=issues,
        )

        messages: list[AgentMessage] = []
        if accepted:
            messages.append(
                self._emit(
                    "merger",
                    "validated_batch",
                    f"第 {chunk_id} 个文本块第 {attempt} 次校验通过 {len(accepted)} 条",
                    {
                        "chunk_id": chunk_id,
                        "attempt": attempt,
                        "triples": accepted,
                    },
                )
            )
        if issues:
            messages.append(
                self._emit(
                    "extractor",
                    "validation_feedback",
                    f"第 {chunk_id} 个文本块第 {attempt} 次校验退回 {len(issues)} 项",
                    {
                        "chunk_id": chunk_id,
                        "attempt": attempt + 1,
                        "next_attempt": attempt + 1,
                        "text": payload.get("text", ""),
                        "issues": issues,
                        "previous_candidates": candidates,
                    },
                )
            )
        return messages


class MergerAgent(BaseAgent):
    role = "merger"
    allowed_senders = frozenset({"orchestrator", "validator"})

    def __init__(self, run_id: str, trace: TraceRecorder) -> None:
        super().__init__(run_id, trace)
        self.state.metadata.update({"batches": 0, "rows": 0, "merged": []})

    def act(self) -> AgentMessage | None:
        request = self._next_message({"validated_batch", "finalize_request"})
        if request.kind == "validated_batch":
            rows = request.payload.get("triples", [])
            self.state.metadata["batches"] += 1
            self.state.metadata["rows"] += len(rows)
            self.state.metadata.setdefault("pending_rows", []).extend(rows)
            self.trace.record(
                "merge_received",
                run_id=self.state.run_id,
                agent=self.role,
                chunk_id=request.payload.get("chunk_id"),
                rows=len(rows),
                pending_rows=self.state.metadata["rows"],
            )
            return None

        raw_rows = self.state.metadata.get("pending_rows", [])
        merged = merge_across_chunks(raw_rows)
        self.state.metadata["merged"] = merged
        self.trace.record(
            "merge_completed",
            run_id=self.state.run_id,
            agent=self.role,
            batches=self.state.metadata["batches"],
            input_rows=len(raw_rows),
            merged_rows=len(merged),
        )
        return self._emit(
            "orchestrator",
            "merged_triples",
            f"合并 {self.state.metadata['batches']} 个批次，得到 {len(merged)} 条三元组",
            {"triples": merged},
        )


class QueryAgent(BaseAgent):
    role = "query"
    allowed_senders = frozenset({"orchestrator"})

    def __init__(
        self,
        run_id: str,
        trace: TraceRecorder,
        client: ChatModel,
        *,
        max_tokens: int = 512,
        top_k: int = 5,
        max_evidence: int = 10,
    ) -> None:
        super().__init__(run_id, trace, client)
        self.max_tokens = max_tokens
        self.top_k = top_k
        self.max_evidence = max_evidence

    def act(self) -> AgentMessage:
        request = self._next_message({"answer_request"})
        question = str(request.payload.get("question", "")).strip()
        triples = list(request.payload.get("triples", []))
        retriever = Retriever(triples)
        # The agent path works on freshly extracted triples without a prebuilt
        # BGE index. Keep its lexical guard stricter than the fallback demo:
        # require an exact entity hit or at least two matching character units.
        entities = retriever.retrieve_entities(question, top_k=max(self.top_k * 3, self.top_k))
        entities = [
            entity
            for entity in entities
            if entity.get("exact") or int(entity.get("overlap", 0)) >= 2
        ]
        evidence = retriever.related_triples(
            [entity["name"] for entity in entities], max_triples=self.max_evidence
        )
        if not question or not evidence:
            self.trace.record(
                "query_abstained",
                run_id=self.state.run_id,
                agent=self.role,
                question=question,
                evidence=0,
            )
            return self._emit(
                "orchestrator",
                "final_answer",
                "证据不足，未调用模型生成答案",
                {
                    "answer": "根据当前抽取的三元组，无法回答该问题。",
                    "evidence": [],
                    "entities": entities,
                    "abstained": True,
                },
            )
        response = self._chat(
            build_rag_prompt(question, evidence),
            max_tokens=self.max_tokens,
            temperature=0.0,
        )
        return self._emit(
            "orchestrator",
            "final_answer",
            f"基于 {len(evidence)} 条证据生成回答",
            {
                "answer": response.text.strip(),
                "evidence": evidence,
                "entities": entities,
                "abstained": False,
            },
        )


def split_text(text: str, max_chars: int = 8000) -> list[str]:
    """Split long source text on blank lines, then by length as a fallback."""
    if max_chars <= 0:
        raise ValueError("max_chars 必须大于 0")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []
    blocks = [block.strip() for block in re.split(r"\n\s*\n", normalized) if block.strip()]
    chunks: list[str] = []
    current = ""
    for block in blocks:
        if len(block) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(block[i : i + max_chars] for i in range(0, len(block), max_chars))
            continue
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current)
            current = block
    if current:
        chunks.append(current)
    return chunks


class MultiAgentPipeline:
    """Orchestrate Extractor -> Validator feedback loop -> Merger -> Query."""

    def __init__(
        self,
        chat_model: ChatModel,
        *,
        trace_path: str | Path | None = None,
        max_retries: int = 2,
        max_tokens: int = 2048,
        temperature: float = 0.2,
        query_max_tokens: int = 512,
        top_k: int = 5,
        max_evidence: int = 10,
        chunk_chars: int = 8000,
        run_id: str | None = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries 不能小于 0")
        self.chat_model = chat_model
        self.trace = TraceRecorder(trace_path)
        self.max_retries = max_retries
        self.chunk_chars = chunk_chars
        self.run_id = run_id or (
            datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:6]
        )
        self.extractor = ExtractorAgent(
            self.run_id,
            self.trace,
            chat_model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self.validator = ValidatorAgent(self.run_id, self.trace)
        self.merger = MergerAgent(self.run_id, self.trace)
        self.query = QueryAgent(
            self.run_id,
            self.trace,
            chat_model,
            max_tokens=query_max_tokens,
            top_k=top_k,
            max_evidence=max_evidence,
        )
        self.agents: dict[str, BaseAgent] = {
            "extractor": self.extractor,
            "validator": self.validator,
            "merger": self.merger,
            "query": self.query,
        }
        self.unresolved_issues: list[dict[str, Any]] = []
        self._started = False

    def _request(
        self,
        recipient: str,
        kind: str,
        content: str,
        payload: dict[str, Any],
    ) -> AgentMessage:
        message = AgentMessage(
            run_id=self.run_id,
            sender="orchestrator",
            recipient=recipient,
            kind=kind,
            content=content,
            payload=payload,
        )
        self.trace.record(
            "message",
            run_id=self.run_id,
            **_trace_message_fields(message),
        )
        return message

    def _deliver(self, message: AgentMessage) -> None:
        if message.recipient not in self.agents:
            raise AgentProtocolError(f"没有可接收 {message.recipient} 消息的 Agent")
        self.agents[message.recipient].receive(message)
        self.trace.record(
            "message_delivered",
            run_id=self.run_id,
            **_trace_message_fields(message),
        )

    def _run_chunk(self, chunk_id: int, text: str) -> None:
        attempt = 1
        committed_keys: set[tuple[str, str, str]] = set()
        request = self._request(
            "extractor",
            "extract_request",
            f"抽取第 {chunk_id} 个文本块",
            {"chunk_id": chunk_id, "text": text, "attempt": attempt},
        )
        self._deliver(request)
        max_attempts = 1 + self.max_retries
        while True:
            candidate_message = self.extractor.act()
            self._deliver(candidate_message)
            feedback: AgentMessage | None = None
            for response in self.validator.act():
                if response.kind == "validated_batch":
                    # On a partial retry the model is asked to output a full JSON
                    # array again, so triples accepted on an earlier attempt can
                    # come back. Forward only newly accepted triples to Merger.
                    fresh: list[dict[str, Any]] = []
                    for triple_row in response.payload.get("triples", []):
                        key = (
                            normalize_entity_name(triple_row["head"]),
                            triple_row["relation"],
                            normalize_entity_name(triple_row["tail"]),
                        )
                        if key not in committed_keys:
                            committed_keys.add(key)
                            fresh.append(triple_row)
                    if fresh:
                        delta = replace(
                            response,
                            content=f"第 {chunk_id} 个文本块新增通过校验 {len(fresh)} 条",
                            payload={**response.payload, "triples": fresh},
                        )
                        self._deliver(delta)
                        self.merger.act()
                elif response.kind == "validation_feedback":
                    feedback = response
            if feedback is None:
                return
            next_attempt = int(feedback.payload.get("next_attempt", attempt + 1))
            if next_attempt > max_attempts:
                self.unresolved_issues.append(
                    {
                        "chunk_id": chunk_id,
                        "attempt": attempt,
                        "issues": feedback.payload.get("issues", []),
                    }
                )
                self.trace.record(
                    "retry_exhausted",
                    run_id=self.run_id,
                    chunk_id=chunk_id,
                    attempt=attempt,
                    max_retries=self.max_retries,
                    remaining_issues=len(feedback.payload.get("issues", [])),
                )
                return
            self._deliver(feedback)
            attempt = next_attempt
            self.trace.record(
                "retry_scheduled",
                run_id=self.run_id,
                chunk_id=chunk_id,
                next_attempt=attempt,
            )

    def run(
        self,
        text: str = "",
        *,
        chunks: list[str] | None = None,
        question: str | None = None,
    ) -> dict[str, Any]:
        if self._started:
            raise RuntimeError(
                "每个 MultiAgentPipeline 实例只运行一次；请新建实例以隔离状态和 trace。"
            )
        run_chunks = (
            [chunk.strip() for chunk in chunks if chunk and chunk.strip()]
            if chunks is not None
            else split_text(text, self.chunk_chars)
        )
        if not run_chunks:
            raise ValueError("待抽取文本不能为空")
        self._started = True
        self.trace.record(
            "run_started",
            run_id=self.run_id,
            chunks=len(run_chunks),
            max_retries=self.max_retries,
            question=bool(question),
        )
        try:
            for index, chunk in enumerate(run_chunks):
                self._run_chunk(index, chunk)

            finalize = self._request(
                "merger", "finalize_request", "合并全部已通过校验的候选", {}
            )
            self._deliver(finalize)
            merged_message = self.merger.act()
            if merged_message is None:
                raise AgentProtocolError("合并 Agent 没有返回结果")
            triples = list(merged_message.payload.get("triples", []))

            answer: str | None = None
            evidence: list[dict[str, Any]] = []
            abstained: bool | None = None
            if question:
                query_request = self._request(
                    "query",
                    "answer_request",
                    "根据合并后的三元组回答问题",
                    {"question": question, "triples": triples},
                )
                self._deliver(query_request)
                query_message = self.query.act()
                answer = str(query_message.payload.get("answer", ""))
                evidence = list(query_message.payload.get("evidence", []))
                abstained = bool(query_message.payload.get("abstained", False))

            stats = {
                "chunks": len(run_chunks),
                "extractor_calls": self.extractor.state.llm_calls,
                "query_calls": self.query.state.llm_calls,
                "llm_calls": self.extractor.state.llm_calls + self.query.state.llm_calls,
                "valid_candidates": self.merger.state.metadata.get("rows", 0),
                "merged_triples": len(triples),
                "retries": self.trace.count("retry_scheduled"),
                "unresolved_chunks": len(self.unresolved_issues),
                "messages": self.trace.count("message"),
                "trace_events": len(self.trace.events) + 1,  # +1 for run_finished below
                "token_usage": self._token_usage(),
            }
            result = {
                "run_id": self.run_id,
                "model": getattr(getattr(self.chat_model, "config", None), "model", None),
                "triples": triples,
                "answer": answer,
                "evidence": evidence,
                "abstained": abstained,
                "unresolved_issues": self.unresolved_issues,
                "stats": stats,
                "trace_path": str(self.trace.path) if self.trace.path is not None else None,
            }
            self.trace.record(
                "run_finished",
                run_id=self.run_id,
                triples=len(triples),
                **stats,
            )
            return result
        except Exception as exc:
            self.trace.record(
                "run_failed",
                run_id=self.run_id,
                error_type=type(exc).__name__,
                error=str(exc)[:500],
            )
            raise

    def _token_usage(self) -> dict[str, int]:
        totals: dict[str, int] = {}
        for agent in self.agents.values():
            for key, value in agent.state.tokens.items():
                totals[key] = totals.get(key, 0) + int(value)
        return totals
