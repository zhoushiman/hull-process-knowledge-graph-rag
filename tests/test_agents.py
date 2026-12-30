from __future__ import annotations

import http.client
import io
import json
import math
import tempfile
import unittest
import urllib.error
from pathlib import Path

from hullkg.agents import (
    AGENT_RELATIONS,
    AgentMessage,
    AgentProtocolError,
    MultiAgentPipeline,
    parse_candidate_response,
    split_text,
)
from hullkg.llm import (
    LLMConfig,
    LLMConfigurationError,
    LLMError,
    LLMResult,
    MaaSChatClient,
)
from hullkg.pipeline import validate_triple


class FakeChatModel:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []
        self.config = LLMConfig(api_key="test-key", model="fake-openpangu")

    def chat(self, messages, *, max_tokens=2048, temperature=0.0):
        self.calls.append(messages)
        if not self.outputs:
            raise AssertionError("FakeChatModel 没有更多预设响应")
        item = self.outputs.pop(0)
        if isinstance(item, Exception):
            raise item
        text = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
        return LLMResult(
            text=text,
            model="fake-openpangu",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            latency_ms=1,
            finish_reason="stop",
        )


def triple(head, relation, tail, confidence=0.9):
    return {"head": head, "relation": relation, "tail": tail, "confidence": confidence}


class MultiAgentPipelineTests(unittest.TestCase):
    def test_validation_feedback_retries_extractor_and_keeps_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "trace.jsonl"
            bad = triple("船台", "unknown_relation", "吊车")
            good = triple("船台", "uses", "吊车")
            other = triple("船台中心线", "uses", "激光经纬仪")
            model = FakeChatModel([[good, bad], [good, other]])
            pipeline = MultiAgentPipeline(
                model, trace_path=trace_path, max_retries=2, run_id="test-run"
            )
            result = pipeline.run("船台配备大型吊车。船台中心线使用激光经纬仪。")

            self.assertEqual(result["stats"]["extractor_calls"], 2)
            self.assertEqual(result["stats"]["retries"], 1)
            self.assertEqual(result["stats"]["unresolved_chunks"], 0)
            self.assertEqual(result["stats"]["merged_triples"], 2)
            self.assertIn("上一轮结果没有通过校验", model.calls[1][1]["content"])
            self.assertIn("关系类型不在允许集合", model.calls[1][1]["content"])
            self.assertEqual(len(pipeline.extractor.state.inbox), 2)
            self.assertEqual(len(pipeline.validator.state.inbox), 2)
            self.assertGreaterEqual(len(pipeline.merger.state.inbox), 3)

            events = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
            names = [event["event"] for event in events]
            self.assertIn("validation", names)
            self.assertIn("retry_scheduled", names)
            self.assertIn("message_delivered", names)
            self.assertEqual(events[-1]["event"], "run_finished")
            self.assertTrue(any(
                e["event"] == "message" and e["sender"] == "validator"
                and e["recipient"] == "extractor" and e["kind"] == "validation_feedback"
                for e in events
            ))

    def test_partial_retry_does_not_double_commit_accepted_triples(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Attempt 1 accepts one triple and rejects one; attempt 2 returns the
            # full array again (including an already-accepted triple with higher
            # confidence) plus the repaired triple.
            model = FakeChatModel([
                [triple("船台", "uses", "吊车", confidence=0.8), triple("船台", "bad", "螺栓")],
                [triple("船台", "uses", "吊车", confidence=0.95), triple("船台", "uses", "螺栓")],
            ])
            pipeline = MultiAgentPipeline(
                model, trace_path=Path(tmp) / "trace.jsonl", max_retries=1, run_id="partial-dedup"
            )
            result = pipeline.run("船台配备吊车与螺栓。")

            self.assertEqual(result["stats"]["retries"], 1)
            self.assertEqual(result["stats"]["unresolved_chunks"], 0)
            self.assertEqual(result["stats"]["valid_candidates"], 2)
            self.assertEqual(result["stats"]["merged_triples"], 2)
            # Only the first chunk batch (good row) + second delta (new row) + finalize.
            self.assertEqual(len(pipeline.merger.state.inbox), 3)
            # run_finished is included in the reported trace_events count.
            self.assertEqual(result["stats"]["trace_events"], len(pipeline.trace.events))

    def test_retry_returning_only_already_committed_triples_skips_empty_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = FakeChatModel([
                [triple("船台", "uses", "吊车"), triple("船台", "bad", "螺栓")],
                [triple("船台", "uses", "吊车")],
            ])
            pipeline = MultiAgentPipeline(
                model, trace_path=Path(tmp) / "trace.jsonl", max_retries=1, run_id="all-dup-retry"
            )
            result = pipeline.run("船台配备吊车。")

            self.assertEqual(result["stats"]["unresolved_chunks"], 0)
            self.assertEqual(result["stats"]["valid_candidates"], 1)
            self.assertEqual(result["triples"], [triple("船台", "uses", "吊车", confidence=0.9)])
            # One non-empty validated batch + finalize request.
            self.assertEqual(len(pipeline.merger.state.inbox), 2)

    def test_retry_budget_is_respected(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = FakeChatModel([[triple("船台", "bad", "吊车")], [triple("船台", "bad", "吊车")]])
            pipeline = MultiAgentPipeline(
                model, trace_path=Path(tmp) / "trace.jsonl", max_retries=1, run_id="retry-limit"
            )
            result = pipeline.run("船台配备吊车。")

            self.assertEqual(result["stats"]["extractor_calls"], 2)
            self.assertEqual(result["stats"]["retries"], 1)
            self.assertEqual(result["stats"]["unresolved_chunks"], 1)
            self.assertEqual(result["triples"], [])
            self.assertEqual(len(result["unresolved_issues"][0]["issues"]), 1)
            self.assertEqual(
                sum(e["event"] == "retry_exhausted" for e in pipeline.trace.events), 1
            )

    def test_merger_deduplicates_rows_from_multiple_chunks(self):
        row = [triple("船台", "uses", "吊车")]
        model = FakeChatModel([row, row])
        pipeline = MultiAgentPipeline(model, max_retries=0, run_id="dedupe")
        result = pipeline.run(chunks=["第一段原文", "第二段原文"])

        self.assertEqual(result["stats"]["chunks"], 2)
        self.assertEqual(result["stats"]["valid_candidates"], 2)
        self.assertEqual(len(result["triples"]), 1)
        self.assertEqual(pipeline.merger.state.metadata["batches"], 2)
        self.assertEqual(pipeline.merger.state.metadata["merged"][0]["confidence"], 0.9)

    def test_query_agent_answers_only_after_retrieving_evidence(self):
        extraction = [triple("船台中心线", "uses", "激光经纬仪")]
        answer = "船台中心线使用激光经纬仪 [1]。"
        model = FakeChatModel([extraction, answer])
        pipeline = MultiAgentPipeline(model, run_id="query-flow")
        result = pipeline.run(
            "船台中心线使用激光经纬仪标画。",
            question="激光经纬仪有什么用途？",
        )

        self.assertEqual(result["answer"], answer)
        self.assertFalse(result["abstained"])
        self.assertEqual(len(result["evidence"]), 1)
        self.assertEqual(result["evidence"][0]["tail"], "激光经纬仪")
        self.assertEqual(result["stats"]["query_calls"], 1)
        self.assertIn("只依据给定三元组", model.calls[1][0]["content"])
        self.assertIn("船台中心线", model.calls[1][1]["content"])

    def test_query_agent_abstains_without_calling_model_when_evidence_is_missing(self):
        model = FakeChatModel([[triple("船台", "uses", "吊车")]])
        pipeline = MultiAgentPipeline(model, run_id="abstain")
        result = pipeline.run("船台配备吊车。", question="火星土壤的pH值是多少？")

        self.assertTrue(result["abstained"])
        self.assertEqual(result["evidence"], [])
        self.assertIn("无法回答", result["answer"])
        self.assertEqual(result["stats"]["query_calls"], 0)
        self.assertEqual(len(model.calls), 1)

    def test_unexpected_message_raises_protocol_error(self):
        model = FakeChatModel([])
        pipeline = MultiAgentPipeline(model, run_id="protocol")
        with self.assertRaises(AgentProtocolError):
            pipeline.validator.act()

    def test_pipeline_instance_cannot_silently_reuse_agent_state(self):
        model = FakeChatModel([[triple("船台", "uses", "吊车")]])
        pipeline = MultiAgentPipeline(model, run_id="single-use")
        first = pipeline.run("船台配备吊车。")
        self.assertEqual(len(first["triples"]), 1)
        with self.assertRaises(RuntimeError):
            pipeline.run("船台配备吊车。")
        self.assertEqual(len(model.calls), 1)

    def test_query_agent_rejects_single_character_overlap_as_evidence(self):
        model = FakeChatModel([[triple("船台", "uses", "吊车")]])
        pipeline = MultiAgentPipeline(model, run_id="weak-overlap")
        result = pipeline.run("船台配备吊车。", question="火车如何制造？")
        self.assertTrue(result["abstained"])
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["stats"]["query_calls"], 0)

    def test_parser_reports_malformed_array_and_non_object_elements(self):
        self.assertTrue(parse_candidate_response("not json")[1])
        self.assertTrue(parse_candidate_response("```json\n[{bad\n```")[1])
        candidates, error = parse_candidate_response(json.dumps([1, triple("船台", "uses", "吊车")]))
        self.assertIn("不是对象", error)
        self.assertEqual(len(candidates), 1)

    def test_validator_rejects_non_string_relation_and_invalid_confidence(self):
        base = triple("船台", "uses", "吊车")
        self.assertTrue(validate_triple(base)[0])
        self.assertFalse(validate_triple({**base, "relation": ["uses"]})[0])
        self.assertFalse(validate_triple({**base, "confidence": 1.01})[0])
        self.assertFalse(validate_triple({**base, "confidence": math.nan})[0])

    def test_agent_rejects_wrong_sender_and_wrong_run(self):
        model = FakeChatModel([])
        pipeline = MultiAgentPipeline(model, run_id="protocol-2")
        wrong_sender = AgentMessage("protocol-2", "merger", "extractor", "extract_request", "")
        with self.assertRaises(AgentProtocolError):
            pipeline.extractor.receive(wrong_sender)
        wrong_run = AgentMessage("other-run", "orchestrator", "extractor", "extract_request", "")
        with self.assertRaises(AgentProtocolError):
            pipeline.extractor.receive(wrong_run)

    def test_prompt_uses_the_six_actual_relation_labels(self):
        from hullkg.agents import extraction_instructions

        prompt = extraction_instructions()
        for relation in AGENT_RELATIONS:
            self.assertIn(f"- {relation}:", prompt)
        self.assertNotIn("aligns_with", prompt)

    def test_split_text_respects_limit_and_empty_input(self):
        self.assertEqual(split_text(" \n\n "), [])
        chunks = split_text("第一段。\n\n第二段。", max_chars=5)
        self.assertEqual(chunks, ["第一段。", "第二段。"])
        self.assertTrue(all(len(c) <= 8 for c in split_text("abcdefghij", max_chars=4)))


class MaaSClientTests(unittest.TestCase):
    def test_config_loads_dotenv_and_environment_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "MAAS_API_KEY=file-key\nMAAS_MODEL=openpangu-2.1-pro\n"
                "MAAS_BASE_URL=https://example.test/openai/v1\nMAAS_TIMEOUT=30\n",
                encoding="utf-8",
            )
            config = LLMConfig.from_env(
                env={"MAAS_MODEL": "override-model", "PATH": "ignored"},
                env_file=env_file,
            )
            self.assertEqual(config.api_key, "file-key")
            self.assertEqual(config.model, "override-model")
            self.assertEqual(config.base_url, "https://example.test/openai/v1")
            self.assertEqual(config.timeout, 30.0)
            self.assertFalse(config.enable_thinking)

    def test_missing_key_is_rejected_without_exposing_other_values(self):
        with self.assertRaises(LLMConfigurationError):
            LLMConfig.from_env(env={}, env_file=None)

    def test_openai_compatible_request_and_response_parsing(self):
        captured = {}

        def transport(request, timeout):
            captured["url"] = request.full_url
            captured["authorization"] = request.get_header("Authorization")
            captured["timeout"] = timeout
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            return json.dumps(
                {
                    "model": "openpangu-2.1-pro",
                    "choices": [{"message": {"content": "[]"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
                }
            ).encode("utf-8")

        config = LLMConfig(
            api_key="secret-test-key",
            base_url="https://example.test/openai/v1",
            model="openpangu-2.1-pro",
            timeout=42.0,
            max_http_retries=0,
        )
        client = MaaSChatClient(config, transport=transport)
        result = client.chat([{"role": "user", "content": "测试"}], max_tokens=64, temperature=0.2)

        self.assertEqual(captured["url"], "https://example.test/openai/v1/chat/completions")
        self.assertEqual(captured["authorization"], "Bearer secret-test-key")
        self.assertEqual(captured["timeout"], 42.0)
        self.assertEqual(captured["payload"]["model"], "openpangu-2.1-pro")
        self.assertEqual(captured["payload"]["max_tokens"], 64)
        self.assertEqual(captured["payload"]["temperature"], 0.2)
        self.assertEqual(captured["payload"]["chat_template_kwargs"], {"thinking": False})
        self.assertEqual(result.text, "[]")
        self.assertEqual(result.usage["total_tokens"], 15)
        self.assertEqual(result.finish_reason, "stop")

    def test_http_error_does_not_leak_api_key(self):
        def transport(request, timeout):
            raise urllib.error.HTTPError(
                request.full_url,
                401,
                "Unauthorized",
                {},
                io.BytesIO(b'{"error":"invalid key"}'),
            )

        config = LLMConfig(
            api_key="super-secret-key", base_url="https://example.test/openai/v1",
            max_http_retries=0,
        )
        client = MaaSChatClient(config, transport=transport)
        with self.assertRaises(LLMError) as context:
            client.chat([{"role": "user", "content": "测试"}])
        self.assertIn("HTTP 401", str(context.exception))
        self.assertNotIn("super-secret-key", str(context.exception))

    def test_config_repr_and_echoed_error_body_do_not_expose_key(self):
        key = "super-secret-key"
        config = LLMConfig(api_key=key)
        self.assertNotIn(key, repr(config))

        def transport(request, timeout):
            raise urllib.error.HTTPError(
                request.full_url,
                401,
                "Unauthorized",
                {},
                io.BytesIO(f"Authorization: Bearer {key}; key={key}".encode("utf-8")),
            )

        client = MaaSChatClient(
            LLMConfig(api_key=key, max_http_retries=0), transport=transport
        )
        with self.assertRaises(LLMError) as context:
            client.chat([{"role": "user", "content": "测试"}])
        self.assertNotIn(key, str(context.exception))
        self.assertIn("[REDACTED]", str(context.exception))

    def test_incomplete_read_is_retried_and_wrapped_as_llm_error(self):
        calls = {"count": 0}

        def transport(request, timeout):
            calls["count"] += 1
            if calls["count"] == 1:
                raise http.client.IncompleteRead(b"partial")
            return json.dumps(
                {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
            ).encode("utf-8")

        client = MaaSChatClient(
            LLMConfig(api_key="test-key", max_http_retries=1),
            transport=transport,
            sleep=lambda _: None,
        )
        result = client.chat([{"role": "user", "content": "测试"}])
        self.assertEqual(result.text, "ok")
        self.assertEqual(calls["count"], 2)


if __name__ == "__main__":
    unittest.main()
