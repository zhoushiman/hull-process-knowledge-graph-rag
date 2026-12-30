"""OpenAI-compatible client for Huawei Cloud MaaS openPangu.

The key is read from ``MAAS_API_KEY`` (or a local, git-ignored ``.env``).
No key is written to logs or returned in error messages.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_URL = "https://api.modelarts-maas.com/openai/v1"
DEFAULT_MODEL = "openpangu-2.1-pro"
DEFAULT_TIMEOUT = 120.0


class LLMError(RuntimeError):
    """Base error for model calls."""


class LLMConfigurationError(LLMError):
    """The API key, base URL, or model configuration is missing or invalid."""


class LLMResponseError(LLMError):
    """The service responded, but not with a usable completion."""


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    usage: dict[str, int]
    latency_ms: int
    finish_reason: str | None = None


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _redact(text: str, api_key: str) -> str:
    """Remove credentials that an upstream proxy/error body might echo."""
    redacted = text.replace(api_key, "[REDACTED]") if api_key else text
    return re.sub(r"(?i)Bearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [REDACTED]", redacted)


def read_env_file(path: str | Path) -> dict[str, str]:
    """Read a small ``KEY=VALUE`` file without logging any values."""
    path = Path(path)
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key] = value
    return values


@dataclass(frozen=True)
class LLMConfig:
    api_key: str = field(repr=False)
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout: float = DEFAULT_TIMEOUT
    max_http_retries: int = 1
    enable_thinking: bool = False

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        env_file: str | Path | None = ROOT / ".env",
        require_key: bool = True,
    ) -> "LLMConfig":
        """Build configuration; explicit environment values override ``.env``."""
        file_values = read_env_file(env_file) if env_file is not None else {}
        supplied = os.environ if env is None else env
        values = {**file_values, **{k: v for k, v in supplied.items() if k.startswith("MAAS_")}}
        key = str(values.get("MAAS_API_KEY", "")).strip()
        if require_key and not key:
            raise LLMConfigurationError(
                "未配置 MAAS_API_KEY。将 API Key 写入项目根目录的 .env（已被 gitignore）"
                "或设置同名环境变量后再运行。"
            )
        base_url = str(values.get("MAAS_BASE_URL", DEFAULT_BASE_URL)).strip().rstrip("/")
        model = str(values.get("MAAS_MODEL", DEFAULT_MODEL)).strip()
        if not base_url.startswith(("http://", "https://")):
            raise LLMConfigurationError("MAAS_BASE_URL 必须以 http:// 或 https:// 开头")
        if not model:
            raise LLMConfigurationError("MAAS_MODEL 不能为空")
        try:
            timeout = float(values.get("MAAS_TIMEOUT", DEFAULT_TIMEOUT))
        except (TypeError, ValueError) as exc:
            raise LLMConfigurationError("MAAS_TIMEOUT 必须是数字") from exc
        try:
            max_http_retries = int(values.get("MAAS_HTTP_RETRIES", 1))
        except (TypeError, ValueError) as exc:
            raise LLMConfigurationError("MAAS_HTTP_RETRIES 必须是整数") from exc
        if timeout <= 0 or max_http_retries < 0:
            raise LLMConfigurationError("MAAS_TIMEOUT 必须大于 0，MAAS_HTTP_RETRIES 不能小于 0")
        return cls(
            api_key=key,
            base_url=base_url,
            model=model,
            timeout=timeout,
            max_http_retries=max_http_retries,
            enable_thinking=_parse_bool(values.get("MAAS_ENABLE_THINKING"), False),
        )

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/chat/completions"


HttpTransport = Callable[[urllib.request.Request, float], bytes]


class MaaSChatClient:
    """Minimal standard-library client for the MaaS OpenAI-compatible surface."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        transport: HttpTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config or LLMConfig.from_env()
        if not self.config.api_key:
            raise LLMConfigurationError("未配置 MAAS_API_KEY")
        self._transport = transport
        self._sleep = sleep
        self.request_count = 0
        self.total_usage: dict[str, int] = {}

    def _post(self, request: urllib.request.Request) -> bytes:
        if self._transport is not None:
            return self._transport(request, self.config.timeout)
        with urllib.request.urlopen(request, timeout=self.config.timeout) as response:
            return response.read()

    def _post_with_retry(self, request: urllib.request.Request) -> bytes:
        last_error: Exception | None = None
        for attempt in range(self.config.max_http_retries + 1):
            try:
                return self._post(request)
            except urllib.error.HTTPError as exc:
                try:
                    detail = exc.read().decode("utf-8", errors="replace")
                except Exception:  # pragma: no cover - defensive
                    detail = ""
                detail = _redact(detail, self.config.api_key)
                last_error = LLMError(
                    f"华为云 MaaS 请求失败：HTTP {exc.code} {detail[:400]}".rstrip()
                )
                if exc.code not in {429, 500, 502, 503, 504} or attempt >= self.config.max_http_retries:
                    raise last_error from exc
            except (
                urllib.error.URLError,
                TimeoutError,
                OSError,
                http.client.HTTPException,
            ) as exc:
                last_error = LLMError(f"无法连接华为云 MaaS：{type(exc).__name__}")
                if attempt >= self.config.max_http_retries:
                    raise last_error from exc
            self._sleep(2**attempt)
        raise last_error or LLMError("华为云 MaaS 请求失败")

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> LLMResult:
        if not messages:
            raise ValueError("messages 不能为空")
        if max_tokens <= 0:
            raise ValueError("max_tokens 必须大于 0")
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
            # The OpenAI-compatible MaaS surface exposes this toggle for openPangu.
            # Extraction is a schema task, so thinking is disabled by default.
            "chat_template_kwargs": {"thinking": bool(self.config.enable_thinking)},
        }
        request = urllib.request.Request(
            self.config.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
            method="POST",
        )
        started = time.perf_counter()
        body = self._post_with_retry(request)
        latency_ms = int((time.perf_counter() - started) * 1000)
        self.request_count += 1
        try:
            data = json.loads(body.decode("utf-8"))
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError("华为云 MaaS 返回了无法解析的响应") from exc
        if not isinstance(content, str):
            raise LLMResponseError("华为云 MaaS 响应中的 message.content 不是字符串")
        usage_raw = data.get("usage") if isinstance(data, dict) else {}
        usage: dict[str, int] = {}
        if isinstance(usage_raw, Mapping):
            for key, value in usage_raw.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    usage[str(key)] = int(value)
                    self.total_usage[str(key)] = self.total_usage.get(str(key), 0) + int(value)
        return LLMResult(
            text=content,
            model=str(data.get("model", self.config.model)),
            usage=usage,
            latency_ms=latency_ms,
            finish_reason=choice.get("finish_reason") if isinstance(choice, dict) else None,
        )


def try_load_maas_client(
    env_file: str | Path | None = ROOT / ".env",
    *,
    require_key: bool = True,
) -> tuple[MaaSChatClient | None, str | None]:
    """Build the optional MaaS client without crashing the offline demo."""
    try:
        config = LLMConfig.from_env(env_file=env_file, require_key=require_key)
        return MaaSChatClient(config), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
