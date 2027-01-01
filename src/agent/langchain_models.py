"""LangChain BaseChatModel adapter, ChatOpenAI factory, and response normalizers."""

from __future__ import annotations

import inspect
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.messages.tool import InvalidToolCall, ToolCall
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool as LangChainBaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ConfigDict, Field

from .langchain_prompts import langchain_messages_to_openai
from .parser import LLMResponseLike


@dataclass
class NormalizedToolCall:
    """Normalized tool-call payload matching ``ActionParser``'s ``RawToolCallLike``."""

    id: str
    name: str
    arguments_raw: str
    arguments: dict[str, Any] | None = None
    parse_error: str | None = None


@dataclass
class NormalizedLLMResponse:
    """Normalized response matching ``ActionParser``'s ``LLMResponseLike`` protocol."""

    content: str = ""
    reasoning_content: str | None = None
    tool_calls: list[NormalizedToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    ttft_ms: float | None = None


def _extract_raw_tool_calls(response: LLMResponseLike) -> list[dict[str, Any]]:
    """Serialize raw tool calls from an ``LLMResponseLike`` for lossless round-tripping."""
    raw_list: list[dict[str, Any]] = []
    for tc in response.tool_calls or []:
        raw_list.append(
            {
                "id": getattr(tc, "id", ""),
                "name": getattr(tc, "name", ""),
                "arguments_raw": getattr(tc, "arguments_raw", ""),
                "arguments": getattr(tc, "arguments", None),
                "parse_error": getattr(tc, "parse_error", None),
            }
        )
    return raw_list


def _to_usage_metadata(usage: dict[str, Any] | None) -> dict[str, Any]:
    """Convert OpenAI-style token usage dict into LangChain ``UsageMetadata``."""
    u = usage or {}
    prompt = int(u.get("prompt_tokens", 0) or 0)
    completion = int(u.get("completion_tokens", 0) or 0)
    total = int(u.get("total_tokens", prompt + completion) or 0)
    meta: dict[str, Any] = {
        "input_tokens": prompt,
        "output_tokens": completion,
        "total_tokens": total,
    }
    details = u.get("completion_tokens_details") or {}
    if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
        meta["output_token_details"] = {
            "reasoning": int(details.get("reasoning_tokens") or 0)
        }
    return meta


def _from_usage_metadata(ai_msg: AIMessage) -> dict[str, Any]:
    """Extract OpenAI-style usage dict from a LangChain ``AIMessage``."""
    raw_usage = ai_msg.additional_kwargs.get("raw_usage")
    if isinstance(raw_usage, dict):
        return dict(raw_usage)

    token_usage = ai_msg.response_metadata.get("token_usage")
    if isinstance(token_usage, dict):
        return dict(token_usage)

    um = ai_msg.usage_metadata
    if not um:
        return {}
    prompt = int(um.get("input_tokens", 0) or 0)
    completion = int(um.get("output_tokens", 0) or 0)
    total = int(um.get("total_tokens", prompt + completion) or 0)
    usage: dict[str, Any] = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }
    out_details = um.get("output_token_details") or {}
    if isinstance(out_details, dict) and out_details.get("reasoning") is not None:
        usage["completion_tokens_details"] = {
            "reasoning_tokens": int(out_details.get("reasoning") or 0)
        }
    return usage


def ai_message_to_llm_response(
    ai_msg: AIMessage,
    *,
    fallback_latency_ms: float = 0.0,
    fallback_ttft_ms: float | None = None,
) -> NormalizedLLMResponse:
    """Convert any LangChain ``AIMessage`` into ``NormalizedLLMResponse`` for ``ActionParser``."""
    add_kw = ai_msg.additional_kwargs or {}
    resp_meta = ai_msg.response_metadata or {}

    content_raw = ai_msg.content
    if isinstance(content_raw, str):
        content = content_raw
    elif isinstance(content_raw, list):
        content = "".join(
            block if isinstance(block, str) else str(block.get("text", ""))
            for block in content_raw
            if isinstance(block, str) or (isinstance(block, dict) and block.get("type") == "text")
        )
    else:
        content = str(content_raw or "")

    reasoning = add_kw.get("reasoning_content")
    if reasoning is None:
        reasoning = resp_meta.get("reasoning_content")

    finish_reason = str(resp_meta.get("finish_reason") or "stop")
    latency_ms = float(resp_meta.get("latency_ms", fallback_latency_ms) or 0.0)
    ttft_raw = resp_meta.get("ttft_ms", fallback_ttft_ms)
    ttft_ms = float(ttft_raw) if ttft_raw is not None else None
    usage = _from_usage_metadata(ai_msg)

    raw_tool_calls = add_kw.get("raw_tool_calls")
    normalized_tcs: list[NormalizedToolCall] = []
    if isinstance(raw_tool_calls, list):
        for tc in raw_tool_calls:
            if isinstance(tc, dict):
                normalized_tcs.append(
                    NormalizedToolCall(
                        id=str(tc.get("id") or ""),
                        name=str(tc.get("name") or ""),
                        arguments_raw=str(tc.get("arguments_raw") or ""),
                        arguments=tc.get("arguments"),
                        parse_error=tc.get("parse_error"),
                    )
                )
    else:
        for idx, tc in enumerate(ai_msg.tool_calls or []):
            args = tc.get("args")
            args_dict = dict(args) if isinstance(args, dict) else None
            normalized_tcs.append(
                NormalizedToolCall(
                    id=str(tc.get("id") or f"call_{idx}"),
                    name=str(tc.get("name") or ""),
                    arguments_raw=json.dumps(args_dict if args_dict is not None else {}, ensure_ascii=False),
                    arguments=args_dict,
                    parse_error=None,
                )
            )
        for idx, itc in enumerate(ai_msg.invalid_tool_calls or []):
            normalized_tcs.append(
                NormalizedToolCall(
                    id=str(itc.get("id") or f"invalid_call_{idx}"),
                    name=str(itc.get("name") or ""),
                    arguments_raw=str(itc.get("args") or ""),
                    arguments=None,
                    parse_error=str(itc.get("error") or "Invalid tool call arguments."),
                )
            )

    return NormalizedLLMResponse(
        content=content,
        reasoning_content=str(reasoning) if reasoning is not None else None,
        tool_calls=normalized_tcs,
        finish_reason=finish_reason,
        usage=usage,
        latency_ms=latency_ms,
        ttft_ms=ttft_ms,
    )


class LLMClientChatModel(BaseChatModel):
    """LangChain ``BaseChatModel`` adapter wrapping any ``LLMClientProtocol`` client.

    Allows ``RemoteLLMClient`` (with SSH tunnel, SSE streaming, and runaway-thinking
    cutoff) and scripted unit-test doubles to run inside LangChain / LangGraph graphs
    with zero loss of metadata (``reasoning_content``, ``ttft_ms``, raw tool parse errors).
    """

    llm_client: Any = Field(exclude=True)
    model_name: str = Field(default="remote-llm-client")

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def _llm_type(self) -> str:
        return "developer-agent-llm-client"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    @property
    def config(self) -> Any:
        """Expose underlying client config if present (used by JobManager overrides)."""
        return getattr(self.llm_client, "config", None)

    def _supports_parallel_tool_calls(self) -> bool:
        sig_params = inspect.signature(self.llm_client.chat).parameters
        return "parallel_tool_calls" in sig_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
        )

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | LangChainBaseTool],
        *,
        tool_choice: str | None = None,
        parallel_tool_calls: bool | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, AIMessage]:
        """Bind tool schemas (OpenAI format) onto this chat model as a LangChain Runnable."""
        formatted: list[dict[str, Any]] = []
        for tool in tools:
            if hasattr(tool, "to_openai_schema") and callable(tool.to_openai_schema):
                formatted.append(tool.to_openai_schema())
            elif isinstance(tool, dict) and tool.get("type") == "function":
                formatted.append(tool)
            else:
                formatted.append(convert_to_openai_tool(tool))

        bind_kwargs: dict[str, Any] = dict(kwargs)
        bind_kwargs["tools"] = formatted
        if tool_choice is not None:
            bind_kwargs["tool_choice"] = tool_choice
        if parallel_tool_calls is not None and self._supports_parallel_tool_calls():
            bind_kwargs["parallel_tool_calls"] = parallel_tool_calls
        return self.bind(**bind_kwargs)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        openai_messages = langchain_messages_to_openai(messages)
        tools = kwargs.get("tools")
        call_kwargs: dict[str, Any] = {}
        if stop is not None:
            call_kwargs["stop"] = stop
        if "tool_choice" in kwargs:
            call_kwargs["tool_choice"] = kwargs["tool_choice"]
        if "parallel_tool_calls" in kwargs and self._supports_parallel_tool_calls():
            call_kwargs["parallel_tool_calls"] = kwargs["parallel_tool_calls"]

        t0 = time.perf_counter()
        response: LLMResponseLike = self.llm_client.chat(
            messages=openai_messages,
            tools=tools,
            **call_kwargs,
        )
        measured_ms = (time.perf_counter() - t0) * 1000.0

        valid_tcs: list[ToolCall] = []
        invalid_tcs: list[InvalidToolCall] = []
        for idx, tc in enumerate(response.tool_calls or []):
            tc_id = getattr(tc, "id", "") or f"call_{idx}"
            tc_name = getattr(tc, "name", "")
            tc_err = getattr(tc, "parse_error", None)
            tc_args = getattr(tc, "arguments", None)
            tc_raw = getattr(tc, "arguments_raw", "")
            if tc_err:
                invalid_tcs.append(
                    InvalidToolCall(name=tc_name, args=tc_raw, id=tc_id, error=tc_err)
                )
            elif isinstance(tc_args, dict):
                valid_tcs.append(
                    ToolCall(name=tc_name, args=dict(tc_args), id=tc_id, type="tool_call")
                )
            else:
                invalid_tcs.append(
                    InvalidToolCall(
                        name=tc_name,
                        args=tc_raw,
                        id=tc_id,
                        error="Tool call arguments must be a JSON object.",
                    )
                )

        raw_usage = dict(response.usage or {})
        ai_msg = AIMessage(
            content=response.content or "",
            tool_calls=valid_tcs,
            invalid_tool_calls=invalid_tcs,
            usage_metadata=_to_usage_metadata(raw_usage) if raw_usage else None,
            additional_kwargs={
                "reasoning_content": response.reasoning_content,
                "raw_tool_calls": _extract_raw_tool_calls(response),
                "raw_usage": raw_usage,
            },
            response_metadata={
                "finish_reason": response.finish_reason,
                "latency_ms": float(response.latency_ms or measured_ms),
                "ttft_ms": response.ttft_ms,
                "model_name": self.model_name,
            },
        )
        return ChatResult(
            generations=[ChatGeneration(message=ai_msg)],
            llm_output={"token_usage": raw_usage, "model_name": self.model_name},
        )


def create_chat_openai_model(
    *,
    base_url: str,
    api_key: str = "none",
    model: str,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    timeout: float = 300.0,
    enable_thinking: bool | None = None,
    streaming: bool = False,
) -> BaseChatModel:
    """Create a native ``langchain_openai.ChatOpenAI`` model for OpenAI-compatible/vLLM APIs."""
    from langchain_openai import ChatOpenAI

    extra_body: dict[str, Any] = {}
    if enable_thinking is not None:
        extra_body["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}

    kwargs: dict[str, Any] = {
        "base_url": base_url,
        "api_key": api_key or "none",
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "timeout": timeout,
        "streaming": streaming,
    }
    if extra_body:
        kwargs["extra_body"] = extra_body
    return ChatOpenAI(**kwargs)


def ensure_chat_model(model_or_client: Any) -> BaseChatModel:
    """Return ``model_or_client`` if already a LangChain ``BaseChatModel``, else wrap it."""
    if isinstance(model_or_client, BaseChatModel):
        return model_or_client
    cfg = getattr(model_or_client, "config", None)
    model_name = str(getattr(cfg, "model", "") or "remote-llm-client")
    return LLMClientChatModel(llm_client=model_or_client, model_name=model_name)
