"""
OpenAI client implementation.

This wraps the OpenAI API and implements the BaseLLMClient interface.
"""

import math
import os
from typing import Dict, List, Optional, Tuple

import tiktoken
from openai import AsyncOpenAI

from utils.output_script import foreign_script_logit_bias

from .llm_client_base import BaseLLMClient


class OpenAIClient(BaseLLMClient):
    """
    LLM client for OpenAI API (and any OpenAI-compatible endpoint such as
    Alibaba Cloud DashScope or a local vLLM server).
    """

    # tiktoken count × factor ≈ served model's count (settings.ai_token_count_factor).
    token_count_factor: float = 1.0

    def __init__(
        self, model: str, api_key: Optional[str] = None, base_url: Optional[str] = None, **kwargs
    ):
        """
        Initialize OpenAI client.

        Args:
            model: Model name (e.g. 'gpt-4o-2024-11-20', 'qwen3-max')
            api_key: API key (defaults to OPENAI_API_KEY env var)
            base_url: Optional base URL for OpenAI-compatible endpoints.
                      Leave empty for the default OpenAI API.
                      Examples:
                        - Alibaba Singapore: https://dashscope-intl.aliyuncs.com/compatible-mode/v1
                        - Alibaba US:        https://dashscope-us.aliyuncs.com/compatible-mode/v1
                        - Alibaba China:     https://dashscope.aliyuncs.com/compatible-mode/v1
            **kwargs: Additional configuration
        """
        super().__init__(model, **kwargs)

        # Get API key from parameter or environment
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("CHATGPT_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAI API key not found. Please set OPENAI_API_KEY environment variable "
                "or pass api_key parameter."
            )

        # Initialize async client — pass base_url only when explicitly set so the
        # default OpenAI endpoint is used when no override is configured.
        from config.settings import settings

        client_kwargs = {
            "api_key": self.api_key,
            "timeout": settings.ai_request_timeout_seconds,
        }
        if base_url:
            client_kwargs["base_url"] = base_url
        self.client = AsyncOpenAI(**client_kwargs)
        self.token_count_factor = settings.ai_token_count_factor

        # Initialize tokenizer
        try:
            self.encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            # Fallback to cl100k_base for unknown models
            self.encoding = tiktoken.get_encoding("cl100k_base")

    def _extra_body(self, kwargs: dict) -> dict:
        """Request extras: reasoning off (it drains tokens), and the foreign-script
        ban while a digest stage writes Vietnamese (utils/output_script.py)."""
        extra: dict = kwargs.pop("extra_body", {})
        extra.setdefault("chat_template_kwargs", {"enable_thinking": False})
        bias = foreign_script_logit_bias(self.model)
        if bias and "logit_bias" not in extra and "logit_bias" not in kwargs:
            extra["logit_bias"] = bias
        return extra

    async def chat_completion(
        self, prompt: str, chat_history: Optional[List[Dict[str, str]]] = None, **kwargs
    ) -> str:
        """
        Call OpenAI chat completion API.

        Args:
            prompt: User prompt
            chat_history: Optional conversation history
            **kwargs: Additional parameters (temperature, max_tokens, etc.)

        Returns:
            Model response text
        """
        # Build messages
        messages = []
        if chat_history:
            messages.extend(chat_history)
        messages.append({"role": "user", "content": prompt})

        extra = self._extra_body(kwargs)
        async with self._semaphore:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                extra_body=extra,
                **kwargs,
            )

        return response.choices[0].message.content.strip()

    async def chat_completion_with_finish_reason(
        self, prompt: str, chat_history: Optional[List[Dict[str, str]]] = None, **kwargs
    ) -> Tuple[str, str]:
        """
        Call OpenAI API and return response with finish reason.

        Args:
            prompt: User prompt
            chat_history: Optional conversation history
            **kwargs: Additional parameters

        Returns:
            Tuple of (response_text, finish_reason)
        """
        # Build messages
        messages = []
        if chat_history:
            messages.extend(chat_history)
        messages.append({"role": "user", "content": prompt})

        extra = self._extra_body(kwargs)
        async with self._semaphore:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                extra_body=extra,
                **kwargs,
            )

        content = response.choices[0].message.content.strip()
        finish_reason = response.choices[0].finish_reason

        # Map OpenAI finish reasons to our standard format
        if finish_reason == "stop":
            finish_reason = "finished"

        return content, finish_reason

    def count_tokens(self, text: str) -> int:
        """
        Count tokens using tiktoken, scaled by ``token_count_factor``.

        Args:
            text: Text to count tokens for

        Returns:
            Number of tokens
        """
        # disallowed_special=(): document text may literally contain strings
        # like '<|endoftext|>' (e.g. papers about LLMs) — that's data to
        # count, not a control token, and the default raises ValueError.
        raw = len(self.encoding.encode(text, disallowed_special=()))
        return math.ceil(raw * self.token_count_factor)
