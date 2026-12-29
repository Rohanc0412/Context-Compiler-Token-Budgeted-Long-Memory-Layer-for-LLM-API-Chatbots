import hashlib
from abc import ABC, abstractmethod

from app.core.config import get_settings


class BaseLLMClient(ABC):
    def generate(self, messages, max_tokens):
        return self.chat(messages[-1].content, max_tokens), None

    @abstractmethod
    def chat(self, prompt: str, max_tokens: int) -> str:
        raise NotImplementedError


class MockLLMClient(BaseLLMClient):
    """Deterministic mock for tests and demos."""

    def chat(self, prompt: str, max_tokens: int) -> str:
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
        return f"[mock-llm-output {digest}]"


class OpenAIClient(BaseLLMClient):
    def __init__(self, api_key: str, model: str = "gpt-3.5-turbo-0125"):
        import openai

        self.client = openai.OpenAI(api_key=api_key, timeout=get_settings().provider_timeout, max_retries=0)
        self.model = model

    def chat(self, prompt: str, max_tokens: int) -> str:
        from app.services.compiler import Message

        return self.generate((Message("user", prompt),), max_tokens)[0]

    def generate(self, messages, max_tokens):
        from openai import APITimeoutError

        try:
            resp = self.client.chat.completions.create(
                model=self.model, messages=[m.wire() for m in messages], max_tokens=max_tokens
            )
        except APITimeoutError:
            raise TimeoutError("Provider timeout") from None
        usage = getattr(resp, "usage", None)
        return resp.choices[0].message.content, usage.model_dump() if usage else None


def get_llm_client() -> BaseLLMClient:
    settings = get_settings()
    if settings.local_chat_path:
        if settings.enable_openai_client:
            raise RuntimeError("Choose only one chat provider")
        from app.services.local_chat import load_chat

        return load_chat(settings.local_chat_path)
    if settings.enable_openai_client:
        if not settings.openai_api_key:
            raise RuntimeError("OpenAI enabled without a key")
        return OpenAIClient(api_key=settings.openai_api_key, model=settings.chat_model)
    return MockLLMClient()
