"""CPU-only ChatML generation. Actual prompt IDs are counted before inference."""

from functools import lru_cache
from threading import RLock
from time import perf_counter_ns

from app.services.compiler import Message


class LocalChat:
    unit = "qwen2"
    model = "qwen2.5-1.5b-instruct"

    def __init__(self, path):
        from llama_cpp import Llama

        self.lock = RLock()
        self.engine = Llama(
            model_path=str(path), n_ctx=4096, n_threads=6, n_threads_batch=8, n_gpu_layers=0, verbose=False
        )
        self.start = self.encode("<|im_start|>", True)
        self.end = self.encode("<|im_end|>", True)
        if len(self.start) != 1 or len(self.end) != 1:
            raise ValueError("Expected a ChatML tokenizer")

    def encode(self, text, special=False):
        with self.lock:
            return self.engine.tokenize(text.encode("utf8"), add_bos=False, special=special)

    def count(self, text):
        return len(self.encode(text))

    def ids(self, messages):
        tokens = []
        for message in messages:
            # Keep special tokens in pasted user text literal.
            tokens += self.start + self.encode(message.role + "\n") + self.encode(message.content)
            tokens += self.end + self.encode("\n")
        return tokens + self.start + self.encode("assistant\n")

    def generate(self, messages, max_tokens, *, seed=None):
        started = perf_counter_ns()
        tokens = self.ids(messages)
        if len(tokens) + max_tokens > 4096:
            raise ValueError("Local window exceeded")
        queued = perf_counter_ns()
        with self.lock:
            acquired = perf_counter_ns()
            if seed is not None:
                self.engine.reset()
            result = self.engine.create_completion(
                seed=seed,
                prompt=tokens,
                max_tokens=max_tokens,
                temperature=0.25,
                repeat_penalty=1.08,
                stop=["<|im_end|>", "<|im_start|>"],
            )
        if seed is not None:
            result["usage"].update(
                encode_ms=(queued - started) / 1e6,
                queue_ms=(acquired - queued) / 1e6,
                generation_ms=(perf_counter_ns() - acquired) / 1e6,
            )
        content = result["choices"][0]["text"].strip()
        return content or "I couldn't generate a reply. Try rephrasing your question.", result["usage"]

    def chat(self, prompt, max_tokens):
        return self.generate((Message("user", prompt),), max_tokens)[0]


@lru_cache(maxsize=1)
def load_chat(path):
    return LocalChat(path)
