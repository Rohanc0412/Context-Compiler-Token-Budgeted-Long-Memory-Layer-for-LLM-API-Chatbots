"""Bounded local response cache, keyed by the exact context and output limit."""

import hashlib
from collections import OrderedDict
from threading import Lock

from app.core.config import get_settings


class ResponseCache:
    def __init__(self, capacity: int = 128):
        self.store = OrderedDict()
        self.capacity = capacity
        self.lock = Lock()
        self.settings = get_settings()

    @staticmethod
    def key(user_id, session_id, model, prompt, output_limit):
        return user_id, session_id, model, hashlib.sha256(prompt.encode()).digest(), output_limit

    def get(self, key):
        if self.settings.enable_semantic_cache:
            with self.lock:
                return self.store.get(key)

    def put(self, key, response):
        if self.settings.enable_semantic_cache:
            with self.lock:
                self.store[key] = response
                if len(self.store) > self.capacity:
                    self.store.popitem(last=False)

    def clear_scope(self, user_id, session_id=None):
        with self.lock:
            for key in list(self.store):
                if key[0] == user_id and (session_id is None or key[1] == session_id):
                    del self.store[key]
