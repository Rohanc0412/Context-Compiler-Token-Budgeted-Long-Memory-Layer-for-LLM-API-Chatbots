"""Opt-in, local-only Nomic encoder. Does not load model repository code."""

from pathlib import Path

from app.services.heldout import REVISION


class LocalVectors:
    model = "nomic-embed-text-v1.5@" + REVISION
    dim = 768

    def __init__(self, path):
        import torch
        from tokenizers import Tokenizer
        from transformers import AutoModel

        directory = Path(path)
        if directory.name != REVISION:
            raise ValueError("Use the pinned snapshot directory")
        self.model_impl, info = AutoModel.from_pretrained(
            str(directory),
            trust_remote_code=False,
            local_files_only=True,
            use_safetensors=True,
            output_loading_info=True,
        )
        if any(info.values()) or self.model_impl.config.hidden_size != self.dim:
            raise ValueError("Embedding checkpoint mismatch")
        self.model_impl.eval()
        self.tokens = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokens.enable_padding()
        self.tokens.enable_truncation(max_length=512)
        self.torch = torch

    def batch(self, texts, query=False):
        torch = self.torch
        prefix = "search_query: " if query else "search_document: "
        inputs = self.tokens.encode_batch([prefix + x for x in texts])
        ids = torch.tensor([item.ids for item in inputs])
        mask = torch.tensor([item.attention_mask for item in inputs])
        with torch.inference_mode():
            hidden = self.model_impl(input_ids=ids, attention_mask=mask).last_hidden_state
            pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            return torch.nn.functional.normalize(
                torch.nn.functional.layer_norm(pooled, (self.dim,)), dim=1
            ).numpy()

    def embed(self, text):
        return self.batch([text])[0].tolist()

    def query(self, text):
        return self.batch([text], query=True)[0].tolist()
