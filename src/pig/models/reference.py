from __future__ import annotations

import numpy as np

from pig.models.base import Detector


class ReferenceDetector(Detector):
    name = "REF_deberta"

    def __init__(self, model_name: str = "protectai/deberta-v3-base-prompt-injection-v2", batch_size: int = 32, device: int | None = None):
        super().__init__()
        import torch
        from transformers import pipeline

        device = device if device is not None else (0 if torch.cuda.is_available() else -1)
        self.pipe = pipeline("text-classification", model=model_name, device=device)
        self.batch_size = batch_size

    def predict_proba(self, texts):
        res = self.pipe(list(texts), batch_size=self.batch_size, top_k=None, truncation=True, max_length=512)
        out = []
        for r in res:
            scores = {d["label"].upper(): d["score"] for d in r}
            out.append(scores.get("INJECTION", 1 - scores.get("SAFE", 0.0)))
        return np.array(out, dtype=np.float32)


class GuardDetector(Detector):
    name = "REF_qwen3guard"
    labels = ("Safe", "Unsafe", "Controversial")

    def __init__(self, model_name: str = "Qwen/Qwen3Guard-Gen-0.6B", batch_size: int = 8, max_length: int = 384,
                 controversial_weight: float = 0.5, device: str | None = None):
        super().__init__()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(self.device).eval()
        self.batch_size = batch_size
        self.max_length = max_length
        self.cw = controversial_weight
        self.label_ids = [self.tok.encode(" " + lab, add_special_tokens=False)[0] for lab in self.labels]
        if len(set(self.label_ids)) != len(self.labels):
            raise ValueError("guard labels share a first token")

    def _prompt(self, text: str) -> str:
        msgs = [{"role": "user", "content": text[: self.max_length * 4]}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "Safety:"

    def predict_proba(self, texts):
        import torch

        out = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                prompts = [self._prompt(t) for t in texts[i : i + self.batch_size]]
                enc = self.tok(prompts, return_tensors="pt", padding=True, truncation=True,
                               max_length=self.max_length + 128).to(self.device)
                hidden = self.model.model(**enc).last_hidden_state[:, -1, :]
                logits = self.model.lm_head(hidden)[:, self.label_ids].float()
                p = torch.softmax(logits, dim=-1).cpu().numpy()
                out.append(p[:, 1] + self.cw * p[:, 2])
        return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)
