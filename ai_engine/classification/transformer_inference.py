"""Framework-light inference wrapper for a saved XLM-R classification bundle."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Sequence

from ai_engine.classification.transformer import ID2LABEL, MODEL_IDENTIFIER, tokenize_texts


def validate_inference_inputs(texts: Sequence[str]) -> None:
    if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Inference inputs must be non-empty strings")


class XLMRInferencePipeline:
    """Load the complete fine-tuned checkpoint and apply PII before tokenization."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        max_sequence_length: int = 256,
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_dir = Path(model_dir).expanduser().resolve()
        self.max_sequence_length = max_sequence_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
        self.model.to(torch.device(self.device))
        self.model.eval()
        self.torch = torch

    def predict(self, texts: Sequence[str], *, batch_size: int = 8) -> tuple[list[str], float]:
        from ai_engine.classification.pii import PIIAnonymizer

        validate_inference_inputs(texts)
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        anonymizer = PIIAnonymizer(default_phone_region="TN").fit(texts)
        anonymized = anonymizer.transform(texts)
        encoded = tokenize_texts(
            self.tokenizer,
            anonymized,
            max_sequence_length=self.max_sequence_length,
        )
        predictions: list[str] = []
        started = perf_counter()
        for start in range(0, len(encoded), batch_size):
            batch = self.tokenizer.pad(
                encoded[start : start + batch_size],
                padding=True,
                return_tensors="pt",
            )
            batch = {key: value.to(self.device) for key, value in batch.items()}
            with self.torch.inference_mode():
                ids = self.model(**batch).logits.argmax(dim=-1).cpu().tolist()
            predictions.extend(ID2LABEL[int(label_id)] for label_id in ids)
        elapsed = perf_counter() - started
        return predictions, elapsed


__all__ = ["MODEL_IDENTIFIER", "XLMRInferencePipeline", "validate_inference_inputs"]
