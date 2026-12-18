"""Optional request adapter for a resident, full-attention text model."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
from threading import Lock

from graph_decode import (
    VERSION,
    ResidentDecode,
    VisionLanguageDecode,
    precompute_nested_absmax,
)

__all__ = [
    "VERSION",
    "Generation",
    "ResidentDecode",
    "TextHarness",
    "VisionLanguageDecode",
    "precompute_nested_absmax",
]


@dataclass(frozen=True)
class Generation:
    """The original Transformers output and a snapshot of the decoder counters."""

    output: object
    prompt_tokens: int
    cached_tokens: int
    receipt: dict

    @property
    def new_ids(self):
        sequences = getattr(self.output, "sequences", self.output)
        return sequences[:, self.prompt_tokens :]


class TextHarness:
    """One adapter per model. The host owns the model, tokenizer and request routing.

    Expects a single unpadded prompt on the same CUDA device as the fixed model.
    The caller selects the generation budget. No adapter-level context cap.
    """

    def __init__(self, model):
        if model.training:
            raise ValueError("Call model.eval() before attaching the inference harness")
        self.model = model
        self.decoder = ResidentDecode(model)
        self._lock = Lock()

    def generate(
        self,
        input_ids,
        *,
        max_new_tokens: int,
        scope: str | None = None,
        segment: int | None = 512,
        cancel_event=None,
        step=None,
        **generation,
    ):
        """Pass full prompt IDs on every call. Use a stable, isolated reuse scope.

        segment is a prefill chunk size only. None or zero delegates all prefill to
        generate(). cancel_event and step apply to the explicit prefill loop.
        """
        import torch

        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or not input_ids.shape[1]:
            raise ValueError("Expected a single non-empty prompt of shape [1, length]")
        if type(max_new_tokens) is not int or max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        if segment is not None and (type(segment) is not int or segment < 0):
            raise ValueError("segment must be a nonnegative integer or None")
        if scope is not None and (not isinstance(scope, str) or not scope):
            raise ValueError("Use a nonempty scope or None to disable prefix reuse")
        if self.model.training:
            raise ValueError("The resident model must remain in evaluation mode")
        if input_ids.device != self.model.device:
            raise ValueError("Move the prompt to the model device before generation")
        options = generation.get("generation_config", self.model.generation_config)
        for name in ("num_beams", "num_return_sequences"):
            if generation.get(name, getattr(options, name, 1)) not in (None, 1):
                raise ValueError("This adapter tracks one sequence per request")
        for name in (
            "past_key_values",
            "attention_mask",
            "position_ids",
            "inputs_embeds",
            "cache_position",
            "use_cache",
            "assistant_model",
            "cache_implementation",
            "prefill_chunk_size",
            "disable_compile",
        ):
            if name in generation:
                raise ValueError(f"{name} is managed by the single-sequence adapter")

        tokens = input_ids[0].tolist()
        key = sha256(scope.encode("utf-8")).hexdigest() if scope is not None else None
        device = (
            torch.cuda.device(input_ids.device) if input_ids.is_cuda else nullcontext()
        )
        with self._lock, device, torch.inference_mode():
            decoder = self.decoder
            try:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Request cancelled before prefill")
                # Leave room for the entire request, including the final output ID.
                decoder.prepare(key, tokens, needed=len(tokens) + max_new_tokens)
                if any(
                    getattr(layer, "is_sliding", False)
                    for layer in decoder.cache.layers
                ):
                    raise ValueError(
                        "Sliding-window rollback requires a model-specific adapter"
                    )
                with decoder:
                    decoder.prefill(
                        input_ids, segment, cancel_event=cancel_event, step=step
                    )
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Request cancelled before generation")
                    output = self.model.generate(
                        input_ids=input_ids,
                        attention_mask=torch.ones_like(input_ids),
                        past_key_values=decoder.cache,
                        max_new_tokens=max_new_tokens,
                        use_cache=True,
                        cache_implementation=None,
                        prefill_chunk_size=None,
                        disable_compile=True,
                        **generation,
                    )
                    sequences = getattr(output, "sequences", output)
                    cached = decoder.finish(sequences[0].tolist())
                receipt = dict(decoder.receipt, resident_bytes=decoder.nbytes())
                return Generation(output, len(tokens), cached, receipt)
            except BaseException:
                # No partial transcript from a failed call may become a later prompt.
                decoder.forget()
                raise

    def forget(self):
        """Release the graph and cache before replacing weights or unloading the model."""
        with self._lock:
            self.decoder.forget()
