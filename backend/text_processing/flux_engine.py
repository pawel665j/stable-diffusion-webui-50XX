"""Flux/SD3.5 T5-XXL text processing engine — thin wrapper around T5TextProcessingEngine."""

from backend.text_processing.t5_engine import T5TextProcessingEngine


class T5XXLEngine(T5TextProcessingEngine):
    """T5-XXL engine for Flux, SD3.5, Chroma models.

    Accepts an optional ``is_chroma`` argument (ignored) for API compatibility
    with callers that pass it unconditionally.
    """

    def __init__(self, text_encoder, tokenizer, emphasis_name="Original", min_length=256, is_chroma=False):
        super().__init__(
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            emphasis_name=emphasis_name,
            min_length=min_length,
        )
