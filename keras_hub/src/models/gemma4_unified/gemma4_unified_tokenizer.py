from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.gemma4.gemma4_tokenizer import Gemma4Tokenizer
from keras_hub.src.models.gemma4_unified.gemma4_unified_backbone import (
    Gemma4UnifiedBackbone,
)

# Gemma 4 chat/tool control tokens registered as special tokens whenever
# present in the tokenizer vocabulary so generate_postprocess() strips them.
_CONTROL_TOKENS = (
    ("<|channel>", "soc_token"),
    ("<channel|>", "eoc_token"),
    ("<|turn>", "sot_token"),
    ("<turn|>", "eot_token"),
    ("<|think|>", "think_token"),
    ("<|tool_call>", "stc_token"),
    ("<tool_call|>", "etc_token"),
    ("<|tool>", "std_token"),
    ("<tool|>", "etd_token"),
    ("<|tool_response>", "str_token"),
    ("<tool_response|>", "etr_token"),
    ('<|"|>', "escape_token"),
)


@keras_hub_export(
    [
        "keras_hub.tokenizers.Gemma4UnifiedTokenizer",
        "keras_hub.models.Gemma4UnifiedTokenizer",
    ]
)
class Gemma4UnifiedTokenizer(Gemma4Tokenizer):
    """Gemma4 Unified tokenizer.

    Subclasses `Gemma4Tokenizer` for `Gemma4UnifiedBackbone` presets with
    `has_audio_tokens=True` by default and optional registration of Gemma 4
    chat/tool control tokens present in the vocabulary.

    Args:
        proto: Either a `string` path to a SentencePiece proto file, or a
            `bytes` object with a serialized SentencePiece proto.
        has_vision_tokens: bool. If `True`, register special vision tokens.
            Defaults to `True`.
        has_audio_tokens: bool. If `True`, register special audio tokens.
            Defaults to `True`.
        has_video_tokens: bool. If `True`, register special video tokens.
            Defaults to `True`.
        **kwargs: Additional keyword arguments forwarded to `Gemma4Tokenizer`.

    Examples:

    ```python
    import keras_hub

    tokenizer = keras_hub.models.Gemma4UnifiedTokenizer.from_preset(
        "gemma4_unified_instruct_12b"
    )
    tokenizer("The quick brown fox jumped.")
    ```
    """

    backbone_cls = Gemma4UnifiedBackbone

    def __init__(
        self,
        proto,
        has_vision_tokens=True,
        has_audio_tokens=True,
        has_video_tokens=True,
        **kwargs,
    ):
        super().__init__(
            proto=proto,
            has_vision_tokens=has_vision_tokens,
            has_audio_tokens=has_audio_tokens,
            has_video_tokens=has_video_tokens,
            **kwargs,
        )

    def _update_special_token_ids(self):
        super()._update_special_token_ids()
        vocab = set(self.get_vocabulary())
        registered = set(getattr(self, "_special_token_attrs", []))
        for token, attr_name in _CONTROL_TOKENS:
            if token in vocab and attr_name not in registered:
                self._add_special_token(token, attr_name)
                registered.add(attr_name)
