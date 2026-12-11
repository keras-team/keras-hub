from keras import ops

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.gemma4.gemma4_backbone import Gemma4Backbone
from keras_hub.src.models.gemma4_unified.gemma4_unified_decoder_block import (
    Gemma4UnifiedTextDecoderBlock,
)


@keras_hub_export("keras_hub.models.Gemma4UnifiedBackbone")
class Gemma4UnifiedBackbone(Gemma4Backbone):
    """Gemma4 Unified (encoder-free) backbone.

    Subclasses `Gemma4Backbone` with three unified-model differences:

    1. Uses `Gemma4UnifiedTextDecoderBlock`: global layers are causal, and
       local (sliding-window) layers allow same-image bidirectional attention
       inside a one-sided sliding window, plus quantized FFW layer calls.
    2. Compacts valid non-padding vision embeddings (`pixel_position_ids >= 0`)
       before interleaving so padding slots from earlier images do not scatter
       onto subsequent image token positions.
    3. Compacts valid audio frames (`audio_mel_mask`) the same way, so clips
       of unequal length in one prompt do not leak padding into later clips.

    For a higher-level object for text generation see
    `keras_hub.models.Gemma4UnifiedCausalLM`.

    Args:
        vocabulary_size: int. The size of the token vocabulary.
        image_size: int or `None`. Stored for configuration compatibility;
            unified models resize dynamically in `Gemma4UnifiedImageConverter`.
            Defaults to `None`.
        num_layers: int. Number of transformer decoder layers.
        num_query_heads: int. Number of query heads per attention layer.
        num_key_value_heads: int. Number of key/value heads (GQA).
        hidden_dim: int. Hidden state dimension at the end of each layer.
        intermediate_dim: int. Intermediate dimension in each FFW sub-block.
        head_dim: int. Per-head dimension in the decoder attention.
        vision_encoder: `keras_hub.models.Gemma4UnifiedVisionEmbedder` or
            `None`. When `None` the model processes no images.
        audio_encoder: `keras_hub.models.Gemma4UnifiedAudioEmbedder` or
            `None`. When `None` the model processes no audio.
        **kwargs: Additional keyword arguments forwarded to `Gemma4Backbone`.

    Examples:

    ```python
    # Load a pretrained Gemma4 Unified backbone.
    model = keras_hub.models.Gemma4UnifiedBackbone.from_preset(
        "gemma4_unified_instruct_12b"
    )

    # Randomly initialized Gemma4 Unified backbone with custom config.
    vision_embedder = keras_hub.models.Gemma4UnifiedVisionEmbedder(
        hidden_dim=3840,
        model_patch_size=48,
        mm_posemb_size=1120,
        num_soft_tokens=280,
    )
    model = keras_hub.models.Gemma4UnifiedBackbone(
        vocabulary_size=262144,
        num_layers=48,
        num_query_heads=16,
        num_key_value_heads=8,
        hidden_dim=3840,
        intermediate_dim=15360,
        head_dim=256,
        vision_encoder=vision_embedder,
        dtype="float32",
    )
    ```
    """

    decoder_block_cls = Gemma4UnifiedTextDecoderBlock

    def __init__(self, vocabulary_size, image_size=None, **kwargs):
        super().__init__(
            vocabulary_size=vocabulary_size, image_size=image_size, **kwargs
        )

    def _get_vision_valid_mask(self, pixel_position_ids):
        return ops.greater_equal(pixel_position_ids[..., 0], 0)

    def _get_audio_valid_mask(self, audio_mel_mask):
        return ops.cast(audio_mel_mask, "bool")

    def default_lora_layer_names(self):
        # The encoder-free embedders have no `query_proj`/`value_proj`, so
        # only the decoder layer names from `Backbone` apply.
        return Backbone.default_lora_layer_names(self)
