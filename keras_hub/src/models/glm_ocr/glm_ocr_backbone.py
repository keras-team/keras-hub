from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.glm_ocr.glm_ocr_attention import GlmOcrRotaryEmbedding
from keras_hub.src.models.glm_ocr.glm_ocr_decoder import (
    GlmOcrTransformerDecoder,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_backbone import Qwen3VLBackbone


@keras_hub_export("keras_hub.models.GlmOcrBackbone")
class GlmOcrBackbone(Qwen3VLBackbone):
    """The GLM-OCR Transformer backbone.

    A causal text decoder uses contiguous multimodal rotary sections.
    When a vision encoder is provided, image features replace the token
    embeddings at the supplied vision indices.

    Args:
        vocabulary_size: int. The size of the token vocabulary.
        num_layers: int. The number of transformer layers.
        num_query_heads: int. The number of query attention heads.
        num_key_value_heads: int. The number of key and value attention heads.
        head_dim: int. The size of each attention head.
        hidden_dim: int. The size of the transformer hidden dimension.
        intermediate_dim: int. The feed-forward intermediate dimension.
        rope_max_wavelength: float. The base of the rotary frequencies.
            Defaults to `10000`.
        layer_norm_epsilon: float. Epsilon of the text RMSNorm layers.
            Defaults to `1e-5`.
        dropout: float. Attention dropout rate. Defaults to `0.0`.
        tie_word_embeddings: bool. Whether the output projection shares the
            token embedding. Defaults to `False`.
        mrope_section: tuple of 3 ints. The number of rotary frequencies for
            the temporal, height and width channels. Defaults to `(16, 24, 24)`.
        vision_encoder: `GlmOcrVisionEncoder` or `None`. Its output width must
            equal `hidden_dim`. Defaults to `None`.
        dtype: string or `keras.mixed_precision.DTypePolicy`. The dtype to use
            for computations and weights. Defaults to `None`, the global policy.

    Call arguments:
        token_ids: int tensor `(batch, seq_len)`.
        padding_mask: int tensor `(batch, seq_len)` with 1 for valid tokens.
        position_ids: int tensor `(batch, seq_len, 3)` with the temporal,
            height and width positions. Defaults to plain 1D positions.
        pixel_values: float tensor `(batch, num_patches, frames, patch_size,
            patch_size, in_channels)`. A still image can have one frame.
        image_grid_thw: int tensor `(batch, num_images, 3)`.
        vision_indices: int tensor `(batch, num_vision_tokens)` giving the
            positions to replace within each sample. Provide all three vision
            inputs together or omit them for a text-only call.

    Returns:
        The last hidden states with shape `(batch, seq_len, hidden_dim)`.

    Examples:

    ```python
    import keras
    import keras_hub

    config = dict(
        vocabulary_size=16,
        num_layers=1,
        num_query_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        hidden_dim=16,
        intermediate_dim=32,
        mrope_section=(2, 1, 1),
    )
    text_inputs = {
        "token_ids": keras.ops.convert_to_tensor([[1, 2, 3]]),
        "padding_mask": keras.ops.ones((1, 3), dtype="int32"),
    }

    # Pretrained GLM-OCR backbone.
    model = keras_hub.models.GlmOcrBackbone.from_preset("hf://zai-org/GLM-OCR")
    model(text_inputs)

    # Randomly initialized backbones with a custom config.
    text_model = keras_hub.models.GlmOcrBackbone(**config)
    text_model(text_inputs)

    encoder = keras_hub.models.GlmOcrVisionEncoder(
        depth=1,
        hidden_size=16,
        num_heads=2,
        intermediate_size=24,
        out_hidden_size=16,
        patch_size=2,
    )
    model = keras_hub.models.GlmOcrBackbone(**config, vision_encoder=encoder)
    model({
        **text_inputs,
        "pixel_values": keras.ops.ones((1, 4, 1, 2, 2, 3)),
        "image_grid_thw": keras.ops.convert_to_tensor([[[1, 2, 2]]]),
        "vision_indices": keras.ops.convert_to_tensor([[1]]),
    })
    ```
    """

    def __init__(
        self,
        vocabulary_size,
        num_layers,
        num_query_heads,
        num_key_value_heads,
        head_dim,
        hidden_dim,
        intermediate_dim,
        rope_max_wavelength=10000,
        layer_norm_epsilon=1e-5,
        dropout=0.0,
        tie_word_embeddings=False,
        mrope_section=(16, 24, 24),
        vision_encoder=None,
        dtype=None,
        **kwargs,
    ):
        super().__init__(
            vocabulary_size=vocabulary_size,
            num_layers=num_layers,
            num_query_heads=num_query_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            hidden_dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            rope_max_wavelength=rope_max_wavelength,
            layer_norm_epsilon=layer_norm_epsilon,
            dropout=dropout,
            tie_word_embeddings=tie_word_embeddings,
            mrope_section=mrope_section,
            vision_encoder=vision_encoder,
            dtype=dtype,
            **kwargs,
        )

    def _make_rotary_embedding(self, **kwargs):
        """Create the GLM-OCR rotary embedding layer."""
        return GlmOcrRotaryEmbedding(**kwargs)

    def _make_decoder_layer(self, **kwargs):
        """Create one GLM-OCR transformer decoder layer."""
        return GlmOcrTransformerDecoder(**kwargs)
