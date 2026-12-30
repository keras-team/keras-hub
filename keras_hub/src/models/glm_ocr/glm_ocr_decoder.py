from keras_hub.src.models.glm_ocr.glm_ocr_attention import GlmOcrAttention
from keras_hub.src.models.qwen3_vl.qwen3_vl_decoder import (
    Qwen3VLTransformerDecoder,
)
from keras_hub.src.utils.keras_utils import clone_initializer


class GlmOcrTransformerDecoder(Qwen3VLTransformerDecoder):
    """A Transformer decoder layer for the GLM-OCR text model.

    Applies RMS normalization before and after attention and the
    feed-forward network, on each residual branch.

    Args:
        intermediate_dim: int. Hidden size of the feed-forward network.
        head_dim: int. Size of each attention head.
        num_query_heads: int. Number of query heads.
        num_key_value_heads: int. Number of key/value heads.
        rope_max_wavelength: float. Base of the rotary frequencies.
            Defaults to `10000`.
        mrope_section: tuple of 3 ints. Number of frequencies for the
            temporal, height and width positions. Defaults to `(16, 24, 24)`.
        layer_norm_epsilon: float. Epsilon for RMS normalization.
            Defaults to `1e-5`.
        activation: Activation of the feed-forward gate. Defaults to `"silu"`.
        kernel_initializer: Initializer for dense kernels.
            Defaults to `"glorot_uniform"`.
        dropout: float. Attention dropout rate. Defaults to `0.0`.

    Call arguments:
        decoder_sequence: Tensor of shape `(batch, seq_len, hidden_dim)`.
        decoder_padding_mask: Optional decoder padding mask.
        decoder_attention_mask: Optional decoder attention mask.
        self_attention_cache: Optional key/value cache.
        self_attention_cache_update_index: Index at which to update the cache.
        position_ids: Optional int Tensor of shape `(batch, 3, seq_len)`.
            When `None`, positions start at the cache update index or zero.
        rotary_embeddings: Optional precomputed `(cos, sin)` tuple.
        training: Boolean, whether in training mode.

    Returns:
        The decoder output, plus the updated cache if a cache is given.
    """

    def __init__(
        self,
        intermediate_dim,
        head_dim,
        num_query_heads,
        num_key_value_heads,
        rope_max_wavelength=10000,
        mrope_section=(16, 24, 24),
        layer_norm_epsilon=1e-5,
        activation="silu",
        kernel_initializer="glorot_uniform",
        dropout=0.0,
        **kwargs,
    ):
        super().__init__(
            intermediate_dim=intermediate_dim,
            head_dim=head_dim,
            num_query_heads=num_query_heads,
            num_key_value_heads=num_key_value_heads,
            rope_max_wavelength=rope_max_wavelength,
            mrope_section=mrope_section,
            layer_norm_epsilon=layer_norm_epsilon,
            activation=activation,
            kernel_initializer=kernel_initializer,
            dropout=dropout,
            **kwargs,
        )

    def build(self, decoder_sequence_shape):
        super().build(decoder_sequence_shape)
        self._post_self_attn_layernorm = self._make_layer_norm(
            "post_self_attn_layernorm"
        )
        self._post_self_attn_layernorm.build(decoder_sequence_shape)
        self._post_mlp_layernorm = self._make_layer_norm("post_mlp_layernorm")
        self._post_mlp_layernorm.build(decoder_sequence_shape)

    def _make_self_attention(self):
        return GlmOcrAttention(
            num_query_heads=self.num_query_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            rope_max_wavelength=self.rope_max_wavelength,
            mrope_section=self.mrope_section,
            kernel_initializer=clone_initializer(self.kernel_initializer),
            dropout=self.dropout,
            dtype=self.dtype_policy,
            name="self_attention",
        )

    def _apply_attention_output_norm(self, x):
        return self._post_self_attn_layernorm(x)

    def _apply_feedforward_output_norm(self, x):
        return self._post_mlp_layernorm(x)
