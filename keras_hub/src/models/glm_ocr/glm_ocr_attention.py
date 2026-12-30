import keras
from keras import ops

from keras_hub.src.layers.modeling.multimodal_rotary_embedding import (
    MultimodalRotaryEmbedding,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_attention import Qwen3VLAttention


class GlmOcrRotaryEmbedding(MultimodalRotaryEmbedding):
    """Multimodal rotary embedding for GLM-OCR.

    Positions use contiguous frequency sections. Neighbouring feature
    pairs are moved to separate halves before the rotation.

    Args:
        mrope_section: tuple of 3 ints. Number of frequencies for the
            temporal, height and width positions.
        **kwargs: Other arguments for `MultimodalRotaryEmbedding`.

    Call arguments:
        inputs: Tensor of shape `(batch, sequence_length, ..., features)`.
        start_index: Position of the first token when `position_ids` is
            `None`. Defaults to `0`.
        position_ids: Optional int Tensor of shape
            `(batch, 3, sequence_length)` with temporal, height and width
            positions.
        rotary_embeddings: Optional `(cos, sin)` tuple from
            `compute_embeddings()`.

    Returns:
        The rotated tensor with its rotary features in split-half order.
    """

    def __init__(self, mrope_section, **kwargs):
        super().__init__(mrope_section, interleaved=False, **kwargs)

    def call(
        self,
        inputs,
        start_index=0,
        position_ids=None,
        rotary_embeddings=None,
    ):
        self._validate_inputs(inputs)
        rotary_inputs = inputs[..., : self.rotary_dim]
        # Stack and reshape avoid an XLA compilation bug on JAX.
        pairs = ops.stack(
            (rotary_inputs[..., ::2], rotary_inputs[..., 1::2]), axis=-2
        )
        reordered = ops.reshape(pairs, ops.shape(rotary_inputs))
        if inputs.shape[-1] == self.rotary_dim:
            inputs = reordered
        else:
            inputs = ops.concatenate(
                (reordered, inputs[..., self.rotary_dim :]), axis=-1
            )
        return super().call(
            inputs,
            start_index=start_index,
            position_ids=position_ids,
            rotary_embeddings=rotary_embeddings,
        )

    def get_config(self):
        config = super().get_config()
        config.pop("interleaved")
        return config


class GlmOcrAttention(Qwen3VLAttention):
    """Grouped-query attention with GLM-OCR rotary embeddings.

    Args:
        num_query_heads: int. Number of query heads.
        num_key_value_heads: int. Number of key/value heads.
        head_dim: int. Size of each attention head.
        rope_max_wavelength: float. Base of the rotary frequencies.
            Defaults to `10000`.
        mrope_section: tuple of 3 ints. Number of frequencies for the
            temporal, height and width positions. Defaults to `(16, 24, 24)`.
        kernel_initializer: Initializer for projection kernels.
            Defaults to `"glorot_uniform"`.
        dropout: float. Attention dropout rate. Defaults to `0.0`.

    Call arguments:
        hidden_states: Tensor of shape `(batch, seq_len, hidden_dim)`.
        attention_mask: Optional mask of shape `(batch, seq_len, key_len)`.
        cache: Optional key/value cache of shape
            `(batch, 2, max_len, num_key_value_heads, head_dim)`.
        cache_update_index: Index at which to update the cache.
        position_ids: Optional int Tensor of shape `(batch, 3, seq_len)`.
            When `None`, positions start at the cache update index or zero.
        rotary_embeddings: Optional precomputed `(cos, sin)` tuple.
        training: Boolean, whether in training mode.

    Returns:
        The attention output, plus the updated cache if a cache is given.
    """

    def __init__(
        self,
        num_query_heads,
        num_key_value_heads,
        head_dim,
        rope_max_wavelength=10000,
        mrope_section=(16, 24, 24),
        kernel_initializer="glorot_uniform",
        dropout=0.0,
        **kwargs,
    ):
        if "layer_norm_epsilon" in kwargs:
            raise ValueError(
                "`layer_norm_epsilon` is unsupported because GLM-OCR text "
                "attention has no query or key normalization."
            )
        super().__init__(
            num_query_heads=num_query_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            rope_max_wavelength=rope_max_wavelength,
            mrope_section=mrope_section,
            kernel_initializer=kernel_initializer,
            dropout=dropout,
            **kwargs,
        )

    def _make_qk_norm(self, name):
        return keras.layers.Identity(dtype=self.dtype_policy, name=name)

    def _make_rotary_embedding(self):
        return GlmOcrRotaryEmbedding(
            mrope_section=self.mrope_section,
            max_wavelength=self.rope_max_wavelength,
            dtype=self.dtype_policy,
            name="rotary_embedding",
        )

    def get_config(self):
        config = super().get_config()
        config.pop("layer_norm_epsilon")
        return config
