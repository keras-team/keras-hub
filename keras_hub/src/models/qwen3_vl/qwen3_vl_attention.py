import math

import keras
from keras import ops

from keras_hub.src.layers.modeling.multimodal_rotary_embedding import (
    MultimodalRotaryEmbedding,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_layers import Qwen3VLLayerNorm
from keras_hub.src.utils.keras_utils import clone_initializer
from keras_hub.src.utils.keras_utils import fused_attention_op_available


class Qwen3VLAttention(keras.layers.Layer):
    """Grouped-query attention with interleaved multimodal RoPE.

    Queries and keys are RMS-normalized per head before rotary embedding,
    as in Qwen3. Rotary frequencies are shared across all of `head_dim`, and
    the temporal, height and width position channels are interleaved over
    the frequencies (`T, H, W, T, H, W, ...`) following HF's
    `apply_interleaved_mrope`.

    Args:
        num_query_heads: int. Number of query heads.
        num_key_value_heads: int. Number of key/value heads.
        head_dim: int. Size of each attention head.
        rope_max_wavelength: float. Base of the rotary frequencies.
            Defaults to `5000000.0`.
        mrope_section: list of 3 ints. Number of frequencies used by the
            temporal, height and width channels. Must sum to `head_dim / 2`.
            Defaults to `(24, 20, 20)`.
        kernel_initializer: Initializer for the projection kernels.
            Defaults to `"glorot_uniform"`.
        dropout: float. Dropout rate applied to the attention probabilities,
            as in HF. Defaults to `0.0`.
        layer_norm_epsilon: float. Epsilon of the query and key RMSNorm.
            Defaults to `1e-6`.

    Call arguments:
        hidden_states: Tensor of shape `(batch, seq_len, hidden_dim)`.
        attention_mask: Optional tensor of shape `(batch, seq_len, key_len)`.
        cache: Optional key/value cache of shape
            `(batch, 2, max_len, num_key_value_heads, head_dim)`.
        cache_update_index: Index at which the cache is updated.
        position_ids: Optional int Tensor of shape `(batch, 3, seq_len)`
            holding the T, H and W positions of `hidden_states`. When `None`,
            positions are `cache_update_index + arange(seq_len)` on all three
            channels.
        rotary_embeddings: Optional `(cos, sin)` tuple from
            `MultimodalRotaryEmbedding.compute_embeddings`. Computed from
            `position_ids` when `None`.
        training: Boolean, whether in training mode.

    Returns:
        The attention output, plus the updated cache if `cache` is given.
    """

    def __init__(
        self,
        num_query_heads,
        num_key_value_heads,
        head_dim,
        rope_max_wavelength=5000000.0,
        mrope_section=(24, 20, 20),
        kernel_initializer="glorot_uniform",
        dropout=0.0,
        layer_norm_epsilon=1e-6,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if 2 * sum(mrope_section) != head_dim:
            raise ValueError(
                "`mrope_section` must sum to `head_dim / 2`. Received: "
                f"mrope_section={mrope_section}, head_dim={head_dim}"
            )
        if num_query_heads % num_key_value_heads:
            raise ValueError(
                "`num_query_heads` must be a multiple of "
                "`num_key_value_heads`. Received: "
                f"num_query_heads={num_query_heads}, "
                f"num_key_value_heads={num_key_value_heads}"
            )
        self.num_query_heads = num_query_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.rope_max_wavelength = rope_max_wavelength
        self.mrope_section = list(mrope_section)
        self.kernel_initializer = keras.initializers.get(
            clone_initializer(kernel_initializer)
        )
        self.dropout = dropout
        self.layer_norm_epsilon = layer_norm_epsilon
        self.num_key_value_groups = num_query_heads // num_key_value_heads

    def build(self, inputs_shape):
        hidden_dim = inputs_shape[-1]
        self._inv_norm_factor = 1.0 / math.sqrt(self.head_dim)
        self._query_dense = keras.layers.EinsumDense(
            equation="bqm,muh->bquh",
            output_shape=(None, self.num_query_heads, self.head_dim),
            kernel_initializer=clone_initializer(self.kernel_initializer),
            dtype=self.dtype_policy,
            name="query",
        )
        self._query_dense.build(inputs_shape)
        self._query_norm = self._make_qk_norm("query_norm")
        self._query_norm.build((None, None, None, self.head_dim))
        self._key_dense = keras.layers.EinsumDense(
            equation="bkm,mvh->bkvh",
            output_shape=(None, self.num_key_value_heads, self.head_dim),
            kernel_initializer=clone_initializer(self.kernel_initializer),
            dtype=self.dtype_policy,
            name="key",
        )
        self._key_dense.build(inputs_shape)
        self._key_norm = self._make_qk_norm("key_norm")
        self._key_norm.build((None, None, None, self.head_dim))
        self._value_dense = keras.layers.EinsumDense(
            equation="bkm,mvh->bkvh",
            output_shape=(None, self.num_key_value_heads, self.head_dim),
            kernel_initializer=clone_initializer(self.kernel_initializer),
            dtype=self.dtype_policy,
            name="value",
        )
        self._value_dense.build(inputs_shape)
        self._softmax = keras.layers.Softmax(
            axis=-1, dtype="float32", name="attention_softmax"
        )
        self._dropout_layer = keras.layers.Dropout(
            rate=self.dropout, dtype=self.dtype_policy
        )
        self._output_dense = keras.layers.EinsumDense(
            equation="bquh,uhm->bqm",
            output_shape=(None, hidden_dim),
            kernel_initializer=clone_initializer(self.kernel_initializer),
            dtype=self.dtype_policy,
            name="attention_output",
        )
        self._output_dense.build(
            (None, None, self.num_query_heads, self.head_dim)
        )
        self._rotary_embedding = self._make_rotary_embedding()
        self._rotary_embedding.build(
            (None, None, self.num_query_heads, self.head_dim)
        )
        self.built = True

    def _make_qk_norm(self, name):
        """Create a query or key normalization layer."""
        return Qwen3VLLayerNorm(
            epsilon=self.layer_norm_epsilon,
            dtype=self.dtype_policy,
            name=name,
        )

    def _make_rotary_embedding(self):
        """Create the rotary embedding layer."""
        return MultimodalRotaryEmbedding(
            mrope_section=self.mrope_section,
            max_wavelength=self.rope_max_wavelength,
            dtype=self.dtype_policy,
            name="rotary_embedding",
        )

    def call(
        self,
        hidden_states,
        attention_mask=None,
        cache=None,
        cache_update_index=None,
        position_ids=None,
        rotary_embeddings=None,
        training=None,
    ):
        start_index = (
            cache_update_index if cache_update_index is not None else 0
        )
        if rotary_embeddings is None:
            rotary_embeddings = self._rotary_embedding.compute_embeddings(
                position_ids,
                sequence_length=ops.shape(hidden_states)[1],
                start_index=start_index,
            )
        query = self._query_norm(self._query_dense(hidden_states))
        query = self._rotary_embedding(
            query, rotary_embeddings=rotary_embeddings
        )

        def _compute_key_value(x):
            key = self._key_norm(self._key_dense(x))
            key = self._rotary_embedding(
                key, rotary_embeddings=rotary_embeddings
            )
            return key, self._value_dense(x)

        if cache is not None:
            key_cache = cache[:, 0, ...]
            value_cache = cache[:, 1, ...]
            if cache_update_index is None:
                key = key_cache
                value = value_cache
            else:
                key_update, value_update = _compute_key_value(hidden_states)
                start = [0, cache_update_index, 0, 0]
                key = ops.slice_update(key_cache, start, key_update)
                value = ops.slice_update(value_cache, start, value_update)
                cache = ops.stack((key, value), axis=1)
        else:
            if cache_update_index is not None:
                raise ValueError(
                    "`cache_update_index` should not be set if `cache` is "
                    f"`None`. Received: cache={cache}, "
                    f"cache_update_index={cache_update_index}"
                )
            key, value = _compute_key_value(hidden_states)

        attention_output = self._compute_attention(
            query, key, value, attention_mask, training=training
        )
        attention_output = self._output_dense(attention_output)
        if cache is not None:
            return attention_output, cache
        return attention_output

    def _compute_attention(
        self, query, key, value, attention_mask=None, training=None
    ):
        # `key` and `value` keep their `num_key_value_heads` heads. Both
        # paths share each one across its group of query heads instead of
        # repeating the cache.
        use_dropout = self.dropout > 0 and training
        if fused_attention_op_available() and not use_dropout:
            if attention_mask is not None:
                attention_mask = ops.cast(
                    ops.expand_dims(attention_mask, axis=1), "bool"
                )
            return ops.dot_product_attention(
                query,
                key,
                value,
                mask=attention_mask,
                scale=self._inv_norm_factor,
            )
        batch_size, query_len = ops.shape(query)[0], ops.shape(query)[1]
        # Query head `n` uses key/value head `n // num_key_value_groups`.
        query = ops.reshape(
            query,
            (
                batch_size,
                query_len,
                self.num_key_value_heads,
                self.num_key_value_groups,
                self.head_dim,
            ),
        )
        scores = ops.einsum("bqkgh,bskh->bkgqs", query, key)
        scores = scores * ops.cast(self._inv_norm_factor, self.compute_dtype)
        if attention_mask is not None:
            scores = self._softmax(scores, attention_mask[:, None, None])
        else:
            scores = self._softmax(scores)
        # Dropout on the attention probabilities, as in HF.
        scores = self._dropout_layer(scores, training=training)
        scores = ops.cast(scores, self.compute_dtype)
        output = ops.einsum("bkgqs,bskh->bqkgh", scores, value)
        return ops.reshape(
            output,
            (batch_size, query_len, self.num_query_heads, self.head_dim),
        )

    def compute_output_spec(
        self,
        hidden_states,
        attention_mask=None,
        cache=None,
        cache_update_index=None,
        position_ids=None,
        rotary_embeddings=None,
        training=None,
    ):
        output = keras.KerasTensor(
            hidden_states.shape, dtype=self.compute_dtype
        )
        if cache is None:
            if cache_update_index is not None:
                raise ValueError(
                    "`cache_update_index` should not be set if `cache` is "
                    f"`None`. Received: cache={cache}, "
                    f"cache_update_index={cache_update_index}"
                )
            return output
        return output, keras.KerasTensor(cache.shape, dtype=self.compute_dtype)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "num_query_heads": self.num_query_heads,
                "num_key_value_heads": self.num_key_value_heads,
                "head_dim": self.head_dim,
                "rope_max_wavelength": self.rope_max_wavelength,
                "mrope_section": self.mrope_section,
                "kernel_initializer": keras.initializers.serialize(
                    self.kernel_initializer
                ),
                "dropout": self.dropout,
                "layer_norm_epsilon": self.layer_norm_epsilon,
            }
        )
        return config
