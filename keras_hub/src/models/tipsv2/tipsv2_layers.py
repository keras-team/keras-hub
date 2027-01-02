"""Shared layers for TIPSv2 text encoder.

Implements the building blocks for the TIPSv2 text transformer encoder:
sinusoidal positional embeddings, masked multi-head attention, masked ReLU
MLP, and the text transformer block.

References:
- HF: google/tipsv2-b14 (text_encoder.py)
- GitHub: google-deepmind/tips/pytorch
"""

import math

import keras
from keras import layers
from keras import ops


class TIPSv2SinusoidalPositionEmbedding(keras.layers.Layer):
    """Sinusoidal positional embedding (computed dynamically, no weights).

    Takes an input tensor and returns a position embedding tensor of the
    same shape, computed using TIPSv2's `[sin, cos]` formula. This layer
    broadcasts the embedding to match the input's batch and sequence
    dimensions.

    Args:
        max_sequence_length: int. Maximum nominal sequence length (retained
            in config for serialization; longer sequences are also supported).
        embedding_dim: int. Dimension of the positional embedding.
        min_timescale: int. Minimum timescale. Defaults to `1`.
        max_timescale: int. Maximum timescale. Defaults to `10000`.
    """

    def __init__(
        self,
        max_sequence_length,
        embedding_dim,
        min_timescale=1,
        max_timescale=10000,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.max_sequence_length = max_sequence_length
        self.embedding_dim = embedding_dim
        self.min_timescale = min_timescale
        self.max_timescale = max_timescale
        self.built = True

    def call(self, inputs):
        """Return position embeddings matching input sequence length.

        Args:
            inputs: Tensor of shape `(B, seq_len, D)`.

        Returns:
            Tensor of shape `(B, seq_len, D)` with position embeddings.
        """
        seq_length = ops.shape(inputs)[-2]
        num_timescales = self.embedding_dim // 2
        log_timescale_increment = math.log(
            float(self.max_timescale) / float(self.min_timescale)
        ) / max(num_timescales - 1, 1)

        inv_timescales = self.min_timescale * ops.exp(
            ops.cast(ops.arange(num_timescales), "float32")
            * (-log_timescale_increment)
        )
        position = ops.cast(ops.arange(seq_length), "float32")[:, None]
        scaled_time = position * inv_timescales[None, :]
        signal = ops.concatenate(
            [ops.sin(scaled_time), ops.cos(scaled_time)], axis=-1
        )
        if self.embedding_dim % 2 != 0:
            signal = ops.pad(signal, [[0, 0], [0, 1]])
        signal = ops.cast(signal, self.compute_dtype)
        return ops.broadcast_to(signal, ops.shape(inputs))

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "max_sequence_length": self.max_sequence_length,
                "embedding_dim": self.embedding_dim,
                "min_timescale": self.min_timescale,
                "max_timescale": self.max_timescale,
            }
        )
        return config


class TIPSv2TextMLP(keras.layers.Layer):
    """Text encoder MLP with ReLU activation and padding mask support.

    The padding mask is applied after both the activation and the
    output projection, matching the HF reference behavior.

    Args:
        mlp_dim: int. Hidden dimension.
        d_model: int. Input/output dimension.
    """

    def __init__(self, mlp_dim, d_model, **kwargs):
        super().__init__(**kwargs)
        self.mlp_dim = mlp_dim
        self.d_model = d_model

    def build(self, input_shape):
        self.c_fc = layers.Dense(
            self.mlp_dim,
            dtype=self.dtype_policy,
            name="c_fc",
        )
        self.c_fc.build(input_shape)
        self.c_proj = layers.Dense(
            self.d_model,
            dtype=self.dtype_policy,
            name="c_proj",
        )
        self.c_proj.build((*input_shape[:-1], self.mlp_dim))
        self.built = True

    def call(self, inputs, mask):
        """Apply MLP with masking.

        Args:
            inputs: Tensor of shape `(B, seq_len, D)`.
            mask: Tensor of shape `(B, seq_len)` with 1 for valid, 0 for
                padding.
        """
        x = self.c_fc(inputs)
        x = ops.relu(x)
        x = x * mask[..., None]  # First masking.
        x = self.c_proj(x)
        x = x * mask[..., None]  # Second masking.
        return x

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "mlp_dim": self.mlp_dim,
                "d_model": self.d_model,
            }
        )
        return config


class TIPSv2TextAttention(keras.layers.Layer):
    """Multi-head attention for the TIPSv2 text encoder.

    Uses a fused in_proj (Q/K/V concatenated) and applies a padding mask.
    Padded keys are masked inside `keras.layers.Softmax`, which keeps rows
    where every key is padded finite.

    Args:
        d_model: int. Model dimension. Must be divisible by `num_heads`.
        num_heads: int. Number of attention heads.
    """

    def __init__(self, d_model, num_heads, **kwargs):
        if d_model % num_heads != 0:
            raise ValueError(
                "`d_model` must be divisible by `num_heads`. "
                f"Received: d_model={d_model}, num_heads={num_heads}"
            )
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim**-0.5

    def build(self, x_shape, mask_shape=None):
        # Fused in_proj for Q, K, V.
        self.in_proj = layers.Dense(
            self.d_model * 3,
            dtype=self.dtype_policy,
            name="in_proj",
        )
        self.in_proj.build(x_shape)
        self.out_proj = layers.Dense(
            self.d_model,
            dtype=self.dtype_policy,
            name="out_proj",
        )
        self.out_proj.build((*x_shape[:-1], self.d_model))
        self._softmax = keras.layers.Softmax(
            axis=-1,
            dtype="float32",
            name="attention_softmax",
        )
        self.built = True

    def call(self, x, mask):
        """Apply masked multi-head attention.

        Args:
            x: Tensor of shape `(B, seq_len, D_in)`.
            mask: Tensor of shape `(B, seq_len)` with 1 for valid, 0 for
                padding.
        """
        shape = ops.shape(x)
        b, seq_len = shape[0], shape[1]

        qkv = self.in_proj(x)  # (B, seq, 3*D)
        qkv = ops.reshape(qkv, (b, seq_len, 3, self.num_heads, self.head_dim))
        qkv = ops.transpose(qkv, (2, 0, 3, 1, 4))  # (3, B, H, S, Dh)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * ops.cast(self.scale, q.dtype)
        attn = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2)))  # (B, H, S, S)

        # Mask padded keys. mask: (B, seq) -> (B, 1, 1, seq).
        attn = self._softmax(attn, mask=mask[:, None, None, :])
        attn = ops.cast(attn, self.compute_dtype)
        x = ops.matmul(attn, v)  # (B, H, S, Dh)
        x = ops.transpose(x, (0, 2, 1, 3))  # (B, S, H, Dh)
        x = ops.reshape(x, (b, seq_len, self.d_model))

        x = self.out_proj(x)
        return x

    def compute_output_shape(self, x_shape, mask_shape=None):
        return (*x_shape[:-1], self.d_model)

    def compute_output_spec(self, x, mask):
        return keras.KerasTensor(
            shape=self.compute_output_shape(x.shape, mask.shape),
            dtype=self.compute_dtype,
        )

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "d_model": self.d_model,
                "num_heads": self.num_heads,
            }
        )
        return config


class TIPSv2TextBlock(keras.layers.Layer):
    """Transformer block for the TIPSv2 text encoder.

    Pre-norm architecture with masked attention and masked MLP.

    Args:
        d_model: int. Model dimension.
        num_heads: int. Number of attention heads.
        mlp_dim: int. MLP hidden dimension.
    """

    def __init__(self, d_model, num_heads, mlp_dim, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim

    def build(self, input_shape):
        self.ln_1 = layers.LayerNormalization(
            epsilon=1e-5, dtype=self.dtype_policy, name="ln_1"
        )
        self.ln_1.build(input_shape)

        self.attn = TIPSv2TextAttention(
            d_model=self.d_model,
            num_heads=self.num_heads,
            dtype=self.dtype_policy,
            name="attn",
        )
        self.attn.build(input_shape)

        self.ln_2 = layers.LayerNormalization(
            epsilon=1e-5, dtype=self.dtype_policy, name="ln_2"
        )
        self.ln_2.build(input_shape)

        self.mlp = TIPSv2TextMLP(
            mlp_dim=self.mlp_dim,
            d_model=self.d_model,
            dtype=self.dtype_policy,
            name="mlp",
        )
        self.mlp.build(input_shape)
        self.built = True

    def call(self, x, mask):
        x = x + self.attn(self.ln_1(x), mask)
        x = x + self.mlp(self.ln_2(x), mask)
        return x

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "d_model": self.d_model,
                "num_heads": self.num_heads,
                "mlp_dim": self.mlp_dim,
            }
        )
        return config
