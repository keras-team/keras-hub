import keras
from keras import ops

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.dinov3.dinov3_layers import DINOV3GatedMLP
from keras_hub.src.models.qwen3_vl.qwen3_vl_layers import Qwen3VLLayerNorm
from keras_hub.src.models.qwen3_vl.qwen3_vl_vision_encoder import (
    Qwen3VLVisionAttention,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_vision_encoder import (
    Qwen3VLVisionBlock,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_vision_encoder import (
    Qwen3VLVisionFrameMask,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_vision_encoder import (
    Qwen3VLVisionPatchEmbedding,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_vision_encoder import (
    Qwen3VLVisionRotary,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_vision_encoder import (
    Qwen3VLVisionTokenLayout,
)


class GlmOcrVisionAttention(Qwen3VLVisionAttention):
    """Vision self-attention with per-head query and key RMS normalization.

    Args:
        hidden_size: int. Embedding dimension.
        num_heads: int. Number of attention heads.
        layer_norm_epsilon: float. RMS normalization epsilon. Defaults to
            `1e-5`.

    Call arguments:
        x: Tensor `(batch, num_patches, hidden_size)`.
        cos: Rotary cosine table for the patches.
        sin: Rotary sine table for the patches.
        frame_id: Int tensor with the frame of every patch.
        frame_mask: Optional precomputed attention mask built from
            `frame_id`.

    Returns:
        Tensor `(batch, num_patches, hidden_size)`.
    """

    def __init__(
        self, hidden_size, num_heads, layer_norm_epsilon=1e-5, **kwargs
    ):
        super().__init__(hidden_size, num_heads, **kwargs)
        self.layer_norm_epsilon = layer_norm_epsilon
        self.q_norm = Qwen3VLLayerNorm(
            epsilon=layer_norm_epsilon, dtype=self.dtype_policy, name="q_norm"
        )
        self.k_norm = Qwen3VLLayerNorm(
            epsilon=layer_norm_epsilon, dtype=self.dtype_policy, name="k_norm"
        )

    def build(self, input_shape):
        head_shape = (*input_shape[:-1], self.num_heads, self.head_dim)
        self.q_norm.build(head_shape)
        self.k_norm.build(head_shape)
        super().build(input_shape)

    def _normalize_qk(self, q, k):
        return self.q_norm(q), self.k_norm(k)

    def get_config(self):
        config = super().get_config()
        config["layer_norm_epsilon"] = self.layer_norm_epsilon
        return config


class GlmOcrVisionBlock(Qwen3VLVisionBlock):
    """Vision transformer block with RMS normalization and a SwiGLU MLP.

    Args:
        hidden_size: int. Embedding dimension.
        num_heads: int. Number of attention heads.
        intermediate_size: int. MLP hidden dimension.
        layer_norm_epsilon: float. RMS normalization epsilon. Defaults to
            `1e-5`.

    Call arguments:
        x: Tensor `(batch, num_patches, hidden_size)`.
        cos: Rotary cosine table for the patches.
        sin: Rotary sine table for the patches.
        frame_id: Int tensor with the frame of every patch.
        frame_mask: Optional precomputed attention mask built from
            `frame_id`.

    Returns:
        Tensor `(batch, num_patches, hidden_size)`.
    """

    def __init__(
        self,
        hidden_size,
        num_heads,
        intermediate_size,
        layer_norm_epsilon=1e-5,
        **kwargs,
    ):
        super().__init__(
            hidden_size,
            num_heads,
            intermediate_size,
            layer_norm_epsilon=layer_norm_epsilon,
            **kwargs,
        )

    def _make_layer_norm(self, name):
        return Qwen3VLLayerNorm(
            epsilon=self.layer_norm_epsilon,
            dtype=self.dtype_policy,
            name=name,
        )

    def _make_self_attention(self):
        return GlmOcrVisionAttention(
            self.hidden_size,
            self.num_heads,
            layer_norm_epsilon=self.layer_norm_epsilon,
            dtype=self.dtype_policy,
            name="attn",
        )

    def _make_mlp(self):
        return DINOV3GatedMLP(
            self.hidden_size,
            self.intermediate_size,
            activation="silu",
            use_bias=True,
            dtype=self.dtype_policy,
            name="mlp",
        )


class GlmOcrVisionPatchMerger(keras.layers.Layer):
    """Merge each spatial window into one vision token.

    Args:
        hidden_size: int. Patch embedding dimension.
        out_hidden_size: int. Output embedding dimension.
        intermediate_size: int. MLP hidden dimension.
        spatial_merge_size: int. Side length of the merge window.

    Call arguments:
        x: Tensor `(batch, num_patches, hidden_size)` in merge-window-major
            order.

    Returns:
        The merged feature tensor of shape
        `(batch, num_patches // spatial_merge_size**2, out_hidden_size)`.
    """

    def __init__(
        self,
        hidden_size,
        out_hidden_size,
        intermediate_size,
        spatial_merge_size,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.out_hidden_size = out_hidden_size
        self.intermediate_size = intermediate_size
        self.spatial_merge_size = spatial_merge_size
        self.downsample = keras.layers.EinsumDense(
            "bnpqc,pqch->bnh",
            output_shape=(None, out_hidden_size),
            bias_axes="h",
            dtype=self.dtype_policy,
            name="downsample",
        )
        self.proj = keras.layers.Dense(
            out_hidden_size,
            use_bias=False,
            dtype=self.dtype_policy,
            name="proj",
        )
        self.post_projection_norm = keras.layers.LayerNormalization(
            epsilon=1e-5, dtype=self.dtype_policy, name="post_projection_norm"
        )
        self.mlp = DINOV3GatedMLP(
            out_hidden_size,
            intermediate_size,
            activation="silu",
            use_bias=False,
            dtype=self.dtype_policy,
            name="mlp",
        )

    def build(self, input_shape):
        merge = self.spatial_merge_size
        self.downsample.build((None, None, merge, merge, self.hidden_size))
        projected_shape = (None, None, self.out_hidden_size)
        self.proj.build(projected_shape)
        self.post_projection_norm.build(projected_shape)
        self.mlp.build(projected_shape)
        super().build(input_shape)

    def call(self, x):
        batch, num_patches, _ = ops.shape(x)
        merge = self.spatial_merge_size
        merged_count = num_patches // merge**2
        x = ops.reshape(
            x, (batch, merged_count, merge, merge, self.hidden_size)
        )
        x = self.downsample(x)
        x = self.post_projection_norm(self.proj(x))
        return self.mlp(ops.gelu(x, approximate=False))

    def compute_output_spec(self, x):
        batch, num_patches, _ = x.shape
        if num_patches is not None:
            num_patches //= self.spatial_merge_size**2
        return keras.KerasTensor(
            (batch, num_patches, self.out_hidden_size), dtype=self.compute_dtype
        )

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "hidden_size": self.hidden_size,
                "out_hidden_size": self.out_hidden_size,
                "intermediate_size": self.intermediate_size,
                "spatial_merge_size": self.spatial_merge_size,
            }
        )
        return config


@keras_hub_export("keras_hub.models.GlmOcrVisionEncoder")
class GlmOcrVisionEncoder(Backbone):
    """Encode packed image patches as merged vision tokens.

    Args:
        depth: int. Number of vision transformer blocks.
        hidden_size: int. Patch embedding dimension.
        num_heads: int. Number of attention heads.
        intermediate_size: int. Hidden dimension of each block's MLP.
        out_hidden_size: int. Output embedding dimension.
        patch_size: int. Spatial side length of a patch. Defaults to `14`.
        temporal_patch_size: int. Number of frames per patch. Defaults to `2`.
        in_channels: int. Number of input channels. Defaults to `3`.
        spatial_merge_size: int. Side length of a merge window in patches.
            Defaults to `2`.
        layer_norm_epsilon: float. RMS normalization epsilon. Defaults to
            `1e-5`.
        rope_max_wavelength: float. Base wavelength for rotary embeddings.
            Defaults to `10000.0`.
        dtype: string or keras DTypePolicy. Defaults to the global policy.

    Call arguments:
        inputs: Dict with `"pixel_values"` of shape
            `(batch, num_patches, frames, patch_size, patch_size, in_channels)`
            in merge-window-major order and `"image_grid_thw"` of shape
            `(batch, num_images, 3)`, giving the grid size of each image in
            temporal, height and width order. The frames axis can be 1 for
            still images or `temporal_patch_size`.

    Returns:
        The merged feature tensor of shape
        `(batch, num_patches // spatial_merge_size**2, out_hidden_size)`.

    Examples:

    ```python
    import keras
    import keras_hub

    encoder = keras_hub.models.GlmOcrVisionEncoder(
        depth=1,
        hidden_size=16,
        num_heads=2,
        intermediate_size=24,
        out_hidden_size=8,
        patch_size=2,
    )
    [features] = encoder({
        "pixel_values": keras.ops.ones((1, 4, 1, 2, 2, 3)),
        "image_grid_thw": keras.ops.convert_to_tensor([[[1, 2, 2]]]),
    })
    assert features.shape == (1, 1, 8)
    ```
    """

    def __init__(
        self,
        depth,
        hidden_size,
        num_heads,
        intermediate_size,
        out_hidden_size,
        patch_size=14,
        temporal_patch_size=2,
        in_channels=3,
        spatial_merge_size=2,
        layer_norm_epsilon=1e-5,
        rope_max_wavelength=10000.0,
        dtype=None,
        **kwargs,
    ):
        if hidden_size % num_heads or (hidden_size // num_heads) % 4:
            raise ValueError(
                "`hidden_size // num_heads` must be a whole number divisible "
                f"by 4. Received: hidden_size={hidden_size}, "
                f"num_heads={num_heads}"
            )

        # === Functional Model ===
        pixel_values = keras.Input(
            shape=(None, None, patch_size, patch_size, in_channels),
            dtype="float32",
            name="pixel_values",
        )
        grid_thw = keras.Input(
            shape=(None, 3), dtype="int32", name="image_grid_thw"
        )
        row, col, _, _, frame_id = Qwen3VLVisionTokenLayout(
            spatial_merge_size, dtype="float32", name="token_layout"
        )(pixel_values, grid_thw)
        x = Qwen3VLVisionPatchEmbedding(
            patch_size=patch_size,
            temporal_patch_size=temporal_patch_size,
            in_channels=in_channels,
            hidden_size=hidden_size,
            dtype=dtype,
            name="patch_embed",
        )(pixel_values)
        frame_mask = Qwen3VLVisionFrameMask(dtype=dtype, name="frame_mask")(
            frame_id
        )
        cos, sin = Qwen3VLVisionRotary(
            hidden_size // num_heads,
            theta=rope_max_wavelength,
            dtype="float32",
            name="rotary",
        )(row, col)
        for i in range(depth):
            x = GlmOcrVisionBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                intermediate_size=intermediate_size,
                layer_norm_epsilon=layer_norm_epsilon,
                dtype=dtype,
                name=f"blocks_{i}",
            )(x, cos, sin, frame_id, frame_mask)
        x = Qwen3VLLayerNorm(
            epsilon=layer_norm_epsilon, dtype=dtype, name="post_layernorm"
        )(x)
        # HF sizes the merger MLP using the input channel count.
        features = GlmOcrVisionPatchMerger(
            hidden_size=hidden_size,
            out_hidden_size=out_hidden_size,
            intermediate_size=out_hidden_size * in_channels,
            spatial_merge_size=spatial_merge_size,
            dtype=dtype,
            name="merger",
        )(x)

        super().__init__(
            inputs={"pixel_values": pixel_values, "image_grid_thw": grid_thw},
            outputs=[features],
            dtype=dtype,
            **kwargs,
        )

        # === Config ===
        self.depth = depth
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.intermediate_size = intermediate_size
        self.out_hidden_size = out_hidden_size
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.spatial_merge_size = spatial_merge_size
        self.layer_norm_epsilon = layer_norm_epsilon
        self.rope_max_wavelength = rope_max_wavelength

    def call(self, inputs, training=None, mask=None):
        # Functional.call unwraps singleton outputs.
        return [super().call(inputs, training=training, mask=mask)]

    @property
    def patch_embed(self):
        return self.get_layer("patch_embed")

    @property
    def blocks(self):
        return [self.get_layer(f"blocks_{i}") for i in range(self.depth)]

    @property
    def post_layernorm(self):
        return self.get_layer("post_layernorm")

    @property
    def merger(self):
        return self.get_layer("merger")

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "depth": self.depth,
                "hidden_size": self.hidden_size,
                "num_heads": self.num_heads,
                "intermediate_size": self.intermediate_size,
                "out_hidden_size": self.out_hidden_size,
                "patch_size": self.patch_size,
                "temporal_patch_size": self.temporal_patch_size,
                "in_channels": self.in_channels,
                "spatial_merge_size": self.spatial_merge_size,
                "layer_norm_epsilon": self.layer_norm_epsilon,
                "rope_max_wavelength": self.rope_max_wavelength,
            }
        )
        return config
