"""TIPSv2 Vision Encoder.

A DINOv2-style Vision Transformer that produces spatially rich features
aligned with text embeddings. Outputs CLS token, register tokens, and
per-patch spatial tokens.
"""

from keras import layers

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.dinov2.dinov2_layers import DINOV2Embedding
from keras_hub.src.models.dinov2.dinov2_layers import DINOV2Layer
from keras_hub.src.utils.keras_utils import standardize_data_format


@keras_hub_export("keras_hub.models.TIPSv2VisionEncoder")
class TIPSv2VisionEncoder(Backbone):
    """TIPSv2 vision encoder based on DINOv2 ViT architecture.

    This encoder processes images through patch embedding, adds positional
    embeddings, prepends a CLS token and register tokens, then applies a
    stack of transformer blocks. The output provides CLS, register, and
    patch tokens.

    The position embeddings are stored at `position_embedding_shape` and
    interpolated to `image_shape` when the model is built, so a saved preset
    can be loaded at a different resolution by passing `image_shape`.

    The default constructor gives a fully customizable, randomly initialized
    model. To load preset architectures and weights, use `from_preset`.

    Args:
        patch_size: int. Size of each square patch.
        hidden_dim: int. Transformer hidden dimension.
        num_layers: int. Number of transformer blocks.
        num_heads: int. Number of attention heads.
        intermediate_dim: int. Hidden dimension of the FFN intermediate layer.
        init_values: float. LayerScale init value. Defaults to `1.0`.
        num_register_tokens: int. Number of register tokens.
            Defaults to `1`.
        ffn_layer: str. FFN type, "mlp" or "swiglu". Defaults to `"mlp"`.
        image_shape: tuple. Input shape (H, W, C). Height and width must be
            equal. Defaults to `(448, 448, 3)`.
        position_embedding_shape: tuple or `None`. The input shape the
            position embeddings were trained at, in the same layout as
            `image_shape`. The embeddings are interpolated from this shape
            to `image_shape`. Defaults to `None`, which uses `image_shape`.
        antialias_in_interpolation: bool. Whether to antialias the
            interpolation of the position embeddings. The reference TIPSv2
            encoder interpolates with antialiasing. Defaults to `True`.
        interpolation_mode: str. The resize method used to interpolate the
            position embeddings, `"bilinear"` or `"bicubic"`. The reference
            TIPSv2 encoder uses bilinear. Defaults to `"bilinear"`.
        data_format: str. Image data format. Defaults to `None`.
        dtype: str or Policy. Dtype for computations. Defaults to `None`.

    Example:
    ```python
    import numpy as np
    import keras_hub

    encoder = keras_hub.models.TIPSv2VisionEncoder(
        patch_size=14,
        hidden_dim=768,
        num_layers=12,
        num_heads=12,
        intermediate_dim=3072,
        image_shape=(448, 448, 3),
    )
    images = np.random.rand(1, 448, 448, 3).astype("float32")
    outputs = encoder({"images": images})
    ```
    """

    def __init__(
        self,
        patch_size,
        hidden_dim,
        num_layers,
        num_heads,
        intermediate_dim,
        init_values=1.0,
        num_register_tokens=1,
        ffn_layer="mlp",
        image_shape=(448, 448, 3),
        position_embedding_shape=None,
        antialias_in_interpolation=True,
        interpolation_mode="bilinear",
        data_format=None,
        dtype=None,
        **kwargs,
    ):
        if ffn_layer not in ("mlp", "swiglu"):
            raise ValueError(
                '`ffn_layer` must be "mlp" or "swiglu". '
                f"Received: ffn_layer={ffn_layer!r}"
            )
        data_format = standardize_data_format(data_format)
        image_shape = tuple(image_shape)
        if position_embedding_shape is None:
            position_embedding_shape = image_shape
        position_embedding_shape = tuple(position_embedding_shape)
        if data_format == "channels_last":
            height, width = image_shape[0], image_shape[1]
            pos_height, pos_width = (
                position_embedding_shape[0],
                position_embedding_shape[1],
            )
        else:
            height, width = image_shape[1], image_shape[2]
            pos_height, pos_width = (
                position_embedding_shape[1],
                position_embedding_shape[2],
            )
        for name, shape, (rows, cols) in (
            ("image_shape", image_shape, (height, width)),
            (
                "position_embedding_shape",
                position_embedding_shape,
                (pos_height, pos_width),
            ),
        ):
            if rows != cols:
                raise ValueError(
                    "`TIPSv2VisionEncoder` expects the height and width to be "
                    f"the same in `{name}`. Received: {name}={shape}"
                )

        # === Layers ===
        self.embeddings = DINOV2Embedding(
            hidden_dim=hidden_dim,
            patch_size=patch_size,
            image_shape=(height, width),
            num_register_tokens=num_register_tokens,
            use_mask_token=False,
            dropout_rate=0.0,
            position_embedding_shape=(pos_height, pos_width),
            antialias_in_interpolation=antialias_in_interpolation,
            interpolation_mode=interpolation_mode,
            data_format=data_format,
            dtype=dtype,
            name="embeddings",
        )
        self.vision_blocks = []
        for i in range(num_layers):
            block = DINOV2Layer(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                intermediate_dim=intermediate_dim,
                layer_scale_init_value=init_values,
                use_swiglu_ffn=(ffn_layer == "swiglu"),
                dtype=dtype,
                name=f"block_{i}",
            )
            self.vision_blocks.append(block)
        self.layernorm = layers.LayerNormalization(
            epsilon=1e-6, dtype=dtype, name="layernorm"
        )

        # === Functional Model ===
        image_input = layers.Input(shape=image_shape, name="images")

        x = self.embeddings(image_input)

        # Transformer blocks.
        for block in self.vision_blocks:
            x = block(x)

        x = self.layernorm(x)

        # Split outputs.
        cls_out = x[:, :1]  # (B, 1, D)
        if num_register_tokens > 0:
            reg_out = x[:, 1 : 1 + num_register_tokens]  # (B, R, D)
            patch_out = x[:, 1 + num_register_tokens :]  # (B, N, D)
        else:
            reg_out = x[:, :0]  # (B, 0, D) - empty
            patch_out = x[:, 1:]

        super().__init__(
            inputs={"images": image_input},
            outputs={
                "cls_token": cls_out,
                "register_tokens": reg_out,
                "patch_tokens": patch_out,
            },
            dtype=dtype,
            **kwargs,
        )

        # === Config ===
        self.patch_size = patch_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.intermediate_dim = intermediate_dim
        self.init_values = init_values
        self.num_register_tokens = num_register_tokens
        self.ffn_layer = ffn_layer
        self.image_shape = image_shape
        self.position_embedding_shape = position_embedding_shape
        self.antialias_in_interpolation = antialias_in_interpolation
        self.interpolation_mode = interpolation_mode
        self.data_format = data_format

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "patch_size": self.patch_size,
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "num_heads": self.num_heads,
                "intermediate_dim": self.intermediate_dim,
                "init_values": self.init_values,
                "num_register_tokens": self.num_register_tokens,
                "ffn_layer": self.ffn_layer,
                "image_shape": self.image_shape,
                "position_embedding_shape": self.position_embedding_shape,
                "antialias_in_interpolation": self.antialias_in_interpolation,
                "interpolation_mode": self.interpolation_mode,
                "data_format": self.data_format,
            }
        )
        return config
