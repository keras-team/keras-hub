import keras
from keras import layers

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.flux.flux_layers import DoubleStreamBlock
from keras_hub.src.models.flux.flux_layers import EmbedND
from keras_hub.src.models.flux.flux_layers import LastLayer
from keras_hub.src.models.flux.flux_layers import MLPEmbedder
from keras_hub.src.models.flux.flux_layers import SingleStreamBlock
from keras_hub.src.models.flux.flux_layers import StripTextTokens
from keras_hub.src.models.flux.flux_layers import deserialize_components
from keras_hub.src.models.flux.flux_layers import standardize_latent_shape
from keras_hub.src.models.flux.flux_layers import track_components
from keras_hub.src.models.flux.flux_maths import TimestepEmbedding


def vae_downsampling_factor(vae):
    """The image size divided by the transformer's latent grid size.

    Every VAE stage but the last halves the resolution, and `FluxBackbone`
    takes the latents packed into 2x2 patches: `16` for FLUX.1.
    """
    return 2 ** (len(vae.decoder_num_filters) - 1) * 2


@keras_hub_export("keras_hub.models.FluxBackbone")
class FluxBackbone(Backbone):
    """Transformer model for flow matching on sequences.

    The model processes image and text data with associated positional and
    timestep embeddings, and optionally applies guidance embedding.
    Double-stream blocks handle separate image and text streams, while
    single-stream blocks combine these streams. Ported from:
    https://github.com/black-forest-labs/flux

    The functional graph of this backbone is the transformer only. As for
    `keras_hub.models.StableDiffusion3Backbone`, the other models of the
    FLUX.1 pipeline, the CLIP-L text encoder (`clip_l`), the T5-XXL text
    encoder (`t5`) and the `vae`, are attached to the backbone, so their
    weights are saved, sharded and loaded with it, and
    `from_preset(..., dtype=...)` reaches them. They are optional, and used
    by `keras_hub.models.FluxTextToImage`; the sampler lives there.

    Args:
        input_channels: int. The number of input channels.
        hidden_size: int. The hidden size of the transformer, must be divisible
            by `num_heads`.
        mlp_ratio: float. The ratio of the MLP dimension to the hidden size.
        num_heads: int. The number of attention heads.
        depth: int. The number of double-stream blocks.
        depth_single_blocks: int. The number of single-stream blocks.
        axes_dim: list[int]. A list of dimensions for the positional embedding
            axes.
        theta: int. The base frequency for positional embeddings.
        use_bias: bool. Whether to apply bias to the query, key, and value
            projections.
        guidance_embed: bool. If True, applies guidance embedding in the model.
        latent_shape: tuple. The shape of the `image` input (the packed
            latent tokens), excluding the batch axis. Its last axis must be
            `input_channels`. Defaults to `(None, input_channels)`.
        text_shape: tuple. The shape of the `text` input, excluding the batch
            axis. Defaults to `(None, 4096)`.
        image_ids_shape: tuple. The shape of the `image_ids` input, excluding
            the batch axis. Defaults to `(None, 3)`.
        text_ids_shape: tuple. The shape of the `text_ids` input, excluding
            the batch axis. Defaults to `(None, 3)`.
        y_shape: tuple. The shape of the `y` input, excluding the batch axis.
            Defaults to `(768,)`.
        image_shape: tuple. The `(height, width, 3)` shape of the images
            that `keras_hub.models.FluxTextToImage` generates with this
            backbone. The transformer itself accepts any number of latent
            tokens; as for Stable Diffusion 3, this is the generated image
            size, which `from_preset(..., image_shape=...)` overrides.
            Defaults to `(1024, 1024, 3)`.
        clip_l: optional `keras_hub.models.CLIPTextEncoder`. The CLIP-L text
            encoder whose pooled output is the `y` input. Its `hidden_dim`
            must equal `y_shape[-1]`. Required by
            `keras_hub.models.FluxTextToImage`. Defaults to `None`.
        t5: optional T5 encoder (`keras_hub.src.models.stable_diffusion_3.
            t5_encoder.T5Encoder`). The T5-XXL text encoder whose hidden
            states are the `text` input. Its `hidden_dim` must equal
            `text_shape[-1]`. Required by `keras_hub.models.FluxTextToImage`.
            Defaults to `None`.
        vae: optional `keras_hub.models.VAEBackbone`. The autoencoder between
            pixel space and the latent space. Its latent channels times `4`
            (2x2 packing) must equal `input_channels`, and the height and
            width of `image_shape` must be divisible by its downsampling
            factor times 2. Required by `keras_hub.models.FluxTextToImage`.
            Defaults to `None`.
        dtype: string or `keras.mixed_precision.DTypePolicy`. The dtype to use
            for the model's computations and weights.

    Call arguments:
        image: KerasTensor. Image input tensor of shape (N, L, D) where N is the
            batch size, L is the sequence length, and D is the feature
            dimension.
        image_ids: KerasTensor. Image ID input tensor of shape (N, L, D)
            corresponding to the image sequences.
        text: KerasTensor. Text input tensor of shape (N, L, D).
        text_ids: KerasTensor. Text ID input tensor of shape (N, L, D)
            corresponding to the text sequences.
        timesteps: KerasTensor. Timestep tensor used to compute positional
            embeddings.
        y: KerasTensor. Additional vector input, such as target values.
        guidance: KerasTensor, optional. Guidance input tensor used
            in guidance-embedded models.
    Raises:
        ValueError: If `hidden_size` is not divisible by `num_heads`, or if
            `sum(axes_dim)` is not equal to the positional embedding
            dimension, or if a pipeline component does not fit the
            transformer.

    Example:
    ```python
    # Load the pretrained FLUX.1 [schnell] backbone, with its text encoders
    # and VAE, from the diffusers repo (gated: accept the license first).
    backbone = keras_hub.models.FluxBackbone.from_preset(
        "hf://black-forest-labs/FLUX.1-schnell"
    )
    ```
    """

    def __init__(
        self,
        input_channels,
        hidden_size,
        mlp_ratio,
        num_heads,
        depth,
        depth_single_blocks,
        axes_dim,
        theta,
        use_bias,
        guidance_embed=False,
        # Defaults match FLUX.1: 64-channel packed latents (`input_channels`),
        # 4096-dim T5 context, and a 768-dim pooled CLIP vector.
        latent_shape=None,
        text_shape=(None, 4096),
        image_ids_shape=(None, 3),
        text_ids_shape=(None, 3),
        y_shape=(768,),
        image_shape=(1024, 1024, 3),
        clip_l=None,
        t5=None,
        vae=None,
        dtype=None,
        **kwargs,
    ):
        latent_shape = standardize_latent_shape(latent_shape, input_channels)
        image_shape = tuple(image_shape)
        if clip_l is not None and clip_l.hidden_dim != y_shape[-1]:
            raise ValueError(
                f"The backbone expects a pooled text vector of size "
                f"{y_shape[-1]} (`y_shape[-1]`), but `clip_l` has "
                f"`hidden_dim={clip_l.hidden_dim}`."
            )
        if t5 is not None and t5.hidden_dim != text_shape[-1]:
            raise ValueError(
                f"The backbone expects {text_shape[-1]} text features "
                f"(`text_shape[-1]`), but `t5` has "
                f"`hidden_dim={t5.hidden_dim}`."
            )
        if vae is not None:
            # The VAE encoder predicts a mean and a log variance per channel.
            vae_channels = vae.sample_channels // 2 * 4
            if vae_channels != input_channels:
                raise ValueError(
                    f"The backbone expects {input_channels} latent channels, "
                    f"but the VAE produces {vae_channels} once packed into "
                    f"2x2 patches (`sample_channels // 2 * 4` = "
                    f"{vae.sample_channels} // 2 * 4)."
                )
            factor = vae_downsampling_factor(vae)
            if image_shape[0] % factor != 0 or image_shape[1] % factor != 0:
                raise ValueError(
                    "The height and width of `image_shape` must be divisible "
                    f"by the VAE downsampling factor times the patch size, "
                    f"{factor}. Received: image_shape={image_shape}"
                )

        # === Layers ===
        self.positional_embedder = EmbedND(
            theta=theta, axes_dim=axes_dim, dtype=dtype
        )
        self.image_input_embedder = keras.layers.Dense(
            hidden_size, use_bias=True, dtype=dtype
        )
        self.time_input_embedder = MLPEmbedder(
            hidden_dim=hidden_size, dtype=dtype
        )
        self.vector_embedder = MLPEmbedder(hidden_dim=hidden_size, dtype=dtype)
        self.guidance_input_embedder = (
            MLPEmbedder(hidden_dim=hidden_size, dtype=dtype)
            if guidance_embed
            else keras.layers.Identity(dtype=dtype)
        )
        self.text_input_embedder = keras.layers.Dense(hidden_size, dtype=dtype)

        self.double_blocks = [
            DoubleStreamBlock(
                hidden_size,
                num_heads,
                mlp_ratio=mlp_ratio,
                use_bias=use_bias,
                dtype=dtype,
            )
            for _ in range(depth)
        ]

        self.single_blocks = [
            SingleStreamBlock(
                hidden_size, num_heads, mlp_ratio=mlp_ratio, dtype=dtype
            )
            for _ in range(depth_single_blocks)
        ]

        self.final_layer = LastLayer(
            hidden_size, 1, input_channels, dtype=dtype
        )
        self.strip_text_tokens = StripTextTokens(dtype=dtype)
        self.timestep_embedding = TimestepEmbedding(dim=256, dtype=dtype)
        self.guidance_embed = guidance_embed

        # === Functional Model ===
        image_input = keras.Input(shape=latent_shape, name="image")
        image_ids = keras.Input(shape=image_ids_shape, name="image_ids")
        text_input = keras.Input(shape=text_shape, name="text")
        text_ids = keras.Input(shape=text_ids_shape, name="text_ids")
        y = keras.Input(shape=y_shape, name="y")
        timesteps_input = keras.Input(shape=(), name="timesteps")

        # Only create guidance input when the model actually uses it.
        if self.guidance_embed:
            guidance_input = keras.Input(
                shape=(),
                name="guidance",
            )
        else:
            guidance_input = None

        # running on sequences image
        image = self.image_input_embedder(image_input)
        modulation_encoding = self.time_input_embedder(
            self.timestep_embedding(timesteps_input)
        )
        if self.guidance_embed:
            if guidance_input is None:
                raise ValueError(
                    "Didn't get guidance strength for guidance distilled model."
                )
            modulation_encoding = (
                modulation_encoding
                + self.guidance_input_embedder(
                    self.timestep_embedding(guidance_input)
                )
            )

        modulation_encoding = modulation_encoding + self.vector_embedder(y)
        text = self.text_input_embedder(text_input)

        ids = keras.ops.concatenate((text_ids, image_ids), axis=1)
        positional_encoding = self.positional_embedder(ids)

        for block in self.double_blocks:
            image, text = block(
                image=image,
                text=text,
                modulation_encoding=modulation_encoding,
                positional_encoding=positional_encoding,
            )

        image = keras.ops.concatenate((text, image), axis=1)
        for block in self.single_blocks:
            image = block(
                image,
                modulation_encoding=modulation_encoding,
                positional_encoding=positional_encoding,
            )
        image = self.strip_text_tokens(image, text)

        image = self.final_layer(
            image, modulation_encoding
        )  # (N, T, patch_size ** 2 * output_channels)

        model_inputs = {
            "image": image_input,
            "image_ids": image_ids,
            "text": text_input,
            "text_ids": text_ids,
            "y": y,
            "timesteps": timesteps_input,
        }

        if guidance_input is not None:
            model_inputs["guidance"] = guidance_input

        super().__init__(
            inputs=model_inputs,
            outputs=image,
            dtype=dtype,
            **kwargs,
        )

        # === Config ===
        self.input_channels = input_channels
        self.output_channels = self.input_channels
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.latent_shape = latent_shape
        self.text_shape = text_shape
        self.image_ids_shape = image_ids_shape
        self.text_ids_shape = text_ids_shape
        self.y_shape = y_shape
        self.mlp_ratio = mlp_ratio
        self.depth = depth
        self.depth_single_blocks = depth_single_blocks
        self.axes_dim = axes_dim
        self.theta = theta
        self.use_bias = use_bias
        self.image_shape = image_shape
        # Not part of the functional graph, which is the transformer only.
        # Set after `super().__init__()` so that they are tracked on every
        # backend: their weights are saved and loaded with the backbone.
        self.clip_l = clip_l
        self.t5 = t5
        self.vae = vae
        track_components(self, (clip_l, t5, vae))

    def get_config(self):
        def serialize(component):
            return None if component is None else layers.serialize(component)

        config = super().get_config()
        config.update(
            {
                "input_channels": self.input_channels,
                "hidden_size": self.hidden_size,
                "mlp_ratio": self.mlp_ratio,
                "num_heads": self.num_heads,
                "depth": self.depth,
                "depth_single_blocks": self.depth_single_blocks,
                "axes_dim": self.axes_dim,
                "theta": self.theta,
                "use_bias": self.use_bias,
                "guidance_embed": self.guidance_embed,
                "latent_shape": self.latent_shape,
                "text_shape": self.text_shape,
                "image_ids_shape": self.image_ids_shape,
                "text_ids_shape": self.text_ids_shape,
                "y_shape": self.y_shape,
                "image_shape": self.image_shape,
                "clip_l": serialize(self.clip_l),
                "t5": serialize(self.t5),
                "vae": serialize(self.vae),
            }
        )
        return config

    @classmethod
    def from_config(cls, config):
        # `from_preset(..., dtype=...)` reaches the text encoders and the
        # VAE, as with `FluxTextToImage.from_preset()`.
        config = deserialize_components(config, ("clip_l", "t5", "vae"))
        return super().from_config(config)
