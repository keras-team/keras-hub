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
from keras_hub.src.models.flux.flux_layers import standardize_latent_shape
from keras_hub.src.models.flux.flux_maths import TimestepEmbedding


def vae_latent_channels(vae):
    """The number of latent channels of a `VAEBackbone`.

    The encoder outputs the mean and the log variance of every latent
    channel, so it has `2 * latent_channels` output channels.
    """
    return vae.sample_channels // 2


def vae_downsampling_factor(vae):
    """The image size divided by the transformer's latent grid size.

    Every VAE stage but the last halves the resolution, and the latents are
    then packed into 2x2 patches: `16` for FLUX.1.
    """
    return 2 ** (len(vae.encoder_num_filters) - 1) * 2


@keras_hub_export("keras_hub.models.FluxBackbone")
class FluxBackbone(Backbone):
    """Transformer model for flow matching on sequences.

    The model processes image and text data with associated positional and
    timestep embeddings, and optionally applies guidance embedding.
    Double-stream blocks handle separate image and text streams, while
    single-stream blocks combine these streams. Ported from:
    https://github.com/black-forest-labs/flux

    The functional graph of this backbone is the transformer only. As for
    `keras_hub.models.StableDiffusion3Backbone` and
    `keras_hub.models.Flux2Backbone`, the other models of the FLUX.1
    pipeline, the CLIP-L text encoder (`clip_l`), the T5-XXL text encoder
    (`t5`) and the autoencoder (`vae`), are attached to the backbone, so
    their weights are saved, sharded and loaded with it, and
    `from_preset(..., dtype=...)` reaches them. They are optional for the
    backbone, and required by `keras_hub.models.FluxTextToImage`, where the
    sampler lives.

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
            must equal `y_shape[-1]`. Defaults to `None`.
        t5: optional T5 encoder (`keras_hub.src.models.stable_diffusion_3.
            t5_encoder.T5Encoder`). The T5-XXL text encoder whose last hidden
            state is the `text` input. Its `hidden_dim` must equal
            `text_shape[-1]`. Defaults to `None`.
        vae: optional `keras_hub.models.VAEBackbone`. The autoencoder between
            pixel space and the transformer's latent space. Its latent
            channels times 4 (2x2 packing) must equal `input_channels`, and
            the height and width of `image_shape` must be divisible by its
            downsampling factor times 2. Its `scale` and `shift` map its
            latents to the transformer's latent space. Defaults to `None`.
        shift: float. The static time shift of the sampling schedule, used
            when `use_dynamic_shifting=False`. `1.0` (no shift) for FLUX.1
            [schnell]. Defaults to `1.0`.
        use_dynamic_shifting: bool. Whether the sampling schedule is shifted
            with the resolution-dependent exponential time shift, as for
            FLUX.1 [dev]. Defaults to `False`.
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
        ValueError: If `hidden_size` is not divisible by `num_heads`, if
            `sum(axes_dim)` is not equal to the positional embedding dimension,
            or if `clip_l`, `t5` or `vae` do not match the transformer.

    Example:
    ```python
    import numpy as np
    import keras_hub

    # Load the pretrained FLUX.1 [schnell] transformer.
    backbone = keras_hub.models.FluxBackbone.from_preset("flux1_schnell")

    # A randomly initialized, tiny FLUX.1 transformer.
    backbone = keras_hub.models.FluxBackbone(
        input_channels=16,
        hidden_size=64,
        mlp_ratio=4.0,
        num_heads=2,
        depth=1,
        depth_single_blocks=2,
        axes_dim=[8, 12, 12],
        theta=10_000,
        use_bias=True,
        text_shape=(None, 24),
        y_shape=(16,),
    )
    outputs = backbone(
        {
            "image": np.ones((1, 12, 16)),
            "image_ids": np.zeros((1, 12, 3)),
            "text": np.ones((1, 5, 24)),
            "text_ids": np.zeros((1, 5, 3)),
            "y": np.ones((1, 16)),
            "timesteps": np.ones((1,)),
        }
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
        shift=1.0,
        use_dynamic_shifting=False,
        dtype=None,
        **kwargs,
    ):
        latent_shape = standardize_latent_shape(latent_shape, input_channels)
        image_shape = tuple(image_shape)
        if clip_l is not None and clip_l.hidden_dim != y_shape[-1]:
            raise ValueError(
                f"The backbone expects a {y_shape[-1]}-dim pooled text "
                f"embedding (`y_shape`), but `clip_l` has "
                f"`hidden_dim={clip_l.hidden_dim}`."
            )
        if t5 is not None and t5.hidden_dim != text_shape[-1]:
            raise ValueError(
                f"The backbone expects {text_shape[-1]} text features "
                f"(`text_shape`), but `t5` has `hidden_dim={t5.hidden_dim}`."
            )
        if vae is not None:
            vae_channels = vae_latent_channels(vae) * 4
            if vae_channels != input_channels:
                raise ValueError(
                    f"The backbone expects {input_channels} latent channels, "
                    f"but the VAE produces {vae_channels} (its "
                    f"{vae_latent_channels(vae)} latent channels packed into "
                    "2x2 patches)."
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
        self.shift = float(shift)
        self.use_dynamic_shifting = bool(use_dynamic_shifting)
        # Not part of the functional graph, which is the transformer only.
        # Set after `super().__init__()` so that they are tracked on every
        # backend: their weights are saved and loaded with the backbone.
        self.clip_l = clip_l
        self.t5 = t5
        self.vae = vae
        # Before Keras 3.15, `Functional.__init__()` replaces `self._layers`
        # with a new list, so the tracker records layers set afterwards in a
        # list that is no longer `self._layers`, and their weights are not
        # part of the backbone's. Add the components explicitly.
        for component in (clip_l, t5, vae):
            if component is not None and not any(
                layer is component for layer in self._layers
            ):
                self._layers.append(component)

    def get_config(self):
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
                "clip_l": (
                    None
                    if self.clip_l is None
                    else layers.serialize(self.clip_l)
                ),
                "t5": None if self.t5 is None else layers.serialize(self.t5),
                "vae": None if self.vae is None else layers.serialize(self.vae),
                "shift": self.shift,
                "use_dynamic_shifting": self.use_dynamic_shifting,
            }
        )
        return config

    @classmethod
    def from_config(cls, config):
        config = config.copy()
        dtype = config.get("dtype")
        if isinstance(dtype, dict):
            dtype = keras.dtype_policies.get(dtype)
        for key in ("clip_l", "t5", "vae"):
            component = config.get(key)
            if not isinstance(component, dict):
                continue
            # `from_preset(..., dtype=...)` only sets the dtype of the
            # backbone, so pass it on to the components. Without one
            # (`dtype=None`, as `from_preset()` passes by default), the
            # backbone uses the default policy, so the components do too. A
            # quantized (`DTypePolicyMap`) dtype is specific to each model,
            # so it is neither passed on nor overridden.
            component = {**component, "config": dict(component["config"])}
            component_dtype = component["config"].get("dtype")
            is_policy_map = isinstance(
                dtype, keras.dtype_policies.DTypePolicyMap
            ) or (
                isinstance(component_dtype, dict)
                and "DTypePolicyMap" in component_dtype.get("class_name", "")
            )
            if not is_policy_map:
                component_policy = (
                    keras.config.dtype_policy()
                    if dtype is None
                    else keras.dtype_policies.get(dtype)
                )
                component["config"]["dtype"] = keras.dtype_policies.serialize(
                    component_policy
                )
            config[key] = layers.deserialize(component)
        return super().from_config(config)
