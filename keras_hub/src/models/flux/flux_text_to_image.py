import keras
from keras import layers
from keras import ops

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.clip.clip_layers import CLIPTextPooler
from keras_hub.src.models.flux.flux_backbone import FluxBackbone
from keras_hub.src.models.flux.flux_backbone import vae_downsampling_factor
from keras_hub.src.models.flux.flux_layers import unpatchify_latents
from keras_hub.src.models.flux.flux_scheduler import FluxFlowMatchScheduler
from keras_hub.src.models.flux.flux_text_to_image_preprocessor import (
    FluxTextToImagePreprocessor,
)
from keras_hub.src.models.stable_diffusion_3.stable_diffusion_3_backbone import (  # noqa: E501
    EulerStep,
)
from keras_hub.src.models.stable_diffusion_3.stable_diffusion_3_backbone import (  # noqa: E501
    LatentRescaling,
)
from keras_hub.src.models.stable_diffusion_3.stable_diffusion_3_backbone import (  # noqa: E501
    TimestepBroadcastTo,
)
from keras_hub.src.models.text_to_image import TextToImage


class FluxPositionIds(layers.Layer):
    """Builds FLUX.1's 3-axis `(t, h, w)` RoPE positions for text-to-image.

    Every text token is at `(0, 0, 0)` and latent token `(row, col)` at
    `(0, row, col)`, as in `FluxPipeline.encode_prompt` and
    `FluxPipeline._prepare_latent_image_ids`. Latent tokens are in row-major
    order.

    Args:
        latent_height: int. The height of the latent token grid.
        latent_width: int. The width of the latent token grid.
        **kwargs: other keyword arguments passed to `keras.layers.Layer`,
            including `name`, `dtype` etc.
    """

    def __init__(self, latent_height, latent_width, **kwargs):
        super().__init__(**kwargs)
        self.latent_height = int(latent_height)
        self.latent_width = int(latent_width)

    def call(self, text, image):
        text_shape = ops.shape(text)
        text_ids = ops.zeros((text_shape[0], text_shape[1], 3), "float32")

        rows = ops.repeat(ops.arange(self.latent_height), self.latent_width)
        cols = ops.tile(ops.arange(self.latent_width), [self.latent_height])
        rows = ops.cast(rows, "float32")
        cols = ops.cast(cols, "float32")
        image_ids = ops.stack([ops.zeros_like(rows), rows, cols], axis=-1)
        num_tokens = self.latent_height * self.latent_width
        image_ids = ops.broadcast_to(
            image_ids[None], (ops.shape(image)[0], num_tokens, 3)
        )
        return text_ids, image_ids

    def compute_output_spec(self, text, image):
        num_tokens = self.latent_height * self.latent_width
        return (
            keras.KerasTensor((text.shape[0], text.shape[1], 3), "float32"),
            keras.KerasTensor((image.shape[0], num_tokens, 3), "float32"),
        )

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "latent_height": self.latent_height,
                "latent_width": self.latent_width,
            }
        )
        return config


class FluxLatentUnpacking(layers.Layer):
    """Unpacks `(B, H, W, 4C)` packed latents into `(B, 2H, 2W, C)`.

    The inverse of the 2x2 packing of `FluxPipeline._pack_latents`, before
    the VAE decodes the latents (`FluxPipeline._unpack_latents`).
    """

    def call(self, latents):
        return unpatchify_latents(latents, patch_size=2)

    def compute_output_shape(self, input_shape):
        batch, height, width, channels = input_shape
        height = None if height is None else height * 2
        width = None if width is None else width * 2
        return (batch, height, width, channels // 4)


@keras_hub_export("keras_hub.models.FluxTextToImage")
class FluxTextToImage(TextToImage):
    """An end-to-end FLUX.1 model for text-to-image generation.

    The pipeline is:

    1. `FluxTextToImagePreprocessor` tokenizes the prompt for CLIP-L (77
       tokens) and for T5-XXL (512 tokens by default).
    2. The backbone's CLIP-L text encoder (`clip_l`) gives the pooled prompt
       embedding (the `y` input of the transformer): its final hidden state
       at the end-of-text token. The backbone's T5-XXL encoder (`t5`) gives
       the per-token prompt embeddings (the `text` input), padding included.
    3. Starting from Gaussian noise in the transformer's packed latent space,
       the `FluxBackbone` velocity is integrated with Euler steps over the
       FLUX.1 flow-matching schedule (`FluxFlowMatchScheduler`).
    4. The latents are unpacked from 2x2 patches, rescaled with the VAE's
       `scale` and `shift`, and decoded by the backbone's `vae`.

    The text encoders and the VAE are part of the `FluxBackbone`, as for
    Stable Diffusion 3, and must be set on it.

    FLUX.1 does not use classifier-free guidance, so there are no negative
    prompts. FLUX.1 [schnell] is timestep-distilled: 4 steps, no guidance at
    all. FLUX.1 [dev] is guidance-distilled: its transformer takes the
    guidance strength as an input (`guidance_embed=True`), set with
    `guidance_scale` in `generate()`.

    Args:
        backbone: A `keras_hub.models.FluxBackbone` instance with a `clip_l`,
            a `t5` and a `vae`.
        preprocessor: A `keras_hub.models.FluxTextToImagePreprocessor`
            instance.
        use_dynamic_shifting: optional bool. Whether the schedule is shifted
            with the image resolution, as for FLUX.1 [dev], instead of with
            the constant `shift`, as for FLUX.1 [schnell]. Defaults to
            `None`, which uses the dynamic shift for guidance-distilled
            backbones ([dev]) and the constant one otherwise ([schnell]), as
            the reference implementation does.
        shift: float. The constant schedule shift, used when
            `use_dynamic_shifting` is `False`. Defaults to `1.0`.

    The generated image size is the backbone's `image_shape`. Its height
    and width must be divisible by the VAE downsampling factor times the
    patch size (`16`).

    Examples:
    ```python
    text_to_image = keras_hub.models.FluxTextToImage.from_preset(
        "hf://black-forest-labs/FLUX.1-schnell", image_shape=(512, 512, 3)
    )
    text_to_image.generate("A cat holding a sign that says hello world")

    # Batched prompts.
    text_to_image.generate(["a red bicycle", "a blue house"])
    ```
    """

    backbone_cls = FluxBackbone
    preprocessor_cls = FluxTextToImagePreprocessor

    def __init__(
        self,
        backbone,
        preprocessor,
        use_dynamic_shifting=None,
        shift=1.0,
        **kwargs,
    ):
        for name in ("clip_l", "t5", "vae"):
            if getattr(backbone, name, None) is None:
                raise ValueError(
                    f"`FluxTextToImage` needs the backbone's `{name}`, but "
                    f"the backbone has `{name}=None`. Pass a `{name}` to "
                    "`FluxBackbone`."
                )
        if use_dynamic_shifting is None:
            use_dynamic_shifting = backbone.guidance_embed
        self.use_dynamic_shifting = bool(use_dynamic_shifting)
        self.shift = float(shift)
        # `FluxBackbone` checks the components against the transformer and
        # `image_shape`.
        factor = vae_downsampling_factor(backbone.vae)
        latent_height = int(backbone.image_shape[0]) // factor
        latent_width = int(backbone.image_shape[1]) // factor
        self._latent_shape = (
            latent_height,
            latent_width,
            backbone.input_channels,
        )

        # === Layers ===
        self.backbone = backbone
        self.preprocessor = preprocessor
        self.clip_l_pooler = CLIPTextPooler(
            dtype=backbone.clip_l.dtype_policy, name="clip_l_pooler"
        )
        self.position_ids = FluxPositionIds(
            latent_height, latent_width, dtype="float32", name="position_ids"
        )
        # The schedule and the Euler update stay in float32, as in the
        # reference scheduler.
        self.scheduler = FluxFlowMatchScheduler(
            latent_height * latent_width,
            use_dynamic_shifting=self.use_dynamic_shifting,
            shift=self.shift,
            dtype="float32",
            name="scheduler",
        )
        self.timestep_broadcast_to = TimestepBroadcastTo(
            dtype="float32", name="timestep_broadcast_to"
        )
        self.euler_step = EulerStep(dtype="float32", name="euler_step")
        self.latent_unpacking = FluxLatentUnpacking(
            dtype="float32", name="latent_unpacking"
        )
        self.latent_rescaling = LatentRescaling(
            scale=backbone.vae.scale,
            offset=backbone.vae.shift,
            dtype=backbone.vae.dtype_policy,
            name="latent_rescaling",
        )

        # === Functional Model ===
        # One denoising step plus decoding, so every component is part of
        # the graph. `generate()` runs the full loop.
        latent_input = keras.Input(shape=self._latent_shape, name="latents")
        clip_l_token_id_input = keras.Input(
            shape=(None,), dtype="int32", name="clip_l_token_ids"
        )
        t5_token_id_input = keras.Input(
            shape=(None,), dtype="int32", name="t5_token_ids"
        )
        num_step_input = keras.Input(shape=(), dtype="int32", name="num_steps")
        inputs = {
            "latents": latent_input,
            "clip_l_token_ids": clip_l_token_id_input,
            "t5_token_ids": t5_token_id_input,
            "num_steps": num_step_input,
        }
        guidance_scale = None
        if backbone.guidance_embed:
            guidance_scale_input = keras.Input(
                shape=(), dtype="float32", name="guidance_scale"
            )
            inputs["guidance_scale"] = guidance_scale_input
            guidance_scale = guidance_scale_input[0]
        embeddings = self.encode_text_step(
            {"clip_l": clip_l_token_id_input, "t5": t5_token_id_input}
        )
        latents = self.denoise_step(
            latent_input, embeddings, 0, num_step_input[0], guidance_scale
        )
        images = self.decode_step(latents)
        super().__init__(inputs=inputs, outputs=images, **kwargs)

    @property
    def image_shape(self):
        """The `(height, width, 3)` shape of the generated images."""
        return tuple(self.backbone.image_shape)

    @property
    def clip_l(self):
        """The backbone's CLIP-L text encoder."""
        return self.backbone.clip_l

    @property
    def t5(self):
        """The backbone's T5-XXL text encoder."""
        return self.backbone.t5

    @property
    def vae(self):
        """The backbone's `VAEBackbone`."""
        return self.backbone.vae

    @property
    def latent_shape(self):
        return (None,) + self._latent_shape

    @property
    def support_negative_prompts(self):
        # FLUX.1 does not use classifier-free guidance.
        return False

    def fit(self, *args, **kwargs):
        raise NotImplementedError(
            "Currently, `fit` is not supported for `FluxTextToImage`."
        )

    def encode_text_step(self, token_ids):
        """Encode token ids to the transformer's text conditioning.

        Args:
            token_ids: A dict with `"clip_l"` and `"t5"` int tensors of shape
                `(batch, sequence)`.

        Returns:
            A `(text, pooled)` tuple: the T5 hidden states, of shape
            `(batch, t5_sequence, t5_hidden_dim)`, and the pooled CLIP-L
            embedding, of shape `(batch, clip_l_hidden_dim)`.
        """

        def to_tensor(x):
            # Not symbolic inputs, which only exist to build the graph.
            if keras.utils.is_keras_tensor(x):
                return x
            return ops.convert_to_tensor(x, "int32")

        clip_l_token_ids = to_tensor(token_ids["clip_l"])
        clip_l_outputs = self.clip_l(
            {"token_ids": clip_l_token_ids}, training=False
        )
        if isinstance(clip_l_outputs, dict):
            clip_l_outputs = clip_l_outputs["sequence_output"]
        # The final hidden state at the (first) end-of-text token, as the
        # `pooler_output` of transformers' `CLIPTextModel`.
        pooled = self.clip_l_pooler(clip_l_outputs, clip_l_token_ids)
        t5_token_ids = to_tensor(token_ids["t5"])
        # As `FluxPipeline`, T5 attends to the padding too.
        text = self.t5(
            {
                "token_ids": t5_token_ids,
                "padding_mask": ops.ones_like(t5_token_ids),
            },
            training=False,
        )
        return text, pooled

    def denoise_step(
        self, latents, embeddings, step, num_steps, guidance_scale=None
    ):
        """One Euler step of the flow-matching ODE.

        Args:
            latents: A `(batch, latent_height, latent_width, channels)`
                tensor in the transformer's packed latent space.
            embeddings: The `(text, pooled)` tuple returned by
                `encode_text_step`.
            step: int or int scalar tensor. The current step.
            num_steps: int or int scalar tensor. The total number of steps.
            guidance_scale: Optional float scalar. The guidance strength of
                guidance-distilled backbones (`guidance_embed=True`).
                Defaults to `1.0` for them, and is ignored otherwise.
        """
        if not keras.utils.is_keras_tensor(step):
            step = ops.convert_to_tensor(step)
        if not keras.utils.is_keras_tensor(num_steps):
            num_steps = ops.convert_to_tensor(num_steps)
        latent_height, latent_width, channels = self._latent_shape
        sigma = self.scheduler(step, num_steps)
        next_sigma = self.scheduler(ops.add(step, 1), num_steps)

        text, pooled = embeddings
        image = ops.reshape(
            latents, (-1, latent_height * latent_width, channels)
        )
        text_ids, image_ids = self.position_ids(text, image)
        inputs = {
            "image": image,
            "image_ids": image_ids,
            "text": text,
            "text_ids": text_ids,
            "y": pooled,
            "timesteps": self.timestep_broadcast_to(image, sigma),
        }
        if self.backbone.guidance_embed:
            if guidance_scale is None:
                guidance_scale = 1.0
            inputs["guidance"] = self.timestep_broadcast_to(
                image, ops.cast(guidance_scale, "float32")
            )
        velocity = self.backbone(inputs, training=False)
        velocity = ops.reshape(
            velocity, (-1, latent_height, latent_width, channels)
        )
        return self.euler_step(latents, velocity, sigma, next_sigma)

    def decode_step(self, latents):
        """Decode packed latents to images in `[-1, 1]`."""
        latents = self.latent_unpacking(latents)
        latents = self.latent_rescaling(latents)
        return self.vae.decode(latents, training=False)

    def generate_step(self, latents, token_ids, num_steps, guidance_scale):
        """A compilable generation function for a batch of inputs.

        Args:
            latents: A `(batch, latent_height, latent_width, channels)`
                tensor of initial Gaussian noise.
            token_ids: The preprocessed prompts, a dict with `"clip_l"` and
                `"t5"` token ids.
            num_steps: int scalar. The number of Euler steps.
            guidance_scale: Optional float scalar. The guidance strength of
                guidance-distilled backbones. Ignored otherwise.
        """
        if not self.backbone.guidance_embed:
            guidance_scale = None
        embeddings = self.encode_text_step(token_ids)

        def body_fun(step, latents):
            return self.denoise_step(
                latents, embeddings, step, num_steps, guidance_scale
            )

        latents = ops.fori_loop(0, num_steps, body_fun, latents)
        return self.decode_step(latents)

    def generate(
        self,
        inputs,
        num_steps=None,
        guidance_scale=None,
        seed=None,
    ):
        """Generate images from prompts.

        Args:
            inputs: A string, a list of strings, or a dict with
                `"prompts"`: strings, or pre-tokenized inputs when
                `preprocessor=None`. FLUX.1 does not use classifier-free
                guidance, so passing `"negative_prompts"` is an error.
            num_steps: int. Defaults to `4` for FLUX.1 [schnell] (no guidance
                embedding) and `28` for guidance-distilled models (FLUX.1
                [dev]), as in diffusers.
            guidance_scale: float. The guidance strength of
                guidance-distilled models (FLUX.1 [dev]), at least `1.0`.
                Defaults to `3.5` for them. Ignored by FLUX.1 [schnell].
            seed: optional int. Used as a random seed.
        """
        # A dict of prompts, or the element structure of a `tf.data.Dataset`.
        structure = getattr(inputs, "element_spec", inputs)
        if isinstance(structure, dict) and "negative_prompts" in structure:
            raise ValueError(
                "`negative_prompts` are not supported by FLUX.1, which does "
                "not use classifier-free guidance. Remove `negative_prompts` "
                "from `inputs`."
            )
        guidance_embed = self.backbone.guidance_embed
        if num_steps is None:
            num_steps = 28 if guidance_embed else 4
        if not guidance_embed:
            guidance_scale = None
        elif guidance_scale is None:
            guidance_scale = 3.5
        elif guidance_scale < 1.0:
            # `TextToImage.generate()` drops guidance scales of 1 and below,
            # which `denoise_step` then treats as `1.0`.
            raise ValueError(
                "`guidance_scale` must be at least `1.0`. Received: "
                f"guidance_scale={guidance_scale}"
            )
        return super().generate(
            inputs,
            num_steps=num_steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "use_dynamic_shifting": self.use_dynamic_shifting,
                "shift": self.shift,
            }
        )
        return config
