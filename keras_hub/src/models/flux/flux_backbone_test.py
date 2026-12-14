import keras
import numpy as np
import pytest
from keras import backend
from keras import ops

from keras_hub.src.models.clip.clip_text_encoder import CLIPTextEncoder
from keras_hub.src.models.flux.flux_backbone import FluxBackbone
from keras_hub.src.models.stable_diffusion_3.t5_encoder import T5Encoder
from keras_hub.src.models.vae.vae_backbone import VAEBackbone
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import gelu_approximate


class FluxBackboneTest(TestCase):
    def setUp(self):
        self.init_kwargs = {
            "input_channels": 64,
            "hidden_size": 256,
            "mlp_ratio": 2.0,
            "num_heads": 4,
            "depth": 2,
            "depth_single_blocks": 4,
            "axes_dim": [8, 28, 28],
            "theta": 10_000,
            "use_bias": True,
            "guidance_embed": True,
            "latent_shape": (16, 64),
            "text_shape": (16, 64),
            "image_ids_shape": (16, 3),
            "text_ids_shape": (16, 3),
            "y_shape": (64,),
        }

        self.input_data = {
            "image": ops.ones((1, 16, 64)),
            "image_ids": ops.ones((1, 16, 3)),
            "text": ops.ones((1, 16, 64)),
            "text_ids": ops.ones((1, 16, 3)),
            "y": ops.ones((1, 64)),
            "timesteps": ops.ones((1)),
            "guidance": ops.ones((1)),
        }

    def test_backbone_basics(self):
        self.run_backbone_test(
            cls=FluxBackbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output_shape=(
                1,
                16,
                64,
            ),
            run_quantization_check=False,
        )

    def test_latent_shape_defaults_to_input_channels(self):
        init_kwargs = {**self.init_kwargs, "input_channels": 32}
        del init_kwargs["latent_shape"]
        backbone = FluxBackbone(**init_kwargs)
        self.assertEqual(tuple(backbone.latent_shape), (None, 32))
        self.assertEqual(backbone.input["image"].shape, (None, None, 32))

    def test_rejects_latent_shape_channel_mismatch(self):
        with self.assertRaisesRegex(ValueError, "latent_shape"):
            FluxBackbone(**{**self.init_kwargs, "latent_shape": (16, 32)})

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=FluxBackbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )

    @pytest.mark.xfail(
        condition=backend.backend() == "torch",
        reason="torch.export guard from Flux's dynamic num_heads reshape.",
    )
    def test_litert_export(self):
        self.run_litert_export_test(
            cls=FluxBackbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            comparison_mode="statistical",
            output_thresholds={"*": {"max": 1e-4, "mean": 1e-5}},
        )


class FluxDynamicShapeTest(TestCase):
    """The published preset has `None` sequence axes, so it must be exercised.

    With static axes the final text/image split happens to work. With
    dynamic axes `text.shape[1]` is `None` during graph construction, and
    `image[:, None:, ...]` is a silent no-op that leaves the text tokens in
    the output -- the model still runs and still produces a plausible
    tensor, just with the wrong sequence length.
    """

    def test_output_contains_only_image_tokens(self):
        backbone = FluxBackbone(
            input_channels=64,
            hidden_size=256,
            mlp_ratio=2.0,
            num_heads=4,
            depth=2,
            depth_single_blocks=2,
            axes_dim=[8, 28, 28],
            theta=10_000,
            use_bias=True,
            guidance_embed=False,
            latent_shape=(None, 64),
            text_shape=(None, 64),
            image_ids_shape=(None, 3),
            text_ids_shape=(None, 3),
            y_shape=(64,),
        )
        # Deliberately unequal: if the text tokens were not stripped the
        # output length would be 17 rather than 12.
        image_length, text_length = 12, 5
        output = backbone(
            {
                "image": ops.ones((1, image_length, 64)),
                "image_ids": ops.ones((1, image_length, 3)),
                "text": ops.ones((1, text_length, 64)),
                "text_ids": ops.ones((1, text_length, 3)),
                "y": ops.ones((1, 64)),
                "timesteps": ops.ones((1,)),
            }
        )
        self.assertEqual(tuple(ops.shape(output)), (1, image_length, 64))


def make_components(text_dim=24, clip_dim=16, latent_channels=4):
    """Tiny CLIP-L, T5 and VAE models for a `FluxBackbone`."""
    clip_l = CLIPTextEncoder(
        64, clip_dim, clip_dim, 2, 2, 32, max_sequence_length=8, name="clip_l"
    )
    t5 = T5Encoder(
        64,
        2,
        2,
        text_dim,
        32,
        key_value_dim=8,
        activation=gelu_approximate,
        name="t5",
    )
    vae = VAEBackbone(
        [32, 32],
        [1, 1],
        [32, 32],
        [1, 1],
        sample_channels=2 * latent_channels,
        scale=0.3611,
        shift=0.1159,
        name="vae",
    )
    return clip_l, t5, vae


class FluxBackboneComponentsTest(TestCase):
    def setUp(self):
        self.clip_l, self.t5, self.vae = make_components()
        self.init_kwargs = {
            "input_channels": 16,
            "hidden_size": 32,
            "mlp_ratio": 2.0,
            "num_heads": 2,
            "depth": 1,
            "depth_single_blocks": 1,
            "axes_dim": [4, 4, 8],
            "theta": 10_000,
            "use_bias": True,
            "text_shape": (None, 24),
            "y_shape": (16,),
            "image_shape": (32, 32, 3),
            "clip_l": self.clip_l,
            "t5": self.t5,
            "vae": self.vae,
        }

    def test_components_are_part_of_the_backbone(self):
        backbone = FluxBackbone(**self.init_kwargs)
        self.assertIs(backbone.clip_l, self.clip_l)
        self.assertIs(backbone.t5, self.t5)
        self.assertIs(backbone.vae, self.vae)
        weight_ids = set(id(weight) for weight in backbone.weights)
        for model in (self.clip_l, self.t5, self.vae):
            for weight in model.weights:
                self.assertIn(id(weight), weight_ids)
        # The functional graph is still the transformer only.
        self.assertNotIn("token_ids", backbone.input)

    def test_components_are_optional(self):
        backbone = FluxBackbone(
            **{**self.init_kwargs, "clip_l": None, "t5": None, "vae": None}
        )
        self.assertIsNone(backbone.clip_l)
        config = backbone.get_config()
        for key in ("clip_l", "t5", "vae"):
            self.assertIsNone(config[key])
        restored = FluxBackbone.from_config(config)
        self.assertIsNone(restored.vae)

    def test_serialization(self):
        self.run_serialization_test(FluxBackbone(**self.init_kwargs))

    def test_save_and_load_weights(self):
        backbone = FluxBackbone(**self.init_kwargs)
        save_dir = self.get_temp_dir()
        backbone.save_to_preset(save_dir)
        restored = FluxBackbone.from_preset(save_dir)
        self.assertIsInstance(restored.t5, T5Encoder)
        for model, restored_model in (
            (backbone.clip_l, restored.clip_l),
            (backbone.t5, restored.t5),
            (backbone.vae, restored.vae),
        ):
            for weight, restored_weight in zip(
                model.weights, restored_model.weights
            ):
                self.assertAllClose(weight, restored_weight)
        token_ids = np.ones((1, 6), "int32")
        inputs = {"token_ids": token_ids, "padding_mask": token_ids}
        self.assertAllClose(backbone.t5(inputs), restored.t5(inputs))

    def test_dtype_reaches_components(self):
        backbone = FluxBackbone(**self.init_kwargs)
        config = backbone.get_config()
        config["dtype"] = "bfloat16"
        restored = FluxBackbone.from_config(config)
        for model in (restored, restored.clip_l, restored.t5, restored.vae):
            self.assertEqual(model.dtype_policy.name, "bfloat16")
        # Without a dtype, the components use the default policy.
        config["dtype"] = None
        restored = FluxBackbone.from_config(config)
        self.assertEqual(
            restored.vae.dtype_policy.name, keras.config.dtype_policy().name
        )

    def test_invalid_components(self):
        clip_l, t5, vae = make_components(
            text_dim=32, clip_dim=32, latent_channels=8
        )
        with self.assertRaisesRegex(ValueError, "pooled text vector"):
            FluxBackbone(**{**self.init_kwargs, "clip_l": clip_l})
        with self.assertRaisesRegex(ValueError, "text features"):
            FluxBackbone(**{**self.init_kwargs, "t5": t5})
        with self.assertRaisesRegex(ValueError, "latent channels"):
            FluxBackbone(**{**self.init_kwargs, "vae": vae})
        # The tiny VAE downsamples by 2, and the latents are packed by 2.
        with self.assertRaisesRegex(ValueError, "divisible by .* 4"):
            FluxBackbone(**{**self.init_kwargs, "image_shape": (34, 32, 3)})
