import pytest
from keras import backend
from keras import ops

from keras_hub.src.models.clip.clip_text_encoder import CLIPTextEncoder
from keras_hub.src.models.flux.flux_backbone import FluxBackbone
from keras_hub.src.models.stable_diffusion_3.t5_encoder import T5Encoder
from keras_hub.src.models.vae.vae_backbone import VAEBackbone
from keras_hub.src.tests.test_case import TestCase


class FluxBackboneTest(TestCase):
    def setUp(self):
        vae = VAEBackbone(
            [32, 32, 32, 32],
            [1, 1, 1, 1],
            [32, 32, 32, 32],
            [1, 1, 1, 1],
            # Use `mode` generate a deterministic output.
            sampler_method="mode",
            name="vae",
        )
        clip_l = CLIPTextEncoder(
            10,
            16,
            16,
            2,
            2,
            32,
            "quick_gelu",
            -2,
            name="clip_l",
        )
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

        self.pipeline_models = {
            "vae": vae,
            "clip_l": clip_l,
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


class FluxBackboneComponentsTest(TestCase):
    """The CLIP-L and T5 text encoders and the VAE `FluxTextToImage` uses."""

    def setUp(self):
        self.clip_l = CLIPTextEncoder(
            10, 16, 16, 1, 2, 32, max_sequence_length=8, name="clip_l"
        )
        self.t5 = T5Encoder(
            vocabulary_size=10,
            num_layers=1,
            num_heads=2,
            hidden_dim=24,
            intermediate_dim=32,
            key_value_dim=8,
            dropout=0.0,
            tie_embedding_weights=True,
            name="t5",
        )
        self.vae = VAEBackbone(
            [32, 32], [1, 1], [32, 32], [1, 1], sample_channels=8, name="vae"
        )
        self.init_kwargs = {
            "input_channels": 16,
            "hidden_size": 32,
            "mlp_ratio": 2.0,
            "num_heads": 2,
            "depth": 1,
            "depth_single_blocks": 1,
            "axes_dim": [4, 6, 6],
            "theta": 10_000,
            "use_bias": True,
            "text_shape": (None, 24),
            "y_shape": (16,),
            "image_shape": (32, 32, 3),
            "clip_l": self.clip_l,
            "t5": self.t5,
            "vae": self.vae,
            "shift": 3.0,
            "use_dynamic_shifting": True,
        }

    def test_components_are_part_of_the_backbone(self):
        backbone = FluxBackbone(**self.init_kwargs)
        weight_ids = {id(weight) for weight in backbone.weights}
        for model in (self.clip_l, self.t5, self.vae):
            for weight in model.weights:
                self.assertIn(id(weight), weight_ids)

    def test_serialization(self):
        backbone = FluxBackbone(**self.init_kwargs)
        self.run_serialization_test(backbone)
        restored = FluxBackbone.from_config(backbone.get_config())
        self.assertIsInstance(restored.t5, T5Encoder)
        self.assertEqual(restored.image_shape, (32, 32, 3))
        self.assertEqual(restored.shift, 3.0)
        self.assertTrue(restored.use_dynamic_shifting)

    def test_dtype_reaches_components(self):
        config = FluxBackbone(**self.init_kwargs).get_config()
        restored = FluxBackbone.from_config({**config, "dtype": "bfloat16"})
        for model in (restored.clip_l, restored.t5, restored.vae):
            self.assertEqual(model.dtype_policy.name, "bfloat16")

    def test_invalid_components(self):
        with self.assertRaisesRegex(ValueError, "`clip_l`"):
            FluxBackbone(**{**self.init_kwargs, "y_shape": (32,)})
        with self.assertRaisesRegex(ValueError, "`t5`"):
            FluxBackbone(**{**self.init_kwargs, "text_shape": (None, 32)})
        with self.assertRaisesRegex(ValueError, "latent channels"):
            FluxBackbone(
                **{
                    **self.init_kwargs,
                    "input_channels": 32,
                    "latent_shape": None,
                }
            )
        with self.assertRaisesRegex(ValueError, "image_shape"):
            FluxBackbone(**{**self.init_kwargs, "image_shape": (30, 32, 3)})
