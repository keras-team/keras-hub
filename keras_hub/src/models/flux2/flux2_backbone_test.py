import keras
import pytest
from keras import backend
from keras import ops

from keras_hub.src.models.flux2.flux2_backbone import Flux2Backbone
from keras_hub.src.models.flux2.flux2_vae import Flux2VAE
from keras_hub.src.models.qwen3.qwen3_backbone import Qwen3Backbone
from keras_hub.src.tests.test_case import TestCase


class Flux2BackboneTest(TestCase):
    def setUp(self):
        self.init_kwargs = {
            "input_channels": 16,
            "hidden_size": 64,
            "mlp_ratio": 3.0,
            "num_heads": 2,
            "depth": 2,
            "depth_single_blocks": 2,
            "axes_dim": [8, 8, 8, 8],
            "theta": 2000,
            "guidance_embed": False,
            "latent_shape": (12, 16),
            "text_shape": (5, 24),
            "image_ids_shape": (12, 4),
            "text_ids_shape": (5, 4),
        }
        self.input_data = {
            "image": ops.ones((2, 12, 16)),
            "image_ids": ops.ones((2, 12, 4)),
            "text": ops.ones((2, 5, 24)),
            "text_ids": ops.ones((2, 5, 4)),
            "timesteps": ops.ones((2,)),
        }

    def test_backbone_basics(self):
        self.run_backbone_test(
            cls=Flux2Backbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output_shape=(2, 12, 16),
            run_quantization_check=False,
        )

    def test_latent_shape_defaults_to_input_channels(self):
        # Not FLUX.2's 128 channels: the default must follow the model.
        init_kwargs = dict(self.init_kwargs)
        del init_kwargs["latent_shape"]
        backbone = Flux2Backbone(**init_kwargs)
        self.assertEqual(tuple(backbone.latent_shape), (None, 16))
        output = backbone(self.input_data)
        self.assertEqual(tuple(ops.shape(output)), (2, 12, 16))

    def test_rejects_latent_shape_channel_mismatch(self):
        with self.assertRaisesRegex(ValueError, "latent_shape"):
            Flux2Backbone(**{**self.init_kwargs, "latent_shape": (12, 128)})

    def test_guidance_embed(self):
        backbone = Flux2Backbone(**{**self.init_kwargs, "guidance_embed": True})
        self.assertIn("guidance", backbone.input)
        output = backbone({**self.input_data, "guidance": ops.ones((2,))})
        self.assertEqual(tuple(ops.shape(output)), (2, 12, 16))

    def test_no_biases(self):
        """No FLUX.2 linear layer has a bias; the checkpoint has none."""
        backbone = Flux2Backbone(**self.init_kwargs)
        biases = [w.path for w in backbone.weights if "bias" in w.path]
        self.assertEqual(biases, [])

    def test_modulation_is_shared(self):
        """One modulation projection per stream type, not one per block."""
        backbone = Flux2Backbone(**self.init_kwargs)
        modulation_weights = [
            w.path for w in backbone.weights if "modulation" in w.path
        ]
        # Image, text and single-stream projections, plus the final layer's
        # adaLN projection. Independent of `depth` and `depth_single_blocks`.
        self.assertEqual(len(modulation_weights), 4)

    def test_rejects_head_dim_mismatch(self):
        with self.assertRaisesRegex(ValueError, "axes_dim"):
            Flux2Backbone(**{**self.init_kwargs, "axes_dim": [8, 8, 8]})

    def test_rejects_indivisible_heads(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            Flux2Backbone(**{**self.init_kwargs, "num_heads": 3})

    def test_rejects_ids_axes_mismatch(self):
        with self.assertRaisesRegex(ValueError, "image_ids_shape"):
            Flux2Backbone(**{**self.init_kwargs, "image_ids_shape": (12, 3)})

    def make_components(self):
        text_encoder = Qwen3Backbone(
            vocabulary_size=32,
            num_layers=2,
            num_query_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            hidden_dim=16,
            intermediate_dim=32,
            name="text_encoder",
        )
        # 4 latent channels in 2x2 patches give the 16 `input_channels`.
        vae = Flux2VAE(
            [32, 32], [1, 1], [32, 32], [1, 1], latent_channels=4, name="vae"
        )
        return text_encoder, vae

    def test_components(self):
        text_encoder, vae = self.make_components()
        init_kwargs = {
            **self.init_kwargs,
            "image_shape": (32, 32, 3),
            "text_encoder": text_encoder,
            "vae": vae,
            "is_distilled": False,
        }
        backbone = Flux2Backbone(**init_kwargs)
        self.assertIs(backbone.text_encoder, text_encoder)
        self.assertIs(backbone.vae, vae)
        self.assertFalse(backbone.is_distilled)
        # Their weights are the backbone's: saved, sharded and counted with
        # it. The functional graph is still the transformer only.
        bare = Flux2Backbone(**self.init_kwargs)
        self.assertEqual(
            backbone.count_params(),
            bare.count_params()
            + text_encoder.count_params()
            + vae.count_params(),
        )
        output = backbone(self.input_data)
        self.assertEqual(tuple(ops.shape(output)), (2, 12, 16))

        # Serialized with the backbone, and `dtype` reaches them.
        self.run_serialization_test(backbone)
        config = backbone.get_config()
        restored = Flux2Backbone.from_config({**config, "dtype": "bfloat16"})
        self.assertIsInstance(restored.text_encoder, Qwen3Backbone)
        self.assertIsInstance(restored.vae, Flux2VAE)
        self.assertFalse(restored.is_distilled)
        for model in (restored, restored.text_encoder, restored.vae):
            self.assertEqual(model.dtype_policy.name, "bfloat16")

        # A quantized (`DTypePolicyMap`) dtype is specific to each model:
        # the backbone's is not passed on to the components ...
        policy_map = keras.dtype_policies.DTypePolicyMap(
            default_policy="bfloat16"
        )
        restored = Flux2Backbone.from_config({**config, "dtype": policy_map})
        self.assertIsInstance(
            restored.dtype_policy, keras.dtype_policies.DTypePolicyMap
        )
        for model in (restored.text_encoder, restored.vae):
            self.assertEqual(model.dtype_policy.name, "float32")
        # ... and a component's own is not overridden.
        text_encoder_config = config["text_encoder"]
        component_map = keras.dtype_policies.DTypePolicyMap(
            default_policy="float32"
        )
        restored = Flux2Backbone.from_config(
            {
                **config,
                "dtype": "bfloat16",
                "text_encoder": {
                    **text_encoder_config,
                    "config": {
                        **text_encoder_config["config"],
                        "dtype": keras.dtype_policies.serialize(component_map),
                    },
                },
            }
        )
        self.assertIsInstance(
            restored.text_encoder.dtype_policy,
            keras.dtype_policies.DTypePolicyMap,
        )
        self.assertEqual(restored.vae.dtype_policy.name, "bfloat16")

    def test_components_saved_to_preset(self):
        text_encoder, vae = self.make_components()
        backbone = Flux2Backbone(
            **{
                **self.init_kwargs,
                "image_shape": (32, 32, 3),
                "text_encoder": text_encoder,
                "vae": vae,
            }
        )
        save_dir = self.get_temp_dir()
        backbone.save_to_preset(save_dir)
        restored = Flux2Backbone.from_preset(save_dir)
        self.assertEqual(len(restored.weights), len(backbone.weights))
        for weight, restored_weight in zip(backbone.weights, restored.weights):
            self.assertAllClose(weight, restored_weight)

    def test_bfloat16_components_saved_to_preset(self):
        text_encoder, vae = self.make_components()
        backbone = Flux2Backbone(
            **{
                **self.init_kwargs,
                "image_shape": (32, 32, 3),
                "text_encoder": text_encoder,
                "vae": vae,
            }
        )
        backbone = Flux2Backbone.from_config(
            {**backbone.get_config(), "dtype": "bfloat16"}
        )
        save_dir = self.get_temp_dir()
        backbone.save_to_preset(save_dir)
        # Without a `dtype`, all three load in the default policy, as with
        # `Flux2TextToImage.from_preset()` ...
        restored = Flux2Backbone.from_preset(save_dir)
        for model in (restored, restored.text_encoder, restored.vae):
            self.assertEqual(model.dtype_policy.name, "float32")
        # ... and with one, all three load in it.
        restored = Flux2Backbone.from_preset(save_dir, dtype="bfloat16")
        for model in (restored, restored.text_encoder, restored.vae):
            self.assertEqual(model.dtype_policy.name, "bfloat16")
        for weight, restored_weight in zip(backbone.weights, restored.weights):
            self.assertAllClose(weight, restored_weight)

    def test_rejects_vae_mismatch(self):
        _, vae = self.make_components()
        with self.assertRaisesRegex(ValueError, "latent channels"):
            Flux2Backbone(
                **{
                    **self.init_kwargs,
                    "input_channels": 32,
                    "latent_shape": (12, 32),
                    "image_shape": (32, 32, 3),
                    "vae": vae,
                }
            )
        with self.assertRaisesRegex(ValueError, "divisible"):
            Flux2Backbone(
                **{**self.init_kwargs, "image_shape": (30, 32, 3), "vae": vae}
            )

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=Flux2Backbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )

    @pytest.mark.xfail(
        condition=backend.backend() == "torch",
        reason="torch.export guard from the dynamic num_heads reshape.",
    )
    def test_litert_export(self):
        self.run_litert_export_test(
            cls=Flux2Backbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            comparison_mode="statistical",
            output_thresholds={"*": {"max": 1e-4, "mean": 1e-5}},
        )


class Flux2DynamicShapeTest(TestCase):
    """Presets keep the sequence axes dynamic, so exercise that path.

    With dynamic axes `text.shape[1]` is `None` while the functional graph
    is built; the text tokens must still be stripped from the output.
    """

    def test_output_contains_only_image_tokens(self):
        backbone = Flux2Backbone(
            input_channels=16,
            hidden_size=64,
            mlp_ratio=3.0,
            num_heads=2,
            depth=1,
            depth_single_blocks=2,
            axes_dim=[8, 8, 8, 8],
            theta=2000,
            latent_shape=(None, 16),
            text_shape=(None, 24),
        )
        # Deliberately unequal, and different from any earlier call.
        for image_length, text_length in ((12, 5), (7, 9)):
            output = backbone(
                {
                    "image": ops.ones((1, image_length, 16)),
                    "image_ids": ops.ones((1, image_length, 4)),
                    "text": ops.ones((1, text_length, 24)),
                    "text_ids": ops.ones((1, text_length, 4)),
                    "timesteps": ops.ones((1,)),
                }
            )
            self.assertEqual(tuple(ops.shape(output)), (1, image_length, 16))
