"""Tests for TIPSv2 Vision Encoder."""

import os

import keras
import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.dinov2.dinov2_layers import DINOV2Embedding
from keras_hub.src.models.dinov2.dinov2_layers import DINOV2Layer
from keras_hub.src.models.tipsv2.tipsv2_vision_encoder import (
    TIPSv2VisionEncoder,
)
from keras_hub.src.tests.test_case import TestCase


class TIPSv2VisionEncoderTest(TestCase):
    def setUp(self):
        self.image_size = 28
        self.patch_size = 14
        self.hidden_dim = 32
        self.num_patches = (self.image_size // self.patch_size) ** 2  # 4
        self.num_register_tokens = 1

        self.init_kwargs = {
            "patch_size": self.patch_size,
            "hidden_dim": self.hidden_dim,
            "num_layers": 2,
            "num_heads": 4,
            "intermediate_dim": 64,
            "init_values": 1.0,
            "num_register_tokens": self.num_register_tokens,
            "ffn_layer": "mlp",
            "image_shape": (self.image_size, self.image_size, 3),
        }
        self.input_data = {
            "images": ops.ones((2, self.image_size, self.image_size, 3)),
        }

    def test_backbone_basics(self):
        self.run_backbone_test(
            cls=TIPSv2VisionEncoder,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output_shape={
                "cls_token": (2, 1, self.hidden_dim),
                "register_tokens": (
                    2,
                    self.num_register_tokens,
                    self.hidden_dim,
                ),
                "patch_tokens": (2, self.num_patches, self.hidden_dim),
            },
        )

    def test_output_values(self):
        encoder = TIPSv2VisionEncoder(**self.init_kwargs)
        outputs = encoder(self.input_data)

        # Check output shapes.
        self.assertEqual(outputs["cls_token"].shape, (2, 1, self.hidden_dim))
        self.assertEqual(
            outputs["register_tokens"].shape,
            (2, self.num_register_tokens, self.hidden_dim),
        )
        self.assertEqual(
            outputs["patch_tokens"].shape,
            (2, self.num_patches, self.hidden_dim),
        )

        # All outputs should be finite.
        for key in ["cls_token", "register_tokens", "patch_tokens"]:
            self.assertTrue(
                np.all(np.isfinite(ops.convert_to_numpy(outputs[key]))),
                f"{key} has non-finite values",
            )

    def test_swiglu_ffn(self):
        """Test with SwiGLU FFN layer (used by g/14 variant)."""
        init_kwargs = {**self.init_kwargs, "ffn_layer": "swiglu"}
        encoder = TIPSv2VisionEncoder(**init_kwargs)
        outputs = encoder(self.input_data)
        self.assertEqual(outputs["cls_token"].shape, (2, 1, self.hidden_dim))

    def test_no_register_tokens(self):
        """Test with num_register_tokens=0."""
        init_kwargs = {**self.init_kwargs, "num_register_tokens": 0}
        encoder = TIPSv2VisionEncoder(**init_kwargs)
        outputs = encoder(self.input_data)
        self.assertEqual(outputs["cls_token"].shape, (2, 1, self.hidden_dim))
        self.assertEqual(
            outputs["patch_tokens"].shape,
            (2, self.num_patches, self.hidden_dim),
        )

    def test_get_config_roundtrip(self):
        encoder = TIPSv2VisionEncoder(**self.init_kwargs)
        config = encoder.get_config()

        self.assertEqual(config["patch_size"], self.patch_size)
        self.assertEqual(config["hidden_dim"], self.hidden_dim)
        self.assertEqual(config["num_layers"], 2)
        self.assertEqual(config["num_heads"], 4)
        self.assertEqual(config["intermediate_dim"], 64)
        self.assertEqual(config["init_values"], 1.0)
        self.assertEqual(
            config["num_register_tokens"], self.num_register_tokens
        )
        self.assertEqual(config["ffn_layer"], "mlp")
        self.assertEqual(
            config["image_shape"],
            (self.image_size, self.image_size, 3),
        )
        self.assertEqual(config["data_format"], encoder.data_format)

        # Roundtrip.
        restored = TIPSv2VisionEncoder.from_config(config)
        outputs = restored(self.input_data)
        self.assertEqual(outputs["cls_token"].shape, (2, 1, self.hidden_dim))

    def test_uses_dinov2_layers_and_requires_intermediate_dim(self):
        encoder = TIPSv2VisionEncoder(**self.init_kwargs)
        for block in encoder.vision_blocks:
            self.assertIsInstance(block, DINOV2Layer)

        kwargs_without_inter = dict(self.init_kwargs)
        kwargs_without_inter.pop("intermediate_dim")
        with self.assertRaises(TypeError):
            TIPSv2VisionEncoder(**kwargs_without_inter)

        fp16_encoder = TIPSv2VisionEncoder(
            **{**self.init_kwargs, "num_layers": 1, "num_heads": 1},
            dtype="mixed_float16",
        )
        out = fp16_encoder(self.input_data)
        for key in ("cls_token", "register_tokens", "patch_tokens"):
            self.assertTrue(np.all(np.isfinite(ops.convert_to_numpy(out[key]))))

    def test_channels_first_config_roundtrip(self):
        encoder = TIPSv2VisionEncoder(
            **{
                **self.init_kwargs,
                "image_shape": (3, self.image_size, self.image_size),
                "data_format": "channels_first",
            }
        )
        config = encoder.get_config()
        self.assertEqual(config["data_format"], "channels_first")
        restored = TIPSv2VisionEncoder.from_config(config)
        self.assertEqual(restored.data_format, "channels_first")
        self.assertEqual(
            tuple(restored.image_shape),
            (3, self.image_size, self.image_size),
        )

    @pytest.mark.large
    def test_position_embedding_interpolation(self):
        encoder = TIPSv2VisionEncoder(**self.init_kwargs)
        outputs = encoder(self.input_data)

        # `position_embedding_shape=None` is stored resolved, so a preset
        # keeps its pretrained grid when `image_shape` is overridden.
        config = encoder.get_config()
        self.assertEqual(
            tuple(config["position_embedding_shape"]),
            (self.image_size, self.image_size, 3),
        )

        # Same-resolution `.keras` round trip is exact.
        keras_path = os.path.join(self.get_temp_dir(), "encoder.keras")
        encoder.save(keras_path)
        reloaded = keras.models.load_model(keras_path)
        self.assertAllClose(
            outputs, reloaded(self.input_data), atol=1e-6, rtol=1e-6
        )

        # A saved preset loads at another resolution.
        preset_dir = os.path.join(self.get_temp_dir(), "encoder_preset")
        encoder.save_to_preset(preset_dir)
        resized = TIPSv2VisionEncoder.from_preset(
            preset_dir, image_shape=(42, 42, 3)
        )
        resized_outputs = resized({"images": ops.ones((2, 42, 42, 3))})
        self.assertEqual(
            resized_outputs["patch_tokens"].shape, (2, 9, self.hidden_dim)
        )
        expected_table = DINOV2Embedding._interpolate_position_embeddings(
            encoder.embeddings.position_embeddings,
            patch_size=self.patch_size,
            source_shape=(self.image_size, self.image_size),
            target_shape=(42, 42),
            antialias=True,
            interpolation="bilinear",
        )
        self.assertAllClose(
            resized.embeddings.interpolated_position_embeddings,
            expected_table,
        )

    def test_interpolation_uses_reference_settings(self):
        # The reference encoder resizes with antialiased bilinear. Downsample
        # (4x4 -> 2x2 grid), where both the mode and antialiasing matter.
        encoder = TIPSv2VisionEncoder(
            **{**self.init_kwargs, "position_embedding_shape": (56, 56, 3)}
        )
        config = encoder.get_config()
        self.assertTrue(config["antialias_in_interpolation"])
        self.assertEqual(config["interpolation_mode"], "bilinear")
        embeddings = encoder.embeddings
        args = (
            embeddings.position_embeddings,
            self.patch_size,
            (56, 56),
            (self.image_size, self.image_size),
        )
        interpolate = DINOV2Embedding._interpolate_position_embeddings
        expected = interpolate(*args, antialias=True, interpolation="bilinear")
        self.assertAllClose(
            embeddings.interpolated_position_embeddings, expected
        )
        # Guard: the test can tell each wrong setting apart.
        for antialias, mode in ((False, "bilinear"), (True, "bicubic")):
            other = interpolate(*args, antialias=antialias, interpolation=mode)
            self.assertNotAllClose(expected, other)

    def test_position_embedding_finetune_round_trip(self):
        encoder = TIPSv2VisionEncoder(**self.init_kwargs)
        pos_table = encoder.embeddings.interpolated_position_embeddings
        # Non-uniform (LayerNorm cancels a constant shift) and all positive,
        # so the signed difference from the stored table sums below zero.
        update = np.random.default_rng(0).uniform(
            0.05, 0.1, size=tuple(pos_table.shape)
        )
        pos_table.assign(
            ops.convert_to_numpy(pos_table) + update.astype("float32")
        )
        tuned_table = ops.convert_to_numpy(pos_table)
        finetuned = encoder(self.input_data)

        weights_path = os.path.join(self.get_temp_dir(), "tipsv2.weights.h5")
        encoder.save_weights(weights_path)
        fresh = TIPSv2VisionEncoder(**self.init_kwargs)
        fresh.load_weights(weights_path)
        self.assertAllClose(
            fresh.embeddings.interpolated_position_embeddings,
            tuned_table,
            atol=1e-6,
        )
        self.assertAllClose(finetuned, fresh(self.input_data), atol=1e-6)

    def test_non_square_image_shape_raises(self):
        with self.assertRaisesRegex(
            ValueError, "height and width to be the same"
        ):
            TIPSv2VisionEncoder(
                **{**self.init_kwargs, "image_shape": (28, 42, 3)}
            )

    def test_non_square_position_embedding_shape_raises(self):
        with self.assertRaisesRegex(
            ValueError, "same in `position_embedding_shape`"
        ):
            TIPSv2VisionEncoder(
                **{**self.init_kwargs, "position_embedding_shape": (28, 42, 3)}
            )

    def test_unknown_ffn_layer_raises(self):
        with self.assertRaisesRegex(ValueError, "Received: ffn_layer='SwiGLU'"):
            TIPSv2VisionEncoder(**{**self.init_kwargs, "ffn_layer": "SwiGLU"})

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=TIPSv2VisionEncoder,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )
