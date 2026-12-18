import os

import keras
import numpy as np

from keras_hub.src.models.gemma4_unified.gemma4_unified_audio_embedder import (
    Gemma4UnifiedAudioEmbedder,
)
from keras_hub.src.tests.test_case import TestCase


class Gemma4UnifiedAudioEmbedderTest(TestCase):
    """Tests for Gemma4UnifiedAudioEmbedder."""

    def _make_embedder(self, hidden_dim=32, audio_embed_dim=16, **kwargs):
        defaults = {
            "hidden_dim": hidden_dim,
            "audio_embed_dim": audio_embed_dim,
            "dtype": "float32",
        }
        defaults.update(kwargs)
        return Gemma4UnifiedAudioEmbedder(**defaults)

    def test_output_shape(self):
        """Embedder should project audio_embed_dim → hidden_dim."""
        embedder = self._make_embedder()
        audio_features = np.random.rand(2, 10, 16).astype("float32")
        audio_mask = np.ones((2, 10), dtype="bool")
        output = embedder(audio_features, audio_mask)
        self.assertEqual(output.shape, (2, 10, 32))

    def test_single_sample(self):
        """Single-sample batched input should work."""
        embedder = self._make_embedder()
        audio_features = np.random.rand(1, 10, 16).astype("float32")
        audio_mask = np.ones((1, 10), dtype="bool")
        output = embedder(audio_features, audio_mask)
        self.assertEqual(output.shape, (1, 10, 32))

    def test_output_is_finite(self):
        """Output should not contain NaN or Inf."""
        import keras

        embedder = self._make_embedder()
        audio_features = np.random.rand(2, 10, 16).astype("float32")
        audio_mask = np.ones((2, 10), dtype="bool")
        output = embedder(audio_features, audio_mask)
        self.assertFalse(
            bool(keras.ops.any(keras.ops.isnan(output))),
            "Output contains NaN",
        )
        self.assertFalse(
            bool(keras.ops.any(keras.ops.isinf(output))),
            "Output contains Inf",
        )

    def test_get_config_round_trip(self):
        """get_config / from_config should reproduce identical parameters."""
        embedder = self._make_embedder()
        config = embedder.get_config()

        self.assertEqual(config["hidden_dim"], 32)
        self.assertEqual(config["audio_embed_dim"], 16)

        restored = Gemma4UnifiedAudioEmbedder.from_config(config)
        self.assertEqual(restored.hidden_dim, 32)
        self.assertEqual(restored.audio_embed_dim, 16)

    def test_build_is_called(self):
        """Embedder should be built after first call."""
        embedder = self._make_embedder()
        audio_features = np.random.rand(2, 10, 16).astype("float32")
        audio_mask = np.ones((2, 10), dtype="bool")
        embedder(audio_features, audio_mask)
        self.assertTrue(embedder.built)

    def test_custom_layer_norm_epsilon(self):
        """Custom layer_norm_epsilon should be stored correctly."""
        embedder = self._make_embedder(layer_norm_epsilon=1e-5)
        self.assertAlmostEqual(embedder.layer_norm_epsilon, 1e-5)

    def test_exact_output(self):
        """Deterministic weights match pinned float32 output."""
        embedder = self._make_embedder()
        audio_features = np.ones((2, 10, 16), dtype="float32")
        audio_mask = np.ones((2, 10), dtype="bool")

        embedder(audio_features, audio_mask)
        rng = np.random.default_rng(0)
        embedder.set_weights(
            [
                rng.standard_normal(w.shape).astype("float32") * 0.1
                for w in embedder.weights
            ]
        )

        output = embedder(audio_features, audio_mask)
        self.assertEqual(output.shape, (2, 10, 32))

        import keras

        out_np = keras.ops.convert_to_numpy(output)
        expected = [
            -0.049372494,
            0.10350018,
            -0.15298781,
            0.28178325,
            -0.14632004,
        ]
        # Measured on CPU; 1e-3 covers TF32 drift in the GPU matrix.
        self.assertAllClose(out_np[0, 0, :5], expected, atol=1e-3)

    def test_with_partial_mask(self):
        """Partial boolean mask leaves unmasked positions identical to full."""
        import keras

        embedder = self._make_embedder()
        rng = np.random.default_rng(1)
        audio_features = rng.standard_normal((2, 10, 16)).astype("float32")
        full_mask = np.ones((2, 10), dtype="bool")
        partial_mask = np.ones((2, 10), dtype="bool")
        partial_mask[0, 6:] = False
        partial_mask[1, 4:] = False

        out_full = keras.ops.convert_to_numpy(
            embedder(audio_features, full_mask)
        )
        out_partial = keras.ops.convert_to_numpy(
            embedder(audio_features, partial_mask)
        )
        self.assertEqual(out_partial.shape, (2, 10, 32))
        self.assertAllClose(out_partial[0, :6], out_full[0, :6], atol=1e-5)
        self.assertAllClose(out_partial[1, :4], out_full[1, :4], atol=1e-5)

    def test_model_subclass_dtype_round_trip(self):
        """Subclasses keras.Model and preserves bfloat16 across round-trips."""
        embedder = self._make_embedder(dtype="bfloat16")
        self.assertIsInstance(embedder, keras.Model)
        self.assertEqual(embedder.dtype_policy.name, "bfloat16")
        self.assertEqual(embedder.compute_dtype, "bfloat16")

        restored = Gemma4UnifiedAudioEmbedder.from_config(embedder.get_config())
        self.assertEqual(restored.dtype_policy.name, "bfloat16")
        self.assertEqual(restored.compute_dtype, "bfloat16")
        self.assertEqual(
            restored.embedding_projection.compute_dtype, "bfloat16"
        )

        deserialized = keras.layers.deserialize(
            keras.layers.serialize(embedder)
        )
        self.assertEqual(deserialized.dtype_policy.name, "bfloat16")
        self.assertEqual(
            deserialized.embedding_projection.compute_dtype, "bfloat16"
        )

    def test_saved_model(self):
        """Keras .keras save/load round-trip matches forward outputs."""
        rng = np.random.default_rng(3)
        audio_features = rng.standard_normal((2, 6, 16)).astype("float32")
        audio_mask = np.ones((2, 6), dtype="bool")

        embedder = self._make_embedder(dtype="float32")
        expected = embedder(audio_features, audio_mask)

        path = os.path.join(self.get_temp_dir(), "audio_embedder.keras")
        keras.saving.save_model(embedder, path)
        restored = keras.saving.load_model(path)
        self.assertIsInstance(restored, Gemma4UnifiedAudioEmbedder)
        self.assertAllClose(
            restored(audio_features, audio_mask), expected, atol=1e-5
        )

    def test_compute_output_shape_3d_and_4d(self):
        embedder = self._make_embedder()
        self.assertEqual(
            tuple(embedder.compute_output_shape((2, 10, 16))), (2, 10, 32)
        )
        # The backbone calls the embedder on `(batch, clips, frames, feat)`.
        self.assertEqual(
            tuple(embedder.compute_output_shape((2, 3, 10, 16))),
            (2, 3, 10, 32),
        )

    def test_single_arg_call(self):
        embedder = self._make_embedder()
        audio_features = np.random.rand(2, 10, 16).astype("float32")
        self.assertAllClose(
            embedder(audio_features),
            embedder(audio_features, np.ones((2, 10), dtype="bool")),
        )

    def test_build_validates_input_shape(self):
        embedder = self._make_embedder(audio_embed_dim=16)
        with self.assertRaisesRegex(ValueError, "audio_embed_dim=16"):
            embedder.build((None, None, 12))
        for shape in ((None, None, 16), None):
            embedder = self._make_embedder(audio_embed_dim=16)
            embedder.build(shape)
            self.assertEqual(
                tuple(embedder.embedding_projection.kernel.shape), (16, 32)
            )

    def test_int8_quantization_round_trip(self):
        embedder = self._make_embedder()
        audio_features = np.random.rand(2, 10, 16).astype("float32")
        embedder(audio_features)
        embedder.quantize("int8")
        expected = embedder(audio_features)

        restored = Gemma4UnifiedAudioEmbedder.from_config(embedder.get_config())
        restored.build((None, None, 16))
        self.assertEqual(len(restored.weights), len(embedder.weights))
        restored.set_weights(embedder.get_weights())
        self.assertAllClose(restored(audio_features), expected)
