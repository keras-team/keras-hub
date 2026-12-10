import keras
import numpy as np
from keras import ops

from keras_hub.src.models.gemma4_unified.gemma4_unified_image_converter import (
    Gemma4UnifiedImageConverter,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.tensor_utils import tf


class Gemma4UnifiedImageConverterTest(TestCase):
    """Tests for Gemma4UnifiedImageConverter."""

    def _make_converter(self, **kwargs):
        defaults = {
            "patch_size": 16,
            "max_soft_tokens": 280,
            "pooling_kernel_size": 3,
        }
        defaults.update(kwargs)
        return Gemma4UnifiedImageConverter(**defaults)

    def test_output_keys(self):
        """Converter should return pixel_values and pixel_position_ids."""
        converter = self._make_converter()
        img = np.random.rand(1, 768, 768, 3).astype("float32") * 255
        outputs = converter(img)
        self.assertIn("pixel_values", outputs)
        self.assertIn("pixel_position_ids", outputs)

    def test_output_shapes(self):
        """Output tensors should have the expected shapes."""
        converter = self._make_converter()
        img = np.random.rand(1, 768, 768, 3).astype("float32") * 255
        outputs = converter(img)

        pv = ops.convert_to_numpy(outputs["pixel_values"])
        pos = ops.convert_to_numpy(outputs["pixel_position_ids"])

        # (batch, max_soft_tokens, model_patch_dim)
        self.assertEqual(pv.shape[0], 1)
        self.assertEqual(pv.shape[1], 280)
        # model_patch_dim = (pooling_kernel_size * patch_size)^2 * 3
        expected_dim = (3 * 16) ** 2 * 3  # 6912
        self.assertEqual(pv.shape[2], expected_dim)

        # (batch, max_soft_tokens, 2)
        self.assertEqual(pos.shape, (1, 280, 2))

    def test_padding_positions_are_negative(self):
        """Padding positions should be -1, valid positions >= 0."""
        converter = self._make_converter()
        img = np.random.rand(1, 768, 768, 3).astype("float32") * 255
        outputs = converter(img)
        pos = ops.convert_to_numpy(outputs["pixel_position_ids"])

        # Valid positions should be >= 0
        valid_mask = ~np.all(pos == -1, axis=-1)
        if valid_mask.any():
            valid_pos = pos[valid_mask]
            self.assertTrue(np.all(valid_pos >= 0))

    def test_no_mixed_padding_corruption(self):
        """Valid positions should never be -1 due to mixed kernel groups."""
        converter = self._make_converter()
        img = np.random.rand(1, 768, 768, 3).astype("float32") * 255
        outputs = converter(img)
        pos = ops.convert_to_numpy(outputs["pixel_position_ids"])[0]

        padding_mask = np.all(pos == -1, axis=-1)
        valid_pos = pos[~padding_mask]
        # All valid positions must be >= 0 (no corruption from padding)
        self.assertTrue(
            np.all(valid_pos >= 0),
            f"Found negative coords in valid positions: "
            f"{valid_pos[valid_pos < 0]}",
        )

    def test_tf_data_path(self):
        """Converter should work inside tf.data.Dataset.map."""
        converter = self._make_converter()
        imgs = np.random.rand(2, 768, 768, 3).astype("float32") * 255
        ds = tf.data.Dataset.from_tensor_slices(imgs).batch(2).map(converter)
        for batch in ds.take(1):
            pv = batch["pixel_values"]
            pos = batch["pixel_position_ids"]
            self.assertEqual(pv.shape[0], 2)
            self.assertEqual(pv.shape[1], 280)
            self.assertEqual(pos.shape, (2, 280, 2))

    def test_get_config_round_trip(self):
        """get_config / from_config should reproduce identical parameters."""
        converter = self._make_converter()
        config = converter.get_config()

        self.assertEqual(config["patch_size"], 16)
        self.assertEqual(config["max_soft_tokens"], 280)
        self.assertEqual(config["pooling_kernel_size"], 3)

        restored = Gemma4UnifiedImageConverter.from_config(config)
        self.assertEqual(restored.patch_size, 16)
        self.assertEqual(restored.max_soft_tokens, 280)
        self.assertEqual(restored.pooling_kernel_size, 3)

    def test_scale_offset(self):
        """Scale and offset should normalise pixel values."""
        converter = self._make_converter(
            scale=[1 / 255.0, 1 / 255.0, 1 / 255.0],
            offset=[0.0, 0.0, 0.0],
        )
        img = np.random.randint(0, 256, size=(1, 768, 768, 3)).astype("float32")
        outputs = converter(img)
        pv = ops.convert_to_numpy(outputs["pixel_values"])
        self.assertAllInRange(pv, -1.0, 1.1)

    def test_extreme_aspect_ratio_long_side_cap(self):
        """Extreme aspect ratios cap long side at max_soft_tokens*side_mult."""
        converter = self._make_converter(max_soft_tokens=70)
        wide = np.random.randint(0, 256, (1, 10, 2000, 3)).astype("float32")
        tall = np.random.randint(0, 256, (1, 2000, 10, 3)).astype("float32")
        out_w = converter(wide)
        out_t = converter(tall)
        self.assertEqual(tuple(out_w["pixel_values"].shape), (1, 70, 6912))
        self.assertEqual(tuple(out_t["pixel_values"].shape), (1, 70, 6912))

        ds = tf.data.Dataset.from_tensor_slices(wide).batch(1).map(converter)
        for batch in ds.take(1):
            self.assertEqual(tuple(batch["pixel_values"].shape), (1, 70, 6912))

    def test_unbatched_3d_variable_size_list_and_symbolic_input(self):
        """Supports 3-D unbatched, tf.data 3-D, lists, and KerasTensor."""
        converter = self._make_converter(
            patch_size=4, max_soft_tokens=4, pooling_kernel_size=2
        )
        img_3d = np.random.randint(0, 256, (16, 16, 3)).astype("float32")
        out_3d = converter(img_3d)
        self.assertEqual(tuple(out_3d["pixel_values"].shape), (4, 192))
        self.assertEqual(tuple(out_3d["pixel_position_ids"].shape), (4, 2))

        ds = tf.data.Dataset.from_tensor_slices(np.stack([img_3d, img_3d])).map(
            converter
        )
        for item in ds.take(1):
            self.assertEqual(tuple(item["pixel_values"].shape), (4, 192))

        img_a = np.random.randint(0, 256, (16, 16, 3)).astype("float32")
        img_b = np.random.randint(0, 256, (8, 24, 3)).astype("float32")
        out_list = converter([img_a, img_b])
        self.assertEqual(tuple(out_list["pixel_values"].shape), (2, 4, 192))

        sym = keras.Input(shape=(None, None, 3))
        sym_out = converter(sym)
        self.assertEqual(tuple(sym_out["pixel_values"].shape), (None, 4, 192))
        self.assertEqual(
            tuple(sym_out["pixel_position_ids"].shape), (None, 4, 2)
        )
