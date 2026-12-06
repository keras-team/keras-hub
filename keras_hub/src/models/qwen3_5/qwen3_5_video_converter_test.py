import pytest
from keras import ops

from keras_hub.src.models.qwen3_5.qwen3_5_video_converter import (
    Qwen3_5VideoConverter,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.tensor_utils import tf


class Qwen3_5VideoConverterTest(TestCase):
    def setUp(self):
        self.converter = Qwen3_5VideoConverter(
            patch_size=14,
            temporal_patch_size=2,
            spatial_merge_size=2,
            min_pixels=1000,
            max_pixels=50000,
            scale=[1.0 / (0.5 * 255)] * 3,
            offset=[-0.5 / 0.5] * 3,
        )

    def test_call_ops(self):
        """Even temporal size, within pixel budget."""
        inputs = ops.ones((4, 60, 60, 3), dtype="float32")
        outputs = self.converter(inputs)
        self.assertEqual(outputs["patches"].shape, (32, 2, 14, 14, 3))
        self.assertAllEqual(outputs["grid_thw"], [2, 4, 4])

    def test_call_ops_padding(self):
        """Odd temporal size -> requires padding."""
        inputs = ops.ones((3, 60, 60, 3), dtype="float32")
        outputs = self.converter(inputs)
        self.assertEqual(outputs["patches"].shape, (32, 2, 14, 14, 3))
        self.assertAllEqual(outputs["grid_thw"], [2, 4, 4])

    def test_call_ops_downscaling(self):
        """Needs downscaling due to temporal * spatial exceeding max_pixels."""
        inputs = ops.ones((10, 200, 200, 3), dtype="float32")
        outputs = self.converter(inputs)
        self.assertEqual(outputs["patches"].shape, (80, 2, 14, 14, 3))
        self.assertAllEqual(outputs["grid_thw"], [5, 4, 4])

    def test_call_ops_upscaling(self):
        """Very small frames, no upscaling (above min_pixels)."""
        inputs = ops.ones((2, 20, 20, 3), dtype="float32")
        outputs = self.converter(inputs)
        self.assertEqual(outputs["patches"].shape, (4, 2, 14, 14, 3))
        self.assertAllEqual(outputs["grid_thw"], [1, 2, 2])

    @pytest.mark.extra_large
    @pytest.mark.requires_tf
    def test_tf_dataset_map(self):
        ds = tf.data.Dataset.from_tensor_slices(
            [ops.ones((4, 60, 60, 3), dtype="float32")]
        )
        ds = ds.map(self.converter)
        outputs = next(iter(ds))
        self.assertEqual(outputs["patches"].shape, (32, 2, 14, 14, 3))
        self.assertAllEqual(outputs["grid_thw"], [2, 4, 4])

    def test_call_ops_odd_frames_pixel_budget(self):
        """Odd frames use padded t_bar in beta for shrink and grow."""
        converter = Qwen3_5VideoConverter(
            patch_size=4,
            temporal_patch_size=2,
            spatial_merge_size=2,
            min_pixels=2048,
            max_pixels=16384,
        )
        downscaled = converter(ops.ones((3, 60, 90, 3), dtype="float32"))
        self.assertAllEqual(downscaled["grid_thw"], [2, 12, 18])
        upscaled = converter(ops.ones((3, 20, 20, 3), dtype="float32"))
        self.assertAllEqual(upscaled["grid_thw"], [2, 6, 6])

    @pytest.mark.requires_tf
    def test_tf_dataset_map_odd_frames_pixel_budget(self):
        converter = Qwen3_5VideoConverter(
            patch_size=4,
            temporal_patch_size=2,
            spatial_merge_size=2,
            min_pixels=2048,
            max_pixels=16384,
        )
        cases = [
            ((3, 60, 90, 3), [2, 12, 18]),
            ((3, 20, 20, 3), [2, 6, 6]),
        ]
        for input_shape, grid in cases:
            dataset = tf.data.Dataset.from_tensor_slices(
                [tf.ones(input_shape, dtype="float32")]
            ).map(converter)
            result = next(iter(dataset))
            self.assertAllEqual(result["grid_thw"], grid)
