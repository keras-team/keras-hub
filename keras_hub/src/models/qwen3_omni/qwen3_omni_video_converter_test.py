import json
import os

import grain
import pytest

from keras_hub.src.layers.preprocessing.video_converter import VideoConverter
from keras_hub.src.models.qwen2_vl import qwen2_vl_video_converter_test
from keras_hub.src.models.qwen3_omni.qwen3_omni_image_converter import (
    Qwen3OmniImageConverter,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_video_converter import (
    Qwen3OmniVideoConverter,
)
from keras_hub.src.tests.test_case import assert_grain_safe_types
from keras_hub.src.utils.tensor_utils import tf


class Qwen3OmniVideoConverterTest(
    qwen2_vl_video_converter_test.Qwen2VLVideoConverterTest,
):
    """Qwen3-Omni runs the shared video-converter suite against
    ``Qwen3OmniVideoConverter``, plus the defaults and serialization
    paths specific to this subclass."""

    video_converter_cls = Qwen3OmniVideoConverter
    image_converter_cls = Qwen3OmniImageConverter

    def test_default_video_bounds(self):
        """Unlike Qwen2-VL, the Omni defaults are a fixed per-frame
        budget (128k/768k pixels), not the image converter's bounds."""
        converter = self.video_converter_cls()
        self.assertEqual(converter.min_pixels, 128 * 1024)
        self.assertEqual(converter.max_pixels, 768 * 1024)

    def test_default_image_converter_uses_omni_defaults(self):
        converter = Qwen3OmniVideoConverter()
        self.assertIsInstance(
            converter.image_converter, Qwen3OmniImageConverter
        )
        # Qwen3-Omni defaults
        self.assertEqual(converter.patch_size, 16)
        self.assertEqual(converter.temporal_patch_size, 2)
        self.assertEqual(converter.spatial_merge_size, 2)
        self.assertAllClose(converter.image_converter.image_mean, [0.5] * 3)
        self.assertAllClose(converter.image_converter.image_std, [0.5] * 3)

    def test_cap_pixels_per_frame_roundtrip(self):
        """`cap_pixels_per_frame` must survive the round-trip — the
        subclass passes it explicitly, which used to collide with the
        inherited config key in `from_config`."""
        converter = self.video_converter_cls(
            cap_pixels_per_frame=True, max_video_tokens=64
        )
        self.run_serialization_test(converter)
        revived = self.video_converter_cls.from_config(converter.get_config())
        self.assertTrue(revived.cap_pixels_per_frame)
        self.assertEqual(revived.max_video_tokens, 64)

    def test_patch_properties_delegate_to_image_converter(self):
        converter = self._make_converter()
        self.assertEqual(converter.patch_size, 14)
        self.assertEqual(converter.temporal_patch_size, 2)
        self.assertEqual(converter.spatial_merge_size, 2)

    def test_grain_map(self):
        converter = self._make_converter()
        video = self._make_video(num_frames=4)
        expected = converter(video)
        ds = grain.MapDataset.source([video, video]).map(converter)
        for element in ds:
            assert_grain_safe_types(element)
            self.assertEqual(element["patches"].shape, (32, 2, 14, 14, 3))
            self.assertAllClose(element["patches"], expected["patches"])
            self.assertAllEqual(element["grid_thw"], [[2, 4, 4]])

    @pytest.mark.requires_tf
    def test_tf_dataset_map(self):
        converter = self._make_converter()
        video = self._make_video(num_frames=4)
        expected = converter(video)

        # The converter runs on the host, so a `tf.data` pipeline reaches
        # it through `tf.py_function` — the same wrapping the preprocessor
        # applies to its media path.
        def convert(frames):
            output = converter(frames)
            return output["patches"], output["grid_thw"]

        def map_video(frames):
            patches, grid_thw = tf.py_function(
                convert, [frames], [tf.float32, tf.int32]
            )
            patches.set_shape((32, 2, 14, 14, 3))
            grid_thw.set_shape((1, 3))
            return {"patches": patches, "grid_thw": grid_thw}

        ds = tf.data.Dataset.from_tensor_slices([video])
        outputs = next(iter(ds.map(map_video)))
        self.assertAllClose(outputs["patches"], expected["patches"])
        self.assertAllEqual(outputs["grid_thw"], expected["grid_thw"])

    def test_from_preset_released_defaults(self):
        # Released Qwen3-Omni checkpoints ship no video preprocessor config;
        # the converter then uses the HF processor class defaults. Write the
        # small subset of the HF config the converter loader reads.
        preset_dir = os.path.join(self.get_temp_dir(), "hf_preset")
        os.makedirs(preset_dir)
        config = {
            "model_type": "qwen3_omni_moe",
            "thinker_config": {
                "vision_config": {
                    "patch_size": 16,
                    "temporal_patch_size": 2,
                    "spatial_merge_size": 2,
                },
            },
        }
        preprocessor_config = {
            "min_pixels": 3136,
            "max_pixels": 12845056,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
        }
        with open(os.path.join(preset_dir, "config.json"), "w") as f:
            json.dump(config, f)
        with open(
            os.path.join(preset_dir, "preprocessor_config.json"), "w"
        ) as f:
            json.dump(preprocessor_config, f)

        converter = VideoConverter.from_preset(preset_dir)
        self.assertIsInstance(converter, Qwen3OmniVideoConverter)
        self.assertEqual(converter.patch_size, 16)
        self.assertEqual(converter.temporal_patch_size, 2)
        self.assertEqual(converter.spatial_merge_size, 2)
        self.assertEqual(converter.min_pixels, 128 * 1024)
        self.assertEqual(converter.max_pixels, 768 * 1024)
        self.assertAllClose(
            converter.image_converter.image_mean, [0.5, 0.5, 0.5]
        )
        self.assertAllClose(
            converter.image_converter.image_std, [0.5, 0.5, 0.5]
        )

    @pytest.mark.large
    def test_from_hf_preset(self):
        converter = VideoConverter.from_preset("hf://tiny-random/qwen3-omni")
        self.assertIsInstance(converter, Qwen3OmniVideoConverter)
        # The patch geometry comes from the preset's `vision_config`.
        self.assertEqual(converter.patch_size, 16)
        self.assertEqual(converter.temporal_patch_size, 2)
        self.assertEqual(converter.spatial_merge_size, 2)
        # The normalization and pixel bounds come from the preset's
        # `preprocessor_config.json`; the video processor's null bounds
        # inherit the image converter's.
        self.assertAllClose(
            converter.image_converter.image_mean,
            [0.48145466, 0.4578275, 0.40821073],
        )
        self.assertAllClose(
            converter.image_converter.image_std,
            [0.26862954, 0.26130258, 0.27577711],
        )
        self.assertEqual(converter.min_pixels, 3136)
        self.assertEqual(converter.max_pixels, 1003520)
