import json
import os

import grain
import numpy as np

from keras_hub.src.layers.preprocessing.image_converter import ImageConverter
from keras_hub.src.models.qwen2_vl.qwen2_vl_image_converter import (
    Qwen2VLImageConverter,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_backbone import (
    Qwen3OmniBackbone,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_image_converter import (
    Qwen3OmniImageConverter,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tests.test_case import assert_grain_safe_types


class Qwen3OmniImageConverterTest(TestCase):
    def setUp(self):
        self.init_kwargs = {
            "patch_size": 14,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "min_pixels": 56 * 56,
            "max_pixels": 56 * 56 * 4,
            "image_mean": (0.5, 0.5, 0.5),
            "image_std": (0.5, 0.5, 0.5),
        }
        self.converter = Qwen3OmniImageConverter(**self.init_kwargs)

    def test_matches_qwen2_vl_converter(self):
        image = np.random.RandomState(0).randint(
            0, 256, (56, 56, 3), dtype="uint8"
        )
        expected = Qwen2VLImageConverter(**self.init_kwargs)(image)
        output = self.converter(image)
        self.assertAllClose(output["patches"], expected["patches"])
        self.assertAllEqual(output["grid_thw"], expected["grid_thw"])

    def test_serialization(self):
        self.run_serialization_test(self.converter)
        revived = Qwen3OmniImageConverter.from_config(
            self.converter.get_config()
        )
        self.assertEqual(revived.patch_size, 14)
        self.assertEqual(revived.temporal_patch_size, 2)
        self.assertEqual(revived.merge_size, 2)
        self.assertEqual(revived.min_pixels, 56 * 56)
        self.assertEqual(revived.max_pixels, 56 * 56 * 4)
        image = np.random.RandomState(0).randint(
            0, 256, (56, 56, 3), dtype="uint8"
        )
        output = self.converter(image)
        revived_output = revived(image)
        self.assertAllClose(revived_output["patches"], output["patches"])
        self.assertAllEqual(revived_output["grid_thw"], output["grid_thw"])

    def test_backbone_cls(self):
        self.assertIs(Qwen3OmniImageConverter.backbone_cls, Qwen3OmniBackbone)

    def test_defaults_are_omni_not_qwen2_vl(self):
        converter = Qwen3OmniImageConverter()
        self.assertEqual(converter.patch_size, 16)
        self.assertEqual(converter.temporal_patch_size, 2)
        self.assertEqual(converter.merge_size, 2)
        self.assertAllClose(converter.image_mean, [0.5] * 3)
        self.assertAllClose(converter.image_std, [0.5] * 3)

    def test_grain_map(self):
        image = np.ones((56, 56, 3), dtype="uint8") * 7
        expected = self.converter(image)
        ds = grain.MapDataset.source([image, image]).map(self.converter)
        for element in ds:
            assert_grain_safe_types(element)
            self.assertAllClose(element["patches"], expected["patches"])
            self.assertAllEqual(element["grid_thw"], [[1, 4, 4]])

    def test_from_preset(self):
        # Write the small subset of a released Qwen3-Omni HF checkpoint
        # config that the converter loader reads.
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

        converter = ImageConverter.from_preset(preset_dir)
        self.assertIsInstance(converter, Qwen3OmniImageConverter)
        self.assertEqual(converter.patch_size, 16)
        self.assertEqual(converter.temporal_patch_size, 2)
        self.assertEqual(converter.merge_size, 2)
        self.assertEqual(converter.min_pixels, 3136)
        self.assertEqual(converter.max_pixels, 12845056)
        self.assertAllClose(converter.image_mean, [0.5, 0.5, 0.5])
        self.assertAllClose(converter.image_std, [0.5, 0.5, 0.5])
