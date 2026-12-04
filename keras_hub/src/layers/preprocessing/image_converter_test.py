import os
import pathlib

import grain
import keras
import numpy as np
import pytest
from absl.testing import parameterized
from keras import ops

from keras_hub.src.layers.preprocessing.image_converter import ImageConverter
from keras_hub.src.models.resnet.resnet_backbone import ResNetBackbone
from keras_hub.src.models.resnet.resnet_image_converter import (
    ResNetImageConverter,
)
from keras_hub.src.tests.test_case import TestCase


class ImageConverterTest(TestCase):
    def setUp(self):
        super().setUp()
        self._allow_python_workflow = True

    def test_layer_basics(self):
        self.run_preprocessing_layer_test(
            cls=ImageConverter,
            init_kwargs={
                "image_size": (4, 4),
                "scale": 1 / 255.0,
                "_allow_python_workflow": self._allow_python_workflow,
            },
            input_data=np.ones((2, 10, 10, 3)) * 255.0,
            expected_output=np.ones((2, 4, 4, 3)).tolist(),
        )

    def test_data_format_is_serialized(self):
        # `run_preprocessing_layer_test` compares config to config, so a key
        # that is missing from `get_config` is missing on both sides and
        # matches. The value only matters once the global image data format
        # differs from the one the converter was built with.
        converter = ImageConverter(
            image_size=(4, 4),
            scale=1 / 255.0,
            _allow_python_workflow=self._allow_python_workflow,
        )
        built = converter.data_format
        config = converter.get_config()
        self.assertEqual(config["data_format"], built)

        original = keras.config.image_data_format()
        other = (
            "channels_first" if built == "channels_last" else "channels_last"
        )
        try:
            keras.config.set_image_data_format(other)
            # `get_config` does not save `_allow_python_workflow`.
            config["_allow_python_workflow"] = self._allow_python_workflow
            revived = ImageConverter.from_config(config)
            self.assertEqual(revived.data_format, built)
            self.assertEqual(revived.resizing.data_format, built)
            shape = (2, 3, 4, 4) if built == "channels_first" else (2, 4, 4, 3)
            outputs = revived(np.ones(shape))
            self.assertEqual(ops.shape(outputs), shape)
        finally:
            keras.config.set_image_data_format(original)

    def test_channels_first_scalar_scale_and_offset(self):
        converter = ImageConverter(
            scale=1 / 255.0,
            offset=-1.0,
            data_format="channels_first",
            _allow_python_workflow=self._allow_python_workflow,
        )
        inputs = np.ones((2, 3, 4, 4)) * 255.0
        self.assertAllClose(converter(inputs), np.zeros((2, 3, 4, 4)))
        self.assertAllClose(converter(inputs[0]), np.zeros((3, 4, 4)))

    def test_resize_simple(self):
        converter = ImageConverter(
            height=4,
            width=4,
            scale=1 / 255.0,
            _allow_python_workflow=self._allow_python_workflow,
        )
        inputs = np.ones((10, 10, 3)) * 255.0
        outputs = converter(inputs)
        self.assertAllClose(outputs, ops.ones((4, 4, 3)))

    def test_resize_in_model(self):
        converter = ImageConverter(
            height=4,
            width=4,
            scale=1 / 255.0,
            _allow_python_workflow=self._allow_python_workflow,
        )
        inputs = keras.Input(shape=(10, 10, 3))
        outputs = converter(inputs)
        model = keras.Model(inputs, outputs)
        batch = np.ones((1, 10, 10, 3)) * 255.0
        self.assertAllClose(model(batch), ops.ones((1, 4, 4, 3)))

    def test_unbatched(self):
        converter = ImageConverter(
            image_size=(4, 4),
            scale=(1.0 / 255.0, 0.8 / 255.0, 1.2 / 255.0),
            offset=(0.2, -0.1, 0.25),
            _allow_python_workflow=self._allow_python_workflow,
        )
        inputs = np.ones((10, 10, 3)) * 128
        outputs = converter(inputs)
        self.assertEqual(ops.shape(outputs), (4, 4, 3))
        self.assertAllClose(outputs[:, :, 0], np.ones((4, 4)) * 0.701961)
        self.assertAllClose(outputs[:, :, 1], np.ones((4, 4)) * 0.301569)
        self.assertAllClose(outputs[:, :, 2], np.ones((4, 4)) * 0.852353)

    def test_dtypes(self):
        converter = ImageConverter(
            image_size=(4, 4),
            scale=1.0 / 255.0,
            _allow_python_workflow=self._allow_python_workflow,
        )
        int_image = ops.ones((10, 10, 3), dtype="uint8") * 255
        float_image = ops.ones((10, 10, 3), dtype="float64") * 255
        self.assertDTypeEqual(converter(int_image), "float32")
        self.assertDTypeEqual(converter(float_image), "float32")
        self.assertAllClose(converter(int_image), np.ones((4, 4, 3)))
        self.assertAllClose(converter(float_image), np.ones((4, 4, 3)))
        converter = ImageConverter(
            image_size=(4, 4),
            scale=1.0 / 255.0,
            dtype="bfloat16",
            _allow_python_workflow=self._allow_python_workflow,
        )
        self.assertDTypeEqual(converter(int_image), "bfloat16")
        self.assertDTypeEqual(converter(float_image), "bfloat16")
        self.assertAllClose(converter(int_image), np.ones((4, 4, 3)))
        self.assertAllClose(converter(float_image), np.ones((4, 4, 3)))

    def test_integer_input_with_offset_and_no_scale(self):
        converter = ImageConverter(
            scale=None,
            offset=-1.5,
            _allow_python_workflow=self._allow_python_workflow,
        )
        inputs = ops.convert_to_tensor(np.array([[[10, 200, 255]]], "uint8"))
        self.assertAllClose(converter(inputs), [[[8.5, 198.5, 253.5]]])
        converter = ImageConverter(
            scale=None,
            offset=-100.0,
            _allow_python_workflow=self._allow_python_workflow,
        )
        self.assertAllClose(converter(inputs), [[[-90.0, 100.0, 155.0]]])

    @parameterized.parameters(
        (True, False),
        (False, True),
    )
    def test_resize_batch(self, crop_to_aspect_ratio, pad_to_aspect_ratio):
        converter = ImageConverter(
            image_size=(4, 4),
            scale=(1.0 / 255.0, 0.8 / 255.0, 1.2 / 255.0),
            offset=(0.2, -0.1, 0.25),
            crop_to_aspect_ratio=crop_to_aspect_ratio,
            pad_to_aspect_ratio=pad_to_aspect_ratio,
            _allow_python_workflow=self._allow_python_workflow,
        )
        inputs = np.ones((2, 10, 10, 3)) * 128
        outputs = converter(inputs)
        self.assertEqual(ops.shape(outputs), (2, 4, 4, 3))
        self.assertAllClose(outputs[:, :, :, 0], np.ones((2, 4, 4)) * 0.701961)
        self.assertAllClose(outputs[:, :, :, 1], np.ones((2, 4, 4)) * 0.301569)
        self.assertAllClose(outputs[:, :, :, 2], np.ones((2, 4, 4)) * 0.852353)

    def test_pad_and_crop_to_aspect_ratio(self):
        with self.assertRaisesRegex(ValueError, "Only one of"):
            _ = ImageConverter(
                image_size=(4, 4),
                scale=1 / 255.0,
                crop_to_aspect_ratio=True,
                pad_to_aspect_ratio=True,
                _allow_python_workflow=self._allow_python_workflow,
            )

    def test_preset_accessors(self):
        resnet_presets = set(ResNetImageConverter.presets.keys())
        all_presets = set(ImageConverter.presets.keys())
        self.assertContainsSubset(resnet_presets, all_presets)
        self.assertIn("resnet_50_imagenet", resnet_presets)
        self.assertIn("resnet_50_imagenet", all_presets)

    @pytest.mark.large
    def test_from_preset(self):
        self.assertIsInstance(
            ImageConverter.from_preset("resnet_50_imagenet"),
            ResNetImageConverter,
        )

    @pytest.mark.large
    def test_from_preset_errors(self):
        with self.assertRaises(ValueError):
            ImageConverter.from_preset("bert_tiny_en_uncased")
        with self.assertRaises(ValueError):
            # No loading on a non-keras model.
            ImageConverter.from_preset("hf://spacy/en_core_web_sm")

    @pytest.mark.large
    def test_save_to_preset(self):
        save_dir = self.get_temp_dir()
        converter = ImageConverter.from_preset(
            "resnet_50_imagenet",
            interpolation="nearest",
            _allow_python_workflow=self._allow_python_workflow,
        )
        converter.save_to_preset(save_dir)
        # Save a tiny backbone so the preset is valid.
        backbone = ResNetBackbone(
            input_conv_filters=[64],
            input_conv_kernel_sizes=[7],
            stackwise_num_filters=[64, 64, 64],
            stackwise_num_blocks=[2, 2, 2],
            stackwise_num_strides=[1, 2, 2],
            block_type="basic_block",
            use_pre_activation=True,
        )
        backbone.save_to_preset(save_dir)

        # Check existence of files.
        path = pathlib.Path(save_dir)
        self.assertTrue(os.path.exists(path / "image_converter.json"))

        # Check loading.
        restored = ImageConverter.from_preset(save_dir)
        test_image = np.random.rand(100, 100, 3) * 255
        self.assertAllClose(restored(test_image), converter(test_image))

    def test_grain_outputs_numpy(self):
        converter = ImageConverter(
            image_size=(4, 4),
            scale=1 / 255.0,
        )
        images = [
            np.random.randint(0, 255, size=(6, 6, 3)).astype("uint8"),
            np.random.randint(0, 255, size=(8, 8, 3)).astype("uint8"),
        ]
        # Direct call returns backend tensors.
        self.assertNotIsInstance(converter(images[0]), np.ndarray)
        # Grain returns numpy arrays.
        ds = grain.MapDataset.source(images).map(converter)
        for output in ds:
            self.assertIsInstance(output, np.ndarray)
            self.assertEqual(output.shape, (4, 4, 3))
        (batch,) = list(ds.batch(2))
        self.assertIsInstance(batch, np.ndarray)
        self.assertEqual(batch.shape, (2, 4, 4, 3))
        # Numerics match the direct call.
        self.assertAllClose(batch[0], converter(images[0]))

    def test_inhomogeneous_batch(self):
        if not self._allow_python_workflow:
            self.skipTest("TF workflow does not support inhomogeneous batches.")
        converter = ImageConverter(
            image_size=(4, 4),
            scale=1 / 255.0,
            _allow_python_workflow=self._allow_python_workflow,
        )
        inputs = [
            np.ones((10, 10, 3)) * 255.0,
            np.ones((20, 20, 3)) * 128.0,
        ]
        outputs = converter(inputs)
        self.assertIsInstance(outputs, list)
        self.assertEqual(len(outputs), 2)
        self.assertEqual(ops.shape(outputs[0]), (4, 4, 3))
        self.assertEqual(ops.shape(outputs[1]), (4, 4, 3))
        self.assertAllClose(outputs[0], ops.ones((4, 4, 3)))
        self.assertAllClose(outputs[1], ops.ones((4, 4, 3)) * (128.0 / 255.0))


@pytest.mark.requires_tf
class ImageConverterTFTest(ImageConverterTest):
    """Set `_allow_python_workflow=False` to test TF execution."""

    def setUp(self):
        super().setUp()
        self._allow_python_workflow = False
