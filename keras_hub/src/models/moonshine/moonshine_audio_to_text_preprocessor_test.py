import inspect
import os
from unittest import mock

import keras
import numpy as np
import pytest

from keras_hub.src.models.moonshine.moonshine_audio_converter import (
    MoonshineAudioConverter,
)
from keras_hub.src.models.moonshine.moonshine_audio_to_text_preprocessor import (  # noqa: E501
    MoonshineAudioToTextPreprocessor,
)
from keras_hub.src.models.moonshine.moonshine_tokenizer import (
    MoonshineTokenizer,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tests.test_case import assert_grain_safe_types
from keras_hub.src.utils import tensor_utils

try:
    import grain
except ImportError:
    grain = None


def _device_type(x):
    """The device type a backend tensor lives on: `"cpu"`, `"gpu"`, ..."""
    if keras.backend.backend() == "tensorflow":
        return x.device.rsplit("device:", 1)[-1].split(":")[0].lower()
    if keras.backend.backend() == "jax":
        return next(iter(x.devices())).platform
    if keras.backend.backend() == "torch":
        return x.device.type
    raise ValueError(f"Unsupported backend: {keras.backend.backend()}")


class MoonshineAudioToTextPreprocessorTest(TestCase):
    def setUp(self):
        self.tokenizer = MoonshineTokenizer(
            proto=os.path.join(self.get_test_data_dir(), "llama_test_vocab.spm")
        )
        self.audio_converter = MoonshineAudioConverter()
        self.init_kwargs = {
            "audio_converter": self.audio_converter,
            "tokenizer": self.tokenizer,
            "decoder_sequence_length": 8,
        }
        # NOTE: Since keras.ops.convert_to_tensor() does not support
        # dtype="string" for the JAX and PyTorch backends, the only way to pass
        # inputs that aren't a mix of tensors and non-tensors is to use a
        # library-specific function. Using np.random.normal here as a substitute
        # to a librosa.load() call.
        self.input_data = (
            {
                "audio": np.random.normal(size=(1, 16000, 1)),
                "text": ["the quick brown fox"],
            },
        )

    def test_preprocessor_basics(self):
        preprocessor = MoonshineAudioToTextPreprocessor(**self.init_kwargs)
        output = preprocessor(*self.input_data)
        x_out, y_out, sample_weight_out = output
        self.assertIn("encoder_input_values", x_out)
        self.assertIn("encoder_padding_mask", x_out)
        self.assertIn("decoder_token_ids", x_out)
        self.assertIn("decoder_padding_mask", x_out)
        self.assertAllEqual(
            keras.ops.shape(x_out["encoder_input_values"]),
            (1, 16000, 1),
        )
        self.assertAllEqual(
            keras.ops.shape(x_out["encoder_padding_mask"]),
            (1, 16000),
        )
        self.assertAllEqual(keras.ops.shape(x_out["decoder_token_ids"]), (1, 8))
        self.assertAllEqual(
            keras.ops.shape(x_out["decoder_padding_mask"]), (1, 8)
        )
        self.assertAllEqual(keras.ops.shape(y_out), (1, 8))
        self.assertAllEqual(keras.ops.shape(sample_weight_out), (1, 8))

    @pytest.mark.skipif(grain is None, reason="grain is not installed")
    def test_grain_pipeline(self):
        # `MoonshineAudioConverter` requires a batch dimension on its audio
        # input, so this preprocessor is mapped over batched Grain elements
        # rather than one sample at a time.
        preprocessor = MoonshineAudioToTextPreprocessor(**self.init_kwargs)
        expected = preprocessor(*self.input_data)
        ds = grain.MapDataset.source([self.input_data])
        (output,) = list(ds.map(lambda x: preprocessor(*x)))
        assert_grain_safe_types(output)
        self.assertAllClose(output, expected)
        # Update the decoder sequence length.
        preprocessor.decoder_sequence_length = 5
        (output,) = list(ds.map(lambda x: preprocessor(*x)))
        x_out, y_out, sample_weight_out = output
        self.assertEqual(x_out["decoder_token_ids"].shape, (1, 5))
        self.assertEqual(y_out.shape, (1, 5))
        self.assertEqual(sample_weight_out.shape, (1, 5))

    def test_generate_preprocess(self):
        preprocessor = MoonshineAudioToTextPreprocessor(**self.init_kwargs)
        output = preprocessor.generate_preprocess(self.input_data[0])
        self.assertIn("encoder_input_values", output)
        self.assertAllEqual(
            keras.ops.shape(output["encoder_input_values"]),
            (1, 16000, 1),
        )
        self.assertAllClose(output["decoder_token_ids"].shape, [1, 8])

        # Scalar text with batch=1 matches length-1 list.
        scalar_single = preprocessor.generate_preprocess(
            {
                "audio": self.input_data[0]["audio"],
                "text": "the quick brown fox",
            }
        )
        self.assertAllEqual(
            scalar_single["decoder_token_ids"], output["decoder_token_ids"]
        )
        self.assertAllEqual(
            scalar_single["decoder_padding_mask"],
            output["decoder_padding_mask"],
        )

        # Scalar and length-1 text broadcast across a batch of audio.
        batched_audio = np.random.normal(size=(2, 16000, 1))
        expected = preprocessor.generate_preprocess(
            {"audio": batched_audio, "text": ["quick", "quick"]}
        )
        for text in (
            "quick",
            b"quick",
            ["quick"],
            np.array("quick"),
            np.array(["quick"]),
        ):
            broadcast = preprocessor.generate_preprocess(
                {"audio": batched_audio, "text": text}
            )
            self.assertAllEqual(
                broadcast["decoder_token_ids"], expected["decoder_token_ids"]
            )
            self.assertAllEqual(
                broadcast["decoder_padding_mask"],
                expected["decoder_padding_mask"],
            )

        with self.assertRaisesRegex(ValueError, "Batch size mismatch"):
            preprocessor.generate_preprocess(
                {"audio": batched_audio, "text": ["quick", "earth", "brown"]}
            )

    @pytest.mark.requires_tf
    def test_generate_preprocess_in_tf_function(self):
        tf = tensor_utils.tf
        preprocessor = MoonshineAudioToTextPreprocessor(**self.init_kwargs)
        batched_audio = np.zeros((2, 1600, 1), dtype="float32")
        expected = preprocessor.generate_preprocess(
            {"audio": batched_audio, "text": ["quick", "quick"]}
        )
        for text in (tf.constant("quick"), tf.constant(["quick"])):
            out = preprocessor.generate_preprocess(
                {"audio": batched_audio, "text": text}
            )
            self.assertAllEqual(
                out["decoder_token_ids"], expected["decoder_token_ids"]
            )
        with self.assertRaisesRegex(ValueError, "Batch size mismatch"):
            preprocessor.generate_preprocess(
                {
                    "audio": batched_audio,
                    "text": tf.constant(["quick", "earth", "brown"]),
                }
            )

        @tf.function(
            input_signature=[
                {
                    "audio": tf.TensorSpec([None, 1600, 1], tf.float32),
                    "text": tf.TensorSpec([], tf.string),
                }
            ]
        )
        def fn_rank0(x):
            return preprocessor.generate_preprocess(x)["decoder_token_ids"]

        self.assertAllEqual(
            fn_rank0(
                {"audio": tf.zeros([2, 1600, 1]), "text": tf.constant("quick")}
            ),
            expected["decoder_token_ids"],
        )

        @tf.function(
            input_signature=[
                {
                    "audio": tf.TensorSpec([None, 1600, 1], tf.float32),
                    "text": tf.TensorSpec([None], tf.string),
                }
            ]
        )
        def fn_dynamic(x):
            return preprocessor.generate_preprocess(x)["decoder_token_ids"]

        self.assertAllEqual(
            fn_dynamic(
                {
                    "audio": tf.zeros([2, 1600, 1]),
                    "text": tf.constant(["quick"]),
                }
            ),
            expected["decoder_token_ids"],
        )
        self.assertAllEqual(
            fn_dynamic(
                {
                    "audio": tf.zeros([2, 1600, 1]),
                    "text": tf.constant(["quick", "quick"]),
                }
            ),
            expected["decoder_token_ids"],
        )
        with self.assertRaisesRegex(
            tf.errors.InvalidArgumentError,
            "Batch size mismatch between audio and text prompts.",
        ):
            fn_dynamic(
                {
                    "audio": tf.zeros([2, 1600, 1]),
                    "text": tf.constant(["quick", "earth", "brown"]),
                }
            )

        @tf.function(
            input_signature=[
                {
                    "audio": tf.TensorSpec([None, 1600, 1], tf.float32),
                    "text": tf.TensorSpec([3], tf.string),
                }
            ]
        )
        def fn_static3(x):
            return preprocessor.generate_preprocess(x)["decoder_token_ids"]

        with self.assertRaisesRegex(
            tf.errors.InvalidArgumentError,
            "Batch size mismatch between audio and text prompts.",
        ):
            fn_static3(
                {
                    "audio": tf.zeros([2, 1600, 1]),
                    "text": tf.constant(["quick", "earth", "brown"]),
                }
            )

    @pytest.mark.skipif(grain is None, reason="grain is not installed")
    def test_grain_pipeline_generate_preprocess(self):
        preprocessor = MoonshineAudioToTextPreprocessor(**self.init_kwargs)
        expected = preprocessor.generate_preprocess(self.input_data[0])
        ds = grain.MapDataset.source([self.input_data[0]])
        # Without TensorFlow, `preprocessing_function` is a no-op, so the
        # undecorated `_generate_preprocess` covers the `tf is None` path.
        unwrapped = inspect.unwrap(
            MoonshineAudioToTextPreprocessor._generate_preprocess
        )
        orig_logical_not = keras.ops.logical_not
        orig_convert = tensor_utils.convert_preprocessing_inputs
        seen_devices = []
        input_devices = []

        def tracked_logical_not(*args, **kwargs):
            result = orig_logical_not(*args, **kwargs)
            seen_devices.append(_device_type(result))
            return result

        def tracked_convert(*args, **kwargs):
            result = orig_convert(*args, **kwargs)
            # Only the top-level call sees the feature dict; nested calls
            # convert its values.
            if isinstance(result, dict):
                input_devices.append(_device_type(result["audio"]))
            return result

        with (
            mock.patch.object(
                keras.ops, "logical_not", side_effect=tracked_logical_not
            ),
            mock.patch.object(
                tensor_utils, "convert_preprocessing_inputs", tracked_convert
            ),
        ):
            (output,) = list(ds.map(preprocessor.generate_preprocess))
            with mock.patch.object(
                MoonshineAudioToTextPreprocessor,
                "_generate_preprocess",
                unwrapped,
            ):
                (unwrapped_output,) = list(
                    ds.map(preprocessor.generate_preprocess)
                )

        assert_grain_safe_types(output)
        self.assertAllClose(output, expected)
        assert_grain_safe_types(unwrapped_output)
        self.assertAllClose(unwrapped_output, expected)
        self.assertEqual(seen_devices, ["cpu", "cpu"])
        expected_inputs = [] if tensor_utils.tf is None else ["cpu"]
        self.assertEqual(input_devices, expected_inputs)

    def test_generate_postprocess(self):
        preprocessor = MoonshineAudioToTextPreprocessor(**self.init_kwargs)
        input_data = {
            "decoder_token_ids": keras.ops.ones((1, 5), dtype="int32"),
            "decoder_padding_mask": keras.ops.ones((1, 5)),
        }
        output = preprocessor.generate_postprocess(input_data)
        self.assertIsInstance(output, list)
        self.assertIsInstance(output[0], str)

        vocab_size = preprocessor.tokenizer.vocabulary_size()
        one_d_output = preprocessor.generate_postprocess(
            {
                "decoder_token_ids": np.array(
                    [1, 4, 9, -1, vocab_size + 5, 2, 0, 0], dtype="int32"
                ),
                "decoder_padding_mask": np.array(
                    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0], dtype="float32"
                ),
            }
        )
        self.assertEqual(one_d_output, "brown round")

    def test_generate_postprocess_batched(self):
        preprocessor = MoonshineAudioToTextPreprocessor(**self.init_kwargs)
        batch_size = 3
        sequence_length = 5
        input_data = {
            "decoder_token_ids": keras.ops.ones(
                (batch_size, sequence_length), dtype="int32"
            ),
            "decoder_padding_mask": keras.ops.ones(
                (batch_size, sequence_length)
            ),
        }
        output = preprocessor.generate_postprocess(input_data)
        self.assertIsInstance(output, list)
        self.assertEqual(len(output), batch_size)
        for item in output:
            self.assertIsInstance(item, str)

        vocab_size = preprocessor.tokenizer.vocabulary_size()
        batched_data = {
            "decoder_token_ids": np.array(
                [
                    [1, 4, 9, -1, vocab_size + 5, 2, 0, 0],
                    [1, 5, 7, 2, 0, 0, 0, 0],
                ],
                dtype="int32",
            ),
            "decoder_padding_mask": np.array(
                [
                    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                ],
                dtype="float32",
            ),
        }
        self.assertEqual(
            preprocessor.generate_postprocess(batched_data),
            ["brown round", "earth is"],
        )

    @pytest.mark.requires_tf
    def test_generate_postprocess_in_tf_function_and_tf_data(self):
        tf = tensor_utils.tf
        preprocessor = MoonshineAudioToTextPreprocessor(**self.init_kwargs)
        vocab_size = preprocessor.tokenizer.vocabulary_size()
        input_data = {
            "decoder_token_ids": np.array(
                [
                    [1, 4, 9, -1, vocab_size + 5, 2, 0, 0],
                    [1, 5, 7, 2, 0, 0, 0, 0],
                ],
                dtype="int32",
            ),
            "decoder_padding_mask": np.array(
                [
                    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                ],
                dtype="float32",
            ),
        }
        self.run_generate_postprocess_tf_test(
            preprocessor, input_data, ["brown round", "earth is"]
        )
        ragged_inputs = {
            "decoder_token_ids": tf.ragged.constant(
                [[1, 4, 9, -1, vocab_size + 5], [1, 5]]
            ),
            "decoder_padding_mask": tf.ragged.constant(
                [[True, True, True, True, True], [True, True]]
            ),
        }
        self.assertEqual(
            preprocessor.generate_postprocess(ragged_inputs),
            ["brown round", "earth"],
        )

    @pytest.mark.extra_large
    def test_all_presets(self):
        for preset in MoonshineAudioToTextPreprocessor.presets:
            self.run_preset_test(
                cls=MoonshineAudioToTextPreprocessor,
                preset=preset,
                input_data=self.input_data[0],
            )

    def test_serialization(self):
        instance = MoonshineAudioToTextPreprocessor(**self.init_kwargs)
        self.run_serialization_test(instance=instance)
