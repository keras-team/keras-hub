import json
from unittest.mock import patch

import keras
import numpy as np
import pytest
from absl.testing import parameterized
from keras import ops

from keras_hub.src.metrics.clip_score import CLIPScore
from keras_hub.src.models.clip.clip_backbone import CLIPBackbone
from keras_hub.src.models.clip.clip_image_converter import CLIPImageConverter
from keras_hub.src.models.clip.clip_preprocessor import CLIPPreprocessor
from keras_hub.src.models.clip.clip_text_encoder import CLIPTextEncoder
from keras_hub.src.models.clip.clip_tokenizer import CLIPTokenizer
from keras_hub.src.models.clip.clip_vision_encoder import CLIPVisionEncoder
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import running_on_gpu
from keras_hub.src.utils.tensor_utils import tf


def _atol():
    return 1e-3 if running_on_gpu() else 1e-5


class CLIPScoreTest(TestCase):
    def setUp(self):
        super().setUp()
        self.backbone = CLIPBackbone(
            vision_encoder=CLIPVisionEncoder(
                16,
                64,
                2,
                2,
                128,
                image_shape=(32, 32, 3),
                name="vision_encoder",
            ),
            text_encoder=CLIPTextEncoder(
                64, 64, 64, 2, 2, 128, name="text_encoder"
            ),
            projection_dim=64,
        )
        merges = ["a i", "p l", "n e</w>", "p o", "r t</w>", "ai r", "pl a"]
        merges += ["po rt</w>", "pla ne</w>"]
        tokens = {"<|endoftext|>", "<|startoftext|>"}
        for merge in merges:
            a, b = merge.split()
            tokens.update((a, b, a + b))
        self.preprocessor = CLIPPreprocessor(
            tokenizer=CLIPTokenizer(
                vocabulary={token: i for i, token in enumerate(sorted(tokens))},
                merges=merges,
            ),
            image_converter=CLIPImageConverter(
                (32, 32),
                [2.0 / 255.0] * 3,
                [-1.0] * 3,
                interpolation="bicubic",
            ),
            sequence_length=8,
            to_lower=False,
        )
        self.metric = CLIPScore(self.backbone, self.preprocessor)
        self.prompts = [
            "airplane",
            "airport",
            "airplane airport",
            "airport airplane",
        ]
        self.images = np.random.default_rng(42).integers(
            0, 256, size=(4, 32, 32, 3), dtype=np.uint8
        )

    def test_initial_result(self):
        self.assertAllClose(self.metric.result(), 0.0)

    def test_unbatched_inputs(self):
        self.metric.update_state(self.prompts[0], self.images[0])
        unbatched_result = self.metric.result()
        self.assertAllClose(self.metric.count, 1)
        self.metric.reset_state()
        self.metric.update_state(self.prompts[:1], self.images[:1])
        self.assertAllClose(
            self.metric.result(), unbatched_result, atol=_atol()
        )

    @parameterized.named_parameters(("list", list), ("tuple", tuple))
    def test_mixed_size_images(self, batch_type):
        images = [self.images[0, :16, :16], self.images[1, :12, :20]]
        predictions = self.images[:2]
        for image, prediction in zip(images, predictions):
            self.metric.update_state(image, prediction)
        expected = self.metric.result()

        self.metric.reset_state()
        self.metric.update_state(batch_type(images), predictions)
        self.assertAllClose(self.metric.count, 2)
        self.assertAllClose(self.metric.result(), expected, atol=_atol())

    @parameterized.named_parameters(("array", np.asarray), ("list", list))
    def test_images_without_converter(self, batch_type):
        preprocessor = CLIPPreprocessor(
            tokenizer=self.preprocessor.tokenizer,
            image_converter=None,
            sequence_length=8,
            to_lower=False,
        )
        metric = CLIPScore(self.backbone, preprocessor)
        images = self.images.astype("float32") / 127.5 - 1.0
        references, predictions = images[:2], images[2:]
        metric.update_state(batch_type(references), batch_type(predictions))

        reference = ops.convert_to_numpy(
            self.backbone.get_vision_embeddings(references)
        )
        prediction = ops.convert_to_numpy(
            self.backbone.get_vision_embeddings(predictions)
        )
        cosine = np.sum(reference * prediction, axis=-1) / (
            np.linalg.norm(reference, axis=-1)
            * np.linalg.norm(prediction, axis=-1)
        )
        expected = (100 * np.clip(cosine, 0, 1)).mean()
        self.assertAllClose(metric.result(), expected, atol=_atol())

    @pytest.mark.tf_only
    @pytest.mark.requires_tf
    def test_tf_function_dynamic_batch(self):
        update = tf.function(
            self.metric.update_state,
            input_signature=[
                tf.TensorSpec([None], tf.string),
                tf.TensorSpec([None, 32, 32, 3], tf.uint8),
            ],
        )
        prompts = tf.constant(self.prompts[:2])
        images = tf.constant(self.images[:2])
        self.metric.update_state(prompts, images)
        expected = self.metric.result()

        self.metric.reset_state()
        update(prompts, images)
        self.assertAllClose(self.metric.count, 2)
        self.assertAllClose(self.metric.result(), expected, atol=_atol())

        with self.assertRaisesRegex(
            tf.errors.InvalidArgumentError, "same number of examples"
        ):
            update(prompts[:1], images)
        self.assertAllClose(self.metric.count, 2)
        self.assertAllClose(self.metric.result(), expected, atol=_atol())

    def test_image_text_value(self):
        inputs = self.preprocessor(
            {"prompts": self.prompts, "images": self.images}
        )
        text = ops.convert_to_numpy(
            self.backbone.get_text_embeddings(inputs["token_ids"])
        )
        vision = ops.convert_to_numpy(
            self.backbone.get_vision_embeddings(inputs["images"])
        )
        cosine = np.sum(text * vision, axis=-1) / (
            np.linalg.norm(text, axis=-1) * np.linalg.norm(vision, axis=-1)
        )
        expected = np.maximum(100 * cosine, 0).mean()
        self.metric.update_state(self.prompts, self.images)
        self.assertAllClose(self.metric.result(), expected, atol=_atol())

    def test_clamps_each_pair_before_averaging(self):
        reference = ops.convert_to_tensor([[1.0, 0.0], [1.0, 0.0]])
        prediction = ops.convert_to_tensor([[1.0, 0.0], [-1.0, 0.0]])
        with patch.object(
            self.backbone,
            "get_vision_embeddings",
            side_effect=[reference, prediction],
        ):
            self.metric.update_state(self.images[:2], self.images[:2])
        self.assertAllClose(self.metric.result(), 50.0)

    def test_multiple_updates(self):
        self.metric.update_state(self.prompts[:2], self.images[:2])
        self.metric.update_state(self.prompts[2:], self.images[2:])
        split_result = self.metric.result()
        self.metric.reset_state()
        self.metric.update_state(self.prompts, self.images)
        self.assertAllClose(self.metric.result(), split_result, atol=_atol())

    def test_unequal_batch_sizes(self):
        metric = self.metric
        references = self.images[:3]
        predictions = self.images[1:]
        metric.update_state(references, predictions)
        first_result = metric.result()
        metric.reset_state()
        metric.update_state(self.images[0], self.images[0])
        second_result = metric.result()

        metric.reset_state()
        metric.update_state(references, predictions)
        metric.update_state(self.images[0], self.images[0])
        self.assertAllClose(
            metric.result(),
            (3 * first_result + second_result) / 4,
            atol=_atol(),
        )

    def test_reset_state(self):
        metric = self.metric
        metric.update_state(self.prompts, self.prompts)
        self.assertGreater(float(metric.result()), 0.0)
        metric.reset_state()
        self.assertAllClose(metric.result(), 0.0)
        self.assertAllClose(metric.total, 0.0)
        self.assertAllClose(metric.count, 0.0)

    def test_result_range(self):
        self.metric.update_state(self.prompts, self.images)
        result = float(self.metric.result())
        self.assertGreaterEqual(result, 0.0)
        self.assertLessEqual(result, 100.0)

    def test_mismatched_batch_sizes(self):
        with self.assertRaisesRegex(ValueError, "same number of examples"):
            self.metric.update_state(self.prompts[:1], self.images)

    def test_get_config(self):
        metric = CLIPScore(
            self.backbone,
            self.preprocessor,
            name="custom_clip_score",
            dtype="float16",
        )
        self.assertEqual(
            metric.get_config(),
            {
                "backbone": keras.saving.serialize_keras_object(self.backbone),
                "preprocessor": keras.saving.serialize_keras_object(
                    self.preprocessor
                ),
                "name": "custom_clip_score",
                "dtype": "float16",
            },
        )

        serialized = keras.saving.serialize_keras_object(metric)
        json.dumps(serialized)
        restored = keras.saving.deserialize_keras_object(serialized)
        self.assertEqual(restored.name, "custom_clip_score")
        self.assertEqual(restored.dtype, "float16")
        self.assertIsInstance(restored.backbone, CLIPBackbone)
        self.assertIsInstance(restored.preprocessor, CLIPPreprocessor)
        self.assertEqual(
            restored.backbone.get_config(), self.backbone.get_config()
        )
        self.assertEqual(
            restored.preprocessor.get_config(), self.preprocessor.get_config()
        )

        # Config serialization leaves weights and tokenizer assets separate.
        restored.backbone.set_weights(self.backbone.get_weights())
        restored.preprocessor.tokenizer.set_vocabulary_and_merges(
            self.preprocessor.tokenizer.vocabulary,
            self.preprocessor.tokenizer.merges,
        )
        metric.update_state(self.prompts, self.images)
        restored.update_state(self.prompts, self.images)
        self.assertAllClose(restored.result(), metric.result(), atol=_atol())

    def test_sample_weight_is_ignored(self):
        metric = self.metric
        metric.update_state(self.prompts, self.prompts)
        unweighted_result = metric.result()
        metric.reset_state()
        metric.update_state(
            self.prompts, self.prompts, sample_weight=np.zeros(4)
        )
        self.assertAllClose(metric.result(), unweighted_result)
        self.assertAllClose(metric.count, 4)

    def test_image_text_order(self):
        self.metric.update_state(self.prompts, self.images)
        text_image_result = self.metric.result()
        self.metric.reset_state()
        self.metric.update_state(self.images, self.prompts)
        self.assertAllClose(
            self.metric.result(), text_image_result, atol=_atol()
        )

    def test_identical_images(self):
        self.metric.update_state(self.images, self.images)
        self.assertAllClose(self.metric.result(), 100.0, atol=_atol())

    @parameterized.named_parameters(
        ("list", list),
        ("nested_tuple", lambda prompts: (prompts[:2], tuple(prompts[2:]))),
        ("numpy_unicode", lambda prompts: np.array(prompts).reshape(2, 2)),
        ("numpy_bytes", lambda prompts: np.array(prompts, dtype=np.bytes_)),
        ("numpy_object", lambda prompts: np.array(prompts, dtype=object)),
    )
    def test_identical_texts(self, make_prompts):
        self.metric.update_state(make_prompts(self.prompts), self.prompts)
        self.assertAllClose(self.metric.result(), 100.0, atol=_atol())

    @pytest.mark.requires_tf
    def test_tensorflow_strings_with_lowercasing(self):
        self.preprocessor.to_lower = True
        prompts = tf.constant([prompt.upper() for prompt in self.prompts])
        self.metric.update_state(prompts, self.images)
        result = self.metric.result()
        self.preprocessor.to_lower = False
        self.metric.reset_state()
        self.metric.update_state(self.prompts, self.images)
        self.assertAllClose(result, self.metric.result(), atol=_atol())

    @parameterized.named_parameters(
        ("empty_text", [], None, "y_true.*nonempty text"),
        ("empty_string_array", np.array([], dtype=str), None, "y_true"),
        ("invalid_rank", None, np.zeros((4, 3)), "y_pred.*rank 3 or 4"),
        ("invalid_dtype", None, np.zeros((2, 2, 3), dtype=object), "y_pred"),
    )
    def test_invalid_inputs(self, y_true, y_pred, message):
        with self.assertRaisesRegex(ValueError, message):
            self.metric.update_state(
                self.images if y_true is None else y_true,
                self.images if y_pred is None else y_pred,
            )

    def test_invalid_metric_dtype(self):
        with self.assertRaisesRegex(ValueError, "floating point type"):
            CLIPScore(self.backbone, self.preprocessor, dtype="int32")
