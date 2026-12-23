import os
import string

import grain
import numpy as np
import pytest

from keras_hub.src.models.siglip.siglip_image_converter import (
    SigLIPImageConverter,
)
from keras_hub.src.models.siglip.siglip_preprocessor import SigLIPPreprocessor
from keras_hub.src.models.siglip.siglip_tokenizer import SigLIPTokenizer
from keras_hub.src.tests import image_text_preprocessor_test_utils
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tests.test_case import assert_grain_safe_types
from keras_hub.src.utils.tensor_utils import no_convert_scope
from keras_hub.src.utils.tensor_utils import tf


class SigLIPPreprocessorTest(TestCase):
    CANONICALIZE_PROMPTS = [
        "  A    B\t\n\f\rC  ",
        "\x0bA\x0b\x0bB\x0b",
        "\xa0A\xa0B\u2003",
        "\u3000X\u2028Y\u2029\x85\x1c\x1f",
        "CAFÉ!",
    ]
    EXPECTED_CANONICALIZED_PROMPTS = [
        "a b c",
        "a\x0b\x0bb",
        "\xa0a\xa0b\u2003",
        "\u3000x\u2028y\u2029\x85\x1c\x1f",
        "cafÉ",
    ]

    def setUp(self):
        self.tokenizer = SigLIPTokenizer(
            proto=os.path.join(
                self.get_test_data_dir(), "siglip_test_vocab.spm"
            ),
        )
        self.image_converter = SigLIPImageConverter(
            (224, 224),
            [2.0 / 255.0] * 3,
            [-1.0] * 3,
            crop_to_aspect_ratio=False,
            interpolation="bicubic",
        )
        self.init_kwargs = {
            "tokenizer": self.tokenizer,
            "image_converter": self.image_converter,
            "sequence_length": 8,
        }
        self.input_data = {
            "prompts": ["the quick brown fox"],
            "images": [np.zeros([512, 512, 3])],
        }

    def test_preprocessor_basics(self):
        self.run_preprocessing_layer_test(
            cls=SigLIPPreprocessor,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output={
                "token_ids": [[4, 9, 5, 7, 2, 2, 2, 2]],
                "padding_mask": [[1, 1, 1, 1, 1, 0, 0, 0]],
                "images": np.ones([1, 224, 224, 3]) * -1.0,
            },
        )

    def test_canonicalize_text(self):
        layer = SigLIPPreprocessor(tokenizer=self.tokenizer, sequence_length=8)
        # Do upper case and add punctuations in the inputs.
        # The outputs must be identical to the inputs without them.
        input_data = self.input_data.copy()
        input_data["prompts"] = [
            f"{x.upper()}{string.punctuation}" for x in input_data["prompts"]
        ]
        self.run_preprocessing_layer_test(
            cls=SigLIPPreprocessor,
            init_kwargs=self.init_kwargs,
            input_data=input_data,
            expected_output={
                "token_ids": [[4, 9, 5, 7, 2, 2, 2, 2]],
                "padding_mask": [[1, 1, 1, 1, 1, 0, 0, 0]],
                "images": np.ones([1, 224, 224, 3]) * -1.0,
            },
        )

        self.assert_custom_canonicalization()
        no_canon = SigLIPPreprocessor(
            tokenizer=self.tokenizer, sequence_length=8, canonicalize_text=False
        )
        image_text_preprocessor_test_utils.assert_prompt_and_numeric_inputs(
            self,
            SigLIPPreprocessor,
            self.init_kwargs,
            ["THE QUICK!", "BROWN FOX!"],
            disabled=no_canon,
        )
        self.assert_canonicalize_inputs(layer, no_canon)

    def assert_canonicalize_inputs(self, preprocessor, no_canon):
        raw_prompts = list(self.CANONICALIZE_PROMPTS)
        expected = list(self.EXPECTED_CANONICALIZED_PROMPTS)
        raw = {"prompts": raw_prompts, "images": self.input_data["images"]}
        seen, _ = image_text_preprocessor_test_utils.capture_tokenizer_prompts(
            preprocessor, [raw]
        )
        self.assertEqual(seen, [expected])

        seen, _ = image_text_preprocessor_test_utils.capture_tokenizer_prompts(
            no_canon, [raw]
        )
        self.assertEqual(seen, [raw_prompts])

        batch_out = preprocessor.canonicalize_inputs(raw_prompts)
        self.assertIsInstance(batch_out, list)
        self.assertEqual(batch_out, expected)
        scalar_out = preprocessor.canonicalize_inputs("CAFÉ!")
        self.assertIsInstance(scalar_out, str)
        self.assertEqual(scalar_out, "cafÉ")
        self.assertEqual(preprocessor.canonicalize_inputs([]), [])
        (grain_out,) = list(
            grain.MapDataset.source([0]).map(
                lambda _: preprocessor.canonicalize_inputs(raw_prompts)
            )
        )
        assert_grain_safe_types(grain_out)
        self.assertIsInstance(grain_out, list)
        self.assertEqual(grain_out, expected)

    def assert_custom_canonicalization(self):
        class CustomSigLIP(SigLIPPreprocessor):
            def canonicalize_inputs(self, inputs):
                return "the quick"

        python_seen = []

        class PythonSigLIP(SigLIPPreprocessor):
            def canonicalize_inputs(self, inputs):
                python_seen.append(inputs)
                if isinstance(inputs, list):
                    return [s.lower() for s in inputs]
                return inputs.lower()

        kwargs = dict(self.init_kwargs, image_converter=None)
        custom = CustomSigLIP(**kwargs)
        ids = [4, 9, 2, 2, 2, 2, 2, 2]
        self.assertAllEqual(
            custom({"prompts": "A", "images": None})["token_ids"], ids
        )
        with self.assertRaises(ValueError):
            custom({"prompts": np.array([1, 2]), "images": None})
        base = SigLIPPreprocessor(**kwargs)
        override_calls = []

        def custom_fn(inputs):
            override_calls.append(inputs)
            return "the quick"

        base.canonicalize_inputs = custom_fn
        self.assertAllEqual(
            base({"prompts": "A", "images": None})["token_ids"], ids
        )
        self.assertLen(override_calls, 1)
        self.assertIsInstance(override_calls[0], str)
        self.assertEqual(override_calls[0], "A")
        python = PythonSigLIP(**kwargs)
        for prompt in ("THE QUICK", np.array("THE QUICK"), b"THE QUICK"):
            self.assertAllEqual(
                python({"prompts": prompt, "images": None})["token_ids"], ids
            )
            self.assertIsInstance(python_seen[-1], str)
            self.assertEqual(python_seen[-1], "THE QUICK")
        self.assertAllEqual(
            python({"prompts": ("THE QUICK",), "images": None})["token_ids"],
            [ids],
        )
        self.assertIsInstance(python_seen[-1], list)
        self.assertIsInstance(python_seen[-1][0], str)
        self.assertEqual(python_seen[-1], ["THE QUICK"])

    @pytest.mark.requires_tf
    def test_canonicalize_text_tf(self):
        preprocessor = SigLIPPreprocessor(
            tokenizer=self.tokenizer,
            sequence_length=8,
            _allow_python_workflow=False,
        )
        direct = preprocessor.canonicalize_inputs(self.CANONICALIZE_PROMPTS)
        self.assertIsInstance(direct, tf.Tensor)
        self.assertEqual(direct.dtype, tf.string)
        self.assertEqual(
            [x.decode("utf-8") for x in direct.numpy().tolist()],
            self.EXPECTED_CANONICALIZED_PROMPTS,
        )
        with self.assertRaises(tf.errors.InvalidArgumentError):
            preprocessor.canonicalize_inputs([])
        with self.assertRaises(ValueError):
            preprocessor.canonicalize_inputs([["a", "b"], ["c"]])

        class CustomSigLIP(SigLIPPreprocessor):
            def canonicalize_inputs(self, inputs):
                return tf.constant("the quick")

        class RankSigLIP(SigLIPPreprocessor):
            def canonicalize_inputs(self, inputs):
                return inputs[0] if inputs.shape.rank else inputs

        kwargs = dict(self.init_kwargs, image_converter=None)
        ids = [4, 9, 2, 2, 2, 2, 2, 2]
        override_calls = []

        def custom_fn(inputs):
            override_calls.append(inputs)
            return "the quick"

        base = SigLIPPreprocessor(**kwargs, _allow_python_workflow=False)
        base.canonicalize_inputs = custom_fn
        self.assertAllEqual(
            base({"prompts": "A", "images": None})["token_ids"], ids
        )
        self.assertLen(override_calls, 1)
        self.assertIsInstance(override_calls[0], tf.Tensor)

        subclass_seen = []

        class RecordingSigLIP(SigLIPPreprocessor):
            def canonicalize_inputs(self, inputs):
                subclass_seen.append(inputs)
                return tf.constant("the quick")

        raw = {"prompts": "THE QUICK", "images": None}
        recording = RecordingSigLIP(**kwargs, _allow_python_workflow=False)
        self.assertAllEqual(recording(raw)["token_ids"], ids)
        self.assertIsInstance(subclass_seen[0], tf.Tensor)

        rank_forced = RankSigLIP(**kwargs, _allow_python_workflow=False)
        rank_ids = [3, 2, 2, 2, 2, 2, 2, 2]
        self.assertAllEqual(
            rank_forced({"prompts": ["A"], "images": None})["token_ids"],
            rank_ids,
        )
        default_layer = SigLIPPreprocessor(**kwargs)
        traced_canon = tf.function(default_layer.canonicalize_inputs)(
            tf.constant(self.CANONICALIZE_PROMPTS)
        )
        self.assertIsInstance(traced_canon, tf.Tensor)
        self.assertEqual(
            [x.decode("utf-8") for x in traced_canon.numpy().tolist()],
            self.EXPECTED_CANONICALIZED_PROMPTS,
        )
        eager_seen = []

        class EagerPythonSigLIP(SigLIPPreprocessor):
            def canonicalize_inputs(self, inputs):
                eager_seen.append(inputs)
                return inputs.lower()

        eager_python = EagerPythonSigLIP(**kwargs)
        self.assertAllEqual(
            eager_python({"prompts": tf.constant("THE QUICK"), "images": None})[
                "token_ids"
            ],
            ids,
        )
        self.assertIsInstance(eager_seen[0], str)
        self.assertEqual(eager_seen[0], "THE QUICK")
        custom = CustomSigLIP(**kwargs)
        rank = RankSigLIP(**kwargs)
        for layer, prompts, target_ids in (
            (default_layer, "THE QUICK!", ids),
            (custom, "A", ids),
            (rank, ["A"], rank_ids),
        ):
            traced = tf.function(
                lambda s: layer({"prompts": s, "images": None})["token_ids"]
            )
            self.assertAllEqual(traced(tf.constant(prompts)), target_ids)

    def test_scoped_empty_prompts(self):
        layer = SigLIPPreprocessor(tokenizer=self.tokenizer, sequence_length=8)
        with no_convert_scope():
            image_text_preprocessor_test_utils.assert_empty_prompts_rejected(
                self, layer
            )
            valid = layer({"prompts": "THE QUICK", "images": None})
            self.assertAllEqual(valid["token_ids"], [4, 9] + [2] * 6)
            self.assertAllEqual(valid["padding_mask"], [1, 1, 1] + [0] * 5)

    def test_invalid_prompts(self):
        regular = SigLIPPreprocessor(tokenizer=self.tokenizer)
        image_text_preprocessor_test_utils.assert_empty_prompts_rejected(
            self, regular
        )
        image_text_preprocessor_test_utils.assert_invalid_bytes(self, regular)
        image_text_preprocessor_test_utils.assert_none_images_converter_call(
            self, SigLIPPreprocessor, self.init_kwargs, "the quick"
        )

    @pytest.mark.requires_tf
    def test_tf_workflow_routing(self):
        layer = SigLIPPreprocessor(tokenizer=self.tokenizer, sequence_length=8)
        with no_convert_scope():
            image_text_preprocessor_test_utils.assert_empty_prompts_rejected_tf(
                self, layer
            )
        forced = SigLIPPreprocessor(
            SigLIPTokenizer(self.tokenizer.proto, _allow_python_workflow=False),
            sequence_length=8,
        )
        image_text_preprocessor_test_utils.assert_empty_prompts_rejected(
            self, forced
        )
        image_text_preprocessor_test_utils.assert_empty_prompts_rejected_tf(
            self, forced
        )
        image_text_preprocessor_test_utils.assert_invalid_bytes(self, forced)
        image_text_preprocessor_test_utils.assert_tf_inputs_and_routing(
            self,
            SigLIPPreprocessor,
            self.init_kwargs,
            ["the quick", "brown fox"],
            disable_norm_kwargs={"canonicalize_text": False},
        )

    @pytest.mark.kaggle_key_required
    @pytest.mark.extra_large
    def test_all_presets(self):
        for preset in SigLIPPreprocessor.presets:
            self.run_preset_test(
                cls=SigLIPPreprocessor,
                preset=preset,
                input_data=self.input_data,
            )
