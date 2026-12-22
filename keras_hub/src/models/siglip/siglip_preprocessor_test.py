import os
import string
from unittest import mock

import numpy as np
import pytest

from keras_hub.src.models.siglip import siglip_preprocessor
from keras_hub.src.models.siglip.siglip_image_converter import (
    SigLIPImageConverter,
)
from keras_hub.src.models.siglip.siglip_preprocessor import SigLIPPreprocessor
from keras_hub.src.models.siglip.siglip_tokenizer import SigLIPTokenizer
from keras_hub.src.tests import image_text_preprocessor_test_utils
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils import tensor_utils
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

        with mock.patch.object(siglip_preprocessor, "tf", None):
            self.assertEqual(
                preprocessor.canonicalize_inputs(raw_prompts), expected
            )
            self.assertEqual(preprocessor.canonicalize_inputs("CAFÉ!"), "cafÉ")
            self.assertEqual(preprocessor.canonicalize_inputs([]), [])

    def assert_custom_canonicalization(self):
        class CustomSigLIP(SigLIPPreprocessor):
            def canonicalize_inputs(self, inputs):
                return "the quick"

        class PythonSigLIP(SigLIPPreprocessor):
            def canonicalize_inputs(self, inputs):
                return inputs.lower()

        kwargs = dict(self.init_kwargs, image_converter=None)
        custom = CustomSigLIP(**kwargs)
        ids = [4, 9, 2, 2, 2, 2, 2, 2]
        self.assertAllEqual(
            custom({"prompts": "A", "images": None})["token_ids"], ids
        )
        base = SigLIPPreprocessor(**kwargs)
        with mock.patch.object(
            base, "canonicalize_inputs", side_effect=lambda x: "the quick"
        ) as spy:
            patched = base({"prompts": "A", "images": None})["token_ids"]
        spy.assert_called_once()
        self.assertAllEqual(patched, ids)
        override_calls = []

        def custom_fn(inputs):
            override_calls.append(inputs)
            return "the quick"

        base.canonicalize_inputs = custom_fn
        self.assertAllEqual(
            base({"prompts": "A", "images": None})["token_ids"], ids
        )
        self.assertLen(override_calls, 1)
        raw = {"prompts": "THE QUICK", "images": None}
        with mock.patch.object(siglip_preprocessor, "tf", None):
            python = PythonSigLIP(**kwargs)
            self.assertAllEqual(python(raw)["token_ids"], ids)

    @pytest.mark.requires_tf
    def test_canonicalize_text_tf(self):
        preprocessor = SigLIPPreprocessor(
            tokenizer=self.tokenizer, sequence_length=8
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

        base = SigLIPPreprocessor(**kwargs)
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
        recording = RecordingSigLIP(**kwargs)
        self.assertAllEqual(recording(raw)["token_ids"], ids)
        self.assertIsInstance(subclass_seen[0], tf.Tensor)

        custom = CustomSigLIP(**kwargs)
        rank = RankSigLIP(**kwargs)
        rank_ids = [3, 2, 2, 2, 2, 2, 2, 2]
        self.assertAllEqual(
            rank({"prompts": ["A"], "images": None})["token_ids"], rank_ids
        )
        for layer, prompts, target_ids in (
            (custom, "A", ids),
            (rank, ["A"], rank_ids),
        ):
            traced = tf.function(
                lambda s: layer({"prompts": s, "images": None})["token_ids"]
            )
            self.assertAllEqual(traced(tf.constant(prompts)), target_ids)

    def _run_in_no_convert_scope_without_tf(self, layer, fn):
        with (
            no_convert_scope(),
            mock.patch.object(
                layer, "_call_tf", wraps=layer._call_tf
            ) as call_tf,
            mock.patch.object(
                tensor_utils,
                "convert_preprocessing_inputs",
                wraps=tensor_utils.convert_preprocessing_inputs,
            ) as convert,
        ):
            fn(layer)
            call_tf.assert_not_called()
            convert.assert_not_called()

    def test_scoped_empty_prompts(self):
        layer = SigLIPPreprocessor(tokenizer=self.tokenizer, sequence_length=8)

        def check(preprocessor):
            image_text_preprocessor_test_utils.assert_empty_prompts_rejected(
                self, preprocessor
            )
            valid = preprocessor({"prompts": "THE QUICK", "images": None})
            self.assertAllEqual(valid["token_ids"], [4, 9] + [2] * 6)
            self.assertAllEqual(valid["padding_mask"], [1, 1, 1] + [0] * 5)

        self._run_in_no_convert_scope_without_tf(layer, check)

    def test_tokenizer_routing(self):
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

        def check_tf_empty(preprocessor):
            image_text_preprocessor_test_utils.assert_empty_prompts_rejected_tf(
                self, preprocessor
            )

        self._run_in_no_convert_scope_without_tf(layer, check_tf_empty)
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
