import re

import keras
import numpy as np
import pytest

from keras_hub.src.models.openai_privacy_filter.openai_privacy_filter_token_classifier_preprocessor import (  # noqa: E501
    OpenAIPrivacyFilterTokenClassifierPreprocessor,
)
from keras_hub.src.models.openai_privacy_filter.openai_privacy_filter_tokenizer import (  # noqa: E501
    OpenAIPrivacyFilterTokenizer,
)
from keras_hub.src.models.token_classifier_preprocessor import (
    _ROW_COUNT_MESSAGE,
)
from keras_hub.src.models.token_classifier_preprocessor import _SHORT_Y_MESSAGE
from keras_hub.src.tests.mocks.mock_bpe_vocabulary import get_bpe_fixture
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.tensor_utils import tf

SHORT_Y = re.escape(_SHORT_Y_MESSAGE)
RANK_MISMATCH = "must have the same rank"


def _row_count(name):
    return re.escape(_ROW_COUNT_MESSAGE.format(name=name))


class OpenAIPrivacyFilterTokenClassifierPreprocessorTest(TestCase):
    def setUp(self):
        self.vocab, self.merges = get_bpe_fixture()
        self.tokenizer = OpenAIPrivacyFilterTokenizer(
            vocabulary=self.vocab, merges=self.merges
        )
        self.init_kwargs = {
            "tokenizer": self.tokenizer,
            "sequence_length": 8,
        }
        self.input_data = (
            ["airplane at airport"],
            [[1, 2, 0, 0, 0]],  # Per-token labels, padded to 8 by the layer.
            [[1.0, 1.0, 1.0, 1.0, 1.0]],  # Padded to 8 by the layer.
        )

    def test_preprocessor_basics(self):
        self.run_preprocessor_test(
            cls=OpenAIPrivacyFilterTokenClassifierPreprocessor,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )

    def _sample_weight_fixture(self):
        pad = self.tokenizer.pad_token_id
        ids = [4, 16, 26, 25, 18, pad, pad, pad]
        mask = [True, True, True, True, True, False, False, False]
        labels = [1, 2, 0, 0, 0, 0, 0, 0]
        padded_half = [1.0, 0.5] + [0.0] * 6
        return ids, mask, labels, padded_half

    def _unbatched_sample_weight_cases(self):
        ids, mask, labels, padded_half = self._sample_weight_fixture()
        # Per-token and scalar per-sample weights for one unbatched string.
        unbatched = [
            ([1.0, 0.5], padded_half),
            (2.0, [2.0] * 5 + [0.0] * 3),
        ]
        cases = []
        for sw, expected_sw in unbatched:
            sample = ("airplane at airport", [1, 2, 0, 0, 0], sw)
            expected = (
                {"token_ids": ids, "padding_mask": mask},
                labels,
                expected_sw,
            )
            cases.append((sample, expected))
        return cases

    def test_sample_weight_handling(self):
        # An explicit `sample_weight` is aligned with the packed `y`: per-token
        # weights are padded or truncated to `sequence_length` (floats kept),
        # a per-sample weight is broadcast, and both are masked so padded
        # positions carry no weight. Each batched case runs on both the
        # Python and the TF workflow via `run_preprocessor_test`.
        ids, mask, labels, padded_half = self._sample_weight_fixture()
        cases = [
            # (name, sample_weight, expected sample_weight)
            ("numpy_2d", np.array([[1.0, 0.5]]), [padded_half]),
            ("ragged_2d", [[1.0, 0.5]], [padded_half]),
            ("truncated", [[1.0] * 10], [[1.0] * 5 + [0.0] * 3]),
            ("pre_padded", [[1.0] * 8], [[1.0] * 5 + [0.0] * 3]),
            ("per_sample", [2.0], [[2.0] * 5 + [0.0] * 3]),
        ]
        for name, sw, expected_sw in cases:
            with self.subTest(name):
                self.run_preprocessor_test(
                    cls=OpenAIPrivacyFilterTokenClassifierPreprocessor,
                    init_kwargs=self.init_kwargs,
                    input_data=(
                        ["airplane at airport"],
                        [[1, 2, 0, 0, 0]],
                        sw,
                    ),
                    expected_output=(
                        {"token_ids": [ids], "padding_mask": [mask]},
                        [labels],
                        expected_sw,
                    ),
                )
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        for sample, expected in self._unbatched_sample_weight_cases():
            self.assertAllClose(preprocessor(*sample), expected)

    @pytest.mark.requires_tf
    def test_sample_weight_handling_tf_data(self):
        # Unbatched: `tf.data.Dataset.from_tensor_slices` cannot slice a
        # scalar string, so check a `from_tensors` pipeline directly.
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        for sample, expected in self._unbatched_sample_weight_cases():
            ds = tf.data.Dataset.from_tensors(sample).map(preprocessor)
            self.assertAllClose(ds.get_single_element(), expected)

    def test_output_structure(self):
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        output = preprocessor(["airplane at airport"])
        x, y, sample_weight = keras.utils.unpack_x_y_sample_weight(output)
        self.assertIn("token_ids", x)
        self.assertIn("padding_mask", x)

    def test_sequence_length_override(self):
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        output = preprocessor(["airplane at airport"], sequence_length=16)
        x, _, _ = keras.utils.unpack_x_y_sample_weight(output)
        from keras import ops

        self.assertEqual(ops.shape(x["token_ids"])[-1], 16)

    def test_no_special_tokens(self):
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        x = preprocessor(["airplane at airport"])
        pad = self.tokenizer.pad_token_id
        self.assertAllEqual(
            x["token_ids"], [[4, 16, 26, 25, 18, pad, pad, pad]]
        )
        self.assertAllEqual(
            x["padding_mask"],
            [[True, True, True, True, True, False, False, False]],
        )

    def test_get_config(self):
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        config = preprocessor.get_config()
        self.assertEqual(config["sequence_length"], 8)
        self.assertEqual(config["truncate"], "round_robin")

    def test_backend_tensor_sample_weight(self):
        # A ragged list of backend tensors passed as sample_weight on the
        # Python path should be converted safely via `tree.map_structure`.
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        sw = [
            keras.ops.convert_to_tensor([1.0, 0.5]),
            keras.ops.convert_to_tensor([1.0, 0.5, 0.25]),
        ]
        if keras.backend.backend() == "torch":
            sw = [t.requires_grad_() for t in sw]
        text, labels = "airplane at airport", [1, 2, 0, 0, 0]
        _, _, sample_weight = preprocessor([text, text], [labels, labels], sw)
        self.assertAllClose(
            sample_weight,
            [[1.0, 0.5] + [0.0] * 6, [1.0, 0.5, 0.25] + [0.0] * 5],
        )

    def test_multi_segment_raises(self):
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        # Multi-segment input is a tuple of batches, one per segment. It has
        # to be passed as `x=`: a positional 2-tuple is unpacked as `(x, y)`.
        with self.assertRaisesRegex(ValueError, "Multi-segment"):
            preprocessor(x=(["airplane at airport"], ["airport"]))

    def test_short_y_raises(self):
        # A `y` row with fewer labels than its tokens would otherwise be
        # padded with label 0 at weight 1.
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        with self.assertRaisesRegex(ValueError, SHORT_Y):
            preprocessor(["airplane at airport"], [[1]])
        with self.assertRaisesRegex(ValueError, SHORT_Y):
            preprocessor("airplane at airport", [1])
        with self.assertRaisesRegex(ValueError, SHORT_Y):
            preprocessor(["airplane at airport", "at"], [[1, 2, 0, 0, 0], [1]])

    @pytest.mark.requires_tf
    def test_short_y_raises_tf(self):
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        ds = tf.data.Dataset.from_tensors(("airplane at airport", [1]))
        with self.assertRaisesRegex(tf.errors.InvalidArgumentError, SHORT_Y):
            ds.map(preprocessor).get_single_element()
        ds = tf.data.Dataset.from_tensor_slices(
            (["airplane at airport", "at"], tf.ragged.constant([[1], [1]]))
        ).batch(2)
        with self.assertRaisesRegex(tf.errors.InvalidArgumentError, SHORT_Y):
            list(ds.map(preprocessor))

        # The TensorFlow workflow run eagerly, as on the TF backend, sees
        # backend tensors from the tokenizer rather than tf ones. The eager
        # assert surfaces with a backend-dependent type; the message is the
        # contract.
        preprocessor._allow_python_workflow = False
        _, y, _ = preprocessor(["airplane at airport"], [[1, 2, 0, 0, 0]])
        self.assertAllEqual(y, [[1, 2, 0, 0, 0, 0, 0, 0]])
        with self.assertRaisesRegex(Exception, SHORT_Y):
            preprocessor(["airplane at airport"], [[1]])

    @pytest.mark.requires_tf
    def test_eager_tf_workflow_ragged_batch(self):
        # Run eagerly, the TensorFlow workflow receives the tokenizer's Python
        # output: a list of lists for a ragged batch ("at" is 2 tokens). The
        # `y` length check must accept it rather than fail to build a dense
        # tensor from it.
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        preprocessor._allow_python_workflow = False
        _, y, _ = preprocessor(
            ["airplane at airport", "at"], [[1, 2, 0, 0, 0], [1, 1]]
        )
        self.assertAllEqual(
            y, [[1, 2, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0]]
        )

    @pytest.mark.requires_tf
    def test_eager_tf_workflow_keeps_float_sample_weight(self):
        # Outside a graph, the TensorFlow workflow pads `sample_weight` by
        # hand like the Python workflow, so per-token float weights keep
        # their dtype and values instead of being cast to int32.
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        preprocessor._allow_python_workflow = False
        _, _, sw = preprocessor(
            ["airplane at airport"], [[1, 2, 0, 0, 0]], [[1.0, 0.5]]
        )
        self.assertDTypeEqual(sw, "float32")
        self.assertAllClose(sw, [[1.0, 0.5] + [0.0] * 6])

    def test_row_count_mismatch_raises(self):
        # Fewer `y` rows than `x` rows used to be truncated silently by `zip`
        # on the Python workflow, which now raises.
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        texts = ["airplane at airport"] * 3
        labels = [[1, 2, 0, 0, 0]] * 2
        with self.assertRaisesRegex(ValueError, _row_count("y")):
            preprocessor(texts, labels)

    @pytest.mark.requires_tf
    def test_row_count_mismatch_raises_tf(self):
        # Inside `tf.data`, the per-row length assert compares two different
        # row counts and fails at run time (a one-row `y` still broadcasts).
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        texts = ["airplane at airport"] * 3
        labels = [[1, 2, 0, 0, 0]] * 2
        ds = tf.data.Dataset.from_tensors((texts, labels))
        with self.assertRaises(tf.errors.InvalidArgumentError):
            ds.map(preprocessor).get_single_element()

    def test_sample_weight_row_count_mismatch_raises(self):
        # A one-row `sample_weight` would otherwise broadcast over a 3-row
        # batch, per-token or per-sample.
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        texts = ["airplane at airport"] * 3
        labels = [[1, 2, 0, 0, 0]] * 3
        for name, sw in [("per_token", [[1.0] * 5]), ("per_sample", [1.0])]:
            with self.subTest(name):
                with self.assertRaisesRegex(
                    ValueError, _row_count("sample_weight")
                ):
                    preprocessor(texts, labels, sw)

    @pytest.mark.requires_tf
    def test_sample_weight_row_count_mismatch_raises_tf(self):
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        texts = ["airplane at airport"] * 3
        labels = [[1, 2, 0, 0, 0]] * 3
        for name, sw in [("per_token", [[1.0] * 5]), ("per_sample", [1.0])]:
            with self.subTest(name):
                ds = tf.data.Dataset.from_tensors((texts, labels, sw))
                with self.assertRaisesRegex(
                    tf.errors.InvalidArgumentError, _row_count("sample_weight")
                ):
                    ds.map(preprocessor).get_single_element()

    def test_truncated_y_and_mismatched_batch_shapes(self):
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        # "airplane at airport " * 3 has 16 tokens.
        # It gets truncated to 8 tokens (init_kwargs has sequence_length=8).
        # A y of length 8 should be accepted. A y of length 7 should raise.
        text = "airplane at airport " * 3
        _, y_out, _ = preprocessor(text, [1] * 8)
        self.assertAllEqual(y_out, [1] * 8)

        with self.assertRaisesRegex(ValueError, SHORT_Y):
            preprocessor(text, [1] * 7)

        # A per-call `sequence_length` moves the truncation point, and the
        # length check with it: 10 labels pass, 9 raise.
        _, y_out, _ = preprocessor(text, [1] * 10, sequence_length=10)
        self.assertAllEqual(y_out, [1] * 10)
        with self.assertRaisesRegex(ValueError, SHORT_Y):
            preprocessor(text, [1] * 9, sequence_length=10)

        # Test T59 mismatched batched ranks
        with self.assertRaisesRegex(ValueError, RANK_MISMATCH):
            preprocessor(["!"], y=[1])
        with self.assertRaisesRegex(ValueError, RANK_MISMATCH):
            preprocessor(["!", "!"], y=[1, 2])

    @pytest.mark.requires_tf
    def test_truncated_y_and_mismatched_batch_shapes_tf(self):
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        text = "airplane at airport " * 3
        ds = tf.data.Dataset.from_tensors((text, [1] * 8))
        _, y_tf, _ = ds.map(preprocessor).get_single_element()
        self.assertAllEqual(y_tf, [1] * 8)

        preprocessor._allow_python_workflow = False
        _, y_eager, _ = preprocessor(text, [1] * 8)
        self.assertAllEqual(y_eager, [1] * 8)
        preprocessor._allow_python_workflow = True

        ds = tf.data.Dataset.from_tensors((text, [1] * 7))
        with self.assertRaisesRegex(tf.errors.InvalidArgumentError, SHORT_Y):
            ds.map(preprocessor).get_single_element()

        def map_fn(x, y):
            return preprocessor(x, y, sequence_length=10)

        ds = tf.data.Dataset.from_tensors((text, [1] * 10))
        _, y_tf, _ = ds.map(map_fn).get_single_element()
        self.assertAllEqual(y_tf, [1] * 10)
        ds = tf.data.Dataset.from_tensors((text, [1] * 9))
        with self.assertRaisesRegex(tf.errors.InvalidArgumentError, SHORT_Y):
            ds.map(map_fn).get_single_element()

        for x, y in [(["!"], [1]), (["!", "!"], [1, 2])]:
            ds = tf.data.Dataset.from_tensors((x, y))
            with self.assertRaisesRegex(ValueError, RANK_MISMATCH):
                ds.map(preprocessor)

    def test_default_sample_weight(self):
        preprocessor = OpenAIPrivacyFilterTokenClassifierPreprocessor(
            **self.init_kwargs
        )
        x_dict, y, sample_weight = preprocessor(
            "airplane at airport", [1, 2, 3, 4, 5]
        )
        self.assertAllEqual(sample_weight, x_dict["padding_mask"])

    @pytest.mark.large
    def test_from_preset(self):
        preprocessor = (
            OpenAIPrivacyFilterTokenClassifierPreprocessor.from_preset(
                "hf://yujiepan/openai-privacy-filter-tiny-random",
                sequence_length=12,
            )
        )
        out = preprocessor("My name is John Smith.")
        self.assertAllEqual(
            out["token_ids"],
            [5444, 1308, 382, 5928, 16627, 13] + [199999] * 6,
        )
        self.assertAllEqual(
            out["padding_mask"],
            [True] * 6 + [False] * 6,
        )
