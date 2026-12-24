import collections
import inspect
import os
import shutil
import unittest
import warnings
from types import MappingProxyType
from unittest import mock

import grain
import keras
import numpy as np
import pytest
from keras import ops

from keras_hub.src.layers.preprocessing.start_end_packer import StartEndPacker
from keras_hub.src.models.bart.bart_backbone import BartBackbone
from keras_hub.src.models.bart.bart_seq_2_seq_lm import BartSeq2SeqLM
from keras_hub.src.models.bart.bart_seq_2_seq_lm_preprocessor import (
    BartSeq2SeqLMPreprocessor,
)
from keras_hub.src.models.bart.bart_tokenizer import BartTokenizer
from keras_hub.src.models.gpt2.gpt2_backbone import GPT2Backbone
from keras_hub.src.models.gpt2.gpt2_causal_lm import GPT2CausalLM
from keras_hub.src.models.gpt2.gpt2_causal_lm_preprocessor import (
    GPT2CausalLMPreprocessor,
)
from keras_hub.src.models.gpt2.gpt2_tokenizer import GPT2Tokenizer
from keras_hub.src.samplers.sampler import Sampler
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tests.test_case import assert_grain_safe_types
from keras_hub.src.tests.test_case import grain_ragged_batch
from keras_hub.src.tests.test_case import grain_source_from_tensor_slices
from keras_hub.src.utils.tensor_utils import tf

torch = None
if keras.config.backend() == "torch":
    import torch


class AssertionsTest(TestCase):
    """The assertions must handle jagged and dict data, not just arrays.

    `np.array()` raises on both, so every case below is one that the plain
    `keras.src.testing.TestCase` implementation cannot express.
    """

    @unittest.skipIf(keras.config.backend() != "torch", "Requires Torch")
    def test_torch_tensor_with_grad(self):
        t1 = (torch.ones(2, requires_grad=True) * 2,)
        t2 = (torch.ones(2) * 2,)
        self.assertAllClose(t1, t2)

        t3 = [torch.ones(2, requires_grad=True) * 2]
        t4 = [torch.ones(2) * 2]
        self.assertAllClose(t3, t4)

        with self.assertRaises(AssertionError):
            self.assertAllClose(t1, (torch.ones(2),))

        def make_a():
            return torch.ones(2, 3, requires_grad=True) * 2

        def make_b():
            return torch.ones(4, requires_grad=True)

        # tuple of DIFFERENT-shape grad tensors
        t_diff_shape = (make_a(), make_b())
        self.assertAllClose(t_diff_shape, (make_a(), make_b()))
        with self.assertRaises(AssertionError):
            self.assertAllClose(
                t_diff_shape, (make_a(), torch.ones(4, requires_grad=True) * 2)
            )

        # nested
        t_nested = [[make_a()], [make_b()]]
        self.assertAllClose(t_nested, [[make_a()], [make_b()]])
        with self.assertRaises(AssertionError):
            self.assertAllClose(
                t_nested, [[make_a()], [torch.ones(4, requires_grad=True) * 2]]
            )

        # jagged
        t_jagged = [[make_a(), make_a()], [make_b()]]
        self.assertAllClose(t_jagged, [[make_a(), make_a()], [make_b()]])
        with self.assertRaises(AssertionError):
            self.assertAllClose(
                t_jagged,
                [[make_a(), torch.ones(2, 3, requires_grad=True)], [make_b()]],
            )

        # tuple of tuples
        t_tuple_tuple = ((make_a(),), (make_b(),))
        self.assertAllClose(t_tuple_tuple, ((make_a(),), (make_b(),)))
        with self.assertRaises(AssertionError):
            self.assertAllClose(
                t_tuple_tuple,
                ((make_a(),), (torch.ones(4, requires_grad=True) * 2,)),
            )

    @pytest.mark.requires_tf
    def test_sparse_tensors(self):
        st1 = tf.SparseTensor(
            indices=[[0, 0], [1, 2]], values=[1.0, 2.0], dense_shape=[3, 4]
        )
        st2 = tf.SparseTensor(
            indices=[[1, 2], [0, 0]], values=[2.0, 1.0], dense_shape=[3, 4]
        )
        self.assertAllEqual(st1, st2)

        st3 = tf.SparseTensor(
            indices=[[0, 0], [1, 2]], values=[1.0, 3.0], dense_shape=[3, 4]
        )
        with self.assertRaises(AssertionError):
            self.assertAllEqual(st1, st3)

    def test_none_leaves(self):
        self.assertAllClose(None, None)
        self.assertAllEqual(None, None)
        with self.assertRaises(AssertionError):
            self.assertAllClose(None, [1.0])

    def test_assert_almost_equal_signature(self):
        # `tf.test.TestCase` exposed `unittest`'s `places=` / `delta=`
        # signature; Keras' base class takes `decimal=` instead. Pin the
        # explicit `unittest` signature so a `*args, **kwargs` passthrough
        # cannot quietly come back.
        params = list(inspect.signature(self.assertAlmostEqual).parameters)
        self.assertEqual(params, ["first", "second", "places", "msg", "delta"])

    def test_assert_almost_equal(self):
        self.assertAlmostEqual(1.0, 1.0000001, places=5)
        self.assertAlmostEqual(1.0, 1.0000001, delta=1e-5)
        with self.assertRaises(AssertionError):
            self.assertAlmostEqual(1.0, 1.1, delta=1e-5)

    def test_get_temp_dir_is_cached(self):
        dir1 = self.get_temp_dir()
        dir2 = self.get_temp_dir()
        self.assertEqual(dir1, dir2)

        self.assertTrue(os.path.exists(dir1))

    def test_ragged_lists(self):
        self.assertAllEqual(
            [[9, 10, 11, 12], [9, 12]], [[9, 10, 11, 12], [9, 12]]
        )
        self.assertAllClose([[1.0, 2.0], [3.0]], [[1.0, 2.0], [3.0]])
        self.assertAllEqual(((1, 2), (3,)), [[1, 2], [3]])
        self.assertAllEqual([np.array([1, 2]), np.array([3])], [[1, 2], [3]])
        self.assertAllEqual(
            [np.ones((2, 2)), np.ones((1, 2))],
            [np.ones((2, 2)), np.ones((1, 2))],
        )
        self.assertAllEqual([[True, False]], [[1, 0]])

    def test_ragged_lists_detect_shape_shift(self):
        with self.assertRaises(AssertionError):
            self.assertAllEqual([[1, 2], [3]], [[1], [2, 3]])
        with self.assertRaises(AssertionError):
            self.assertAllClose([[1.0, 2.0], [3.0]], [[1.0], [2.0, 3.0]])

    def test_ragged_fast_path_reports_exact_location(self):
        with self.assertRaisesRegex(AssertionError, r"at \[1\]"):
            self.assertAllEqual([[1, 2], [3, 4, 5]], [[1, 2], [9, 4, 5]])

    def test_ragged_lists_detect_mismatch(self):
        with self.assertRaises(AssertionError):
            self.assertAllEqual([[9, 10], [9, 12]], [[9, 10], [9, 13]])
        with self.assertRaises(AssertionError):
            self.assertAllClose([[1.0, 2.0], [3.0]], [[1.0, 2.0], [4.0]])

    def test_ragged_lists_detect_length_mismatch(self):
        with self.assertRaises(AssertionError):
            self.assertAllEqual([[1, 2], [3]], [[1, 2], [3], [4]])
        with self.assertRaises(AssertionError):
            self.assertAllEqual([[1, 2], [3]], [[1, 2], [3, 4]])

    def test_detect_shape_mismatch(self):
        # numpy broadcasts a scalar against an array and calls it equal, so
        # these pass unless shapes are compared first.
        with self.assertRaises(AssertionError):
            self.assertAllEqual(5, [5, 5])
        with self.assertRaises(AssertionError):
            self.assertAllClose(5.0, [5.0, 5.0])
        with self.assertRaises(AssertionError):
            self.assertAllEqual(np.zeros(()), np.zeros((2, 3)))

    def test_detect_nesting_depth_mismatch(self):
        # `[3]` vs `3` is a rank mismatch reached partway down the recursion.
        with self.assertRaises(AssertionError):
            self.assertAllEqual([[1, 2], [3]], [[1, 2], 3])

    @pytest.mark.requires_tf
    def test_ragged_tensors(self):
        ragged = tf.ragged.constant([[9, 10, 11, 12], [9, 12]])
        self.assertAllEqual(ragged, [[9, 10, 11, 12], [9, 12]])
        self.assertAllClose(ragged, [[9, 10, 11, 12], [9, 12]])
        with self.assertRaises(AssertionError):
            self.assertAllEqual(ragged, [[9, 10, 11, 12], [9, 13]])

    def test_dicts(self):
        x = {"token_ids": np.array([[1, 2]]), "padding_mask": [[True, False]]}
        self.assertAllClose(x, dict(x))
        self.assertAllEqual(x, dict(x))

    def test_dicts_detect_mismatch(self):
        x = {"token_ids": np.array([[1, 2]])}
        with self.assertRaises(AssertionError):
            self.assertAllClose(x, {"token_ids": np.array([[1, 3]])})
        with self.assertRaises(AssertionError):
            self.assertAllClose(x, {"other_key": np.array([[1, 2]])})
        with self.assertRaises(AssertionError):
            self.assertAllClose(x, np.array([[1, 2]]))

    def test_nested_dicts_and_tuples(self):
        x = ({"ids": [[1, 2, 3], [4]]}, np.array([0.5, 1.0]))
        self.assertAllClose(x, ({"ids": [[1, 2, 3], [4]]}, [0.5, 1.0]))
        with self.assertRaises(AssertionError):
            self.assertAllClose(x, ({"ids": [[1, 2, 3], [5]]}, [0.5, 1.0]))

    def test_strings(self):
        self.assertAllEqual(["a", "bb"], ["a", "bb"])
        self.assertAllClose([["a"], ["b", "c"]], [["a"], ["b", "c"]])
        if tf is not None:
            self.assertAllEqual(tf.constant(["a", "bb"]), ["a", "bb"])
        self.assertAllEqual(np.array([b"a", b"bb"]), ["a", "bb"])
        with self.assertRaises(AssertionError):
            self.assertAllEqual(["a", "bb"], ["a", "cc"])

    def test_bytes_are_not_equal_to_str(self):
        with self.assertRaises(AssertionError):
            self.assertEqual(b"abc", "abc")
        with self.assertRaises(AssertionError):
            self.assertEqual([b"abc", b"d"], ["abc", "d"])

    def test_bytes_that_are_not_utf8(self):
        # Must compare equal rather than raising `UnicodeDecodeError`.
        self.assertAllEqual([b"\xe4\xbd"], [b"\xe4\xbd"])
        self.assertAllEqual([b"abc"], ["abc"])

    def test_dicts_of_arrays(self):
        self.assertEqual({"ids": np.array([1, 2])}, {"ids": np.array([1, 2])})
        with self.assertRaises(AssertionError):
            self.assertEqual(
                {"x": np.array([1.0, 2.0])}, {"x": np.array([1.0, 2.0000001])}
            )

    def test_dict_keys_of_mixed_types(self):
        self.assertAllEqual({1: 1, "a": 2}, {1: 1, "a": 2})

    def test_zero_dim_and_non_array_leaves(self):
        with self.assertRaises(AssertionError):
            self.assertAllEqual([[1, 2], [3]], np.array(5))
        policy = keras.DTypePolicy("float32")
        with self.assertRaises(AssertionError):
            self.assertNotAllEqual(policy, policy)
        with self.assertRaises(AssertionError):
            self.assertNotAllEqual(2**70, 2**70)

    def test_non_dict_mappings(self):
        # A `MappingProxyType` must be walked like a dict. Comparing the two
        # mappings directly with `==` raises on the array values, so a
        # fallback that does not recurse reports these as unequal.
        self.assertAllClose(
            MappingProxyType({"k": np.array([1.0, 2.0])}),
            MappingProxyType({"k": np.array([1.0, 2.0])}),
        )
        with self.assertRaises(AssertionError):
            self.assertAllClose(
                MappingProxyType({"k": 1.0}), MappingProxyType({"k": 2.0})
            )

    def test_namedtuples_compare_by_field_name(self):
        nt = collections.namedtuple("NT", ["a", "b"])
        nt2 = collections.namedtuple("NT2", ["b", "a"])
        with self.assertRaises(AssertionError):
            self.assertAllClose(
                nt(a=[1.0], b=[2.0, 3.0]), nt2(b=[1.0], a=[2.0, 3.0])
            )

    @pytest.mark.requires_tf
    def test_ragged_is_not_equal_to_dense(self):
        with self.assertRaises(AssertionError):
            self.assertAllEqual(
                tf.ragged.constant([[1, 2], [3, 4]]),
                tf.constant([[1, 2], [3, 4]]),
            )

    @pytest.mark.requires_tf
    def test_string_ragged_and_dense_compare_by_value(self):
        self.assertAllEqual(
            tf.ragged.constant([["a"], ["b"]]),
            tf.constant([["a"], ["b"]]),
        )
        with self.assertRaises(AssertionError):
            self.assertAllEqual(
                tf.ragged.constant([["a"], ["b"]]),
                tf.constant([["a"], ["c"]]),
            )

    def test_assert_not_all_equal(self):
        self.assertNotAllEqual([1, 2], [1, 3])
        self.assertNotAllEqual([[1, 2], [3]], [[1, 2], [4]])
        with self.assertRaises(AssertionError):
            self.assertNotAllEqual([1, 2], [1, 2])

    def test_assert_all_in_range(self):
        self.assertAllInRange(np.array([0.0, 0.5, 1.0]), 0.0, 1.0)
        self.assertAllInRange(ops.zeros((2, 2)), -1.0, 1.0)
        with self.assertRaises(AssertionError):
            self.assertAllInRange(np.array([0.0, 1.5]), 0.0, 1.0)

    def test_ragged_mixed_dtype_cross_row_promotion(self):
        self.assertAllEqual([[1, 2], ["3"]], [[1, 2], ["3"]])
        self.assertAllClose([[1.0], ["a"]], [[1.0], ["a"]])
        with self.assertRaises(AssertionError):
            self.assertAllEqual([[1, 2], ["3"]], [["1", "2"], ["3"]])
        with self.assertRaises(AssertionError):
            self.assertAllClose([[1.0], ["a"]], [["1.0"], ["a"]])

    @pytest.mark.requires_tf
    def test_assert_equal_ragged_vs_dense(self):
        ragged = tf.ragged.constant([[1, 2], [3, 4]])
        dense = tf.constant([[1, 2], [3, 4]])
        self.assertEqual({"a": ragged}, {"a": ragged})
        with self.assertRaises(AssertionError):
            self.assertEqual({"a": ragged}, {"a": dense})

    def test_assert_dict_equal_non_dict(self):
        self.assertDictEqual({"a": [1, 2]}, {"a": [1, 2]})
        with self.assertRaises(AssertionError):
            self.assertDictEqual([1, 2], [1, 2])
        with self.assertRaises(AssertionError):
            self.assertDictEqual(1, 1)

    def test_dict_plain_values_follow_unittest(self):
        # Plain values compare as in `unittest`: strict on string and
        # container types, while `1 == True` and `1 == 1.0` hold in Python.
        with self.assertRaises(AssertionError):
            self.assertEqual({"a": b"abc"}, {"a": "abc"})
        with self.assertRaises(AssertionError):
            self.assertDictEqual({"a": b"abc"}, {"a": "abc"})
        with self.assertRaises(AssertionError):
            self.assertEqual({"a": (1, 2)}, {"a": [1, 2]})
        self.assertEqual({"a": 1}, {"a": True})
        self.assertEqual({"a": 1}, {"a": 1.0})
        self.assertDictEqual({"a": "abc", "n": [1]}, {"a": "abc", "n": [1]})

    def test_dict_plain_value_next_to_array_is_strict(self):
        x = np.array([1, 2])
        self.assertEqual({"x": x, "a": "abc"}, {"x": x, "a": "abc"})
        with self.assertRaises(AssertionError):
            self.assertEqual({"x": x, "a": b"abc"}, {"x": x, "a": "abc"})
        # Arrays keep the shape check, numpy scalars included.
        with self.assertRaises(AssertionError):
            self.assertEqual({"a": np.array([1])}, {"a": np.array([[1]])})
        with self.assertRaises(AssertionError):
            self.assertEqual({"a": np.int64(1)}, {"a": [1]})

    def test_dict_strictness_is_top_level_only(self):
        # Deliberate: a container that holds an array is compared
        # structurally as a whole, so its plain members compare loosely.
        x = np.array([1, 2])
        self.assertEqual({"a": [x, b"abc"]}, {"a": (x, "abc")})
        self.assertEqual(
            {"a": {"x": x, "s": b"abc"}}, {"a": {"x": x, "s": "abc"}}
        )
        with self.assertRaises(AssertionError):
            self.assertEqual({"a": [x, b"abc"]}, {"a": [x, "abd"]})

    def test_dict_mixed_type_keys(self):
        # Keys that cannot be ordered must not matter, alone or nested.
        mixed = {1: 1, "a": 2}
        x = np.array([1, 2])
        self.assertEqual(mixed, dict(mixed))
        self.assertDictEqual(mixed, dict(mixed))
        self.assertEqual({1: x, "a": 2}, {1: x, "a": 2})
        self.assertEqual({"k": mixed, "x": x}, {"k": dict(mixed), "x": x})
        self.assertEqual({"k": {1: x, "a": 2}}, {"k": {1: x, "a": 2}})
        with self.assertRaises(AssertionError):
            self.assertEqual(mixed, {1: 1, "a": 3})
        with self.assertRaises(AssertionError):
            self.assertEqual({1: x, "a": 2}, {1: x, "a": 3})

    def test_dict_failure_names_the_key(self):
        x = np.array([1, 2])
        with self.assertRaisesRegex(AssertionError, r"differ at \['a'\]"):
            self.assertEqual({"x": x, "a": 1}, {"x": x, "a": 2})
        with self.assertRaisesRegex(AssertionError, r"differ at \['x'\]"):
            self.assertEqual({"x": x, "a": 1}, {"x": x + 1, "a": 1})
        with self.assertRaisesRegex(AssertionError, "context"):
            self.assertEqual({"x": x, "a": 1}, {"x": x, "a": 2}, msg="context")
        with self.assertRaisesRegex(
            AssertionError, r"Dict keys differ: \['x', 'a'\] vs \['x', 'b'\]"
        ):
            self.assertEqual({"x": x, "a": 1}, {"x": x, "b": 1})

    def test_assert_not_all_equal_nan_and_inf(self):
        # NaN and NaT in the same position count as equal, as they do for
        # `assertAllEqual`.
        self.assertAllEqual([np.nan, 1.0], [np.nan, 1.0])
        with self.assertRaises(AssertionError):
            self.assertNotAllEqual([np.nan, 1.0], [np.nan, 1.0])
        nat = np.array(["NaT", "2020-01-01"], dtype="datetime64[D]")
        self.assertAllEqual(nat, nat.copy())
        with self.assertRaises(AssertionError):
            self.assertNotAllEqual(nat, nat.copy())
        self.assertNotAllEqual([np.inf], [-np.inf])
        self.assertNotAllEqual([np.nan, 1.0], [1.0, np.nan])

    def test_jagged_structured_dtype_rows(self):
        dtype = np.dtype([("a", "i4")])

        def rows(last):
            return [
                np.array([(1,)], dtype=dtype),
                np.array([(2,), (last,)], dtype=dtype),
            ]

        self.assertAllEqual(rows(3), rows(3))
        self.assertNotAllEqual(rows(3), rows(4))
        with self.assertRaises(AssertionError):
            self.assertAllEqual(rows(3), rows(4))
        with self.assertRaises(AssertionError):
            self.assertNotAllEqual(rows(3), rows(3))

    def test_assert_not_all_equal_compares_jagged_rows_once(self):
        # Unequal jagged rows are settled by one flat comparison, and numpy
        # never builds a failure message that would be thrown away.
        with (
            mock.patch("numpy.array_equal", wraps=np.array_equal) as equal,
            mock.patch(
                "numpy.testing.assert_array_equal",
                wraps=np.testing.assert_array_equal,
            ) as assert_equal,
        ):
            self.assertNotAllEqual([[1], [2, 3]], [[1], [4, 5]])
        self.assertEqual(equal.call_count, 1)
        assert_equal.assert_not_called()
        with self.assertRaises(AssertionError):
            self.assertNotAllEqual([[1], [2, 3]], [[1], [2, 3]])

    def test_assert_all_close_ignores_tpu_tolerances(self):
        # Keras helpers pass `tpu_atol` / `tpu_rtol`; they are accepted and
        # have no effect.
        self.assertAllClose([1.0], [1.0], tpu_atol=1e-6, tpu_rtol=1e-6)
        with self.assertRaises(AssertionError):
            self.assertAllClose([1.0], [1.1], tpu_atol=1.0, tpu_rtol=1.0)


class GrainSourceFromTensorSlicesTest(TestCase):
    def test_list_of_strings(self):
        ds = grain_source_from_tensor_slices(["a", "bb"])
        self.assertEqual(list(ds), ["a", "bb"])

    def test_dict_and_tuple_structure(self):
        input_data = (
            {"text": ["a", "bb"], "ids": np.array([[1, 2], [3, 4]])},
            [0, 1],
            ops.convert_to_tensor([0.5, 1.0]),
        )
        ds = grain_source_from_tensor_slices(input_data)
        self.assertEqual(len(ds), 2)
        x, y, sw = ds[1]
        self.assertEqual(x["text"], "bb")
        self.assertAllEqual(x["ids"], [3, 4])
        self.assertIsInstance(x["ids"], np.ndarray)
        self.assertEqual(y, 1)
        self.assertEqual(float(sw), 1.0)
        assert_grain_safe_types(ds[1])

    @pytest.mark.requires_tf
    def test_ragged_and_string_tensors(self):
        ragged = tf.ragged.constant([[1, 2, 3], [4]])
        strings = tf.constant(["a", "bb"])
        ds = grain_source_from_tensor_slices({"x": ragged, "s": strings})
        self.assertEqual(
            list(ds), [{"x": [1, 2, 3], "s": "a"}, {"x": [4], "s": "bb"}]
        )

    def test_mismatched_lengths(self):
        with self.assertRaisesRegex(ValueError, "same first dimension"):
            grain_source_from_tensor_slices((["a", "b"], [1]))


class GrainRaggedBatchTest(TestCase):
    def test_stacks_dense_leaves(self):
        elements = [
            {"a": np.array([1, 2]), "b": 1.0},
            {"a": np.array([3, 4]), "b": 2.0},
        ]
        batch = grain_ragged_batch(elements)
        self.assertAllEqual(batch["a"], [[1, 2], [3, 4]])
        self.assertAllClose(batch["b"], [1.0, 2.0])

    def test_lists_ragged_leaves(self):
        elements = [
            ([1, 2, 3], np.array([1, 2, 3]), "a"),
            ([4], np.array([4]), "bb"),
        ]
        batch = grain_ragged_batch(elements)
        self.assertEqual(
            batch, ([[1, 2, 3], [4]], [[1, 2, 3], [4]], ["a", "bb"])
        )


class AssertGrainSafeTypesTest(TestCase):
    def test_accepts_numpy_and_python(self):
        assert_grain_safe_types(
            {"a": np.ones(2), "b": [[1, 2], [3]], "c": "str", "d": None, "e": 1}
        )

    def test_rejects_backend_and_tf_tensors(self):
        with self.assertRaisesRegex(AssertionError, "NumPy arrays"):
            assert_grain_safe_types({"a": ops.ones(2)})
        if tf is not None:
            with self.assertRaisesRegex(AssertionError, "NumPy arrays"):
                assert_grain_safe_types((tf.ones(2),))


class LeakyLayer(keras.layers.Layer):
    """A layer that returns backend tensors regardless of the pipeline."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._convert_input_args = False
        self._allow_non_tensor_positional_args = True

    def call(self, inputs):
        return ops.convert_to_tensor(np.asarray(inputs, dtype="int32"))


class GrainHarnessTest(TestCase):
    def test_grain_checks_pass_for_grain_safe_layer(self):
        layer = StartEndPacker(
            sequence_length=4, start_value=1, end_value=2, pad_value=0
        )
        input_data = [[5, 6], [7]]
        expected = [[1, 5, 6, 2], [1, 7, 2, 0]]
        self.run_grain_preprocessing_test(layer, input_data, expected)

    def test_grain_checks_catch_backend_tensor_outputs(self):
        layer = LeakyLayer()
        input_data = np.array([[1, 2], [3, 4]])
        # Sanity check the layer does leak backend tensors inside Grain.
        (element,) = list(grain.MapDataset.source([input_data]).map(layer))
        self.assertTrue(ops.is_tensor(element))
        with self.assertRaisesRegex(AssertionError, "NumPy arrays"):
            self.run_grain_preprocessing_test(layer, input_data, input_data)

    def test_grain_checks_catch_output_mismatch(self):
        layer = StartEndPacker(sequence_length=3, start_value=1)
        input_data = [[5, 6], [7, 8]]
        with self.assertRaises(AssertionError):
            self.run_grain_preprocessing_test(
                layer, input_data, [[1, 5, 6], [1, 7, 7]]
            )


class EarlyStoppingHarnessTest(TestCase):
    def setUp(self):
        merges = ["Ġ a", "Ġ t", "Ġ i", "Ġ b", "a i", "p l", "n e"]
        merges += ["Ġa t", "p o", "r t", "Ġt h", "ai r", "pl a", "po rt"]
        merges += ["Ġai r", "Ġa i", "pla ne"]
        vocab = []
        for merge in merges:
            a, b = merge.split(" ")
            vocab.extend([a, b, a + b])
        vocab += ["!", "<|endoftext|>"]
        vocab = dict((token, i) for i, token in enumerate(sorted(set(vocab))))
        preprocessor = GPT2CausalLMPreprocessor(
            GPT2Tokenizer(vocabulary=vocab, merges=merges),
            sequence_length=8,
        )
        backbone = GPT2Backbone(
            vocabulary_size=preprocessor.tokenizer.vocabulary_size(),
            num_layers=2,
            num_heads=2,
            hidden_dim=4,
            intermediate_dim=8,
            max_sequence_length=preprocessor.sequence_length,
        )
        self.init_kwargs = {"preprocessor": preprocessor, "backbone": backbone}
        self.prompt = [" airplane at airport", " airplane"]

    def test_early_stopping_checks_pass_when_generation_stops(self):
        self.run_early_stopping_test(
            GPT2CausalLM, self.init_kwargs, self.prompt
        )
        # A single string is wrapped into a batch of one.
        self.run_early_stopping_test(
            GPT2CausalLM, self.init_kwargs, self.prompt[1]
        )

    def test_early_stopping_checks_catch_generation_that_does_not_stop(self):
        generate = GPT2CausalLM.generate

        def generate_without_stopping(self, inputs, **kwargs):
            kwargs["stop_token_ids"] = None
            return generate(self, inputs, **kwargs)

        with mock.patch.object(
            GPT2CausalLM, "generate", generate_without_stopping
        ):
            with self.assertRaises(AssertionError):
                self.run_early_stopping_test(
                    GPT2CausalLM, self.init_kwargs, self.prompt
                )

    def test_early_stopping_checks_catch_sampler_that_does_not_stop(self):
        # The padding mask is still rebuilt from the stop tokens, so only the
        # tail check can catch this.
        sampler_call = Sampler.__call__

        def call_without_stopping(self, *args, **kwargs):
            kwargs["stop_token_ids"] = None
            return sampler_call(self, *args, **kwargs)

        with mock.patch.object(Sampler, "__call__", call_without_stopping):
            with self.assertRaises(AssertionError):
                self.run_early_stopping_test(
                    GPT2CausalLM, self.init_kwargs, self.prompt
                )

    def test_early_stopping_checks_catch_unmasked_output(self):
        generate = GPT2CausalLM.generate

        def generate_with_full_mask(self, inputs, **kwargs):
            outputs = generate(self, inputs, **kwargs)
            outputs["padding_mask"] = ops.ones_like(
                outputs["padding_mask"], dtype="bool"
            )
            return outputs

        with mock.patch.object(
            GPT2CausalLM, "generate", generate_with_full_mask
        ):
            with self.assertRaises(AssertionError):
                self.run_early_stopping_test(
                    GPT2CausalLM, self.init_kwargs, self.prompt
                )

    def test_early_stopping_checks_catch_unchanged_prompt(self):
        def return_prompt(self, inputs, **kwargs):
            return inputs

        with mock.patch.object(GPT2CausalLM, "generate", return_prompt):
            with self.assertRaises(AssertionError):
                self.run_early_stopping_test(
                    GPT2CausalLM, self.init_kwargs, self.prompt
                )


class Seq2SeqEarlyStoppingHarnessTest(TestCase):
    def setUp(self):
        vocab = {
            token: i
            for i, token in enumerate(["<s>", "</s>", "<pad>", "a", "b", "ab"])
        }
        preprocessor = BartSeq2SeqLMPreprocessor(
            BartTokenizer(vocabulary=vocab, merges=["a b"]),
            encoder_sequence_length=8,
            decoder_sequence_length=8,
        )
        backbone = BartBackbone(
            vocabulary_size=len(vocab),
            num_layers=1,
            num_heads=2,
            hidden_dim=4,
            intermediate_dim=8,
            max_sequence_length=8,
        )
        self.init_kwargs = {"preprocessor": preprocessor, "backbone": backbone}
        self.prompt = {
            "encoder_text": ["ab", "ab"],
            "decoder_text": ["aba", "a"],
        }

    def test_early_stopping_checks_pass_when_generation_stops(self):
        self.run_early_stopping_test(
            BartSeq2SeqLM, self.init_kwargs, self.prompt
        )

    def test_early_stopping_checks_catch_sampler_that_does_not_stop(self):
        sampler_call = Sampler.__call__

        def call_without_stopping(self, *args, **kwargs):
            kwargs["stop_token_ids"] = None
            return sampler_call(self, *args, **kwargs)

        with mock.patch.object(Sampler, "__call__", call_without_stopping):
            with self.assertRaises(AssertionError):
                self.run_early_stopping_test(
                    BartSeq2SeqLM, self.init_kwargs, self.prompt
                )


class TestCaseTest(TestCase):
    def test_run_task_test_tf_none(self):
        @keras.saving.register_keras_serializable(package="TestDummy")
        class DummyPreprocessor(keras.layers.Layer):
            def call(self, *args, **kwargs):
                return ({"inputs": ops.ones((2, 1))}, ops.ones((2, 1)), None)

            def get_config(self):
                return super().get_config()

        @keras.saving.register_keras_serializable(package="TestDummy")
        class DummyTask(keras.Model):
            def __init__(self, preprocessor=None, **kwargs):
                kwargs.pop("compile", None)
                inputs = {"inputs": keras.Input(shape=(1,), name="inputs")}
                super().__init__(
                    inputs=inputs, outputs=inputs["inputs"], **kwargs
                )
                # A named parameter keeps the argspec distinct from
                # Functional.__init__ on Keras 3.14 (whose decorator hides
                # its signature), otherwise from_config revives the model as
                # functional and passes inputs twice; it also mirrors real
                # Task signatures.
                self.preprocessor = preprocessor or DummyPreprocessor()

            def compile(self, **kwargs):
                self.compiled = True
                # `super().compile()` adds state that `get_config()` doesn't
                # restore, failing the `dir()` check in
                # `run_serialization_test`.

            def fit(self, *args, **kwargs):
                if getattr(self, "compiled", False) is False:
                    raise ValueError("You must call `compile`")

            def predict(self, x, **kwargs):
                return ops.ones((2, 1))

            def get_config(self):
                return super().get_config()

        with (
            mock.patch("keras_hub.src.tests.test_case.tf", None),
            warnings.catch_warnings(record=True) as w,
        ):
            warnings.simplefilter("always", UserWarning)
            self.run_task_test(
                cls=DummyTask,
                init_kwargs={},
                train_data=(
                    {"inputs": ops.ones((2, 1))},
                    ops.ones((2, 1)),
                    None,
                ),
                expected_output_shape=(2, 1),
                batch_size=2,
                compile_kwargs={"optimizer": "sgd", "loss": "mse"},
            )
        self.assertEqual(
            [warn for warn in w if issubclass(warn.category, UserWarning)], []
        )

    def test_get_temp_dir_survives_deletion(self):
        shutil.rmtree(self.get_temp_dir())
        self.assertFalse(os.path.exists(self.get_temp_dir()))
