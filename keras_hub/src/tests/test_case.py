import collections.abc
import gc
import json
import os
import pathlib
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch

import grain
import keras
import numpy as np
from keras import ops
from keras import tree
from keras.layers import ReversibleEmbedding
from keras.src.testing import TestCase as KerasTestCase

from keras_hub.src.models.retinanet.feature_pyramid import FeaturePyramid
from keras_hub.src.tokenizers.tokenizer import Tokenizer
from keras_hub.src.utils.tensor_utils import convert_to_numpy
from keras_hub.src.utils.tensor_utils import is_float_dtype
from keras_hub.src.utils.tensor_utils import tf

_TEST_SEED = 87654321


def convert_to_comparible_type(x):
    """Convert tensors to comparable types.

    Any string are converted to plain python types. Any jax or torch tensors
    are converted to numpy. Ragged tensors are converted to nested lists,
    which is also how the Python preprocessing path represents them.
    """
    if tf is not None and isinstance(x, tf.SparseTensor):
        return tf.sparse.to_dense(tf.sparse.reorder(x)).numpy()
    if tf is not None and isinstance(x, (tf.Tensor, tf.RaggedTensor)):
        if x.dtype == tf.string:
            if isinstance(x, tf.RaggedTensor):
                x = x.to_list()
            else:
                x = x.numpy() if x.shape.rank == 0 else x.numpy().tolist()
            return tree.map_structure(lambda x: x.decode("utf-8"), x)
        if isinstance(x, tf.RaggedTensor):
            return x.to_list()
        return x.numpy()
    if hasattr(x, "__array__"):
        return ops.convert_to_numpy(x)
    return x


def _to_numpy_leaf(e):
    if hasattr(e, "__array__") and not isinstance(e, np.ndarray):
        if tf is not None and isinstance(
            e,
            (
                tf.Tensor,
                tf.RaggedTensor,
            ),
        ):
            return e
        return ops.convert_to_numpy(e)
    return e


def _shallow_convert(x):
    """Shallowly convert elements to numpy arrays.

    Backend tensors on an accelerator or with grad cannot be ingested by
    `np.asarray`/`np.ndim`. tf objects stay raw for the ragged-vs-dense
    check and are converted one level down. Namedtuples are left for the
    `_asdict` path below.
    """
    if isinstance(x, list):
        return [_to_numpy_leaf(e) for e in x]
    if isinstance(x, tuple) and not hasattr(x, "_asdict"):
        return tuple(_to_numpy_leaf(e) for e in x)
    return x


def _as_dense_array(x):
    """Return `x` as a dense numpy array, or `None` if it is not dense.

    A leaf is "not dense" if it is a dict, or a jagged sequence such as
    `[[9, 10, 11, 12], [9, 12]]`, which `np.array` cannot represent. Those
    have to be compared recursively, element by element.
    """
    if isinstance(x, dict):
        return None

    orig = x
    try:
        x = np.asarray(x)
    except (ValueError, TypeError, RuntimeError):
        # Fallback to the recursive walk for un-arrayable containers.
        return None
    if x.dtype.kind == "O":
        return None
    if not isinstance(orig, np.ndarray) and x.dtype.kind in ("S", "U"):
        if not all(
            isinstance(e, (str, bytes))
            or (isinstance(e, np.ndarray) and e.dtype.kind in ("S", "U"))
            for e in tree.flatten(orig)
        ):
            return None

    if x.dtype.kind == "S":
        # Compare all strings as `str`, never as `bytes`. Bytes that are not
        # valid UTF-8 still have to survive the round trip and compare equal.
        flat = [
            e.decode("utf-8", errors="surrogateescape")
            for e in x.reshape(-1).tolist()
        ]
        return np.array(flat, dtype=str).reshape(x.shape)
    return x


def _is_leaf(x):
    if isinstance(x, (str, bytes)):
        return True
    try:
        if np.ndim(x) == 0:
            return True
    except (ValueError, TypeError, RuntimeError):
        # Containers holding backend tensors on an accelerator or with grad
        # cannot be viewed as arrays; fall through to the `__len__` check.
        pass
    if not hasattr(x, "__len__"):
        return True
    return False


def _is_1d_row(row):
    return (isinstance(row, np.ndarray) and row.ndim == 1) or isinstance(
        row, (list, tuple)
    )


def _jagged_fast_path(x1, x2, compare_dense, raise_errors):
    """Compare jagged numeric rows with one flat comparison.

    Returns `True` if the rows are equal. If they differ, returns `False`
    when not raising, and `None` when raising so the caller walks the rows
    and reports where they differ. Also returns `None` when the fast path
    does not apply.
    """
    if not (
        isinstance(x1, (list, tuple)) and isinstance(x2, (list, tuple)) and x1
    ):
        return None
    if not (all(_is_1d_row(r) for r in x1) and all(_is_1d_row(r) for r in x2)):
        return None
    if not all(len(r1) == len(r2) for r1, r2 in zip(x1, x2)):
        return None
    try:
        c1 = np.concatenate(x1)
        c2 = np.concatenate(x2)
    except (ValueError, TypeError, RuntimeError):
        # Backend tensors on an accelerator or with grad cannot be
        # viewed as arrays.
        return None
    if c1.dtype.kind not in "biufc" or c2.dtype.kind not in "biufc":
        return None
    if c1.ndim != 1 or c2.ndim != 1:
        return None
    if compare_dense(c1, c2, None, None, raise_errors=False):
        return True
    return None if raise_errors else False


def _format_failure(err_msg, msg, path):
    where = f" at {path}" if path else ""
    detail = f"\n{msg}" if msg else ""
    return f"{err_msg}{where}.{detail}"


def _compare_structures(x1, x2, compare_dense, msg, path, raise_errors=True):
    """Recursively compare two structures, one dense leaf at a time.

    `keras.src.testing.TestCase` compares with `np.array(x)`, which raises on
    dicts and on the jagged output that Keras Hub preprocessing layers produce
    constantly. This walks both structures instead, and only calls
    `compare_dense` once it reaches a pair of dense, array-able leaves.
    """

    def _raise(err_msg):
        if not raise_errors:
            return False
        raise AssertionError(_format_failure(err_msg, msg, path))

    if (
        tf is not None
        and isinstance(x1, (tf.Tensor, tf.RaggedTensor))
        and isinstance(x2, (tf.Tensor, tf.RaggedTensor))
        # Strings are exempt from the ragged-vs-dense check because string
        # tensors are converted to nested Python lists and compared by value,
        # so a ragged and a dense string tensor with the same values are equal.
        and x1.dtype != tf.string
    ):
        is_ragged_1 = isinstance(x1, tf.RaggedTensor)
        is_ragged_2 = isinstance(x2, tf.RaggedTensor)
        if is_ragged_1 != is_ragged_2:
            return _raise("Structures differ: ragged vs dense")
        if is_ragged_1 and x1.ragged_rank != x2.ragged_rank:
            return _raise(
                f"ragged_rank differs: {x1.ragged_rank} vs {x2.ragged_rank}"
            )

    x1 = convert_to_comparible_type(x1)
    x2 = convert_to_comparible_type(x2)
    x1 = _shallow_convert(x1)
    x2 = _shallow_convert(x2)

    if x1 is None or x2 is None:
        if x1 is not None or x2 is not None:
            return _raise(f"Structures differ: {x1} vs {x2}")
        return True

    if hasattr(x1, "_asdict"):
        x1 = x1._asdict()
    if hasattr(x2, "_asdict"):
        x2 = x2._asdict()

    if isinstance(x1, collections.abc.Mapping) or isinstance(
        x2, collections.abc.Mapping
    ):
        if not isinstance(x1, collections.abc.Mapping) or not isinstance(
            x2, collections.abc.Mapping
        ):
            return _raise(f"Structures differ: {type(x1)} vs {type(x2)}")
        if x1.keys() != x2.keys():
            return _raise(
                f"Dict keys differ: {list(x1.keys())} vs {list(x2.keys())}"
            )
        for key in x1:
            if not _compare_structures(
                x1[key],
                x2[key],
                compare_dense,
                msg,
                f"{path}[{key!r}]",
                raise_errors,
            ):
                return False
        return True
    dense1, dense2 = _as_dense_array(x1), _as_dense_array(x2)
    if dense1 is not None and dense2 is not None:
        return compare_dense(dense1, dense2, msg, path, raise_errors)

    if _is_leaf(x1) or _is_leaf(x2):
        try:
            is_equal = bool(x1 == x2)
        except (ValueError, TypeError):
            is_equal = False
        if not is_equal:
            return _raise(f"Values differ: {x1} vs {x2}")
        return True

    if len(x1) != len(x2):
        return _raise(f"Lengths differ: {len(x1)} vs {len(x2)}")

    # Fast path for jagged lists: one comparison of the concatenated rows.
    # When raising, a mismatch still goes through the per-row walk below so
    # the reported path stays exact.
    fast_result = _jagged_fast_path(x1, x2, compare_dense, raise_errors)
    if fast_result is not None:
        return fast_result

    for i, (e1, e2) in enumerate(zip(x1, x2)):
        if not _compare_structures(
            e1, e2, compare_dense, msg, f"{path}[{i}]", raise_errors
        ):
            return False
    return True


def _dense_allclose_fn(atol, rtol):
    def compare(x1, x2, msg, path, raise_errors=True):
        if x1.shape != x2.shape:
            if not raise_errors:
                return False
            raise AssertionError(
                _format_failure(
                    f"Shapes differ: {x1.shape} vs {x2.shape}", msg, path
                )
            )
        if not raise_errors:
            # Boolean verdict only, so numpy builds no failure message.
            if atol is None and rtol is None:
                if x1.dtype.kind in "UV" or x2.dtype.kind in "UV":
                    # numpy cannot test strings or structured arrays for NaN.
                    return np.array_equal(x1, x2)
                return np.array_equal(x1, x2, equal_nan=True)
            # Only numeric rows from the jagged fast path get here.
            return np.allclose(x1, x2, atol=atol, rtol=rtol, equal_nan=True)

        try:
            if atol is None and rtol is None:
                np.testing.assert_array_equal(x1, x2, err_msg="")
            elif x1.dtype.kind == "U" or x2.dtype.kind == "U":
                # Strings have no tolerance; compare them exactly.
                np.testing.assert_array_equal(x1, x2, err_msg="")
            else:
                np.testing.assert_allclose(
                    x1, x2, atol=atol, rtol=rtol, err_msg=""
                )
        except AssertionError as e:
            raise AssertionError(
                f"{_format_failure('Values differ', msg, path)}\n{str(e)}"
            )
        return True

    return compare


def _to_host_leaf(x):
    """Move a backend tensor leaf (e.g. a torch CUDA tensor) to NumPy.

    `tf.data` cannot consume tensors that live on an accelerator. Native `tf`
    tensors are left as is (unlike `_to_grain_leaf`), since converting a
    `tf.RaggedTensor` yields a non-rectangular list that `from_tensor_slices`
    rejects. Other leaves are passed through unchanged.
    """
    if isinstance(x, list):
        return [_to_host_leaf(e) for e in x]
    if ops.is_tensor(x) and not isinstance(x, (tf.Tensor, tf.RaggedTensor)):
        return ops.convert_to_numpy(x)
    return x


def _to_grain_leaf(x):
    """Convert a single data leaf to a Grain friendly Python/NumPy object."""
    if tf is not None and isinstance(x, tf.RaggedTensor):
        x = x.to_list()
    elif tf is not None and isinstance(x, tf.Tensor):
        x = x.numpy()
    elif not isinstance(x, (list, np.ndarray)) and ops.is_tensor(x):
        x = ops.convert_to_numpy(x)
    if isinstance(x, np.ndarray) and x.dtype.kind in ("S", "U", "O"):
        x = x.tolist()
    if isinstance(x, list):
        x = tree.map_structure(
            lambda e: e.decode("utf-8") if isinstance(e, bytes) else e, x
        )
    return x


def _map_leaves(fn, *structures):
    """Like `tree.map_structure`, but only dicts and tuples are structures.

    This mirrors `tf.data.Dataset.from_tensor_slices`, where lists, arrays and
    tensors are data leaves. Treating lists as leaves also allows zipping
    ragged lists of differing lengths across `structures`.
    """
    x = structures[0]
    if isinstance(x, dict):
        return {
            k: _map_leaves(fn, *(s[k] for s in structures)) for k in x.keys()
        }
    if isinstance(x, tuple):
        return tuple(_map_leaves(fn, *vs) for vs in zip(*structures))
    return fn(*structures)


def _flatten_leaves(x):
    """Like `tree.flatten`, but only dicts and tuples are structures."""
    if isinstance(x, dict):
        return [e for v in x.values() for e in _flatten_leaves(v)]
    if isinstance(x, tuple):
        return [e for v in x for e in _flatten_leaves(v)]
    return [x]


def grain_source_from_tensor_slices(input_data):
    """`grain.MapDataset` analog of `tf.data.Dataset.from_tensor_slices`.

    Every data leaf in `input_data` is sliced along its first axis, and each
    element of the returned dataset has the same nested structure as
    `input_data` with one slice per leaf. Elements are plain Python objects and
    NumPy arrays, never tf or backend tensors.
    """
    input_data = _map_leaves(_to_grain_leaf, input_data)
    lengths = set(len(x) for x in _flatten_leaves(input_data))
    if len(lengths) != 1:
        raise ValueError(
            "All leaves of `input_data` must have the same first dimension. "
            f"Received lengths: {sorted(lengths)}"
        )
    records = [
        _map_leaves(lambda x: x[i], input_data) for i in range(lengths.pop())
    ]
    return grain.MapDataset.source(records)


def grain_ragged_batch(elements):
    """A Grain `batch_fn` that stacks dense leaves and lists ragged ones.

    This is the Grain analog of `tf.data.Dataset.ragged_batch`. Leaves whose
    shapes agree across elements are stacked into a NumPy array. All other
    leaves (ragged lists, strings) are collected in a Python list, matching the
    lists-of-lists convention of the Python preprocessing path.
    """

    def batch(*leaves):
        if all(isinstance(x, np.ndarray) for x in leaves):
            if len(set(x.shape for x in leaves)) == 1:
                return np.stack(leaves)
            return [x.tolist() for x in leaves]
        if all(isinstance(x, (int, float, bool, np.generic)) for x in leaves):
            return np.array(leaves)
        return list(leaves)

    return _map_leaves(batch, *elements)


def assert_grain_safe_types(x):
    """Assert `x` only contains NumPy arrays and plain Python objects.

    Grain pickles every element across worker process boundaries, so
    preprocessing outputs inside a Grain pipeline must never be tf or backend
    tensors.
    """

    def check(leaf):
        if leaf is None or isinstance(leaf, (str, bytes, int, float, bool)):
            return
        if isinstance(leaf, (np.ndarray, np.generic)):
            return
        raise AssertionError(
            "Preprocessing outputs inside a Grain pipeline must be NumPy "
            f"arrays or plain Python objects. Received: {type(leaf)}"
        )

    tree.map_structure(check, x)


def _contains_array_or_tensor(x):
    """Whether `x`, or anything nested in it, is an array or a tensor.

    Walks dicts, lists and tuples by hand. `keras.tree.flatten` sorts dict
    keys on some backends and raises on keys that cannot be ordered.
    """
    if isinstance(x, dict):
        return any(_contains_array_or_tensor(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return any(_contains_array_or_tensor(v) for v in x)
    if hasattr(x, "__array__") and not isinstance(
        x, (str, bytes, np.str_, np.bytes_)
    ):
        return True
    if tf is not None and isinstance(x, (tf.RaggedTensor, tf.SparseTensor)):
        return True
    return False


class TestCase(KerasTestCase):
    """Base test case class for KerasHub."""

    def setUp(self):
        super().setUp()
        keras.utils.set_random_seed(_TEST_SEED)

    def assertAllClose(
        self,
        x1,
        x2,
        atol=1e-6,
        rtol=1e-6,
        msg=None,
        tpu_atol=None,
        tpu_rtol=None,
    ):
        # tpu_atol and tpu_rtol are accepted for signature compatibility
        # with Keras helpers but are ignored.
        if x1.__class__.__name__ == "_MetricDict":
            x1 = dict(x1)
        if x2.__class__.__name__ == "_MetricDict":
            x2 = dict(x2)
        _compare_structures(x1, x2, _dense_allclose_fn(atol, rtol), msg, "")

    def assertDictEqual(self, x1, x2, msg=None):
        self.assertIsInstance(x1, dict, msg)
        self.assertIsInstance(x2, dict, msg)
        # Values holding an array or tensor need the structural walk. Every
        # other value is a plain Python value and is compared strictly, as
        # `unittest` does. The split is per top-level key only: a container
        # that holds an array is compared structurally as a whole.
        structural_keys = {
            k
            for k in x1.keys() | x2.keys()
            if any(k in x and _contains_array_or_tensor(x[k]) for x in (x1, x2))
        }
        if not structural_keys:
            super().assertDictEqual(x1, x2, msg=msg)
            return
        if x1.keys() != x2.keys():
            raise AssertionError(
                _format_failure(
                    f"Dict keys differ: {list(x1.keys())} vs {list(x2.keys())}",
                    msg,
                    "",
                )
            )
        compare_dense = _dense_allclose_fn(None, None)
        for k in x1:
            path = f"[{k!r}]"
            if k in structural_keys:
                _compare_structures(x1[k], x2[k], compare_dense, msg, path)
                continue
            try:
                self.assertEqual(x1[k], x2[k])
            except AssertionError as e:
                failure = _format_failure("Values differ", msg, path)
                raise AssertionError(f"{failure}\n{e}") from None

    def assertEqual(self, x1, x2, msg=None):
        if isinstance(x1, dict) and isinstance(x2, dict):
            return self.assertDictEqual(x1, x2, msg=msg)
        x1 = tree.map_structure(convert_to_comparible_type, x1)
        x2 = tree.map_structure(convert_to_comparible_type, x2)
        super().assertEqual(x1, x2, msg=msg)

    def assertAllEqual(self, x1, x2, msg=None):
        _compare_structures(x1, x2, _dense_allclose_fn(None, None), msg, "")

    def assertNotAllEqual(self, x1, x2, msg=None):
        is_equal = _compare_structures(
            x1, x2, _dense_allclose_fn(None, None), msg, "", raise_errors=False
        )
        if not is_equal:
            return
        raise AssertionError(
            f"The two values are equal at all elements.\n{msg or ''}"
            f"\nValues: {x1}"
        )

    def assertAlmostEqual(
        self, first, second, places=None, msg=None, delta=None
    ):
        # `tf.test.TestCase` inherited `unittest`'s signature, which takes
        # `places=` and `delta=`. Keras replaces both with `decimal=`, so go
        # straight to `unittest` and keep the existing call sites working.
        return unittest.TestCase.assertAlmostEqual(
            self, first, second, places=places, msg=msg, delta=delta
        )

    def assertAllInRange(self, x, lower_bound, upper_bound, msg=None):
        x = tree.map_structure(convert_to_comparible_type, x)
        x = _as_dense_array(x)
        self.assertIsNotNone(
            x, "`assertAllInRange` requires dense, numeric input."
        )
        if not (np.all(x >= lower_bound) and np.all(x <= upper_bound)):
            self.fail(
                msg
                or f"Values are not all in [{lower_bound}, {upper_bound}]. "
                f"Range: [{np.min(x)}, {np.max(x)}]"
            )

    def get_temp_dir(self):
        if getattr(self, "_keras_hub_temp_dir", None) is None:
            self._keras_hub_temp_dir = tempfile.mkdtemp()
            self.addCleanup(
                shutil.rmtree, self._keras_hub_temp_dir, ignore_errors=True
            )
        return self._keras_hub_temp_dir

    def assertDTypeEqual(self, x, expected_dtype, msg=None):
        input_dtype = keras.backend.standardize_dtype(x.dtype)
        super().assertEqual(input_dtype, expected_dtype, msg=msg)

    def run_layer_test(
        self,
        cls,
        init_kwargs,
        input_data,
        expected_output_shape,
        expected_output_data=None,
        expected_num_trainable_weights=0,
        expected_num_non_trainable_weights=0,
        expected_num_non_trainable_variables=0,
        run_training_check=True,
        run_precision_checks=True,
    ):
        """Run basic tests for a modeling layer."""
        # Serialization test.
        layer = cls(**init_kwargs)
        self.run_serialization_test(layer)

        def run_build_asserts(layer):
            self.assertTrue(layer.built)
            self.assertLen(
                layer.trainable_weights,
                expected_num_trainable_weights,
                msg="Unexpected number of trainable_weights",
            )
            self.assertLen(
                layer.non_trainable_weights,
                expected_num_non_trainable_weights,
                msg="Unexpected number of non_trainable_weights",
            )
            self.assertLen(
                layer.non_trainable_variables,
                expected_num_non_trainable_variables,
                msg="Unexpected number of non_trainable_variables",
            )

        def run_output_asserts(layer, output, eager=False):
            output_shape = tree.map_structure(
                lambda x: None if x is None else x.shape, output
            )
            self.assertEqual(
                expected_output_shape,
                output_shape,
                msg="Unexpected output shape",
            )
            output_dtype = tree.flatten(output)[0].dtype
            self.assertEqual(
                keras.backend.standardize_dtype(layer.dtype),
                keras.backend.standardize_dtype(output_dtype),
                msg="Unexpected output dtype",
            )
            if eager and expected_output_data is not None:
                self.assertAllClose(expected_output_data, output)

        def run_training_step(layer, input_data, output_data):
            class TestModel(keras.Model):
                def __init__(self, layer):
                    super().__init__()
                    self.layer = layer

                def call(self, x):
                    if isinstance(x, dict):
                        if isinstance(layer, FeaturePyramid):
                            return self.layer(x)
                        else:
                            return self.layer(**x)
                    else:
                        return self.layer(x)

            input_data = tree.map_structure(
                lambda x: ops.convert_to_numpy(x), input_data
            )
            output_data = tree.map_structure(
                lambda x: ops.convert_to_numpy(x), output_data
            )
            model = TestModel(layer)
            # Temporarily disable jit compilation on torch backend.
            jit_compile = keras.config.backend() != "torch"
            model.compile(optimizer="sgd", loss="mse", jit_compile=jit_compile)
            model.fit(input_data, output_data, verbose=0)

        # Build test.
        layer = cls(**init_kwargs)
        if isinstance(input_data, dict):
            shapes = {k + "_shape": v.shape for k, v in input_data.items()}
            if isinstance(layer, FeaturePyramid):
                layer.build(shapes)
            else:
                layer.build(**shapes)
        else:
            layer.build(input_data.shape)
        run_build_asserts(layer)

        # Symbolic call test.
        keras_tensor_inputs = tree.map_structure(
            lambda x: keras.KerasTensor(x.shape, x.dtype), input_data
        )
        layer = cls(**init_kwargs)
        if isinstance(keras_tensor_inputs, dict):
            if isinstance(layer, FeaturePyramid):
                keras_tensor_outputs = layer(keras_tensor_inputs)
            else:
                keras_tensor_outputs = layer(**keras_tensor_inputs)
        else:
            keras_tensor_outputs = layer(keras_tensor_inputs)
        run_build_asserts(layer)
        run_output_asserts(layer, keras_tensor_outputs)

        # Eager call test and compiled training test.
        layer = cls(**init_kwargs)
        if isinstance(input_data, dict):
            if isinstance(layer, FeaturePyramid):
                output_data = layer(input_data)
            else:
                output_data = layer(**input_data)
        else:
            output_data = layer(input_data)
        run_output_asserts(layer, output_data, eager=True)

        if run_training_check:
            run_training_step(layer, input_data, output_data)

        if run_precision_checks:
            self.run_precision_test(cls, init_kwargs, input_data)

    def run_preprocessing_layer_test(
        self,
        cls,
        init_kwargs,
        input_data,
        expected_output=None,
        expected_detokenize_output=None,
        return_output=False,
    ):
        """Run basic tests for a preprocessing layer."""
        layer = cls(**init_kwargs)
        # Check serialization (without a full save).
        self.run_serialization_test(layer)

        # Run with direct call.
        if isinstance(input_data, tuple):
            # Mimic tf.data unpacking behavior for preprocessing layers.
            output = layer(*input_data)
        else:
            output = layer(input_data)

        # For tokenizers only, also check detokenize.
        if isinstance(layer, Tokenizer):
            if not expected_detokenize_output:
                expected_detokenize_output = input_data
            detokenize_output = layer.detokenize(output)
            self.assertAllEqual(detokenize_output, expected_detokenize_output)

        if tf is not None:
            ds = tf.data.Dataset.from_tensor_slices(input_data)

            # Run with an unbatched dataset.
            output_ds = ds.map(layer).ragged_batch(1_000)
            self.assertAllClose(output, output_ds.get_single_element())

            # Run with a batched dataset.
            output_ds = ds.batch(1_000).map(layer)
            self.assertAllClose(output, output_ds.get_single_element())

        # Check Grain parity with the direct call and the tf.data path.
        self.run_grain_preprocessing_test(layer, input_data, output)

        if expected_output:
            self.assertAllClose(output, expected_output)

        if return_output:
            return output

    def run_grain_preprocessing_test(self, layer, input_data, expected_output):
        """Check a preprocessing layer runs in Grain and matches direct calls.

        Runs the layer inside a `grain.MapDataset` both on an unbatched source
        (one record per sample, followed by a ragged-aware batch) and on a
        batched source (the full `input_data` as a single record). Both must
        match `expected_output`, and every Grain output must be a NumPy array
        or plain Python object so it can be pickled across Grain workers.
        """
        if isinstance(input_data, tuple):
            # Mimic tf.data unpacking behavior for preprocessing layers.
            def map_fn(x):
                return layer(*x)
        else:
            map_fn = layer

        # Run with an unbatched dataset.
        ds = grain_source_from_tensor_slices(input_data)
        output_ds = ds.map(map_fn)
        for element in output_ds:
            assert_grain_safe_types(element)
        output_ds = output_ds.batch(len(ds), batch_fn=grain_ragged_batch)
        (grain_output,) = list(output_ds)
        self.assertAllClose(expected_output, grain_output)

        # Run with a batched dataset.
        ds = grain.MapDataset.source([_map_leaves(_to_grain_leaf, input_data)])
        (grain_output,) = list(ds.map(map_fn))
        assert_grain_safe_types(grain_output)
        self.assertAllClose(expected_output, grain_output)

    def run_preprocessor_test(
        self,
        cls,
        init_kwargs,
        input_data,
        expected_output=None,
        expected_detokenize_output=None,
        token_id_key="token_ids",
    ):
        """Run basic tests for a Model Preprocessor layer.

        Returns the output of calling the preprocessor directly on
        `input_data`, for any additional assertions a test wants to make.
        """
        direct_output = self.run_preprocessing_layer_test(
            cls,
            init_kwargs,
            input_data,
            expected_output=expected_output,
            expected_detokenize_output=expected_detokenize_output,
            return_output=True,
        )

        layer = cls(**self.init_kwargs)
        if isinstance(input_data, tuple):
            output = layer(*input_data)
        else:
            output = layer(input_data)
        output, _, _ = keras.utils.unpack_x_y_sample_weight(output)
        shape = ops.shape(output[token_id_key])
        self.assertEqual(shape[-1], layer.sequence_length)
        # Update the sequence length.
        layer.sequence_length = 17
        if isinstance(input_data, tuple):
            output = layer(*input_data)
        else:
            output = layer(input_data)
        output, _, _ = keras.utils.unpack_x_y_sample_weight(output)
        shape = ops.shape(output[token_id_key])
        self.assertEqual(shape[-1], 17)

        # Check the updated sequence length is respected inside Grain, and that
        # (x, y, sample_weight) outputs come back as Grain safe NumPy/Python
        # types after batching.
        if isinstance(input_data, tuple):

            def map_fn(x):
                return layer(*x)
        else:
            map_fn = layer
        ds = grain_source_from_tensor_slices(input_data).map(map_fn)
        (grain_output,) = list(ds.batch(len(ds), batch_fn=grain_ragged_batch))
        assert_grain_safe_types(grain_output)
        grain_output, _, _ = keras.utils.unpack_x_y_sample_weight(grain_output)
        self.assertEqual(np.shape(grain_output[token_id_key])[-1], 17)
        return direct_output

    def run_generate_postprocess_tf_test(
        self, preprocessor, input_data, expected_output
    ):
        """Check `generate_postprocess` eagerly, in `tf.function`/`tf.data`."""
        self.assertEqual(
            preprocessor.generate_postprocess(input_data), expected_output
        )
        if tf is None:
            return

        np_inputs = {k: convert_to_numpy(v) for k, v in input_data.items()}
        tf_inputs = {k: tf.constant(v) for k, v in np_inputs.items()}
        self.assertEqual(
            convert_to_comparible_type(
                preprocessor.generate_postprocess(tf_inputs)
            ),
            expected_output,
        )

        @tf.function
        def postprocess_fn(x):
            return preprocessor.generate_postprocess(x)

        self.assertEqual(
            convert_to_comparible_type(postprocess_fn(tf_inputs)),
            expected_output,
        )

        if isinstance(expected_output, str):
            ds = tf.data.Dataset.from_tensors(np_inputs).map(
                preprocessor.generate_postprocess
            )
        else:
            ds = (
                tf.data.Dataset.from_tensor_slices(np_inputs)
                .batch(len(expected_output))
                .map(preprocessor.generate_postprocess)
            )
        self.assertEqual(
            convert_to_comparible_type(next(iter(ds))), expected_output
        )

    def run_serialization_test(self, instance):
        """Check idempotency of serialize/deserialize.

        Not this is a much faster test than saving."""
        run_dir_test = (
            not keras.config.backend() == "tensorflow"
            or not isinstance(instance, Tokenizer)
        )
        # get_config roundtrip
        cls = instance.__class__
        cfg = instance.get_config()
        cfg_json = json.dumps(cfg, sort_keys=True, indent=4)
        ref_dir = dir(instance)[:]
        revived_instance = cls.from_config(cfg)
        revived_cfg = revived_instance.get_config()
        revived_cfg_json = json.dumps(revived_cfg, sort_keys=True, indent=4)
        self.assertEqual(cfg_json, revived_cfg_json)
        if run_dir_test:
            self.assertEqual(set(ref_dir), set(dir(revived_instance)))

        # serialization roundtrip
        serialized = keras.saving.serialize_keras_object(instance)
        serialized_json = json.dumps(serialized, sort_keys=True, indent=4)
        revived_instance = keras.saving.deserialize_keras_object(
            json.loads(serialized_json)
        )
        revived_cfg = revived_instance.get_config()
        revived_cfg_json = json.dumps(revived_cfg, sort_keys=True, indent=4)
        self.assertEqual(cfg_json, revived_cfg_json)
        if run_dir_test:
            new_dir = dir(revived_instance)[:]
            for lst in [ref_dir, new_dir]:
                if "__annotations__" in lst:
                    lst.remove("__annotations__")
            self.assertEqual(set(ref_dir), set(new_dir))

    def run_precision_test(self, cls, init_kwargs, input_data):
        # Never test mixed precision on torch CPU. Torch lacks support.
        if keras.config.backend() == "torch":
            import torch

            if not torch.cuda.is_available():
                return

        for policy in ["mixed_float16", "mixed_bfloat16", "bfloat16"]:
            policy = keras.mixed_precision.Policy(policy)
            # Ensure the correct `dtype` is set for sublayers or submodels in
            # `init_kwargs`.
            original_init_kwargs = init_kwargs.copy()
            for k, v in init_kwargs.items():
                if isinstance(v, keras.Layer):
                    config = v.get_config()
                    config["dtype"] = policy
                    init_kwargs[k] = v.__class__.from_config(config)
            layer = cls(**{**init_kwargs, "dtype": policy})
            if isinstance(layer, keras.Model):
                output_data = layer(input_data)
                output_spec = layer.compute_output_spec(input_data)
            elif isinstance(input_data, dict):
                if isinstance(layer, FeaturePyramid):
                    output_data = layer(input_data)
                    output_spec = layer.compute_output_spec(input_data)
                else:
                    output_data = layer(**input_data)
                    output_spec = layer.compute_output_spec(**input_data)
            else:
                output_data = layer(input_data)
                output_spec = layer.compute_output_spec(input_data)
            for tensor in tree.flatten(output_data):
                if is_float_dtype(tensor.dtype):
                    self.assertDTypeEqual(tensor, policy.compute_dtype)
            for spec in tree.flatten(output_spec):
                if is_float_dtype(spec.dtype):
                    self.assertDTypeEqual(spec, policy.compute_dtype)
            for weight in layer.weights:
                if is_float_dtype(weight.dtype):
                    self.assertDTypeEqual(weight, policy.variable_dtype)
            for sublayer in layer._flatten_layers():
                if isinstance(sublayer, keras.layers.Softmax):
                    continue
                if isinstance(sublayer, keras.layers.InputLayer):
                    continue
                self.assertEqual(policy.compute_dtype, sublayer.compute_dtype)
                self.assertEqual(policy.variable_dtype, sublayer.variable_dtype)
            # Restore `init_kwargs`.
            init_kwargs = original_init_kwargs

    def run_quantization_test(self, instance, cls, init_kwargs, input_data):
        # TODO: revert the following if. This works around a torch
        # quantization failure in `MultiHeadAttention` with Keras 3.7.
        if keras.config.backend() == "torch":
            return

        def _get_supported_layers(mode):
            supported_layers = [keras.layers.Dense, keras.layers.EinsumDense]
            if mode == "int8":
                supported_layers.append(keras.layers.Embedding)
                supported_layers.append(ReversibleEmbedding)
            return supported_layers

        for mode in ["int8", "float8"]:
            # Manually configure DTypePolicyMap to avoid intensive computation
            # in `Model.quantize`.
            policy_map = keras.dtype_policies.DTypePolicyMap("float32")
            for layer in instance._flatten_layers():
                if type(layer) in _get_supported_layers(mode):
                    policy_map[layer.path] = keras.dtype_policies.get(
                        f"{mode}_from_float32"
                    )
            # Ensure the correct `dtype` is set for sublayers or submodels in
            # `init_kwargs`.
            original_init_kwargs = init_kwargs.copy()
            for k, v in init_kwargs.items():
                if isinstance(v, keras.Layer):
                    config = v.get_config()
                    config["dtype"] = policy_map
                    init_kwargs[k] = v.__class__.from_config(config)
            # Instantiate the layer.
            model = cls(**{**init_kwargs, "dtype": policy_map})
            # Call layer eagerly.
            if isinstance(model, keras.Model):
                _ = model(input_data)
            elif isinstance(input_data, dict):
                _ = model(**input_data)
            else:
                _ = model(input_data)
            # Verify sublayer's dtype policy.
            for sublayer in model._flatten_layers():
                if type(sublayer) in _get_supported_layers(mode):
                    self.assertEqual(mode, sublayer.quantization_mode)
            # `get_config` roundtrip.
            cfg = model.get_config()
            revived_model = cls.from_config(cfg)
            revived_cfg = revived_model.get_config()
            self.assertEqual(cfg, revived_cfg)
            # Check weights loading.
            weights = model.get_weights()
            revived_model.set_weights(weights)
            # Restore `init_kwargs`.
            init_kwargs = original_init_kwargs

    def run_model_saving_test(
        self,
        cls,
        init_kwargs,
        input_data,
        atol=0.000001,
        rtol=0.000001,
    ):
        """Save and load a model from disk and assert output is unchanged."""
        model = cls(**init_kwargs)
        model_output = model(input_data)
        path = os.path.join(self.get_temp_dir(), "model.keras")
        model.save(path, save_format="keras_v3")
        restored_model = keras.models.load_model(path)

        # Check we got the real object back.
        self.assertIsInstance(restored_model, cls)

        # Check that output matches.
        restored_output = restored_model(input_data)
        self.assertAllClose(model_output, restored_output, atol=atol, rtol=rtol)

    def _verify_litert_outputs(
        self,
        keras_output,
        litert_output,
        sig_outputs,
        expected_output_shape=None,
        verify_numerics=True,
        comparison_mode="strict",
        output_thresholds=None,
    ):
        """Verify LiteRT outputs against expected shape and Keras outputs.

        Args:
            keras_output: Keras model output (can be None if not verifying
                numerics)
            litert_output: LiteRT interpreter output
            sig_outputs: Output names from SignatureDef
            expected_output_shape: Expected output shape (optional)
            verify_numerics: Whether to verify numerical correctness
            comparison_mode: "strict" or "statistical"
            output_thresholds: Thresholds for statistical comparison
        """
        # Handle single output case: if Keras has single output but LiteRT
        # returns dict
        if (
            not isinstance(keras_output, dict)
            and isinstance(litert_output, dict)
            and len(litert_output) == 1
        ):
            litert_output = list(litert_output.values())[0]

        # Verify output shape if specified
        if expected_output_shape is not None:
            self.assertEqual(litert_output.shape, expected_output_shape)

        # Verify numerical correctness if requested
        if verify_numerics:
            self._verify_litert_numerics(
                keras_output,
                litert_output,
                sig_outputs,
                output_thresholds,
                comparison_mode,
            )

    def _verify_litert_numerics(
        self,
        keras_output,
        litert_output,
        sig_outputs,
        output_thresholds,
        comparison_mode,
    ):
        """Verify numerical accuracy between Keras and LiteRT outputs.

        This method compares outputs using the SignatureDef output names to
        match Keras outputs with LiteRT outputs properly.

        Args:
            keras_output: Keras model output (tensor or dict)
            litert_output: LiteRT interpreter output (tensor or dict)
            sig_outputs: List of output names from SignatureDef
            output_thresholds: Dict of thresholds for comparison
            comparison_mode: "strict" or "statistical"
        """
        if isinstance(keras_output, dict) and isinstance(litert_output, dict):
            # Both outputs are dicts - compare using SignatureDef output names
            for output_name in sig_outputs:
                if output_name not in keras_output:
                    self.fail(
                        f"SignatureDef output '{output_name}' not found in "
                        f"Keras outputs.\n"
                        f"Keras keys: {list(keras_output.keys())}"
                    )
                if output_name not in litert_output:
                    self.fail(
                        f"SignatureDef output '{output_name}' not found in "
                        f"LiteRT outputs.\n"
                        f"LiteRT keys: {list(litert_output.keys())}"
                    )

                keras_val_np = ops.convert_to_numpy(keras_output[output_name])
                litert_val = litert_output[output_name]
                output_threshold = output_thresholds.get(
                    output_name,
                    output_thresholds.get("*", {"max": 10.0, "mean": 0.1}),
                )
                self._compare_outputs(
                    keras_val_np,
                    litert_val,
                    comparison_mode,
                    output_name,
                    output_threshold["max"],
                    output_threshold["mean"],
                )
        elif not isinstance(keras_output, dict) and not isinstance(
            litert_output, dict
        ):
            # Both outputs are single tensors - direct comparison
            keras_output_np = ops.convert_to_numpy(keras_output)
            output_threshold = output_thresholds.get(
                "*", {"max": 1e-2, "mean": 1e-3}
            )
            self._compare_outputs(
                keras_output_np,
                litert_output,
                comparison_mode,
                key=None,
                max_threshold=output_threshold["max"],
                mean_threshold=output_threshold["mean"],
            )
        else:
            keras_type = type(keras_output).__name__
            litert_type = type(litert_output).__name__
            self.fail(
                f"Output structure mismatch: Keras returns "
                f"{keras_type}, LiteRT returns {litert_type}"
            )

    @staticmethod
    def _build_litert_torch_input_signature(input_data):
        """Build a concrete input signature for torch-backend LiteRT export.

        The torch export path does not support dynamic shapes, so it needs a
        fully specified `keras.InputSpec` tree derived from the sample data.
        """
        dtype_map = {
            "float64": "float32",
            "int64": "int32",
        }

        def _to_spec(x):
            x = ops.convert_to_numpy(x)
            dtype = keras.backend.standardize_dtype(x.dtype)
            dtype = dtype_map.get(dtype, dtype)
            return keras.InputSpec(shape=x.shape, dtype=dtype)

        return [tree.map_structure(_to_spec, input_data)]

    @staticmethod
    def _map_litert_torch_inputs(converted_input_data, sig_inputs):
        """Map dict inputs to their torch-export signature input names.

        Depending on the litert-torch version, a flattened dict input is
        named either with the original key suffixed (`args_0_<key>`) or
        purely positionally (`args_0`, `args_1`, ...). Prefer an exact key
        match; otherwise fall back to positional order (the model's input
        definition order, which the test ``input_data`` mirrors).
        """
        keys = list(converted_input_data.keys())
        stripped = {re.sub(r"^args_\d+_", "", n): n for n in sig_inputs}
        if all(key in stripped for key in keys):
            return {stripped[key]: converted_input_data[key] for key in keys}

        def _index(name):
            match = re.search(r"\d+", name)
            return int(match.group()) if match else 0

        ordered = sorted(sig_inputs, key=_index)
        return {
            ordered[i]: converted_input_data[key] for i, key in enumerate(keys)
        }

    def run_litert_export_test(
        self,
        cls=None,
        init_kwargs=None,
        input_data=None,
        expected_output_shape=None,
        model=None,
        verify_numerics=True,
        # No LiteRT output in model saving test; remove undefined return
        output_thresholds=None,
        **export_kwargs,
    ):
        """Export model to LiteRT format and verify outputs.

        Args:
            cls: Model class to test (optional if model is provided)
            init_kwargs: Initialization arguments for the model (optional
                if model is provided)
            input_data: Input data to test with (dict or tensor)
            expected_output_shape: Expected output shape from LiteRT inference
            model: Pre-created model instance (optional, if provided cls and
                init_kwargs are ignored)
            verify_numerics: Whether to verify numerical correctness
                between Keras and LiteRT outputs. Set to False for preset
                models with load_weights=False where outputs are random.
            comparison_mode: "strict" (default) or "statistical".
                - "strict": All elements must be within default tolerances
                    (1e-6)
                - "statistical": Check mean/max absolute differences against
                    provided thresholds
            output_thresholds: Dict mapping output names to threshold dicts
                with "max" and "mean" keys. Use "*" as wildcard for defaults.
                Example: {"output1": {"max": 1e-4, "mean": 1e-5},
                         "*": {"max": 1e-3, "mean": 1e-4}}
            **export_kwargs: Additional keyword arguments to pass to
                model.export().
        """
        # Extract comparison_mode from export_kwargs if provided
        comparison_mode = export_kwargs.pop("comparison_mode", "strict")
        backend = keras.backend.backend()

        # The rewritten LiteRT export path currently runs on the PyTorch
        # backend only.
        if backend != "torch":
            self.skipTest(
                "LiteRT export is supported on the PyTorch backend only."
            )

        # The torch export path is provided by the optional litert-torch
        # package.
        try:
            import litert_torch  # noqa: F401
        except (ImportError, ModuleNotFoundError):
            self.skipTest(
                "litert-torch is required for LiteRT export with the "
                "torch backend"
            )

        # Use the ai-edge-litert interpreter exclusively. The legacy
        # tf.lite.Interpreter is deprecated and removed in recent TensorFlow
        # releases, so we intentionally do not fall back to it.
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            self.skipTest(
                "LiteRT export tests require the 'ai-edge-litert' package."
            )

        if output_thresholds is None:
            output_thresholds = {"*": {"max": 10.0, "mean": 0.1}}

        if model is None:
            if cls is None or init_kwargs is None:
                raise ValueError(
                    "Either 'model' or 'cls' and 'init_kwargs' must be provided"
                )
            model = cls(**init_kwargs)
            _ = model(input_data)

        interpreter = None
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                export_path = os.path.join(temp_dir, "model.tflite")

                # The torch export path needs a concrete input signature, since
                # it does not support dynamic shapes.
                if "input_signature" not in export_kwargs:
                    export_kwargs["input_signature"] = (
                        self._build_litert_torch_input_signature(input_data)
                    )

                # Step 1: Export model and get Keras output
                model.export(export_path, format="litert", **export_kwargs)
                self.assertTrue(os.path.exists(export_path))
                self.assertGreater(os.path.getsize(export_path), 0)

                keras_output = model(input_data) if verify_numerics else None

                # Step 2: Load interpreter and verify SignatureDef
                interpreter = Interpreter(model_path=export_path)
                signature_defs = interpreter.get_signature_list()
                self.assertIn(
                    "serving_default",
                    signature_defs,
                    "Missing serving_default signature",
                )

                serving_sig = signature_defs["serving_default"]
                sig_inputs = serving_sig.get("inputs", [])
                sig_outputs = serving_sig.get("outputs", [])

                self.assertGreater(
                    len(sig_inputs),
                    0,
                    "Should have at least one input in SignatureDef",
                )
                self.assertGreater(
                    len(sig_outputs),
                    0,
                    "Should have at least one output in SignatureDef",
                )

                # Verify input signature
                if isinstance(input_data, dict):
                    # torch export renames inputs to `args_0_<key>`, so we
                    # only check the input count here.
                    self.assertEqual(
                        len(input_data),
                        len(sig_inputs),
                        f"Input count mismatch: model has "
                        f"{len(input_data)} inputs but SignatureDef has "
                        f"{len(sig_inputs)}: {sig_inputs}",
                    )
                else:
                    # For numpy arrays, just verify we have exactly one input
                    # (since we're passing a single tensor)
                    if len(sig_inputs) != 1:
                        self.fail(
                            "Expected 1 input for numpy array input_data, "
                            f"but SignatureDef has {len(sig_inputs)}: "
                            f"{sig_inputs}"
                        )

                # Verify output signature
                if verify_numerics and isinstance(keras_output, dict):
                    expected_outputs = set(keras_output.keys())
                    actual_outputs = set(sig_outputs)
                    if expected_outputs != actual_outputs:
                        self.fail(
                            f"Output name mismatch: Expected "
                            f"{sorted(expected_outputs)}, "
                            f"but SignatureDef has {sorted(actual_outputs)}"
                        )

                # Step 3: Run LiteRT inference
                os.remove(export_path)
                # Simple inference implementation
                runner = interpreter.get_signature_runner("serving_default")

                # Convert input data dtypes to match TFLite expectations
                dtype_map = {
                    "bool": "int32",
                    "float64": "float32",
                    "int64": "int32",
                }

                def convert_for_tflite(x):
                    """Convert tensor/array to TFLite-compatible dtypes."""
                    x = ops.convert_to_numpy(x)
                    dtype = keras.backend.standardize_dtype(x.dtype)
                    target = dtype_map.get(dtype)
                    if target is not None:
                        x = x.astype(target)
                    return x

                if isinstance(input_data, dict):
                    converted_input_data = tree.map_structure(
                        convert_for_tflite, input_data
                    )
                    # litert-torch renames dict inputs (positionally as
                    # `args_<n>` or as `args_<n>_<key>`); map them back and
                    # cast to the interpreter's expected dtype.
                    runner_kwargs = self._map_litert_torch_inputs(
                        converted_input_data, sig_inputs
                    )
                    expected_dtypes = {
                        d["name"]: d["dtype"]
                        for d in interpreter.get_input_details()
                    }
                    for sig_name, value in list(runner_kwargs.items()):
                        for dname, dtype in expected_dtypes.items():
                            if sig_name in dname and value.dtype != dtype:
                                runner_kwargs[sig_name] = value.astype(dtype)
                                break
                    litert_output = runner(**runner_kwargs)
                else:
                    # For single tensor inputs, get the input name
                    sig_inputs = serving_sig.get("inputs", [])
                    input_name = sig_inputs[
                        0
                    ]  # We verified len(sig_inputs) == 1 above
                    converted_input = convert_for_tflite(input_data)
                    litert_output = runner(**{input_name: converted_input})

                # Step 4: Verify outputs
                self._verify_litert_outputs(
                    keras_output,
                    litert_output,
                    sig_outputs,
                    expected_output_shape=expected_output_shape,
                    verify_numerics=verify_numerics,
                    comparison_mode=comparison_mode,
                    output_thresholds=output_thresholds,
                )
        finally:
            if interpreter is not None:
                del interpreter
            if model is not None and cls is not None:
                del model
            gc.collect()

    def _compare_outputs(
        self,
        keras_val,
        litert_val,
        comparison_mode,
        key=None,
        max_threshold=10.0,
        mean_threshold=0.1,
    ):
        """Compare Keras and LiteRT outputs using specified comparison mode.

        Args:
            keras_val: Keras model output (numpy array)
            litert_val: LiteRT model output (numpy array)
            comparison_mode: "strict" or "statistical"
            key: Output key name for error messages (optional)
            max_threshold: Maximum absolute difference threshold for statistical
                mode
            mean_threshold: Mean absolute difference threshold for statistical
                mode
        """
        key_msg = f" for output key '{key}'" if key else ""

        # Check if shapes are compatible for comparison
        self.assertEqual(
            keras_val.shape,
            litert_val.shape,
            f"Shape mismatch{key_msg}: Keras shape "
            f"{keras_val.shape}, LiteRT shape {litert_val.shape}. "
            "Numerical comparison cannot proceed due to incompatible shapes.",
        )

        if comparison_mode == "strict":
            # Original strict element-wise comparison with default tolerances
            self.assertAllClose(
                keras_val,
                litert_val,
                atol=1e-6,
                rtol=1e-6,
                msg=f"Mismatch{key_msg}",
            )
        elif comparison_mode == "statistical":
            # Statistical comparison

            # Calculate element-wise absolute differences
            abs_diff = np.abs(keras_val - litert_val)

            # Element-wise statistics
            mean_abs_diff = np.mean(abs_diff)
            max_abs_diff = np.max(abs_diff)

            # Assert reasonable bounds on statistical differences
            self.assertLessEqual(
                mean_abs_diff,
                mean_threshold,
                f"Mean absolute difference too high: {mean_abs_diff:.6e}"
                f"{key_msg} (threshold: {mean_threshold})",
            )
            self.assertLessEqual(
                max_abs_diff,
                max_threshold,
                f"Max absolute difference too high: {max_abs_diff:.6e}"
                f"{key_msg} (threshold: {max_threshold})",
            )
        else:
            raise ValueError(
                f"Unknown comparison_mode: {comparison_mode}. Must be "
                "'strict' or 'statistical'"
            )

    def run_backbone_test(
        self,
        cls,
        init_kwargs,
        input_data,
        expected_output_shape,
        variable_length_data=None,
        run_mixed_precision_check=True,
        run_quantization_check=True,
    ):
        """Run basic tests for a backbone, including compilation."""
        backbone = cls(**init_kwargs)
        # Check serialization (without a full save).
        self.run_serialization_test(backbone)

        # Call model eagerly.
        output = backbone(input_data)
        if isinstance(expected_output_shape, dict):
            for key in expected_output_shape:
                self.assertEqual(output[key].shape, expected_output_shape[key])
        else:
            self.assertEqual(output.shape, expected_output_shape)
        if backbone.token_embedding is not None:
            # Check we can embed tokens eagerly.
            output = backbone.token_embedding(ops.zeros((2, 3), dtype="int32"))

            # Check variable length sequences.
            if variable_length_data is None:
                # If no variable length data passed, assume the second axis of
                # all inputs is our sequence axis and create it ourselves.
                variable_length_data = [
                    tree.map_structure(
                        lambda x: x[:, :seq_length, ...], input_data
                    )
                    for seq_length in (2, 3, 4)
                ]
            for batch in variable_length_data:
                backbone(batch)

        # Check compiled predict function.
        backbone.predict(input_data)
        if tf is not None:
            # Convert to numpy first, torch GPU tensor -> tf.data will error.
            numpy_data = tree.map_structure(ops.convert_to_numpy, input_data)
            # Create a dataset.
            input_dataset = tf.data.Dataset.from_tensor_slices(
                numpy_data
            ).batch(2)
            backbone.predict(input_dataset)

        # Check name maps to classname.
        name = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", cls.__name__)
        name = re.sub("([a-z])([A-Z])", r"\1_\2", name).lower()
        self.assertRegex(backbone.name, name)

        # Check mixed precision.
        if run_mixed_precision_check:
            self.run_precision_test(cls, init_kwargs, input_data)

        # Check quantization.
        if run_quantization_check:
            self.run_quantization_test(backbone, cls, init_kwargs, input_data)

    def run_vision_backbone_test(
        self,
        cls,
        init_kwargs,
        input_data,
        expected_output_shape,
        spatial_output_keys=None,
        expected_pyramid_output_keys=None,
        expected_pyramid_image_sizes=None,
        variable_length_data=None,
        run_mixed_precision_check=True,
        run_quantization_check=True,
        run_data_format_check=True,
    ):
        """Run basic tests for a vision backbone, including compilation."""
        can_run_data_format_check = True
        if (
            keras.config.backend() == "tensorflow"
            and not tf.config.list_physical_devices("GPU")
        ):
            # Never test the "channels_first" format on tensorflow CPU.
            # Tensorflow lacks support for "channels_first" convolution.
            can_run_data_format_check = False

        ori_data_format = keras.config.image_data_format()
        keras.config.set_image_data_format("channels_last")
        self.run_backbone_test(
            cls=cls,
            init_kwargs=init_kwargs,
            input_data=input_data,
            expected_output_shape=expected_output_shape,
            variable_length_data=variable_length_data,
            run_mixed_precision_check=run_mixed_precision_check,
            run_quantization_check=run_quantization_check,
        )

        if expected_pyramid_output_keys:
            backbone = cls(**init_kwargs)
            model = keras.models.Model(
                backbone.inputs, backbone.pyramid_outputs
            )
            output_data = model(input_data)

            self.assertIsInstance(output_data, dict)
            self.assertEqual(
                sorted(output_data.keys()),
                sorted(backbone.pyramid_outputs.keys()),
            )
            self.assertEqual(
                sorted(output_data.keys()), sorted(expected_pyramid_output_keys)
            )
            # check height and width of each level.
            for i, (k, v) in enumerate(output_data.items()):
                self.assertEqual(
                    tuple(v.shape[1:3]), expected_pyramid_image_sizes[i]
                )

        # Check data_format. We assume that `input_data` is in "channels_last"
        # format.
        if run_data_format_check and can_run_data_format_check:
            keras.config.set_image_data_format("channels_first")
            input_data_shape = ops.shape(input_data)
            if len(input_data_shape) == 3:
                input_data = ops.transpose(input_data, axes=(2, 0, 1))
            elif len(input_data_shape) == 4:
                input_data = ops.transpose(input_data, axes=(0, 3, 1, 2))
            if isinstance(expected_output_shape, dict):
                # Handle dictionary of shapes.
                transposed_shapes = {}
                for key, shape in expected_output_shape.items():
                    if spatial_output_keys and key not in spatial_output_keys:
                        transposed_shapes[key] = shape
                        continue
                    if len(shape) == 3:
                        transposed_shapes[key] = (shape[0], shape[2], shape[1])
                    elif len(shape) == 4:
                        transposed_shapes[key] = (
                            shape[0],
                            shape[3],
                            shape[1],
                            shape[2],
                        )
                    else:
                        transposed_shapes[key] = shape
                expected_output_shape = transposed_shapes
            elif len(expected_output_shape) == 3:
                x = expected_output_shape
                expected_output_shape = (x[0], x[2], x[1])
            elif len(expected_output_shape) == 4:
                x = expected_output_shape
                expected_output_shape = (x[0], x[3], x[1], x[2])
            original_init_kwargs = init_kwargs.copy()
            init_kwargs = original_init_kwargs.copy()
            # Handle nested `keras.Model` instances passed within `init_kwargs`.
            for k, v in init_kwargs.items():
                if isinstance(v, keras.Model) and hasattr(v, "data_format"):
                    config = v.get_config()
                    config["data_format"] = "channels_first"
                    if (
                        "image_shape" in config
                        and config["image_shape"] is not None
                        and len(config["image_shape"]) == 3
                    ):
                        config["image_shape"] = tuple(
                            reversed(config["image_shape"])
                        )
                    init_kwargs[k] = v.__class__.from_config(config)
            if "image_shape" in init_kwargs:
                init_kwargs = init_kwargs.copy()
                init_kwargs["image_shape"] = tuple(
                    reversed(init_kwargs["image_shape"])
                )
            self.run_backbone_test(
                cls=cls,
                init_kwargs=init_kwargs,
                input_data=input_data,
                expected_output_shape=expected_output_shape,
                variable_length_data=variable_length_data,
                run_mixed_precision_check=run_mixed_precision_check,
                run_quantization_check=run_quantization_check,
            )

        # Restore the original `image_data_format`.
        keras.config.set_image_data_format(ori_data_format)

    def run_task_test(
        self,
        cls,
        init_kwargs,
        train_data,
        expected_output_shape=None,
        batch_size=2,
        compile_kwargs=None,
        atol=1e-6,
        rtol=1e-6,
    ):
        """Run basic tests for a backbone, including compilation."""
        task = cls(**init_kwargs)
        if compile_kwargs:
            task.compile(**compile_kwargs)
        # Check serialization (without a full save).
        self.run_serialization_test(task)
        preprocessor = task.preprocessor
        x, y, sw = keras.utils.unpack_x_y_sample_weight(train_data)
        # `tf.data` coverage is additive; the direct calls below run either way.
        ds = None
        if tf is not None:
            # `tf.data` cannot consume tensors that live on an accelerator, so
            # move them back to the host first.
            host_data = _map_leaves(_to_host_leaf, train_data)
            ds = tf.data.Dataset.from_tensor_slices(host_data).batch(batch_size)

        # Test: the tree struct output by the
        # preprocessor must match what model expects.
        preprocessed_data = preprocessor(*train_data)[0]
        tree.assert_same_structure(
            preprocessed_data,
            task._inputs_struct,
            check_types=False,
        )

        # Test predict.
        output = task.predict(x)
        if expected_output_shape is not None:
            output_shape = tree.map_structure(lambda x: x.shape, output)
            self.assertAllClose(output_shape, expected_output_shape)
        if ds is not None:
            # With a dataset.
            output_ds = task.predict(ds)
            self.assertAllClose(output, output_ds, atol=atol, rtol=rtol)
            # With split preprocessing.
            task.preprocessor = None
            output_split = task.predict(ds.map(preprocessor))
            task.preprocessor = preprocessor
            self.assertAllClose(output, output_split, atol=atol, rtol=rtol)

        # Test fit.
        task.fit(x, y, sample_weight=sw)
        if ds is not None:
            # With a dataset.
            task.fit(ds)
            # With split preprocessing.
            task.preprocessor = None
            task.fit(ds.map(preprocessor))
            task.preprocessor = preprocessor
        # Turn off default compilation, should error during `fit()`.
        task = cls(**init_kwargs, compile=False)
        with self.assertRaisesRegex(ValueError, "You must call `compile"):
            task.fit(x, y, sample_weight=sw)

    def run_generate_test(self, cls, init_kwargs, prompt):
        """Check that generation preserves text and preprocessed prompts.

        `prompt` is a string or a dict with scalar strings and optional
        batched arrays. For seq2seq tasks, check the decoder prompt.
        """
        task = cls(**init_kwargs)
        output = task.generate(prompt)
        if isinstance(prompt, dict):
            prompt_text = prompt.get("decoder_text", prompt.get("text"))
            batched_prompt = {
                key: [value] if isinstance(value, str) else value
                for key, value in prompt.items()
            }
        else:
            prompt_text = prompt
            batched_prompt = [prompt]
        for text in output if isinstance(output, list) else [output]:
            self.assertIn(prompt_text, text)

        prompt_ids = task.preprocessor.generate_preprocess(batched_prompt)
        prefix = "decoder_" if "decoder_token_ids" in prompt_ids else ""
        ids_key = prefix + "token_ids"
        mask_key = prefix + "padding_mask"
        prompt_lengths = ops.convert_to_numpy(
            ops.sum(ops.cast(prompt_ids[mask_key], "int32"), axis=-1)
        )
        task.preprocessor = None
        outputs = task.generate(prompt_ids, stop_token_ids=None)
        for i, length in enumerate(prompt_lengths):
            self.assertGreater(length, 0)
            self.assertAllEqual(
                outputs[ids_key][i, :length], prompt_ids[ids_key][i, :length]
            )
            self.assertAllEqual(
                outputs[mask_key][i, :length], prompt_ids[mask_key][i, :length]
            )

    def assert_generate_does_not_mutate_inputs(
        self, task, inputs, **generate_kwargs
    ):
        """Assert `task.generate(inputs)` leaves a caller-owned dict intact."""
        original = dict(inputs)
        list_snapshots = {
            key: list(value)
            for key, value in inputs.items()
            if isinstance(value, list)
        }
        output = task.generate(inputs, **generate_kwargs)
        self.assertEqual(set(inputs.keys()), set(original.keys()))
        for key, value in original.items():
            self.assertIs(inputs[key], value)
            if key in list_snapshots:
                self.assertEqual(len(inputs[key]), len(list_snapshots[key]))
                for current_item, orig_item in zip(
                    inputs[key], list_snapshots[key]
                ):
                    self.assertIs(current_item, orig_item)
        return output

    def run_generate_compilation_test(self, cls, init_kwargs, prompt):
        """Check the generate function is reused until `compile` is called.

        `prompt` is any input the task's `generate` accepts.
        """
        task = cls(**init_kwargs)
        task.generate(prompt)
        first_fn = task.generate_function
        self.assertIsNotNone(first_fn)
        # Assert we do not recompile with successive calls.
        task.generate(prompt)
        second_fn = task.generate_function
        self.assertEqual(first_fn, second_fn)
        # Assert we do recompile after compile is called.
        task.compile(sampler="greedy")
        self.assertIsNone(task.generate_function)

    def run_early_stopping_test(
        self, cls, init_kwargs, prompt, stop_token_ids="auto"
    ):
        """Check generation stops once every sequence has hit a stop token.

        `prompt` is a string, a list of strings, or a dict of batched
        inputs. Seq2seq tasks are checked on their decoder outputs.
        `stop_token_ids="auto"` resolves to the tokenizer's `end_token_id`.
        The first stop token is forced into the logits.
        """
        task = cls(**init_kwargs)
        preprocessor = task.preprocessor
        if stop_token_ids == "auto":
            stop_token_ids = (preprocessor.tokenizer.end_token_id,)
        # Always favor a stop token, so each sequence stops at its first
        # generated position.
        forced_id = stop_token_ids[0]
        cache_method = (
            "call_decoder_with_cache"
            if hasattr(task, "call_decoder_with_cache")
            else "call_with_cache"
        )
        call_with_cache = getattr(task, cache_method)

        def wrapper(*args, **kwargs):
            """Modify output logits to always favor `forced_id`"""
            logits, *rest = call_with_cache(*args, **kwargs)
            update = ops.ones_like(logits[..., :1]) * 1.0e9
            logits = ops.slice_update(logits, (0, 0, forced_id), update)
            return logits, *rest

        if isinstance(prompt, str):
            prompt = [prompt]
        prompt_ids = preprocessor.generate_preprocess(prompt)
        prefix = "decoder_" if "decoder_token_ids" in prompt_ids else ""
        ids_key = prefix + "token_ids"
        mask_key = prefix + "padding_mask"
        token_ids = ops.convert_to_numpy(prompt_ids[ids_key])
        prompt_lengths = ops.convert_to_numpy(
            ops.sum(ops.cast(prompt_ids[mask_key], "int32"), -1)
        )
        longest_prompt = int(prompt_lengths.max())
        # The tail past the longest prompt's stop token must exist, and must
        # not already hold the forced token as padding.
        self.assertLess(longest_prompt + 1, token_ids.shape[1])
        self.assertNotEqual(forced_id, token_ids[0, -1])

        task.preprocessor = None
        with patch.object(task, cache_method, wraps=wrapper):
            outputs = task.generate(prompt_ids, stop_token_ids=stop_token_ids)
        output_ids = ops.convert_to_numpy(outputs[ids_key])
        output_mask = ops.convert_to_numpy(outputs[mask_key])
        # Each row emits the forced token right after its prompt and masks
        # everything past it.
        for i, n in enumerate(prompt_lengths):
            self.assertEqual(output_ids[i, n], forced_id)
            self.assertFalse(output_mask[i, n + 1 :].any())
        # The padding mask is rebuilt from the stop tokens after sampling, so
        # the row checks alone also pass when the sampler runs to the end.
        # Nothing may be sampled past the longest prompt's stop token.
        self.assertNotIn(forced_id, output_ids[:, longest_prompt + 1 :])

    def run_preset_test(
        self,
        cls,
        preset,
        input_data,
        init_kwargs={},
        expected_output=None,
        expected_output_shape=None,
        expected_partial_output=None,
        expected_labels=None,
    ):
        """Run instantiation and a forward pass for a preset."""
        with self.assertRaises(Exception):
            cls.from_preset("clowntown", **init_kwargs)

        instance = cls.from_preset(preset, **init_kwargs)

        if isinstance(input_data, tuple):
            # Mimic tf.data unpacking behavior for preprocessing layers.
            output = instance(*input_data)
        else:
            output = instance(input_data)

        if isinstance(instance, keras.Model):
            instance = cls.from_preset(
                preset, load_weights=False, **init_kwargs
            )
            instance(input_data)

        if expected_output is not None:
            self.assertAllClose(output, expected_output)

        if expected_output_shape is not None:
            output_shape = tree.map_structure(lambda x: x.shape, output)
            self.assertAllClose(output_shape, expected_output_shape)

        if expected_partial_output is not None:
            # Allow passing a partial output snippet of the last dimension.
            # We want check stability, but the full output would be too long.
            def compare(actual, expected):
                expected = ops.convert_to_numpy(expected)
                self.assertEqual(len(expected.shape), 1)
                actual = ops.reshape(actual, (-1,))[: expected.shape[0]]
                self.assertAllClose(actual, expected, atol=0.01, rtol=0.01)

            tree.map_structure(compare, output, expected_partial_output)

        if expected_labels is not None:
            output = ops.argmax(output, axis=-1)
            self.assertAllEqual(output, expected_labels)

    def run_reference_parity_test(
        self,
        model_type,
        reference_class,
        config,
        backbone_cls,
        task_cls=None,
    ):
        """Check a transformers converter against the transformers model.

        A tiny `reference_class` model is built from `config`, its weights
        are redrawn ("revealing"), and the checkpoint written by
        `save_pretrained` is loaded with `from_preset` on the CPU. The test
        checks that:

        - `from_preset` succeeds and returns `backbone_cls` (and `task_cls`,
          if given);
        - every output (hidden states, pooled output, and the
          logits of `task_cls`) differs from transformers by at most
          `reference_parity.PARITY_THRESHOLD` times the root mean square of
          the transformers output, at every valid position.

        A negative control checks the test itself. This helper supports text
        models with `token_ids`, `padding_mask`, and optional
        `segment_ids`. The backbone must expose `token_embedding`. The
        load, forward pass, and negative control run on the CPU. Rolling
        the token embedding rows must change every compared output.

        Args:
            model_type: string. The `model_type` keras-hub dispatches on.
            reference_class: string. The transformers class to save, e.g.
                `"GPT2LMHeadModel"`.
            config: dict. Small values for fields of the reference config.
            backbone_cls: `type[Backbone]`. The keras-hub backbone class the
                load must return.
            task_cls: Optional `type[Task]`. The keras-hub task class to load
                through, whose logits are then compared too.
        """
        if keras.config.backend() == "openvino":
            self.skipTest("Reference parity tests do not run on OpenVINO.")
        from keras_hub.src.tests import reference_parity

        header = (
            f"Reference parity of model_type `{model_type}` "
            f"({reference_class} against "
            f"{(task_cls or backbone_cls).__name__}):"
        )

        with tempfile.TemporaryDirectory() as directory:
            problems, comparisons, notes = reference_parity.run_checks(
                model_type,
                reference_class,
                config,
                backbone_cls,
                task_cls,
                directory,
            )
        failures = reference_parity.judge_checks(comparisons)
        measured = []
        if notes:
            measured = ["Measured:"] + [f"  {note}" for note in notes]
        if problems or failures:
            lines = [header] + problems + failures
            self.fail("\n".join(lines + measured))

    def get_test_data_dir(self):
        return str(pathlib.Path(__file__).parent / "test_data")

    def load_test_image(self, target_size=None):
        # From https://commons.wikimedia.org/wiki/File:California_quail.jpg
        path = os.path.join(self.get_test_data_dir(), "test_image.jpg")
        img = keras.utils.load_img(
            path, target_size=target_size, keep_aspect_ratio=True
        )
        return np.array(img)
