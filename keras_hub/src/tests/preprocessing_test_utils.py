import contextlib
import copy
from unittest import mock

import keras
import numpy as np
from keras import ops

from keras_hub.src.utils.tensor_utils import tf


def _is_string_payload(value):
    return (
        isinstance(value, (bytes, str))
        or (isinstance(value, np.ndarray) and value.dtype.kind in "SUO")
        or (
            isinstance(value, (list, tuple))
            and any(isinstance(s, (str, bytes)) for s in value)
        )
    )


def capture_tokenizer_prompts(test_case, preprocessor, calls, **call_kwargs):
    """Call `preprocessor` eagerly with a non-forwarding `tokenizer.call` spy.

    Forbids `_call_tf` and TF string conversions, and snapshots each input's
    keys and `prompts` before calling to assert no in-place mutation.
    """
    seen = []
    tf_string_calls = []

    def spy(inputs, *args, **kwargs):
        seen.append(inputs)
        return [[4]]

    def watch(fn):
        def observe(value, *args, **kwargs):
            if _is_string_payload(value):
                tf_string_calls.append(fn.__name__)
            return fn(value, *args, **kwargs)

        return observe

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(
                preprocessor, "_call_tf", side_effect=AssertionError("TF path")
            )
        )
        stack.enter_context(
            mock.patch.object(preprocessor.tokenizer, "call", side_effect=spy)
        )
        if tf is not None:
            stack.enter_context(
                mock.patch.object(tf, "constant", watch(tf.constant))
            )
            stack.enter_context(
                mock.patch.object(
                    tf, "convert_to_tensor", watch(tf.convert_to_tensor)
                )
            )
            stack.enter_context(
                mock.patch.object(
                    tf.strings, "lower", side_effect=AssertionError("tf.lower")
                )
            )
        last_output = None
        for raw in calls:
            keys_snap = tuple(raw.keys())
            prompts_snap = copy.deepcopy(raw["prompts"])
            last_output = preprocessor(raw, **call_kwargs)
            test_case.assertEqual(tuple(raw.keys()), keys_snap)
            test_case.assertEqual(raw["prompts"], prompts_snap)
    test_case.assertEqual(tf_string_calls, [])
    return seen, last_output


def assert_enabled_tuple_and_installed_tensors(
    test_case, cls, init_kwargs, prompts, images
):
    """Check tuple/list parity and tensor output without an image converter."""
    kw = dict(init_kwargs, image_converter=None)
    layer = cls(**kw)
    y_vals = [1 + 2 * i for i in range(len(prompts))]
    sw_vals = [0.25 + 2.25 * i for i in range(len(prompts))]
    list_out, y_out, sw_out = layer(
        {"prompts": list(prompts), "images": images},
        y=y_vals,
        sample_weight=sw_vals,
    )
    tuple_out = layer({"prompts": tuple(prompts), "images": images})
    test_case.assertAllEqual(list_out["token_ids"], tuple_out["token_ids"])
    test_case.assertAllEqual(
        list_out["padding_mask"], tuple_out["padding_mask"]
    )
    test_case.assertAllEqual(list_out["images"], images)
    test_case.assertAllEqual(y_out, y_vals)
    test_case.assertAllEqual(sw_out, sw_vals)
    if tf is not None:
        test_case.assertTrue(ops.is_tensor(list_out["images"]))
        test_case.assertTrue(ops.is_tensor(y_out))
        test_case.assertTrue(ops.is_tensor(sw_out))
        noop_cls = type(init_kwargs["image_converter"])
        noop = cls(**dict(init_kwargs, image_converter=noop_cls()))
        int_img = noop({"prompts": prompts[0], "images": [[[1, 2, 3]]]})[
            "images"
        ]
        test_case.assertEqual(
            keras.backend.standardize_dtype(int_img.dtype), "int32"
        )
        tf_img = noop(
            {"prompts": tf.constant(prompts[0]), "images": tf.ones((2, 2, 3))}
        )["images"]
        test_case.assertTrue(ops.is_tensor(tf_img))
        test_case.assertAllEqual(tf_img, np.ones((2, 2, 3), dtype="float32"))
        if keras.config.backend() != "tensorflow":
            test_case.assertNotIsInstance(tf_img, tf.Tensor)


def assert_empty_integer_prompts(test_case, preprocessor, expected_ids):
    """Assert TF-installed `int32` empty prompts reject on TF only."""
    for empty in (
        np.array([], dtype="int32"),
        tf.constant([], dtype=tf.int32),
    ):
        if keras.config.backend() == "tensorflow":
            with test_case.assertRaises(ValueError):
                preprocessor({"prompts": empty, "images": None})
        else:
            test_case.assertAllEqual(
                preprocessor({"prompts": empty, "images": None})["token_ids"],
                expected_ids,
            )


def assert_tf_workflow_routing(test_case, cls, init_kwargs, input_data):
    """Assert `tf.function`, `tf.data.map`, and forced TF never hit Python."""
    if tf is None:
        return
    forbid = mock.patch.object
    expected = cls(**init_kwargs)(input_data)

    traced_layer = cls(**init_kwargs)
    with forbid(
        traced_layer, "_call_python", side_effect=AssertionError("Python path")
    ):
        traced_out = tf.function(traced_layer)(
            {k: tf.convert_to_tensor(v) for k, v in input_data.items()}
        )
    test_case.assertAllEqual(traced_out["token_ids"], expected["token_ids"])
    test_case.assertAllEqual(
        traced_out["padding_mask"], expected["padding_mask"]
    )

    ds_layer = cls(**init_kwargs)
    with forbid(
        ds_layer, "_call_python", side_effect=AssertionError("Python path")
    ):
        ds = tf.data.Dataset.from_tensor_slices(input_data).batch(1)
        (ds_out,) = list(ds.map(ds_layer))
    test_case.assertAllEqual(ds_out["token_ids"], expected["token_ids"])
    test_case.assertAllEqual(ds_out["padding_mask"], expected["padding_mask"])

    forced_layer = cls(**init_kwargs, _allow_python_workflow=False)
    with forbid(
        forced_layer, "_call_python", side_effect=AssertionError("Python path")
    ):
        forced_out = forced_layer(input_data)
    test_case.assertAllEqual(forced_out["token_ids"], expected["token_ids"])
    test_case.assertAllEqual(
        forced_out["padding_mask"], expected["padding_mask"]
    )
