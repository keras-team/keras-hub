import contextlib
import copy
from unittest import mock

import grain
import keras
import numpy as np
from keras import ops

from keras_hub.src.tests.test_case import assert_grain_safe_types
from keras_hub.src.utils.tensor_utils import no_convert_scope
from keras_hub.src.utils.tensor_utils import tf

# Routing tests generate images at the converter's native `image_size` so
# resize is identity; backend vs TF resize kernels differ by up to ~0.2 on
# torch, so resizing would measure kernel drift rather than routing parity.
_IMAGE_ROUTING_ATOL = 1e-5


def make_non_uniform_images(batch_size, height=64, width=64):
    """Build deterministic non-uniform float32 images in `[0, 255]`."""
    rng = np.random.default_rng(0)
    return rng.integers(
        0, 256, size=(batch_size, height, width, 3), dtype="uint8"
    ).astype("float32")


def _is_string_payload(value):
    return (
        isinstance(value, (bytes, str))
        or (isinstance(value, np.ndarray) and value.dtype.kind in "SUO")
        or (
            isinstance(value, (list, tuple))
            and any(_is_string_payload(s) for s in value)
        )
        or (
            tf is not None
            and isinstance(value, (tf.Tensor, tf.RaggedTensor))
            and value.dtype == tf.string
        )
    )


def capture_tokenizer_prompts(test_case, preprocessor, calls, **call_kwargs):
    """Call `preprocessor` eagerly with a non-forwarding `tokenizer.call` spy.

    Forbid TF string processing and check prompts and images for mutation.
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
            for module, name in (
                (tf, "constant"),
                (tf, "convert_to_tensor"),
                (tf.ragged, "constant"),
            ):
                stack.enter_context(
                    mock.patch.object(
                        module, name, watch(getattr(module, name))
                    )
                )
            for name in ("lower", "regex_replace", "strip"):
                stack.enter_context(
                    mock.patch.object(
                        tf.strings, name, side_effect=AssertionError(name)
                    )
                )
        last_output = None
        for raw in calls:
            snapshot = keras.tree.map_structure(
                lambda v: (
                    ops.convert_to_numpy(v).copy()
                    if ops.is_tensor(v)
                    else copy.deepcopy(v)
                ),
                raw,
            )
            last_output = preprocessor(raw, **call_kwargs)
            test_case.assertEqual(tuple(raw), tuple(snapshot))
            keras.tree.assert_same_structure(raw, snapshot)
            test_case.assertAllEqual(raw, snapshot)
    test_case.assertEqual(tf_string_calls, [])
    return seen, last_output


def assert_prompt_and_numeric_inputs(
    test_case, cls, init_kwargs, prompts, disabled
):
    """Check prompt containers and numeric outputs (None/no-op converter)."""
    shape = (len(prompts), 32, 32, 3)
    images = np.arange(np.prod(shape), dtype="float32").reshape(shape)
    layer = cls(**dict(init_kwargs, image_converter=None))
    first, second = prompts
    layer_expected = layer({"prompts": list(prompts), "images": None})
    disabled_expected = disabled({"prompts": list(prompts), "images": None})
    test_case.assertAllEqual(
        layer({"prompts": [np.array(first), second], "images": None}),
        layer_expected,
    )
    for batch in (
        [np.array(first), second],
        tuple(p.encode("utf-8") for p in prompts),
        np.array(prompts),
    ):
        test_case.assertAllEqual(
            disabled({"prompts": batch, "images": None}), disabled_expected
        )
    test_case.assertAllEqual(
        disabled({"prompts": np.array(first), "images": None}),
        disabled({"prompts": first, "images": None}),
    )
    with test_case.assertRaises(ValueError):
        disabled({"prompts": np.array([], dtype=str), "images": None})
    # Keras rejects nested call() args mixing tensors and non-tensors on the
    # TensorFlow backend; tensor_utils_test covers that tuple at helper level.
    if tf is not None and keras.config.backend() != "tensorflow":
        test_case.assertAllEqual(
            layer(
                {
                    "prompts": (tf.constant(first), second.encode("utf-8")),
                    "images": None,
                }
            ),
            layer_expected,
        )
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
    for value in (list_out["images"], y_out, sw_out):
        test_case.assertTrue(ops.is_tensor(value))

    dataset = grain.MapDataset.source([0]).map(
        lambda _: layer(
            {"prompts": prompts, "images": images},
            y=ops.array(y_vals),
            sample_weight=sw_vals,
        )
    )
    ((features, y, sw),) = list(dataset)
    assert_grain_safe_types((features, y, sw))
    for value in (*features.values(), y, sw):
        test_case.assertIsInstance(value, np.ndarray)
    test_case.assertAllEqual(y, y_vals)
    test_case.assertAllEqual(sw, sw_vals)

    noop_cls = type(init_kwargs["image_converter"])
    noop = cls(**dict(init_kwargs, image_converter=noop_cls()))
    int_img = noop({"prompts": prompts[0], "images": [[[1, 2, 3]]]})["images"]
    test_case.assertDTypeEqual(int_img, "int32")
    if tf is not None:
        tf_img = noop(
            {"prompts": tf.constant(prompts[0]), "images": tf.ones((2, 2, 3))}
        )["images"]
        test_case.assertTrue(ops.is_tensor(tf_img))
        test_case.assertAllEqual(tf_img, np.ones((2, 2, 3), dtype="float32"))
        if keras.config.backend() != "tensorflow":
            test_case.assertNotIsInstance(tf_img, tf.Tensor)


def assert_empty_prompts_rejected(test_case, preprocessor):
    """Assert empty prompts raise ValueError inside and outside scope."""
    cases = [
        [],
        np.array([], dtype=str),
        np.zeros((0, 2), "int32"),
        ops.zeros((0,), "int32"),
    ]
    if tf is not None:
        cases.extend(
            [
                tf.constant([], tf.int32),
                tf.constant([], tf.string),
                tf.ragged.constant([], tf.string, ragged_rank=1),
                tf.ragged.constant([[], []], tf.string),
            ]
        )
    for prompts in cases:
        raw = {"prompts": prompts, "images": None}
        with test_case.assertRaises(ValueError):
            preprocessor(raw)
        with no_convert_scope(), test_case.assertRaises(ValueError):
            preprocessor(raw)


def assert_invalid_bytes(test_case, layer):
    with test_case.assertRaises(UnicodeDecodeError):
        layer({"prompts": b"A\xffB", "images": None})


def assert_forced_tokenizer_bytes(test_case, layer, expected_ids, valid_length):
    """A forced tokenizer needs the original bytes only on decode failure."""
    with mock.patch.object(layer, "_call_tf", wraps=layer._call_tf) as call_tf:
        layer({"prompts": b"AIRPLANE", "images": None})
        call_tf.assert_not_called()
        result = layer({"prompts": b"A\xffB", "images": None})
        call_tf.assert_called_once()
    test_case.assertAllEqual(result["token_ids"], expected_ids)
    length = valid_length + 1
    short = layer(
        {"prompts": b"A\xffB", "images": None}, sequence_length=length
    )
    test_case.assertAllEqual(short["token_ids"], expected_ids[:length])
    test_case.assertAllEqual(
        result["padding_mask"], np.arange(len(expected_ids)) < valid_length
    )


def assert_none_images_converter_call(test_case, cls, init_kwargs, prompt):
    """Assert `images=None` skips `image_converter` and yields `None`."""
    seen = []

    def record(image):
        seen.append(image)
        return image

    layers = [cls(**dict(init_kwargs, image_converter=record))]
    if tf is not None:
        layers.append(
            cls(
                **dict(init_kwargs, image_converter=record),
                _allow_python_workflow=False,
            )
        )
    for layer in layers:
        seen.clear()
        out = layer({"prompts": prompt, "images": None})
        test_case.assertIn("images", out)
        test_case.assertIsNone(out["images"])
        test_case.assertEqual(seen, [])


def assert_tf_workflow_routing(
    test_case, cls, init_kwargs, prompts, disable_norm_kwargs=None
):
    """Assert `tf.function`, `tf.data.map`, and forced TF never hit Python."""
    if tf is None:
        return
    eager = cls(**init_kwargs)
    converter = getattr(eager, "image_converter", None)
    height, width = getattr(converter, "image_size", None) or (64, 64)
    input_data = {
        "prompts": prompts,
        "images": make_non_uniform_images(len(prompts), height, width),
    }
    with mock.patch.object(eager, "_call_tf", side_effect=AssertionError):
        expected = eager(input_data)

    batch_size = len(prompts)
    tensors = {k: tf.convert_to_tensor(v) for k, v in input_data.items()}
    ds = tf.data.Dataset.from_tensor_slices(tensors).batch(batch_size)
    for route in ("traced", "mapped", "forced"):
        layer = cls(**init_kwargs, _allow_python_workflow=route != "forced")
        with mock.patch.object(
            layer, "_call_python", side_effect=AssertionError
        ):
            if route == "traced":
                actual = tf.function(layer)(tensors)
            elif route == "mapped":
                (actual,) = list(ds.map(layer))
            else:
                actual = layer(input_data)
        test_case.assertEqual(actual.keys(), expected.keys(), msg=route)
        test_case.assertAllEqual(
            actual["token_ids"], expected["token_ids"], msg=route
        )
        test_case.assertAllEqual(
            actual["padding_mask"], expected["padding_mask"], msg=route
        )
        test_case.assertAllClose(
            actual["images"],
            expected["images"],
            atol=_IMAGE_ROUTING_ATOL,
            rtol=_IMAGE_ROUTING_ATOL,
            msg=route,
        )
    if disable_norm_kwargs:
        tuple_in = {"prompts": tuple(prompts), "images": None}
        eager_plain = cls(**init_kwargs, **disable_norm_kwargs)
        forced_plain = cls(
            **init_kwargs,
            **disable_norm_kwargs,
            _allow_python_workflow=False,
        )
        with mock.patch.object(
            forced_plain, "_call_python", side_effect=AssertionError
        ):
            forced_out = forced_plain(tuple_in)
        test_case.assertAllEqual(forced_out, eager_plain(tuple_in))
