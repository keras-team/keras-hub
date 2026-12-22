from unittest import mock

import grain
import keras
import numpy as np
from keras import ops

from keras_hub.src.tests.test_case import assert_grain_safe_types
from keras_hub.src.utils.tensor_utils import no_convert_scope
from keras_hub.src.utils.tensor_utils import tf

_IMAGE_ROUTING_ATOL = 1e-5


def make_non_uniform_images(batch_size, height=64, width=64):
    """Build deterministic non-uniform float32 images in `[0, 255]`."""
    rng = np.random.default_rng(0)
    return rng.integers(
        0, 256, size=(batch_size, height, width, 3), dtype="uint8"
    ).astype("float32")


def capture_tokenizer_prompts(preprocessor, calls, **call_kwargs):
    """Call `preprocessor` eagerly and record inputs passed to `tokenizer`."""
    seen = []

    def spy(inputs, *args, **kwargs):
        seen.append(inputs)
        return [[4]]

    last_output = None
    with mock.patch.object(preprocessor.tokenizer, "call", side_effect=spy):
        for raw in calls:
            last_output = preprocessor(raw, **call_kwargs)
    return seen, last_output


def assert_prompt_and_numeric_inputs(
    test_case, cls, init_kwargs, prompts, disabled
):
    """Check prompt containers and numeric outputs eagerly and in Grain."""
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

    int_img = layer({"prompts": first, "images": [[[1, 2, 3]]]})["images"]
    test_case.assertDTypeEqual(int_img, "int32")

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

    with_converter = cls(**init_kwargs)
    converter_images = make_non_uniform_images(len(prompts), 32, 32)
    conv_ds = grain.MapDataset.source([0]).map(
        lambda _: with_converter(
            {"prompts": prompts, "images": converter_images}
        )
    )
    (conv_out,) = list(conv_ds)
    assert_grain_safe_types(conv_out)
    test_case.assertIsInstance(conv_out["images"], np.ndarray)


def _assert_empty_cases_rejected(test_case, preprocessor, cases):
    for prompts in cases:
        raw = {"prompts": prompts, "images": None}
        with test_case.assertRaises(ValueError):
            preprocessor(raw)
        with no_convert_scope(), test_case.assertRaises(ValueError):
            preprocessor(raw)


def assert_empty_prompts_rejected(test_case, preprocessor):
    """Assert empty prompts raise ValueError inside and outside scope."""
    cases = [
        [],
        np.array([], dtype=str),
        np.zeros((0, 2), "int32"),
        ops.zeros((0,), "int32"),
    ]
    _assert_empty_cases_rejected(test_case, preprocessor, cases)


def assert_empty_prompts_rejected_tf(test_case, preprocessor):
    """Assert TF empty prompts raise ValueError inside and outside scope."""
    cases = [
        tf.constant([], tf.int32),
        tf.constant([], tf.string),
        tf.ragged.constant([], tf.string, ragged_rank=1),
        tf.ragged.constant([[], []], tf.string),
    ]
    _assert_empty_cases_rejected(test_case, preprocessor, cases)


def assert_invalid_bytes(test_case, layer):
    with test_case.assertRaises(UnicodeDecodeError):
        layer({"prompts": b"A\xffB", "images": None})


def assert_none_images_converter_call(
    test_case, cls, init_kwargs, prompt, **extra_kwargs
):
    """Assert `images=None` skips `image_converter` and yields `None`."""
    seen = []

    def record(image):
        seen.append(image)
        return image

    layer = cls(**dict(init_kwargs, image_converter=record), **extra_kwargs)
    out = layer({"prompts": prompt, "images": None})
    test_case.assertIn("images", out)
    test_case.assertIsNone(out["images"])
    test_case.assertEqual(seen, [])


def assert_tf_inputs_and_routing(
    test_case, cls, init_kwargs, prompts, disable_norm_kwargs=None
):
    """Assert TF-only prompt/image inputs, empty rejection, and TF routing."""
    layer = cls(**dict(init_kwargs, image_converter=None))
    first, second = prompts
    if keras.config.backend() != "tensorflow":
        expected = layer({"prompts": list(prompts), "images": None})
        test_case.assertAllEqual(
            layer(
                {
                    "prompts": (tf.constant(first), second.encode("utf-8")),
                    "images": None,
                }
            ),
            expected,
        )
    tf_img = layer(
        {"prompts": tf.constant(first), "images": tf.ones((2, 2, 3))}
    )["images"]
    test_case.assertTrue(ops.is_tensor(tf_img))
    test_case.assertAllEqual(tf_img, np.ones((2, 2, 3), dtype="float32"))
    if keras.config.backend() != "tensorflow":
        test_case.assertNotIsInstance(tf_img, tf.Tensor)
    assert_empty_prompts_rejected_tf(test_case, layer)
    assert_none_images_converter_call(
        test_case,
        cls,
        init_kwargs,
        first,
        _allow_python_workflow=False,
    )
    assert_tf_workflow_routing(
        test_case,
        cls,
        init_kwargs,
        prompts,
        disable_norm_kwargs=disable_norm_kwargs,
    )


def assert_tf_workflow_routing(
    test_case, cls, init_kwargs, prompts, disable_norm_kwargs=None
):
    """Assert `tf.function`, `tf.data.map`, and forced TF never hit Python."""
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
