"""Shared `_call_python`/`_call_tf` helpers for image-text preprocessors."""

import keras
import numpy as np
from keras import ops

from keras_hub.src.utils.tensor_utils import ascii_lower_python_strings
from keras_hub.src.utils.tensor_utils import convert_to_numpy
from keras_hub.src.utils.tensor_utils import in_grain_data_pipeline
from keras_hub.src.utils.tensor_utils import in_no_convert_scope
from keras_hub.src.utils.tensor_utils import is_string_dtype
from keras_hub.src.utils.tensor_utils import normalize_python_strings
from keras_hub.src.utils.tensor_utils import tensor_to_list
from keras_hub.src.utils.tensor_utils import tf


def _dense_numeric_shape(value):
    if isinstance(value, (bool, int, float, complex, np.number, np.bool_)):
        return (), False
    if isinstance(value, np.ndarray):
        return (value.shape, False) if value.dtype.kind in "biufc" else None
    if tf is not None and isinstance(value, (tf.RaggedTensor, tf.Tensor)):
        if isinstance(value, tf.RaggedTensor) or value.dtype == tf.string:
            return None
        return tuple(value.shape), True
    if ops.is_tensor(value):
        if is_string_dtype(value.dtype):
            return None
        return tuple(value.shape), True
    if not isinstance(value, list):
        return None
    if not value:
        return (0,), False
    shape, has_tensor = None, False
    for item in value:
        info = _dense_numeric_shape(item)
        if info is None or (shape is not None and info[0] != shape):
            return None
        shape, has_tensor = info[0], has_tensor or info[1]
    return (len(value),) + shape, has_tensor


def _stack_dense(value, in_grain):
    if isinstance(value, list):
        return ops.stack([_stack_dense(v, in_grain) for v in value])
    is_native = ops.is_tensor(value)
    if (in_grain and is_native) or (
        tf is not None and isinstance(value, tf.Tensor) and not is_native
    ):
        dtype = (
            keras.backend.standardize_dtype(value.dtype) if is_native else None
        )
        return ops.convert_to_tensor(convert_to_numpy(value), dtype=dtype)
    return value


def _convert_numeric(value, in_grain, convert_dense):
    if value is None:
        return None
    if isinstance(value, dict):
        return {
            k: _convert_numeric(v, in_grain, convert_dense)
            for k, v in value.items()
        }
    if isinstance(value, tuple):
        return tuple(
            _convert_numeric(v, in_grain, convert_dense) for v in value
        )
    if isinstance(value, list):
        if not convert_dense:
            return [_convert_numeric(v, in_grain, False) for v in value]
        info = _dense_numeric_shape(value)
        if info is None:
            return [_convert_numeric(v, in_grain, False) for v in value]
        if info[1]:
            if in_grain:
                with keras.device("cpu"):
                    return ops.convert_to_numpy(_stack_dense(value, True))
            return _stack_dense(value, False)
        array = np.array(value)
        if array.dtype.kind not in "biufc":
            return [_convert_numeric(v, in_grain, False) for v in value]
        value = array.astype(np.int32) if array.dtype == np.int64 else array
    if tf is not None and isinstance(value, (tf.RaggedTensor, tf.Tensor)):
        if isinstance(value, tf.RaggedTensor) or value.dtype == tf.string:
            return tensor_to_list(value)
        if not ops.is_tensor(value):
            value = convert_to_numpy(value)
            convert_dense = True
    if ops.is_tensor(value):
        return ops.convert_to_numpy(value) if in_grain else value
    if not (
        convert_dense
        and isinstance(value, (np.ndarray, np.generic))
        and value.dtype.kind in "biufc"
    ):
        return value
    if in_grain:
        with keras.device("cpu"):
            return ops.convert_to_numpy(ops.convert_to_tensor(value))
    return ops.convert_to_tensor(value)


def convert_preprocessing_numeric(value):
    """Convert dense numeric companion inputs for Python preprocessing.

    Args:
        value: Numeric array/tensor, list, nested dict/tuple, or scalar.

    Returns:
        Backend tensors eagerly, or Grain-safe NumPy/Python values on CPU.
    """
    if in_no_convert_scope() or value is None:
        return value
    return _convert_numeric(value, in_grain_data_pipeline(), convert_dense=True)


def _is_empty_prompt(prompts):
    if isinstance(prompts, (list, tuple)):
        return not prompts or all(_is_empty_prompt(x) for x in prompts)
    if isinstance(prompts, np.ndarray):
        return prompts.size == 0
    if tf is not None and isinstance(prompts, tf.RaggedTensor):
        flat = prompts.flat_values.shape
        return prompts.shape[0] == 0 or (
            flat.rank is not None and 0 in tuple(flat)
        )
    if tf is not None and isinstance(prompts, tf.Tensor):
        return prompts.shape.rank is not None and 0 in tuple(prompts.shape)
    if ops.is_tensor(prompts):
        return 0 in tuple(prompts.shape)
    return False


def prepare_python_text_inputs(
    prompts, normalize, *, normalizer=ascii_lower_python_strings
):
    """Validate and normalize text prompts for Python preprocessing.

    Args:
        prompts: Text prompt scalar, sequence, array, or tensor.
        normalize: Apply `normalizer` if `True`; otherwise decode/unwrap only.
        normalizer: Callable applied when `normalize` is `True`.

    Returns:
        Normalized Python string or nested `list` of `str`.

    Raises:
        ValueError: If `prompts` is empty or contains non-string values or
            dtypes.
        UnicodeDecodeError: If byte inputs are not valid UTF-8.
    """
    if _is_empty_prompt(prompts):
        name = type(prompts).__name__
        if hasattr(prompts, "shape") and hasattr(prompts, "dtype"):
            detail = (
                f"{name} (shape={tuple(prompts.shape)}, dtype={prompts.dtype})"
            )
        else:
            detail = name
        raise ValueError(f"Expected string prompts. Received empty {detail}.")
    fn = normalizer if normalize else normalize_python_strings
    return fn(prompts)


def pack_image_text_inputs(
    layer, prompts, images, y, sample_weight, sequence_length
):
    """Tokenize prompts, convert images/labels, and pack preprocessor outputs.

    `convert_preprocessing_numeric` is a no-op on the TF route because
    `@preprocessing_function` runs `_call_tf` inside `no_convert_scope()`, so
    callers on the TF route must be decorated with `@preprocessing_function`.

    Args:
        layer: Preprocessor with `tokenizer`, `packer`, and `image_converter`.
        prompts: Normalized prompts ready for `layer.tokenizer`.
        images: Image input or `None` (skips `image_converter` when `None`).
        y: Optional target labels.
        sample_weight: Optional sample weights.
        sequence_length: Optional sequence length overriding `layer`.

    Returns:
        Packed `(x, y, sample_weight)` outputs via `pack_x_y_sample_weight`.
    """
    tokens = layer.tokenizer(prompts)
    if images is not None and layer.image_converter:
        images = layer.image_converter(images)
    else:
        images = convert_preprocessing_numeric(images)
    y, sample_weight = convert_preprocessing_numeric((y, sample_weight))
    token_ids, padding_mask = layer.packer(
        tokens,
        sequence_length=sequence_length or layer.sequence_length,
        add_start_value=layer.add_start_token,
        add_end_value=layer.add_end_token,
    )
    x = {"token_ids": token_ids, "padding_mask": padding_mask, "images": images}
    return keras.utils.pack_x_y_sample_weight(x, y, sample_weight)


def call_image_text_python(
    layer,
    x,
    y,
    sample_weight,
    sequence_length,
    *,
    normalize,
    normalizer=ascii_lower_python_strings,
):
    """Run eager Python preprocessing for an image-text preprocessor.

    Args:
        layer: Preprocessor with `tokenizer`, `packer`, and `image_converter`.
        x: Input dict containing `"prompts"` and `"images"`.
        y: Optional target labels.
        sample_weight: Optional sample weights.
        sequence_length: Optional sequence length overriding `layer`.
        normalize: Apply `normalizer` to `x["prompts"]` when `True`.
        normalizer: Callable applied when `normalize` is `True`.

    Returns:
        Packed `(x, y, sample_weight)` outputs via `pack_x_y_sample_weight`.
    """
    prompts = prepare_python_text_inputs(
        x["prompts"], normalize, normalizer=normalizer
    )
    return pack_image_text_inputs(
        layer, prompts, x["images"], y, sample_weight, sequence_length
    )


def call_image_text_tf(
    layer,
    x,
    y,
    sample_weight,
    sequence_length,
    *,
    normalize,
    normalizer=None,
):
    """Run TensorFlow preprocessing for an image-text preprocessor.

    Args:
        layer: Preprocessor with `tokenizer`, `packer`, and `image_converter`.
        x: Input dict containing `"prompts"` and `"images"`.
        y: Optional target labels.
        sample_weight: Optional sample weights.
        sequence_length: Optional sequence length overriding `layer`.
        normalize: Apply `normalizer` (or `tf.strings.lower`) to prompts.
        normalizer: Optional callable overriding `tf.strings.lower`.

    Returns:
        Packed `(x, y, sample_weight)` outputs via `pack_x_y_sample_weight`.
    """
    prompts = x["prompts"]
    if isinstance(prompts, tuple):
        prompts = tf.convert_to_tensor(list(prompts))
    if normalize:
        fn = normalizer if normalizer is not None else tf.strings.lower
        prompts = fn(prompts)
    return pack_image_text_inputs(
        layer, prompts, x["images"], y, sample_weight, sequence_length
    )
