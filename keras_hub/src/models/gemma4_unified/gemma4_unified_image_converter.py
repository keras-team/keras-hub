import math

import keras
import numpy as np
from keras import ops

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.layers.preprocessing.image_converter import ImageConverter
from keras_hub.src.models.gemma4.gemma4_image_converter import (
    Gemma4AspectRatioResizing,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_backbone import (
    Gemma4UnifiedBackbone,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_converter_utils import (  # noqa: E501
    _TFOrPythonCallMixin,
)
from keras_hub.src.utils.tensor_utils import (
    convert_preprocessing_outputs_python,
)
from keras_hub.src.utils.tensor_utils import convert_to_numpy
from keras_hub.src.utils.tensor_utils import preprocessing_function
from keras_hub.src.utils.tensor_utils import tf

# Large value used to push padding patches to the end during argsort.
_PADDING_SORT_SENTINEL = 1_000_000_000

# `ImageConverter` arguments that configure the base `keras.layers.Resizing`,
# which `Gemma4AspectRatioResizing` replaces: only their defaults (what
# `get_config()` emits) are accepted.
_IGNORED_IMAGE_CONVERTER_DEFAULTS = {
    "image_size": None,
    "crop_to_aspect_ratio": True,
    "pad_to_aspect_ratio": False,
    "interpolation": "bilinear",
    "antialias": False,
}


def _reject_ineffective_kwargs(cls_name, kwargs, defaults):
    """Raise if `kwargs` sets any key of `defaults` to a non-default value."""
    bad = {
        k: kwargs[k]
        for k in defaults
        if k in kwargs and kwargs[k] != defaults[k]
    }
    if bad:
        raise ValueError(
            f"`{cls_name}` resizes each image by aspect ratio and ignores "
            f"these arguments; leave them at their defaults. Received: {bad}"
        )


def _patches_merge_numpy(patches, positions_xy, length):
    """Merge k×k groups of teacher patches into model patches (NumPy).

    Args:
        patches: (batch, L, D) teacher patches.
        positions_xy: (batch, L, 2) integer XY positions (-1 for padding).
        length: target number of output patches (= max_soft_tokens).

    Returns:
        Tuple of (merged_patches, merged_positions).
    """
    batch_size = patches.shape[0]
    L = patches.shape[1]
    D = patches.shape[2]
    patch_size = int(math.isqrt(D // 3))
    k = int(math.isqrt(L // length))

    if batch_size == 0:
        merged_dim = k * patch_size * k * patch_size * 3
        return (
            np.empty((0, length, merged_dim), dtype=patches.dtype),
            np.empty((0, length, 2), dtype=np.int32),
        )

    all_merged_patches = []
    all_merged_positions = []
    for b in range(batch_size):
        p = patches[b]
        pos = positions_xy[b]

        max_x = pos[:, 0].max() + 1
        kernel_x = pos[:, 0] // k
        kernel_y = pos[:, 1] // k

        num_from_tl = k * k * kernel_x + k * max_x * kernel_y
        within_kernel_x = pos[:, 0] % k
        within_kernel_y = pos[:, 1] % k
        num_from_tl_kernel = within_kernel_x + within_kernel_y * k
        target_ordering = num_from_tl_kernel + num_from_tl

        is_padding = (pos[:, 0] == -1) & (pos[:, 1] == -1)
        target_ordering = np.where(
            is_padding, _PADDING_SORT_SENTINEL, target_ordering
        )

        perm = np.argsort(target_ordering)
        kernel_ordered = p[perm]

        kernel_ordered = kernel_ordered.reshape(
            length, k, k, patch_size, patch_size, 3
        )
        kernel_ordered = kernel_ordered.transpose(0, 1, 3, 2, 4, 5)
        merged = kernel_ordered.reshape(
            length, k * patch_size * k * patch_size * 3
        )

        kernel_pos = pos[perm]
        kernel_pos = kernel_pos.reshape(length, k * k, 2)
        is_pad = (kernel_pos == -1).all(axis=-1, keepdims=True)
        safe_pos = np.where(is_pad, np.iinfo(np.int32).max, kernel_pos)
        new_pos = (safe_pos // k).min(axis=1)
        all_pad = is_pad.all(axis=1)
        new_pos = np.where(all_pad, -1, new_pos).astype(np.int32)

        all_merged_patches.append(merged)
        all_merged_positions.append(new_pos)

    return np.stack(all_merged_patches), np.stack(all_merged_positions)


@keras_hub_export("keras_hub.layers.Gemma4UnifiedImageConverter")
class Gemma4UnifiedImageConverter(_TFOrPythonCallMixin, ImageConverter):
    """Preprocess raw images for Gemma4 Unified (12B) vision inputs.

    Unlike `Gemma4ImageConverter` which produces teacher-level patches,
    this converter additionally merges groups of `pooling_kernel_size**2`
    teacher patches into larger model patches, matching the encoder-free
    architecture of the Gemma4 Unified 12B model.

    Args:
        patch_size: int. Teacher patch size in pixels. Defaults to `16`.
        max_soft_tokens: int. Maximum merged soft tokens per image. Defaults
            to `280`.
        pooling_kernel_size: int. Number of teacher patches merged along each
            spatial axis. Defaults to `3`.
        scale: float, list of floats or `None`. Multiplier applied to raw
            pixel values. Defaults to `1.0 / 255.0`; `None` leaves pixel
            values unscaled.
        **kwargs: Additional keyword arguments forwarded to
            `keras_hub.layers.ImageConverter`. `image_size`, `interpolation`,
            `antialias`, `crop_to_aspect_ratio` and `pad_to_aspect_ratio`
            only accept their defaults: images are resized per aspect ratio.

    Examples:

    ```python
    import numpy as np
    import keras_hub

    converter = keras_hub.layers.Gemma4UnifiedImageConverter()
    image = np.random.randint(0, 256, (256, 256, 3)).astype("float32")
    outputs = converter(image)
    ```
    """

    backbone_cls = Gemma4UnifiedBackbone

    def __init__(
        self,
        patch_size=16,
        max_soft_tokens=280,
        pooling_kernel_size=3,
        scale=1.0 / 255.0,
        **kwargs,
    ):
        # Always do image preprocessing in float32.
        kwargs.pop("dtype", None)
        dtype = "float32"
        _reject_ineffective_kwargs(
            type(self).__name__, kwargs, _IGNORED_IMAGE_CONVERTER_DEFAULTS
        )
        super().__init__(scale=scale, dtype=dtype, **kwargs)
        self._convert_input_args = False
        self._allow_non_tensor_positional_args = True
        self.patch_size = patch_size
        self.max_soft_tokens = max_soft_tokens
        self.pooling_kernel_size = pooling_kernel_size
        self.model_patch_size = patch_size * pooling_kernel_size

        self.resizing = Gemma4AspectRatioResizing(
            patch_size=self.patch_size,
            max_soft_tokens=self.max_soft_tokens,
            pooling_kernel_size=self.pooling_kernel_size,
            two_pass_uint8_resize=True,
        )

    @property
    def image_size(self):
        """Always `None`: images are resized per aspect ratio, not to a size."""
        return None

    @image_size.setter
    def image_size(self, value):
        if value is not None:
            raise ValueError(
                "`Gemma4UnifiedImageConverter` resizes each image dynamically "
                "and has no fixed `image_size`. Received: "
                f"image_size={value}"
            )

    def compute_output_spec(self, inputs):
        is_dict = isinstance(inputs, dict)
        img_spec = inputs["images"] if is_dict else inputs
        shape = getattr(img_spec, "shape", None)
        patch_dim = (self.model_patch_size**2) * 3
        if shape is not None and len(shape) == 3:
            pv_shape = (self.max_soft_tokens, patch_dim)
            pos_shape = (self.max_soft_tokens, 2)
        else:
            batch = shape[0] if shape is not None and len(shape) >= 1 else None
            pv_shape = (batch, self.max_soft_tokens, patch_dim)
            pos_shape = (batch, self.max_soft_tokens, 2)
        outputs = {
            "pixel_values": keras.KerasTensor(
                pv_shape, dtype=self.compute_dtype
            ),
            "pixel_position_ids": keras.KerasTensor(pos_shape, dtype="int32"),
        }
        if is_dict:
            return {**inputs, **outputs}
        return outputs

    def _normalize_image_python(self, x):
        x = ops.cast(x, self.compute_dtype)
        if self.scale is not None:
            scale = self._expand_non_channel_dims(self.scale, x)
            x, scale = self._convert_types(x, scale, self.compute_dtype)
            x = x * scale
        if self.offset is not None:
            offset = self._expand_non_channel_dims(self.offset, x)
            x, offset = self._convert_types(x, offset, x.dtype)
            x = x + offset
        return x

    def _process_batch_numpy(self, x):
        x = self.resizing.call(x)
        x = self._normalize_image_python(x)
        x_np = x if isinstance(x, np.ndarray) else ops.convert_to_numpy(x)

        ps = self.patch_size
        k = self.pooling_kernel_size
        max_teacher_patches = self.max_soft_tokens * (k**2)

        batch_size = x_np.shape[0]
        h, w = x_np.shape[1], x_np.shape[2]
        n_h = h // ps
        n_w = w // ps

        x_np = x_np.reshape(batch_size, n_h, ps, n_w, ps, 3)
        x_np = x_np.transpose(0, 1, 3, 2, 4, 5)
        teacher_patches = x_np.reshape(batch_size, n_h * n_w, 3 * ps * ps)

        col_ids = np.arange(n_w, dtype=np.int32)
        row_ids = np.arange(n_h, dtype=np.int32)
        col_grid = np.tile(col_ids.reshape(1, n_w), (n_h, 1))
        row_grid = np.tile(row_ids.reshape(n_h, 1), (1, n_w))
        positions = np.stack(
            [col_grid.reshape(-1), row_grid.reshape(-1)], axis=-1
        )
        positions = np.tile(positions[np.newaxis], (batch_size, 1, 1))

        current = n_h * n_w
        pad_len = max_teacher_patches - current
        if pad_len > 0:
            p_pad = np.zeros(
                (batch_size, pad_len, 3 * ps * ps),
                dtype=teacher_patches.dtype,
            )
            teacher_patches = np.concatenate([teacher_patches, p_pad], axis=1)
            pos_pad = np.full(
                (batch_size, pad_len, 2), -1, dtype=positions.dtype
            )
            positions = np.concatenate([positions, pos_pad], axis=1)

        return _patches_merge_numpy(
            teacher_patches, positions, self.max_soft_tokens
        )

    def _call_python(self, inputs):
        is_dict = isinstance(inputs, dict)
        raw = inputs["images"] if is_dict else inputs

        is_image_list = False
        if isinstance(raw, (list, tuple)):
            if len(raw) == 0:
                raise ValueError("Image list input cannot be empty.")
            first_arr = np.asarray(convert_to_numpy(raw[0]))
            is_image_list = first_arr.ndim >= 3

        if is_image_list:
            pvs, poss = [], []
            for item in raw:
                arr = np.asarray(convert_to_numpy(item))
                if arr.ndim == 3:
                    arr = np.expand_dims(arr, axis=0)
                pv_i, pos_i = self._process_batch_numpy(arr)
                pvs.append(pv_i)
                poss.append(pos_i)
            merged_patches = np.concatenate(pvs, axis=0)
            merged_positions = np.concatenate(poss, axis=0)
            unbatched = False
        else:
            arr = np.asarray(convert_to_numpy(raw))
            unbatched = arr.ndim == 3
            if unbatched:
                arr = np.expand_dims(arr, axis=0)
            merged_patches, merged_positions = self._process_batch_numpy(arr)
            if unbatched:
                merged_patches = np.squeeze(merged_patches, axis=0)
                merged_positions = np.squeeze(merged_positions, axis=0)

        # Backend tensors normally, NumPy arrays inside a Grain pipeline.
        outputs = convert_preprocessing_outputs_python(
            {
                "pixel_values": merged_patches.astype(self.compute_dtype),
                "pixel_position_ids": merged_positions.astype(np.int32),
            }
        )
        if is_dict:
            return {**inputs, **outputs}
        return outputs

    @preprocessing_function
    def _call_tf(self, inputs):
        is_dict = isinstance(inputs, dict)
        raw = inputs["images"] if is_dict else inputs
        unbatched = len(raw.shape) == 3
        if unbatched:
            raw = tf.expand_dims(raw, axis=0)

        x = self.resizing.call(raw)
        x = tf.cast(x, self.compute_dtype)

        if self.scale is not None:
            scale = self._expand_non_channel_dims(self.scale, x)
            x, scale = self._convert_types(x, scale, self.compute_dtype)
            x = x * scale
        if self.offset is not None:
            offset = self._expand_non_channel_dims(self.offset, x)
            x, offset = self._convert_types(x, offset, x.dtype)
            x = x + offset

        ps = self.patch_size
        k = self.pooling_kernel_size
        max_teacher_patches = self.max_soft_tokens * (k**2)

        shape = tf.shape(x)
        batch_size = shape[0]
        h = shape[1]
        w = shape[2]
        n_h = h // ps
        n_w = w // ps

        x = tf.reshape(x, (batch_size, n_h, ps, n_w, ps, 3))
        x = tf.transpose(x, (0, 1, 3, 2, 4, 5))
        teacher_patches = tf.reshape(x, (batch_size, n_h * n_w, 3 * ps * ps))

        col_ids = tf.range(n_w, dtype="int32")
        row_ids = tf.range(n_h, dtype="int32")
        col_grid = tf.tile(tf.reshape(col_ids, (1, n_w)), (n_h, 1))
        row_grid = tf.tile(tf.reshape(row_ids, (n_h, 1)), (1, n_w))
        positions = tf.stack(
            [tf.reshape(col_grid, [-1]), tf.reshape(row_grid, [-1])],
            axis=-1,
        )
        positions = tf.tile(tf.expand_dims(positions, 0), [batch_size, 1, 1])

        current = n_h * n_w
        pad_len = tf.cast(max_teacher_patches, tf.int32) - current
        p_pad = tf.zeros(
            (batch_size, pad_len, 3 * ps * ps),
            dtype=teacher_patches.dtype,
        )
        teacher_patches = tf.concat([teacher_patches, p_pad], axis=1)
        teacher_patches = tf.ensure_shape(
            teacher_patches,
            [None, max_teacher_patches, 3 * ps * ps],
        )
        pos_pad = tf.fill((batch_size, pad_len, 2), -1)
        positions = tf.concat([positions, pos_pad], axis=1)
        positions = tf.ensure_shape(positions, [None, max_teacher_patches, 2])

        merged_patches, merged_positions = self._patches_merge_tf(
            teacher_patches, positions, self.max_soft_tokens
        )
        pixel_values = tf.ensure_shape(
            merged_patches,
            [None, self.max_soft_tokens, (k * ps) ** 2 * 3],
        )
        pixel_position_ids = tf.ensure_shape(
            merged_positions, [None, self.max_soft_tokens, 2]
        )

        if unbatched:
            pixel_values = tf.squeeze(pixel_values, axis=0)
            pixel_position_ids = tf.squeeze(pixel_position_ids, axis=0)

        outputs = {
            "pixel_values": pixel_values,
            "pixel_position_ids": pixel_position_ids,
        }
        if is_dict:
            return {**inputs, **outputs}
        return outputs

    def _patches_merge_tf(self, patches, positions_xy, length):
        """Merge k×k groups of teacher patches (TF graph-safe path)."""
        ps = self.patch_size
        k = self.pooling_kernel_size

        def _merge_single(args):
            p, pos = args

            max_x = tf.reduce_max(pos[:, 0]) + 1
            kernel_x = pos[:, 0] // k
            kernel_y = pos[:, 1] // k

            num_from_tl = k * k * kernel_x + k * max_x * kernel_y
            within_kernel_x = pos[:, 0] % k
            within_kernel_y = pos[:, 1] % k
            num_from_tl_kernel = within_kernel_x + within_kernel_y * k
            target_ordering = num_from_tl_kernel + num_from_tl

            is_padding = tf.math.logical_and(
                tf.equal(pos[:, 0], -1), tf.equal(pos[:, 1], -1)
            )
            target_ordering = tf.where(
                is_padding,
                tf.cast(_PADDING_SORT_SENTINEL, target_ordering.dtype),
                target_ordering,
            )

            perm = tf.argsort(target_ordering)
            kernel_ordered = tf.gather(p, perm)

            kernel_ordered = tf.reshape(
                kernel_ordered, (length, k, k, ps, ps, 3)
            )
            kernel_ordered = tf.transpose(kernel_ordered, (0, 1, 3, 2, 4, 5))
            merged = tf.reshape(kernel_ordered, (length, k * ps * k * ps * 3))

            kernel_pos = tf.gather(pos, perm)
            kernel_pos = tf.reshape(kernel_pos, (length, k * k, 2))
            is_pad = tf.reduce_all(
                tf.equal(kernel_pos, -1), axis=-1, keepdims=True
            )
            large_val = tf.constant(2147483647, dtype=kernel_pos.dtype)
            safe_pos = tf.where(is_pad, large_val, kernel_pos)
            new_pos = tf.reduce_min(safe_pos // k, axis=1)
            all_pad = tf.reduce_all(is_pad, axis=1)
            new_pos = tf.where(all_pad, -1, new_pos)
            new_pos = tf.cast(new_pos, tf.int32)

            return merged, new_pos

        merged, positions = tf.map_fn(
            _merge_single,
            (patches, positions_xy),
            fn_output_signature=(
                tf.TensorSpec((length, (k * ps) ** 2 * 3), patches.dtype),
                tf.TensorSpec((length, 2), tf.int32),
            ),
        )
        return merged, positions

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "patch_size": self.patch_size,
                "max_soft_tokens": self.max_soft_tokens,
                "pooling_kernel_size": self.pooling_kernel_size,
            }
        )
        return config
