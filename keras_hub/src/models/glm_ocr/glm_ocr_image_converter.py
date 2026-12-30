import numpy as np
from keras import ops

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.glm_ocr.glm_ocr_backbone import GlmOcrBackbone
from keras_hub.src.models.qwen3_vl.qwen3_vl_image_converter import (
    Qwen3VLImageConverter,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_image_converter import (
    bicubic_weights,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_image_converter import (
    bicubic_weights_tf,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_image_converter import (
    smart_resize_volume,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_image_converter import (
    smart_resize_volume_tf,
)
from keras_hub.src.utils.tensor_utils import tf

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _resize_float_axis(image, size, axis):
    in_size = image.shape[axis]
    if in_size == size:
        return image
    indices, weights = bicubic_weights(in_size, size, np.float32)
    moved = np.moveaxis(image, axis, -1)
    total = np.zeros(moved.shape[:-1] + (size,), dtype="float32")
    for k in range(indices.shape[1]):
        total += moved[..., indices[:, k]] * weights[:, k]
    return np.moveaxis(total, -1, axis)


def _resize_float_axis_tf(image, size, axis):
    in_size = tf.shape(image)[axis]

    def resize():
        indices, weights = bicubic_weights_tf(in_size, size, "float32")
        perm = list(range(4))
        perm[axis], perm[3] = 3, axis
        moved = tf.transpose(image, perm)
        initial = tf.zeros(
            tf.concat([tf.shape(moved)[:-1], [size]], 0), "float32"
        )

        def step(total, taps):
            indices, weights = taps
            return total + tf.gather(moved, indices, axis=3) * weights

        total = tf.foldl(
            step, (tf.transpose(indices), tf.transpose(weights)), initial
        )
        return tf.transpose(total, perm)

    return tf.cond(tf.equal(in_size, size), lambda: image, resize)


@keras_hub_export("keras_hub.layers.GlmOcrImageConverter")
class GlmOcrImageConverter(Qwen3VLImageConverter):
    """Resize, normalize, and patchify an image for GLM-OCR.

    Patches are ordered by spatial merge block. Within each block, patches
    are ordered row by row.

    Args:
        patch_size: int. Side of a square patch in pixels. Defaults to `14`.
        temporal_patch_size: int. Number of frames per patch. A still image
            is repeated along this axis. Defaults to `2`.
        spatial_merge_size: int. Side of the patch block merged into one
            token. Defaults to `2`.
        min_pixels: int. Lower pixel limit for resizing, counting all
            repeated frames. Defaults to `12544`.
        max_pixels: int. Upper pixel limit for resizing, counting all
            repeated frames. Defaults to `9633792`.
        scale: float or list of floats. Multiplier applied to pixels in
            `[0, 255]`. Defaults to the reciprocal of 255 times the CLIP
            standard deviation for each channel.
        offset: float or list of floats. Value added after scaling.
            Defaults to the negative CLIP mean divided by the CLIP
            standard deviation for each channel.
        interpolation: string. Resize method. Defaults to `"bicubic"`.
        antialias: bool. Whether resizing is antialiased. Defaults to `True`.
        crop_to_aspect_ratio: bool. Defaults to `False`.

    Call arguments:
        inputs: A `(height, width, 3)` image with values in `[0, 255]`.
        repeat_frames: bool. Whether to repeat the image
            `temporal_patch_size` times along the time axis. Defaults to
            `True`.

    Returns:
        A dict with `"patches"`, a float tensor of shape
        `(num_patches, temporal_patch_size, patch_size, patch_size, 3)`,
        or `(num_patches, 1, patch_size, patch_size, 3)` if
        `repeat_frames=False`, and `"grid_thw"`, the int32 vector
        `[1, resized_height // patch_size, resized_width // patch_size]`.

    Examples:
    ```python
    # Settings from the pretrained checkpoint.
    converter = keras_hub.layers.GlmOcrImageConverter.from_preset(
        "hf://zai-org/GLM-OCR"
    )
    # Or the default settings.
    converter = keras_hub.layers.GlmOcrImageConverter()
    outputs = converter(np.zeros((84, 112, 3), dtype="uint8"))
    outputs["patches"].shape  # (48, 2, 14, 14, 3)
    outputs["grid_thw"]  # [1, 6, 8]
    ```
    """

    backbone_cls = GlmOcrBackbone

    def __init__(
        self,
        patch_size=14,
        temporal_patch_size=2,
        spatial_merge_size=2,
        min_pixels=12544,
        max_pixels=9633792,
        scale=tuple(1.0 / (255.0 * std) for std in _CLIP_STD),
        offset=tuple(-mean / std for mean, std in zip(_CLIP_MEAN, _CLIP_STD)),
        interpolation="bicubic",
        antialias=True,
        crop_to_aspect_ratio=False,
        **kwargs,
    ):
        super().__init__(
            patch_size=patch_size,
            temporal_patch_size=temporal_patch_size,
            spatial_merge_size=spatial_merge_size,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            scale=scale,
            offset=offset,
            interpolation=interpolation,
            antialias=antialias,
            crop_to_aspect_ratio=crop_to_aspect_ratio,
            **kwargs,
        )

    def _target_size(self, height, width):
        if 0 < min(height, width) < self._factor:
            scale = max(self._factor / height, self._factor / width)
            height, width = int(height * scale), int(width * scale)
        return smart_resize_volume(
            self.temporal_patch_size,
            height,
            width,
            self.temporal_patch_size,
            self._factor,
            self.min_pixels,
            self.max_pixels,
            check_min_size=False,
        )

    def _target_size_tf(self, height, width):
        short_side = tf.minimum(height, width)
        scale = self._factor / tf.cast(tf.maximum(short_side, 1), "float64")
        scale = tf.where(
            (short_side > 0) & (short_side < self._factor), scale, 1.0
        )
        height = tf.cast(tf.cast(height, "float64") * scale, "int32")
        width = tf.cast(tf.cast(width, "float64") * scale, "int32")
        return smart_resize_volume_tf(
            self.temporal_patch_size,
            height,
            width,
            self.temporal_patch_size,
            self._factor,
            self.min_pixels,
            self.max_pixels,
            check_min_size=False,
        )

    def _resize_float(self, image, height, width):
        if self.interpolation != "bicubic" or not self.antialias:
            return ops.image.resize(
                image,
                size=(height, width),
                interpolation=self.interpolation,
                antialias=self.antialias,
            )
        image = _resize_float_axis(ops.convert_to_numpy(image), width, axis=2)
        return ops.convert_to_tensor(_resize_float_axis(image, height, axis=1))

    def _resize_float_tf(self, image, height, width):
        if self.interpolation != "bicubic" or not self.antialias:
            return tf.image.resize(
                image,
                (height, width),
                method=self.interpolation,
                antialias=self.antialias,
            )
        image = _resize_float_axis_tf(image, width, axis=2)
        return _resize_float_axis_tf(image, height, axis=1)
