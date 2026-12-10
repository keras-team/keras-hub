import keras
import numpy as np

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.layers.preprocessing.video_converter import VideoConverter
from keras_hub.src.models.gemma4_unified.gemma4_unified_backbone import (
    Gemma4UnifiedBackbone,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_image_converter import (
    Gemma4UnifiedImageConverter,
)
from keras_hub.src.utils.tensor_utils import (
    convert_preprocessing_outputs_python,
)
from keras_hub.src.utils.tensor_utils import convert_to_numpy
from keras_hub.src.utils.tensor_utils import in_tf_function
from keras_hub.src.utils.tensor_utils import preprocessing_function
from keras_hub.src.utils.tensor_utils import tf


@keras_hub_export("keras_hub.layers.Gemma4UnifiedVideoConverter")
class Gemma4UnifiedVideoConverter(VideoConverter):
    """Video converter for Gemma4 Unified model.

    This layer handles video inputs by sampling frames (keeping all unique
    frames when `total_frames <= num_frames`) and delegating to an image
    converter for frame-level processing. By default, it uses
    `Gemma4UnifiedImageConverter`.

    Args:
        patch_size: int. Size of each square patch in pixels. Defaults to
            `16`.
        max_soft_tokens: int. Maximum number of pooled soft tokens per video
            frame. Defaults to `70`.
        pooling_kernel_size: int. Spatial pooling kernel size applied after
            the vision encoder. Defaults to `3`.
        num_frames: int. Maximum number of frames to uniformly sample from the
            video. Defaults to `32`.
        image_converter: A `Gemma4UnifiedImageConverter` instance to use for
            per-frame processing. If `None` (default), one is created
            automatically.

    Examples:

    ```python
    import numpy as np
    import keras_hub

    converter = keras_hub.layers.Gemma4UnifiedVideoConverter(num_frames=8)
    video = np.random.randint(0, 256, (1, 16, 128, 128, 3)).astype("float32")
    outputs = converter(video)
    ```
    """

    backbone_cls = Gemma4UnifiedBackbone

    def __init__(
        self,
        patch_size=16,
        max_soft_tokens=70,
        pooling_kernel_size=3,
        num_frames=32,
        image_converter=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._convert_input_args = False
        self._allow_non_tensor_positional_args = True
        if image_converter is not None:
            self.image_converter = image_converter
        else:
            self.image_converter = Gemma4UnifiedImageConverter(
                patch_size=patch_size,
                max_soft_tokens=max_soft_tokens,
                pooling_kernel_size=pooling_kernel_size,
                **kwargs,
            )
        self.num_frames = num_frames
        self.patch_size = patch_size
        self.max_soft_tokens = max_soft_tokens
        self.pooling_kernel_size = pooling_kernel_size

    def _sample_indices_numpy(self, total_frames):
        if total_frames <= 0:
            raise ValueError("Video input must contain at least 1 frame.")
        if total_frames < self.num_frames:
            # HF's default_sample_indices_fn raises ValueError here; keep the
            # clip's own unique frames instead.
            return np.arange(total_frames, dtype=np.int32)
        return (
            np.arange(self.num_frames, dtype=np.int64)
            * total_frames
            // self.num_frames
        ).astype(np.int32)

    def _process_single_video_python(self, video):
        if isinstance(video, (list, tuple)):
            if len(video) == 0:
                raise ValueError("Video frame list cannot be empty.")
            video_np = np.stack(
                [np.asarray(convert_to_numpy(f)) for f in video], axis=0
            )
        else:
            video_np = np.asarray(convert_to_numpy(video))

        total_frames = video_np.shape[0]
        indices = self._sample_indices_numpy(total_frames)
        sampled_video = video_np[indices]

        image_outputs = self.image_converter._call_python(sampled_video)
        pv = np.asarray(convert_to_numpy(image_outputs["pixel_values"]))
        pos = np.asarray(convert_to_numpy(image_outputs["pixel_position_ids"]))

        return {
            "pixel_values": np.expand_dims(pv, axis=0),
            "pixel_position_ids": np.expand_dims(pos, axis=0),
        }

    def _call_python(self, inputs):
        if isinstance(inputs, (list, tuple)):
            if len(inputs) == 0:
                raise ValueError("Video input cannot be empty.")
            first = inputs[0]
            if isinstance(first, (list, tuple)):
                outputs = [
                    self._process_single_video_python(video) for video in inputs
                ]
                return convert_preprocessing_outputs_python(outputs)
            first_np = np.asarray(convert_to_numpy(first))
            if first_np.ndim == 3:
                video_np = np.stack(
                    [np.asarray(convert_to_numpy(f)) for f in inputs], axis=0
                )
                out = self._process_single_video_python(video_np)
                return convert_preprocessing_outputs_python(out)
            outputs = [
                self._process_single_video_python(video) for video in inputs
            ]
            return convert_preprocessing_outputs_python(outputs)

        video_np = np.asarray(convert_to_numpy(inputs))
        if video_np.ndim == 4:
            video_np = np.expand_dims(video_np, axis=0)
        if video_np.ndim != 5:
            raise ValueError(
                f"Expected 4-D or 5-D video tensor, got shape {video_np.shape}."
            )

        batch_size, total_frames, h, w, c = video_np.shape
        indices = self._sample_indices_numpy(total_frames)
        num_sampled = len(indices)
        sampled = video_np[:, indices, :, :, :]
        flat_inputs = sampled.reshape(batch_size * num_sampled, h, w, c)

        image_outputs = self.image_converter._call_python(flat_inputs)
        pv = np.asarray(convert_to_numpy(image_outputs["pixel_values"]))
        pos = np.asarray(convert_to_numpy(image_outputs["pixel_position_ids"]))

        out = {
            "pixel_values": pv.reshape(
                batch_size, num_sampled, pv.shape[1], pv.shape[2]
            ),
            "pixel_position_ids": pos.reshape(
                batch_size, num_sampled, pos.shape[1], pos.shape[2]
            ),
        }
        return convert_preprocessing_outputs_python(out)

    @preprocessing_function
    def _call_tf(self, inputs):
        if len(inputs.shape) == 4:
            inputs = tf.expand_dims(inputs, axis=0)

        shape = tf.shape(inputs)
        batch_size = shape[0]
        total_frames = shape[1]
        h, w, c = shape[2], shape[3], shape[4]

        num_sampled = tf.minimum(total_frames, self.num_frames)
        indices = tf.cond(
            total_frames < self.num_frames,
            lambda: tf.range(total_frames, dtype=tf.int32),
            lambda: tf.cast(
                (
                    tf.range(self.num_frames, dtype=tf.int64)
                    * tf.cast(total_frames, tf.int64)
                )
                // self.num_frames,
                tf.int32,
            ),
        )
        sampled = tf.gather(inputs, indices, axis=1)
        flat_inputs = tf.reshape(sampled, (batch_size * num_sampled, h, w, c))

        image_outputs = self.image_converter._call_tf(flat_inputs)
        pv = image_outputs["pixel_values"]
        pos = image_outputs["pixel_position_ids"]

        pv_shape = tf.shape(pv)
        pos_shape = tf.shape(pos)
        pixel_values = tf.reshape(
            pv, (batch_size, num_sampled, pv_shape[1], pv_shape[2])
        )
        pixel_position_ids = tf.reshape(
            pos, (batch_size, num_sampled, pos_shape[1], pos_shape[2])
        )
        return {
            "pixel_values": pixel_values,
            "pixel_position_ids": pixel_position_ids,
        }

    def call(self, inputs):
        # Dispatch on in_tf_function() rather than _use_tf_workflow() so eager
        # tuples, nested frame lists, and empty containers bypass
        # @preprocessing_function input coercion.
        if in_tf_function():
            return self._call_tf(inputs)
        return self._call_python(inputs)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "patch_size": self.patch_size,
                "max_soft_tokens": self.max_soft_tokens,
                "pooling_kernel_size": self.pooling_kernel_size,
                "num_frames": self.num_frames,
                "image_converter": keras.layers.serialize(self.image_converter),
            }
        )
        return config

    @classmethod
    def from_config(cls, config):
        image_converter_config = config.pop("image_converter", None)
        if image_converter_config is not None:
            config["image_converter"] = keras.layers.deserialize(
                image_converter_config
            )
        return cls(**config)
