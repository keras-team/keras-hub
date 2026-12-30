import keras
import numpy as np
from keras import ops

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.utils.tensor_utils import canonicalize_python_string_inputs
from keras_hub.src.utils.tensor_utils import in_tf_function
from keras_hub.src.utils.tensor_utils import is_float_dtype
from keras_hub.src.utils.tensor_utils import is_int_dtype
from keras_hub.src.utils.tensor_utils import is_string_dtype
from keras_hub.src.utils.tensor_utils import tf


@keras_hub_export("keras_hub.metrics.CLIPScore")
class CLIPScore(keras.metrics.Metric):
    """CLIPScore metric.

    Averages `max(100 * cosine_similarity, 0)` over pairs of CLIP
    embeddings. TorchMetrics clamps the mean cosine similarity after
    averaging. The `sample_weight` argument is ignored.

    Note on input shapes:
    Each input is detected independently. Strings, lists or tuples of
    strings, and string arrays or tensors are text. A scalar string is one
    example, and nested text inputs are flattened into a batch. Numeric
    arrays or tensors of shape `(height, width, 3)` or
    `(batch_size, height, width, 3)` are images. Lists or tuples of rank-3
    numeric images can contain different spatial sizes. Both inputs must
    contain the same number of examples. Text preprocessing without
    TensorFlow requires a CLIP preprocessor with `to_lower=False`.

    Args:
        backbone: A `keras_hub.models.CLIPBackbone` instance.
        preprocessor: A `keras_hub.models.CLIPPreprocessor` instance.
        dtype: string. Precision of metric computation.
            Defaults to `"float32"`.
        name: string. Name of the metric instance.
        **kwargs: Other keyword arguments.

    Examples:
    ```python
    import keras_hub
    import numpy as np

    backbone = keras_hub.models.CLIPBackbone.from_preset(
        "clip_vit_base_patch16"
    )
    preprocessor = keras_hub.models.CLIPPreprocessor.from_preset(
        "clip_vit_base_patch16"
    )
    metric = keras_hub.metrics.CLIPScore(backbone, preprocessor)
    image = np.zeros((224, 224, 3), dtype="uint8")
    metric.update_state(image, "a black image")
    score = metric.result()
    ```
    """

    def __init__(
        self,
        backbone,
        preprocessor,
        dtype="float32",
        name="clip_score",
        **kwargs,
    ):
        if not is_float_dtype(dtype):
            raise ValueError(
                "`dtype` must be a floating point type. "
                f"Received: dtype={dtype}"
            )

        super().__init__(name=name, dtype=dtype, **kwargs)
        self.backbone = backbone
        self.preprocessor = preprocessor
        self.total = self.add_variable(
            shape=(), initializer="zeros", name="total"
        )
        self.count = self.add_variable(
            shape=(), initializer="zeros", name="count"
        )

    @staticmethod
    def _is_numeric_image(inputs, ranks):
        dtype = getattr(inputs, "dtype", None)
        if dtype is None or getattr(inputs, "ndim", None) not in ranks:
            return False
        try:
            return is_int_dtype(dtype) or is_float_dtype(dtype)
        except ValueError:
            return False

    def _detect_input(self, inputs, name):
        if isinstance(inputs, str):
            return True, inputs
        if isinstance(inputs, (list, tuple)):
            texts = keras.tree.flatten(inputs)
            if texts and all(isinstance(text, str) for text in texts):
                return True, texts
            if inputs and all(
                self._is_numeric_image(image, (3,)) for image in inputs
            ):
                return False, inputs
        if isinstance(inputs, np.ndarray) and inputs.size:
            if inputs.dtype.kind in ("U", "S") or (
                inputs.dtype.kind == "O"
                and all(isinstance(text, str) for text in inputs.flat)
            ):
                texts, batched, _ = canonicalize_python_string_inputs(inputs)
                return True, texts if batched else texts[0]
        if (
            tf is not None
            and tf.is_tensor(inputs)
            and is_string_dtype(inputs.dtype)
        ):
            if inputs.shape.num_elements() != 0:
                return True, tf.reshape(inputs, [-1])
        elif self._is_numeric_image(inputs, (3, 4)):
            return False, inputs
        raise ValueError(
            f"`{name}` must be nonempty text or a numeric image input "
            f"of rank 3 or 4. Received: {type(inputs).__name__} "
            f"with shape {getattr(inputs, 'shape', None)}."
        )

    def _preprocess_text(self, texts):
        token_ids = self.preprocessor({"prompts": texts, "images": None})[
            "token_ids"
        ]
        if len(token_ids.shape) == 1:
            token_ids = ops.expand_dims(token_ids, axis=0)
        return token_ids

    def _preprocess_images(self, images):
        image_converter = self.preprocessor.image_converter
        if isinstance(images, (list, tuple)):
            if image_converter:
                images = [image_converter(image) for image in images]
            return ops.stack(images)
        if image_converter:
            images = image_converter(images)
        if len(images.shape) == 3:
            images = ops.expand_dims(images, axis=0)
        return images

    def update_state(self, y_true, y_pred, sample_weight=None):
        true_is_text, y_true = self._detect_input(y_true, "y_true")
        pred_is_text, y_pred = self._detect_input(y_pred, "y_pred")
        y_true = (
            self._preprocess_text(y_true)
            if true_is_text
            else self._preprocess_images(y_true)
        )
        y_pred = (
            self._preprocess_text(y_pred)
            if pred_is_text
            else self._preprocess_images(y_pred)
        )

        batch_size = ops.shape(y_true)[0]
        pred_batch_size = ops.shape(y_pred)[0]
        message = (
            "`y_true` and `y_pred` must contain the same number of examples."
        )
        if in_tf_function():
            check = tf.debugging.assert_equal(
                batch_size, pred_batch_size, message=message
            )
            with tf.control_dependencies([check]):
                y_true = tf.identity(y_true)
                batch_size = tf.identity(batch_size)
        elif batch_size != pred_batch_size:
            raise ValueError(
                f"{message} Received: {batch_size} and {pred_batch_size}."
            )

        y_true = (
            self.backbone.get_text_embeddings(y_true)
            if true_is_text
            else self.backbone.get_vision_embeddings(y_true)
        )
        y_pred = (
            self.backbone.get_text_embeddings(y_pred)
            if pred_is_text
            else self.backbone.get_vision_embeddings(y_pred)
        )

        y_true = ops.cast(y_true, self.dtype)
        y_pred = ops.cast(y_pred, self.dtype)
        y_true = ops.divide_no_nan(
            y_true, ops.norm(y_true, axis=-1, keepdims=True)
        )
        y_pred = ops.divide_no_nan(
            y_pred, ops.norm(y_pred, axis=-1, keepdims=True)
        )
        cosine = ops.sum(y_true * y_pred, axis=-1)
        scores = 100 * ops.clip(cosine, 0, 1)
        self.total.assign_add(ops.sum(scores))
        self.count.assign_add(ops.cast(batch_size, self.dtype))

    def result(self):
        return ops.divide_no_nan(self.total, self.count)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "backbone": keras.saving.serialize_keras_object(self.backbone),
                "preprocessor": keras.saving.serialize_keras_object(
                    self.preprocessor
                ),
            }
        )
        return config

    @classmethod
    def from_config(cls, config):
        config = config.copy()
        for key in ("backbone", "preprocessor"):
            if isinstance(config.get(key), dict):
                config[key] = keras.saving.deserialize_keras_object(config[key])
        return cls(**config)
