import keras
import numpy as np
from keras import ops

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.layers.preprocessing.start_end_packer import StartEndPacker
from keras_hub.src.models.preprocessor import Preprocessor
from keras_hub.src.models.sam3.sam3_image_converter import SAM3ImageConverter
from keras_hub.src.models.sam3.sam3_pc_backbone import (
    SAM3PromptableConceptBackbone,
)
from keras_hub.src.models.sam3.sam3_tokenizer import SAM3Tokenizer
from keras_hub.src.utils.tensor_utils import (
    convert_preprocessing_outputs_python,
)
from keras_hub.src.utils.tensor_utils import convert_to_numpy
from keras_hub.src.utils.tensor_utils import normalize_python_strings
from keras_hub.src.utils.tensor_utils import preprocessing_function
from keras_hub.src.utils.tensor_utils import tf


def _to_cpu_if_torch(x):
    if keras.config.backend() == "torch" and ops.is_tensor(x):
        return x.cpu()
    return x


def _is_unbatched_boxes(boxes):
    if hasattr(boxes, "shape"):
        return len(boxes.shape) == 2
    if isinstance(boxes, (list, tuple)):
        if len(boxes) == 0:
            return True
        first = boxes[0]
        if hasattr(first, "shape"):
            return len(first.shape) == 1
        if isinstance(first, (list, tuple)):
            if len(first) == 0:
                return False
            return not (
                isinstance(first[0], (list, tuple))
                or hasattr(first[0], "shape")
            )
    return False


def _convert_boxes_and_labels_to_numpy(boxes, box_labels, point_pad_value):
    if box_labels is None:
        raise ValueError(
            "`box_labels` must be provided when `boxes` are provided."
        )

    def _is_dense_array(x):
        return (
            isinstance(x, np.ndarray)
            or ops.is_tensor(x)
            or (tf is not None and isinstance(x, tf.Tensor))
        )

    def _has_explicit_dtype(x):
        if _is_dense_array(x):
            return True
        if tf is not None and isinstance(x, tf.RaggedTensor):
            return True
        if isinstance(x, (list, tuple)):
            return any(_has_explicit_dtype(item) for item in x)
        return False

    def _cast_default_python_dtype(dtype):
        dtype = np.dtype(dtype)
        if dtype == np.int64:
            return np.int32
        if dtype == np.float64:
            return np.float32
        return dtype

    def _convert_sequence_to_numpy(
        value,
        default_dtype,
        trailing_shape,
        max_num_boxes=None,
        preserve_uniform_shape=False,
    ):
        if tf is not None and isinstance(value, tf.RaggedTensor):
            dtype = np.dtype(keras.backend.standardize_dtype(value.dtype))
            rows = []
            for row in value.to_list():
                if len(row) == 0:
                    rows.append(None)
                else:
                    arr = np.asarray(row, dtype=dtype)
                    if trailing_shape:
                        arr = arr[..., : trailing_shape[0]]
                    rows.append(arr)
        elif _is_dense_array(value):
            return convert_to_numpy(value)
        else:
            explicit_dtype = _has_explicit_dtype(value)
            rows = []
            row_dtypes = []
            for row in value:
                if _is_dense_array(row):
                    arr = convert_to_numpy(row)
                    row_dtypes.append(arr.dtype)
                    rows.append(arr)
                elif len(row) == 0:
                    rows.append(None)
                else:
                    arr = np.asarray(row)
                    row_dtypes.append(arr.dtype)
                    rows.append(arr)
            if row_dtypes:
                dtype = np.result_type(*row_dtypes)
                if not explicit_dtype:
                    dtype = _cast_default_python_dtype(dtype)
            else:
                dtype = default_dtype

            if (
                preserve_uniform_shape
                and rows
                and all(row is not None for row in rows)
                and len({row.shape for row in rows}) == 1
            ):
                return np.stack(
                    [row.astype(dtype, copy=False) for row in rows], axis=0
                )

        if max_num_boxes is None:
            max_num_boxes = max(
                (len(row) for row in rows if row is not None), default=0
            )
        result = np.full(
            (len(rows), max_num_boxes, *trailing_shape),
            point_pad_value,
            dtype=dtype,
        )
        for i, row in enumerate(rows):
            if row is not None and len(row) > 0:
                if trailing_shape:
                    row = row[..., : trailing_shape[0]]
                result[i, : len(row)] = row.astype(dtype, copy=False)
        return result

    boxes_np = _convert_sequence_to_numpy(
        boxes,
        default_dtype=np.float32,
        trailing_shape=(4,),
        preserve_uniform_shape=True,
    )
    labels_np = _convert_sequence_to_numpy(
        box_labels,
        default_dtype=np.int32,
        trailing_shape=(),
        max_num_boxes=boxes_np.shape[1],
    )
    return boxes_np, labels_np


@keras_hub_export(
    "keras_hub.models.SAM3PromptableConceptImageSegmenterPreprocessor"
)
class SAM3PromptableConceptImageSegmenterPreprocessor(Preprocessor):
    """SAM3 Promptable Concept Image Segmenter preprocessor.

    This preprocessing layer is meant for use with
    `keras_hub.models.SAM3PromptableConceptImageSegmenter`.

    Args:
        tokenizer: A `keras_hub.models.SAM3Tokenizer` instance.
        image_converter: A `keras_hub.layers.SAM3ImageConverter` instance.
        sequence_length: The length of the packed token_ids. Defaults to `32`.
        add_start_token: If `True`, the preprocessor will prepend the tokenizer
            start token to each input sequence. Defaults to `True`.
        add_end_token: If `True`, the preprocessor will append the tokenizer
            end token to each input sequence. Defaults to `True`.
        point_pad_value: int. The padding value for box prompts. Defaults to
            `-10`.

    Call arguments:
        x: A dictionary with the following keys:
            - images: A single image or a batch of images, of shape
              `(height, width, 3)` or `(batch_size, height, width, 3)`.
            - prompts: (optional) A string or a batch of strings containing the
              text prompts. If not provided, a default prompt will be used.
            - boxes: (optional) A tensor of shape `(num_boxes, 4)` or
              `(batch_size, num_boxes, 4)` containing box coordinates in
                `(x_min, y_min, x_max, y_max)` format. Coordinates should be in
                absolute pixel values. If not provided, no box prompts will be
                used. `-10` is used as the padding value.
            - box_labels: (optional) A tensor of shape `(num_boxes,)` or
              `(batch_size, num_boxes)` containing box labels. If not provided,
              no box labels will be used. `-10` is used as the padding value.

    Examples:

    ```python
    # Load the preprocessor from a preset.
    preprocessor = keras_hub.models.SAM3PromptableConceptImageSegmenterPreprocessor.from_preset(
        "sam3_pcs"
    )

    # Unbatched inputs, with one image and one text prompt.
    preprocessor(
        {
            "prompts": "ear",
            "images": np.ones((896, 896, 3), dtype="float32")
        }
    )

    # Unbatched inputs, with one image and one box prompt.
    preprocessor(
        {
            "boxes": [[0, 0, 300, 300]],
            "box_labels": [1],
            "images": np.ones((896, 896, 3), dtype="float32")
        }
    )

    # Batched inputs, one image per text prompt.
    preprocessor(
        {
            "prompts": [
                "ear",
                "head"
            ],
            "images": [
                np.ones((896, 896, 3), dtype="float32"),
                np.ones((896, 896, 3), dtype="float32")
            ]
        }
    )

    # Batched inputs, one image per box prompt.
    preprocessor(
        {
            "boxes": [
                [[0, 0, 300, 300]],
                [[50, 50, 100, 100]]
            ],
            "box_labels": [
                [1],
                [1]
            ],
            "images": [
                np.ones((896, 896, 3), dtype="float32"),
                np.ones((896, 896, 3), dtype="float32")
            ]
        }
    )

    # Different number of box prompts in every sample.
    preprocessor(
        {
            "boxes": [
                [[0, 0, 300, 300]],
                [[50, 50, 100, 100], [150, 150, 200, 200]]
            ],
            "box_labels": [
                [1],
                [1, 1]
            ],
            "images": [
                np.ones((896, 896, 3), dtype="float32"),
                np.ones((896, 896, 3), dtype="float32")
            ]
        }
    )

    # Apply preprocessing to a `tf.data.Dataset`.
    inputs = {
        "prompts": [
            "ear",
            "head",
        ],
        "images": np.ones((2, 896, 896, 3), dtype="float32")
    }
    ds = tf.data.Dataset.from_tensor_slices(inputs)
    ds = ds.map(preprocessor, num_parallel_calls=tf.data.AUTOTUNE)
    ```
    """  # noqa: E501

    backbone_cls = SAM3PromptableConceptBackbone
    tokenizer_cls = SAM3Tokenizer
    image_converter_cls = SAM3ImageConverter

    def __init__(
        self,
        tokenizer,
        image_converter,
        sequence_length=32,
        add_start_token=True,
        add_end_token=True,
        point_pad_value=-10,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.tokenizer = tokenizer
        self.packer = None
        self.image_converter = image_converter
        self.sequence_length = sequence_length
        self.add_start_token = add_start_token
        self.add_end_token = add_end_token
        self.point_pad_value = point_pad_value

    def build(self, input_shape):
        # Defer packer creation to `build()` so that we can be sure tokenizer
        # assets have loaded when restoring a saved model.
        self.packer = StartEndPacker(
            start_value=self.tokenizer.start_token_id,
            end_value=self.tokenizer.end_token_id,
            pad_value=self.tokenizer.pad_token_id,
            sequence_length=self.sequence_length,
            return_padding_mask=True,
        )
        self.built = True

    def _preprocess_boxes_tf(self, boxes, box_labels, height, width):
        def to_tf(x):
            if isinstance(x, (tf.Tensor, tf.RaggedTensor)):
                return x
            return tf.convert_to_tensor(convert_to_numpy(x))

        boxes, box_labels = to_tf(boxes), to_tf(box_labels)
        if isinstance(boxes, tf.RaggedTensor):
            max_num_boxes = tf.reduce_max(boxes.row_lengths(axis=1))
            boxes = boxes.to_tensor(
                shape=[None, max_num_boxes, 4],
                default_value=self.point_pad_value,
            )
            box_labels = box_labels.to_tensor(
                shape=[None, max_num_boxes],
                default_value=self.point_pad_value,
            )
        box_dtype = keras.backend.standardize_dtype(boxes.dtype)
        normalized_boxes = tf.stack(
            [
                boxes[..., 0] / tf.cast(width, box_dtype),
                boxes[..., 1] / tf.cast(height, box_dtype),
                boxes[..., 2] / tf.cast(width, box_dtype),
                boxes[..., 3] / tf.cast(height, box_dtype),
            ],
            axis=-1,
        )
        boxes = tf.where(
            tf.equal(tf.expand_dims(box_labels, axis=-1), self.point_pad_value),
            tf.fill(
                tf.shape(normalized_boxes),
                tf.cast(self.point_pad_value, normalized_boxes.dtype),
            ),
            normalized_boxes,
        )
        # XYXY to CXCYWH.
        boxes = tf.stack(
            [
                (boxes[..., 0] + boxes[..., 2]) / 2.0,
                (boxes[..., 1] + boxes[..., 3]) / 2.0,
                boxes[..., 2] - boxes[..., 0],
                boxes[..., 3] - boxes[..., 1],
            ],
            axis=-1,
        )
        # Add batch indices.
        batch_size = tf.shape(boxes)[0]
        batch_indices = tf.range(batch_size, dtype=boxes.dtype)
        batch_indices = tf.reshape(batch_indices, (batch_size, 1, 1))
        batch_indices = tf.tile(batch_indices, (1, tf.shape(boxes)[1], 1))
        boxes = tf.concat([batch_indices, boxes], axis=-1)
        return boxes, box_labels

    def _preprocess_boxes_python(self, boxes, box_labels, height, width):
        boxes, box_labels = _convert_boxes_and_labels_to_numpy(
            boxes, box_labels, self.point_pad_value
        )
        width_val = np.asarray(width, dtype=boxes.dtype)
        height_val = np.asarray(height, dtype=boxes.dtype)
        normalized_boxes = np.stack(
            [
                boxes[..., 0] / width_val,
                boxes[..., 1] / height_val,
                boxes[..., 2] / width_val,
                boxes[..., 3] / height_val,
            ],
            axis=-1,
        )
        pad_value = np.asarray(
            self.point_pad_value, dtype=normalized_boxes.dtype
        )
        boxes = np.where(
            box_labels[..., None] == self.point_pad_value,
            pad_value,
            normalized_boxes,
        )
        # XYXY to CXCYWH.
        two = np.asarray(2.0, dtype=boxes.dtype)
        boxes = np.stack(
            [
                (boxes[..., 0] + boxes[..., 2]) / two,
                (boxes[..., 1] + boxes[..., 3]) / two,
                boxes[..., 2] - boxes[..., 0],
                boxes[..., 3] - boxes[..., 1],
            ],
            axis=-1,
        )
        # Add batch indices.
        batch_size = boxes.shape[0]
        batch_indices = np.arange(batch_size, dtype=boxes.dtype)
        batch_indices = np.broadcast_to(
            batch_indices[:, None, None], (batch_size, boxes.shape[1], 1)
        )
        boxes = np.concatenate([batch_indices, boxes], axis=-1)
        return boxes, box_labels

    def _call_python(
        self,
        x,
        y=None,
        sample_weight=None,
        sequence_length=None,
    ):
        sequence_length = sequence_length or self.sequence_length

        images = x["images"]
        prompts = x.get("prompts", None)
        boxes, box_labels = x.get("boxes", None), x.get("box_labels", None)

        if isinstance(images, (list, tuple)):
            images = np.asarray([convert_to_numpy(img) for img in images])
        elif tf is not None and isinstance(images, tf.Tensor):
            images = convert_to_numpy(images)

        if prompts is not None:
            prompts = normalize_python_strings(prompts)

        # Convert to batched inputs.
        if len(images.shape) == 3:
            is_batched = False
            if isinstance(images, np.ndarray):
                images = np.expand_dims(images, axis=0)
            else:
                images = ops.expand_dims(images, axis=0)
            if prompts is not None and isinstance(prompts, str):
                prompts = [prompts]
            if boxes is not None:
                if box_labels is None:
                    raise ValueError(
                        "`box_labels` must be provided when `boxes` are "
                        "provided."
                    )
                if _is_unbatched_boxes(boxes):
                    boxes = [boxes]
                    box_labels = [box_labels]
        else:
            is_batched = True

        batch_size = images.shape[0]
        height = images.shape[1]
        width = images.shape[2]

        # Add placeholders if not provided.
        if prompts is None:
            prompts = ["visual"] * batch_size
        if boxes is None:
            boxes = np.zeros((batch_size, 0, 4), dtype="float32")
            box_labels = np.zeros((batch_size, 0), dtype="int32")

        # Tokenise the prompts and resize/normalize the images.
        if batch_size == 0:
            token_ids = np.zeros((0, sequence_length + 1), dtype="int32")
            padding_mask = np.zeros((0, sequence_length + 1), dtype="bool")
            with keras.device("cpu"):
                pixel_values = self.image_converter(_to_cpu_if_torch(images))
        else:
            prompts = self.tokenizer(prompts)
            token_ids, padding_mask = self.packer(
                prompts,
                sequence_length=sequence_length + 1,
                add_start_value=self.add_start_token,
                add_end_value=self.add_end_token,
            )
            pixel_values = self.image_converter(images)

        # Normalize the boxes.
        boxes, box_labels = self._preprocess_boxes_python(
            boxes, box_labels, height, width
        )

        if not is_batched:

            def _squeeze_batch_axis(v):
                if v.shape[0] != 1:
                    raise ValueError(
                        "Cannot squeeze batch axis of size "
                        f"{v.shape[0]} for unbatched input."
                    )
                if isinstance(v, np.ndarray):
                    return np.squeeze(v, axis=0)
                return ops.squeeze(v, axis=0)

            token_ids = _squeeze_batch_axis(token_ids)
            padding_mask = _squeeze_batch_axis(padding_mask)
            pixel_values = _squeeze_batch_axis(pixel_values)
            boxes = _squeeze_batch_axis(boxes)
            box_labels = _squeeze_batch_axis(box_labels)

        x = {
            "pixel_values": pixel_values,
            "token_ids": token_ids[..., :-1],
            "padding_mask": padding_mask[..., :-1],
            "boxes": boxes,
            "box_labels": box_labels,
        }
        x = convert_preprocessing_outputs_python(x)
        return keras.utils.pack_x_y_sample_weight(x, y, sample_weight)

    @preprocessing_function
    def _call_tf(
        self,
        x,
        y=None,
        sample_weight=None,
        sequence_length=None,
    ):
        sequence_length = sequence_length or self.sequence_length

        images = x["images"]
        prompts = x.get("prompts", None)
        boxes, box_labels = x.get("boxes", None), x.get("box_labels", None)

        if isinstance(prompts, tuple):
            prompts = tf.convert_to_tensor(list(prompts))

        # Convert to batched inputs.
        if len(images.shape) == 3:
            is_batched = False
            images = tf.expand_dims(images, axis=0)
            if prompts is not None and len(prompts.shape) == 0:
                prompts = tf.expand_dims(prompts, axis=0)
            if boxes is not None and len(boxes.shape) == 2:
                boxes = tf.expand_dims(boxes, axis=0)
                box_labels = tf.expand_dims(box_labels, axis=0)
        else:
            is_batched = True

        batch_size = tf.shape(images)[0]
        height = tf.shape(images)[1]
        width = tf.shape(images)[2]

        # Add placeholders if not provided.
        if prompts is None:
            prompts = tf.convert_to_tensor("visual")
            prompts = tf.tile(prompts[None], [batch_size])
        if boxes is None:
            boxes = tf.zeros((batch_size, 0, 4), dtype="float32")
            box_labels = tf.zeros((batch_size, 0), dtype="int32")

        # Tokenise the prompts.
        prompts = self.tokenizer(prompts)
        token_ids, padding_mask = self.packer(
            prompts,
            sequence_length=sequence_length + 1,
            add_start_value=self.add_start_token,
            add_end_value=self.add_end_token,
        )

        # Resize and normalize the images.
        pixel_values = self.image_converter(images)

        # Normalize the boxes.
        boxes, box_labels = self._preprocess_boxes_tf(
            boxes, box_labels, height, width
        )

        if not is_batched:
            token_ids = tf.squeeze(_to_cpu_if_torch(token_ids), axis=0)
            padding_mask = tf.squeeze(_to_cpu_if_torch(padding_mask), axis=0)
            pixel_values = tf.squeeze(_to_cpu_if_torch(pixel_values), axis=0)
            boxes = tf.squeeze(boxes, axis=0)
            box_labels = tf.squeeze(box_labels, axis=0)

        x = {
            "pixel_values": pixel_values,
            "token_ids": token_ids[..., :-1],
            "padding_mask": padding_mask[..., :-1],
            "boxes": boxes,
            "box_labels": box_labels,
        }
        return keras.utils.pack_x_y_sample_weight(x, y, sample_weight)

    def call(
        self,
        x,
        y=None,
        sample_weight=None,
        sequence_length=None,
    ):
        if self._use_tf_workflow():
            return self._call_tf(
                x,
                y=y,
                sample_weight=sample_weight,
                sequence_length=sequence_length,
            )
        return self._call_python(
            x,
            y=y,
            sample_weight=sample_weight,
            sequence_length=sequence_length,
        )

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "sequence_length": self.sequence_length,
                "add_start_token": self.add_start_token,
                "add_end_token": self.add_end_token,
                "point_pad_value": self.point_pad_value,
            }
        )
        return config

    @property
    def sequence_length(self):
        """The padded length of model input sequences."""
        return self._sequence_length

    @sequence_length.setter
    def sequence_length(self, value):
        self._sequence_length = value
        if self.packer is not None:
            self.packer.sequence_length = value

    @property
    def image_size(self):
        """Settable tuple of `(height, width)` ints. The output image shape."""
        if self.image_converter.resizing.height is None:
            return None
        return (
            self.image_converter.resizing.height,
            self.image_converter.resizing.width,
        )

    @image_size.setter
    def image_size(self, value):
        if value is None:
            value = (None, None)
        self.image_converter.resizing.height = value[0]
        self.image_converter.resizing.width = value[1]
