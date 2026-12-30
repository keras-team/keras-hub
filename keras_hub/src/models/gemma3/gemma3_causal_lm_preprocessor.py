import keras
import numpy as np

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.layers.preprocessing.multi_segment_packer import (
    MultiSegmentPacker,
)
from keras_hub.src.models.causal_lm_preprocessor import CausalLMPreprocessor
from keras_hub.src.models.gemma3.gemma3_backbone import Gemma3Backbone
from keras_hub.src.models.gemma3.gemma3_image_converter import (
    Gemma3ImageConverter,
)
from keras_hub.src.models.gemma3.gemma3_tokenizer import Gemma3Tokenizer
from keras_hub.src.utils.tensor_utils import canonicalize_python_string_inputs
from keras_hub.src.utils.tensor_utils import (
    convert_preprocessing_outputs_python,
)
from keras_hub.src.utils.tensor_utils import convert_to_numpy
from keras_hub.src.utils.tensor_utils import preprocessing_function
from keras_hub.src.utils.tensor_utils import strip_to_ragged
from keras_hub.src.utils.tensor_utils import strip_to_ragged_python
from keras_hub.src.utils.tensor_utils import tf


@keras_hub_export("keras_hub.models.Gemma3CausalLMPreprocessor")
class Gemma3CausalLMPreprocessor(CausalLMPreprocessor):
    """Gemma3 Causal LM preprocessor.

    This preprocessing layer is meant for use with
    `keras_hub.models.Gemma3CausalLM`. It can be configured in two ways:
    text-only and text + vision, based on whether the passed value of
    `image_converter` is None. For the former, it takes in batches of strings,
    whereas for the latter, it takes in batches of images and strings. It
    returns outputs in a `(x, y, sample_weight)` format, where the `y` label is
    the next token id in the `x` sequence. `sample_weight` is 0 for "prompt"
    tokens, and 1 for "response" tokens, so that the loss is computed only on
    the "response" tokens.

    For the text + vision case, this layer replaces instance of
    `<start_of_image>` token in the prompt with `num_vision_tokens_per_image`
    placeholder tokens. It also returns indices of where these vision tokens
    are present so that in the model, image embeddings can be placed in the
    right position in the sequence of text embeddings. Note that if
    `max_images_per_prompt` is 2, you can pass either 0, 1, 2 images per sample.
    The value 0 corresponds to text-only input.

    For use with generation, the layer also exposes two methods
    `generate_preprocess()` and `generate_postprocess()`. When this preprocessor
    is attached to a `keras_hub.models.Gemma3CausalLM` instance, these methods
    will be called implicitly in `generate()`. They can also be called
    standalone (e.g. to precompute preprocessing inputs for generation in a
    separate process).

    Args:
        tokenizer: A `keras_hub.models.Gemma3Tokenizer` instance.
        image_converter: A `keras_hub.layers.ImageConverter` instance. Defaults
            to `None`.
        sequence_length: The length of the packed inputs. Defaults to 1024.
        add_start_token: If `True`, the preprocessor will prepend the tokenizer
            start token to each input sequence. Defaults to `True`.
        add_end_token: If `True`, the preprocessor will append the tokenizer
            end token to each input sequence. Defaults to `True`.
        max_images_per_prompt: int. Permissible number of images per sample in
            the batch. Defaults to 2.
        num_vision_tokens_per_image: int. Number of vision placeholder tokens
            per image. Defaults to 256.

    Call arguments:
        x: A dict with `"prompts"`, `"responses"`, and optional `"images"`
            (accepting strings, lists, NumPy arrays, or tensors).
        y: Label data. Should always be `None` as the layer generates labels.
        sample_weight: Label weights. Should always be `None` as the layer
            generates label weights.
        sequence_length: Pass to override the configured `sequence_length` of
            the layer.

    Examples:
    ```python
    # === Language Gemma3 model ===
    # Load the preprocessor from a preset.
    preprocessor = keras_hub.models.Gemma3CausalLMPreprocessor.from_preset(
        "gemma3_instruct_1b"
    )

    # Unbatched inputs.
    preprocessor(
        {
            "prompts": "What is the capital of India?",
            "responses": "New Delhi",
        }
    )

    # Batched inputs.
    preprocessor(
        {
            "prompts": [
                "What is the capital of India?",
                "What is the capital of Spain?"
            ],
            "responses": ["New Delhi", "Madrid"],
        }
    )

    # Apply preprocessing to a `tf.data.Dataset`.
    features = {
        "prompts": [
            "What is the capital of India?",
            "What is the capital of Spain?"
        ],
        "responses": ["New Delhi", "Madrid"],
    }

    ds = tf.data.Dataset.from_tensor_slices(features)
    ds = ds.map(preprocessor, num_parallel_calls=tf.data.AUTOTUNE)

    # Prepare tokens for generation (no end token).
    preprocessor.generate_preprocess(["The quick brown fox jumped."])

    # Map generation outputs back to strings.
    preprocessor.generate_postprocess({
        'token_ids': np.array([[2, 818, 3823, 8864, 37423, 32694, 236761, 0]]),
        'padding_mask': np.array([[ 1, 1, 1, 1, 1, 1, 1, 0]]),
    })

    # === Vision and Language Gemma3 model ===
    # Load the preprocessor from a preset.
    preprocessor = keras_hub.models.Gemma3CausalLMPreprocessor.from_preset(
        "gemma3_instruct_4b"
    )

    # text-only inputs (unbatched)
    preprocessor(
        {
            "prompts": "What is the capital of India?",
            "responses": "New Delhi",
        }
    )

    # text-only inputs (batched)
    preprocessor(
        {
            "prompts": [
                "What is the capital of India?",
                "What is the capital of Spain?"
            ],
            "responses": ["New Delhi", "Madrid"],
        }
    )

    # Unbatched inputs, with one image.
    preprocessor(
        {
            "prompts": "this is a lily <start_of_image>",
            "responses": "pristine!",
            "images": np.ones((896, 896, 3), dtype="float32")
        }
    )

    # Unbatched inputs, with two images.
    preprocessor(
        {
            "prompts": "lily: <start_of_image>, sunflower: <start_of_image>",
            "responses": "pristine!",
            "images": [
                np.ones((896, 896, 3), dtype="float32"),
                np.ones((896, 896, 3), dtype="float32")
            ],
        }
    )

    # Batched inputs, one image per prompt.
    preprocessor(
        {
            "prompts": [
                "this is a lily: <start_of_image>",
                "this is a sunflower: <start_of_image>"
            ],
            "responses": ["pristine!", "radiant!"],
            "images": [
                np.ones((896, 896, 3), dtype="float32"),
                np.ones((896, 896, 3), dtype="float32")
            ]
        }
    )

    # Can also be written this way.
    preprocessor(
        {
            "prompts": [
                "this is a lily: <start_of_image>",
                "this is a sunflower: <start_of_image>"
            ],
            "responses": ["pristine!", "radiant!"],
            "images": [
                [np.ones((896, 896, 3), dtype="float32")],
                [np.ones((896, 896, 3), dtype="float32")]
            ]
        }
    )

    # Different number of images in every sample.
    preprocessor(
        {
            "prompts": [
                "Who is this singer: <start_of_image>?",
                "Who are these musicians <start_of_image>, <start_of_image>?"
            ],
            "responses": ["Arijit Singh", "John Lennon, Paul Mccartney"],
            "images": [
                [
                    np.ones((896, 896, 3), dtype="float32"),
                    np.ones((896, 896, 3), dtype="float32")
                ],
                [np.ones((896, 896, 3), dtype="float32")]
            ]
        }
    )

    # Apply preprocessing to a `tf.data.Dataset`.
    inputs = {
        "prompts": [
            "Who are these two: <start_of_image>, <start_of_image>",
            "Who is this: <start_of_image>?",
            "What is the capital of India?"
        ],
        "responses": [
            "John Lennon, Paul Mccartney",
            "Arijit Singh",
            "New Delhi"
        ],
        "images": (
            tf.ragged.constant(
                [
                    [np.ones((10, 10, 3)), np.ones((10, 10, 3))],
                    [np.ones((10, 10, 3))],
                    [],
                ]
            )
        )
    }
    ds = tf.data.Dataset.from_tensor_slices(inputs)
    ds = ds.map(preprocessor, num_parallel_calls=tf.data.AUTOTUNE)
    ```
    """

    backbone_cls = Gemma3Backbone
    tokenizer_cls = Gemma3Tokenizer
    image_converter_cls = Gemma3ImageConverter

    def __init__(
        self,
        tokenizer,
        image_converter=None,
        sequence_length=1024,
        add_start_token=True,
        add_end_token=True,
        max_images_per_prompt=2,
        num_vision_tokens_per_image=256,
        **kwargs,
    ):
        super().__init__(
            tokenizer=tokenizer,
            sequence_length=sequence_length,
            add_start_token=add_start_token,
            add_end_token=add_end_token,
            **kwargs,
        )

        # Ensure `max_images_per_prompt * num_vision_tokens_per_image` is
        # greater than `sequence_length`.
        if (
            image_converter is not None
            and sequence_length
            <= max_images_per_prompt * num_vision_tokens_per_image
        ):
            raise ValueError(
                "`sequence_length` should be greater than "
                "`max_images_per_prompt * num_vision_tokens_per_image`."
                f"Received: `sequence_length` = {sequence_length}"
                f"`max_images_per_prompt` = {max_images_per_prompt}"
                "`num_vision_tokens_per_image` = "
                f"{num_vision_tokens_per_image}"
            )

        self.image_converter = image_converter
        self.max_images_per_prompt = max_images_per_prompt
        self.num_vision_tokens_per_image = num_vision_tokens_per_image

        # The preprocessor and model are "text-only" if `self.image_converter`
        # is `None`.
        self.text_only_model = self.image_converter is None

        if self.text_only_model:
            self.image_placeholder = None
            self.start_of_image_token = None
            self.end_of_image_token = None
        else:
            self.image_placeholder = self.tokenizer.image_placeholder
            self.start_of_image_token = self.tokenizer.start_of_image_token
            self.end_of_image_token = self.tokenizer.end_of_image_token

    def build(self, input_shape):
        # Defer packer creation to `build()` so that we can be sure tokenizer
        # assets have loaded when restoring a saved model.
        self.packer = MultiSegmentPacker(
            start_value=self.tokenizer.start_token_id,
            end_value=self.tokenizer.end_token_id,
            pad_value=self.tokenizer.pad_token_id,
            sep_value=[],
            sequence_length=self.sequence_length,
        )
        self.built = True

    def _image_token_replacement(self):
        return (
            f"\n\n{self.start_of_image_token}"
            + self.image_placeholder * self.num_vision_tokens_per_image
            + f"{self.end_of_image_token}\n\n"
        )

    def _ids_to_strip(self):
        # We do not want to strip SoI token because it is provided by the user.
        return [
            token_id
            for token_id in self.tokenizer.special_token_ids
            if token_id != self.tokenizer.start_of_image_token_id
        ]

    def _canonicalize_text_python(self, text, name="prompts"):
        texts, batched, outer_shape = canonicalize_python_string_inputs(text)
        if outer_shape is not None:
            raise ValueError(
                "Expected rank-0 or rank-1 string inputs. "
                f"Received outer shape: {outer_shape}"
            )
        if batched and len(texts) == 0:
            raise ValueError(f"`{name}` cannot be empty.")
        return texts, batched

    def _validate_text_pair_python(self, prompts, responses):
        prompts, batched = self._canonicalize_text_python(
            prompts, name="prompts"
        )
        responses, responses_batched = self._canonicalize_text_python(
            responses, name="responses"
        )
        if batched != responses_batched:
            raise ValueError(
                "`prompts` and `responses` must have the same rank "
                "(both batched or both unbatched)."
            )
        if len(prompts) != len(responses):
            raise ValueError(
                "`prompts` and `responses` must have the same length. "
                f"Received: len(prompts)={len(prompts)}, "
                f"len(responses)={len(responses)}."
            )
        return prompts, responses, batched

    def _check_non_empty_prompts_tf(self, prompts):
        if (isinstance(prompts, (list, tuple)) and len(prompts) == 0) or (
            hasattr(prompts, "shape")
            and len(prompts.shape) == 1
            and prompts.shape[0] == 0
        ):
            raise ValueError("`prompts` cannot be empty.")
        if (
            isinstance(prompts, tf.Tensor)
            and prompts.shape.rank == 1
            and prompts.shape[0] is None
        ):
            with tf.control_dependencies(
                [
                    tf.debugging.assert_positive(
                        tf.shape(prompts)[0],
                        message="`prompts` cannot be empty.",
                    )
                ]
            ):
                prompts = tf.identity(prompts)
        return prompts

    def _get_vision_indices_python(self, vision_mask):
        mask = convert_to_numpy(vision_mask).astype(bool)
        max_tokens = (
            self.max_images_per_prompt * self.num_vision_tokens_per_image
        )
        indices = np.zeros((mask.shape[0], max_tokens), dtype="int32")
        for i in range(mask.shape[0]):
            pos = np.flatnonzero(mask[i])[:max_tokens]
            indices[i, : len(pos)] = pos
        return indices

    def _get_vision_indices_tf(self, vision_mask):
        """Computes indices given vision mask, and pads with 0.

        If `vision_mask` is

        ```
        [
            [False, True, True], [False, True, False], [False, False, False]
        ]
        ```

        , then the output will be:

        ```
        [
            [1, 2, 0], [1, 0, 0], [0, 0, 0]
        ]
        ```
        """
        batch_size, sequence_length = vision_mask.shape

        vision_mask_flattened = tf.reshape(vision_mask, [-1])
        vision_indices = tf.where(vision_mask_flattened)[..., 0]
        vision_indices = tf.cast(vision_indices, dtype=tf.int32)

        row_lengths = tf.math.reduce_sum(
            tf.cast(vision_mask, dtype=vision_indices.dtype), axis=1
        )

        batched_vision_indices = tf.RaggedTensor.from_row_lengths(
            values=vision_indices,
            row_lengths=row_lengths,
        )

        to_subtract = tf.math.scalar_mul(
            scalar=tf.cast(sequence_length, dtype=tf.int32),
            x=tf.range(
                start=0,
                limit=tf.shape(vision_mask)[0],
                dtype=tf.int32,
            ),
        )

        # All indices should be independent of other samples in the batch. If
        # not, and if we do sharding along the batch dimension for data
        # parallel, things might get weird.
        batched_vision_indices = tf.math.subtract(
            batched_vision_indices,
            tf.expand_dims(to_subtract, axis=-1),
        )

        # Pad the indices.
        batched_vision_indices = batched_vision_indices.to_tensor(
            shape=[
                batch_size,
                self.max_images_per_prompt * self.num_vision_tokens_per_image,
            ],
            default_value=0,
        )
        return batched_vision_indices

    def _format_output_python(
        self,
        images,
        token_ids,
        vision_mask,
        response_mask,
        padding_mask,
        return_labels=False,
        text_only_input=False,
        batched=False,
    ):
        if return_labels:
            # Target `y` will be the next token.
            y = token_ids[..., 1:]
            # Only compute the loss for labels in the response.
            sample_weight = response_mask[..., 1:]

            # The last token does not have a next token. So, remove it.
            token_ids = token_ids[..., :-1]
            vision_mask = vision_mask[..., :-1]
            response_mask = response_mask[..., :-1]
            padding_mask = padding_mask[..., :-1]

        batch_size = vision_mask.shape[0]

        if text_only_input:
            vision_indices = np.ones((batch_size, 0), dtype="int32")
        else:
            vision_indices = self._get_vision_indices_python(
                vision_mask=vision_mask
            )

        x = {
            # Image
            "images": images if batched else np.squeeze(images, axis=0),
            # Text
            "token_ids": (
                token_ids if batched else np.squeeze(token_ids, axis=0)
            ),
            "vision_indices": (
                vision_indices
                if batched
                else np.squeeze(vision_indices, axis=0)
            ),
            "vision_mask": (
                vision_mask if batched else np.squeeze(vision_mask, axis=0)
            ),
            "padding_mask": (
                padding_mask if batched else np.squeeze(padding_mask, axis=0)
            ),
        }

        if return_labels:
            if not batched:
                y = np.squeeze(y, axis=0)
                sample_weight = np.squeeze(sample_weight, axis=0)

            return convert_preprocessing_outputs_python(
                keras.utils.pack_x_y_sample_weight(x, y, sample_weight)
            )
        else:
            return convert_preprocessing_outputs_python(x)

    def _format_output_tf(
        self,
        images,
        token_ids,
        vision_mask,
        response_mask,
        padding_mask,
        return_labels=False,
        text_only_input=False,
        batched=False,
    ):
        if return_labels:
            # Target `y` will be the next token.
            y = token_ids[..., 1:]
            # Only compute the loss for labels in the response.
            sample_weight = response_mask[..., 1:]

            # The last token does not have a next token. So, remove it.
            token_ids = token_ids[..., :-1]
            vision_mask = vision_mask[..., :-1]
            response_mask = response_mask[..., :-1]
            padding_mask = padding_mask[..., :-1]

        batch_size = tf.shape(vision_mask)[0]

        if text_only_input:
            vision_indices = tf.ones(
                shape=[
                    batch_size,
                    0,
                ],
                dtype=tf.int32,
            )
        else:
            vision_indices = self._get_vision_indices_tf(
                vision_mask=vision_mask
            )

        x = {
            # Image
            "images": images if batched else tf.squeeze(images, axis=0),
            # Text
            "token_ids": (
                token_ids if batched else tf.squeeze(token_ids, axis=0)
            ),
            "vision_indices": (
                vision_indices
                if batched
                else tf.squeeze(vision_indices, axis=0)
            ),
            # This mask is redundant information. But easier to compute it here
            # than the model forward pass.
            "vision_mask": (
                vision_mask if batched else tf.squeeze(vision_mask, axis=0)
            ),
            "padding_mask": (
                padding_mask if batched else tf.squeeze(padding_mask, axis=0)
            ),
        }

        if return_labels:
            if not batched:
                y = tf.squeeze(y, axis=0)
                sample_weight = tf.squeeze(sample_weight, 0)

            return keras.utils.pack_x_y_sample_weight(x, y, sample_weight)
        else:
            return x

    def _run_image_converter_tf(self, batch):
        images = self.image_converter(batch)
        # Inside a Grain pipeline the image converter returns NumPy arrays,
        # otherwise torch tensors which may live on an accelerator.
        if keras.config.backend() == "torch" and keras.ops.is_tensor(images):
            images = images.cpu()
        return tf.convert_to_tensor(images)

    def _unpack_images_python(self, images, batched):
        def _is_array_or_tensor(x):
            return (
                isinstance(x, np.ndarray)
                or keras.ops.is_tensor(x)
                or (tf is not None and isinstance(x, tf.Tensor))
            )

        def _is_image_item(x):
            if _is_array_or_tensor(x):
                return len(x.shape) == 3
            cur = x
            for _ in range(3):
                if not isinstance(cur, (list, tuple)) or len(cur) == 0:
                    return False
                cur = cur[0]
            return isinstance(cur, (int, float, np.number))

        def _unpack_dense(x, batched):
            if isinstance(x, (list, tuple)):
                x = keras.tree.map_structure(convert_to_numpy, x)
            arr = convert_to_numpy(x)
            if not batched:
                if arr.ndim == 3:
                    return [[arr]]
                if arr.ndim == 4:
                    return [list(arr)]
                raise ValueError(
                    "Unbatched `images` must have rank 3 or 4. "
                    f"Received shape: {arr.shape}"
                )
            if arr.ndim == 4:
                return [[img] for img in arr]
            if arr.ndim == 5:
                return [list(row) for row in arr]
            raise ValueError(
                "Batched `images` must have rank 4 or 5. "
                f"Received shape: {arr.shape}"
            )

        if tf is not None and isinstance(images, tf.RaggedTensor):
            rank = images.shape.rank
            if not batched:
                if rank == 3:
                    return [[images.to_tensor().numpy()]]
                if rank == 4:
                    return [
                        [
                            img.to_tensor().numpy()
                            if isinstance(img, tf.RaggedTensor)
                            else img.numpy()
                            for img in images
                        ]
                    ]
                raise ValueError(
                    "Unbatched `images` must have rank 3 or 4. "
                    f"Received shape: {images.shape}"
                )
            if rank == 4:
                return [
                    [
                        img.to_tensor().numpy()
                        if isinstance(img, tf.RaggedTensor)
                        else img.numpy()
                    ]
                    for img in images
                ]
            if rank == 5:
                return [
                    [
                        img.to_tensor().numpy()
                        if isinstance(img, tf.RaggedTensor)
                        else img.numpy()
                        for img in row
                    ]
                    for row in images
                ]
            raise ValueError(
                "Batched `images` must have rank 4 or 5. "
                f"Received shape: {images.shape}"
            )

        if _is_array_or_tensor(images):
            return _unpack_dense(images, batched)

        if isinstance(images, (list, tuple)):
            if len(images) == 0:
                raise ValueError("`images` cannot be empty.")
            if not batched:
                if _is_image_item(images[0]):
                    return [list(images)]
                return _unpack_dense(images, batched=False)
            if _is_image_item(images[0]):
                return [[img] for img in images]
            if (
                isinstance(images[0], (list, tuple))
                and (len(images[0]) == 0 or _is_image_item(images[0][0]))
            ) or (_is_array_or_tensor(images[0]) and len(images[0].shape) == 4):
                return [
                    list(convert_to_numpy(row))
                    if _is_array_or_tensor(row)
                    else list(row)
                    for row in images
                ]
            return _unpack_dense(images, batched=True)

        raise ValueError(
            "`images` should be a list, ragged tensor, dense tensor."
            f"Received: `type(images)` = {type(images)}"
        )

    def _preprocess_images_python(self, images, batched, batch_size):
        desired_height, desired_width = self.image_converter.image_size
        rows = self._unpack_images_python(images, batched)
        if len(rows) != batch_size:
            raise ValueError(
                "`images` batch size must match `prompts` batch size. "
                f"Received: {len(rows)} image rows for {batch_size} prompts."
            )

        # Convert every leaf to CPU NumPy before checking shapes or resizing.
        np_rows = []
        for row in rows:
            np_row = []
            for img in row:
                img = convert_to_numpy(img)
                if img.ndim != 3 or img.shape[-1] != 3:
                    raise ValueError(
                        "Each image must have shape (H, W, 3). "
                        f"Received shape: {img.shape}"
                    )
                np_row.append(img)
            np_rows.append(np_row)

        # Detect jagged Python lists and determine the common input dtype
        # across all rows and images BEFORE slicing to `max_images_per_prompt`,
        # matching `tf.ragged.constant`'s dtype inference.
        is_list_input = isinstance(images, (list, tuple))
        is_jagged_list = False
        if is_list_input:
            row_lengths = {len(row) for row in np_rows}
            shapes = {img.shape for row in np_rows for img in row}
            is_jagged_list = len(row_lengths) > 1 or len(shapes) > 1

        all_dtypes = [img.dtype for row in np_rows for img in row]
        if not all_dtypes:
            common_in_dtype = np.dtype("float32")
        elif any(keras.backend.is_float_dtype(d) for d in all_dtypes):
            common_in_dtype = np.dtype("float32")
        elif is_list_input and (
            any(d == np.int64 for d in all_dtypes)
            or is_jagged_list
            or len(set(all_dtypes)) > 1
        ):
            common_in_dtype = np.dtype("int32")
        else:
            common_in_dtype = all_dtypes[0]

        sliced_rows = [row[: self.max_images_per_prompt] for row in np_rows]
        flat_imgs = [
            img.astype(common_in_dtype) if img.dtype != common_in_dtype else img
            for row in sliced_rows
            for img in row
        ]
        needs_padding = any(
            len(row) < self.max_images_per_prompt for row in sliced_rows
        )
        out_shape = (
            len(sliced_rows),
            self.max_images_per_prompt,
            desired_height,
            desired_width,
            3,
        )
        if flat_imgs and len({img.shape for img in flat_imgs}) == 1:
            converted_flat = convert_to_numpy(
                self.image_converter(np.stack(flat_imgs, axis=0))
            )
            if not needs_padding:
                return converted_flat.reshape(out_shape)
        else:
            converted_flat = [
                convert_to_numpy(
                    self.image_converter(np.expand_dims(img, axis=0))
                )[0]
                for img in flat_imgs
            ]

        if needs_padding:
            empty_slot = convert_to_numpy(
                self.image_converter(
                    np.zeros((1, 1, 1, 3), dtype=common_in_dtype)
                )
            )[0]
            out = np.broadcast_to(empty_slot, out_shape).copy()
        else:
            out_dtype = (
                converted_flat[0].dtype
                if len(converted_flat) > 0
                else self.image_converter.compute_dtype
            )
            out = np.empty(out_shape, dtype=out_dtype)

        idx = 0
        for i, row in enumerate(sliced_rows):
            for j in range(len(row)):
                out[i, j] = converted_flat[idx]
                idx += 1
        return out

    def _preprocess_images_tf(self, images, batched, batch_size):
        desired_height = self.image_converter.image_size[0]
        desired_width = self.image_converter.image_size[1]

        # Images can be lists/ragged tensors. We need to pad them/truncate them.
        if isinstance(images, list):
            images = tf.ragged.constant(images)
        elif isinstance(images, tf.RaggedTensor):
            pass
        elif isinstance(images, (np.ndarray, tf.Tensor)):
            images = tf.convert_to_tensor(images)
        else:
            # Attempt to convert anyway. This handles the case where
            # the inputs might be `jax.Array`, `torch.Tensor`. To check the
            # type, we will have to import all three frameworks, which is
            # undesirable.
            try:
                if keras.ops.is_tensor(images):
                    images = tf.convert_to_tensor(convert_to_numpy(images))
                else:
                    images = tf.RaggedTensor.from_tensor(images)
            except:  # noqa: E722
                raise ValueError(
                    "`images` should be a list, ragged tensor, dense tensor."
                    f"Received: `type(images)` = {type(images)}"
                )

        is_ragged = isinstance(images, tf.RaggedTensor)
        if batched and images.shape.rank == 3:
            raise ValueError(
                "Batched `images` must have rank 4 or 5. "
                f"Received shape: {images.shape}"
            )
        if not is_ragged:
            images = tf.RaggedTensor.from_tensor(images)
        if not batched:
            images = tf.expand_dims(images, axis=0)

        # If the input is a list of images, instead of list of lists of images.
        if len(images.shape) == 4:
            images = tf.expand_dims(images, axis=1)

        static_image_batch = images.shape[0]
        static_prompt_batch = tf.get_static_value(batch_size)
        if static_image_batch is not None and static_prompt_batch is not None:
            if int(static_image_batch) != int(static_prompt_batch):
                raise ValueError(
                    "`images` batch size must match `prompts` batch size. "
                    f"Received: {int(static_image_batch)} image rows for "
                    f"{int(static_prompt_batch)} prompts."
                )
        else:
            with tf.control_dependencies(
                [
                    tf.debugging.assert_equal(
                        images.nrows(out_type=tf.int32),
                        tf.cast(batch_size, tf.int32),
                        message=(
                            "`images` batch size must match `prompts` "
                            "batch size."
                        ),
                    )
                ]
            ):
                images = images.with_values(tf.identity(images.values))

        if not is_ragged:
            # Convert to dense tensor.
            images = images.to_tensor(
                shape=[None, self.max_images_per_prompt, None, None, 3],
                default_value=0,
            )

            # Resize, rescale, etc. the images.
            original_images_shape = tf.shape(images)

            # Before passing through image converter, we need to collapse the
            # first two dimensions (`batch_size`, `max_images_per_prompt`) into
            # one.
            images = tf.reshape(
                images,
                [
                    -1,
                    original_images_shape[-3],
                    original_images_shape[-2],
                    original_images_shape[-1],
                ],
            )
            images = self._run_image_converter_tf(images)

            # Recover the rank.
            images = tf.reshape(
                images,
                [
                    original_images_shape[0],
                    self.max_images_per_prompt,
                    desired_height,
                    desired_width,
                    original_images_shape[-1],
                ],
            )
            return images

        if len(images.shape) != 5:
            # Let `to_tensor` raise TensorFlow's shape-mismatch error for
            # malformed empty nested lists such as `[[]]` / `[[], []]`.
            images.to_tensor(
                shape=[None, self.max_images_per_prompt, None, None, 3],
                default_value=0,
            )

        empty_slot = self._run_image_converter_tf(
            tf.zeros([1, 1, 1, 3], dtype=images.dtype)
        )[0]
        images = images[:, : self.max_images_per_prompt]
        row_lengths = images.row_lengths()
        flat_images = images.values

        def convert_one(img):
            if isinstance(img, tf.RaggedTensor):
                img = img.to_tensor()
            converted = self._run_image_converter_tf(tf.expand_dims(img, 0))
            return tf.squeeze(converted, axis=0)

        converted = tf.map_fn(
            convert_one,
            flat_images,
            fn_output_signature=tf.TensorSpec(
                shape=[desired_height, desired_width, 3],
                dtype=empty_slot.dtype,
            ),
        )
        batched_images = tf.RaggedTensor.from_row_lengths(
            values=converted,
            row_lengths=row_lengths,
        )
        return batched_images.to_tensor(
            shape=[
                None,
                self.max_images_per_prompt,
                desired_height,
                desired_width,
                3,
            ],
            default_value=empty_slot,
        )

    def _format_multimodal_output_python(
        self,
        images,
        token_ids,
        response_mask,
        padding_mask,
        batched,
        return_labels,
    ):
        batch_size = token_ids.shape[0]
        desired_height = self.image_converter.image_size[0]
        desired_width = self.image_converter.image_size[1]
        if images is None:
            images = np.ones(
                (batch_size, 0, desired_height, desired_width, 3),
                dtype="float32",
            )
            vision_mask = np.zeros_like(token_ids, dtype=bool)
            return self._format_output_python(
                images=images,
                token_ids=token_ids,
                vision_mask=vision_mask,
                response_mask=response_mask,
                padding_mask=padding_mask,
                return_labels=return_labels,
                text_only_input=True,
                batched=batched,
            )

        images = self._preprocess_images_python(
            images=images, batched=batched, batch_size=batch_size
        )
        vision_mask = token_ids == self.tokenizer.image_placeholder_id
        return self._format_output_python(
            images=images,
            token_ids=token_ids,
            vision_mask=vision_mask,
            response_mask=response_mask,
            padding_mask=padding_mask,
            return_labels=return_labels,
            text_only_input=False,
            batched=batched,
        )

    def _call_python(
        self,
        x,
        y=None,
        sample_weight=None,
        sequence_length=None,
    ):
        sequence_length = sequence_length or self.sequence_length

        # Extract text part of the input.
        prompts, responses, batched = self._validate_text_pair_python(
            x["prompts"], x["responses"]
        )

        images = x.get("images", None)
        if self.text_only_model and images is not None:
            raise ValueError(
                "The initialized preprocessor/model is text-only, but "
                " `images` is not `None`."
            )

        if not self.text_only_model:
            replacement = self._image_token_replacement()
            prompts = [
                p.replace(self.start_of_image_token, replacement)
                for p in prompts
            ]

        prompts = self.tokenizer(prompts)
        responses = self.tokenizer(responses)

        token_ids, segment_ids = self.packer(
            (prompts, responses),
            sequence_length=sequence_length + 1,
            add_start_value=self.add_start_token,
            add_end_value=self.add_end_token,
        )
        token_ids = convert_to_numpy(token_ids)
        segment_ids = convert_to_numpy(segment_ids)
        response_mask = segment_ids == 1
        padding_mask = token_ids != self.tokenizer.pad_token_id

        if self.text_only_model:
            x_out = {
                "token_ids": token_ids[..., :-1],
                "padding_mask": padding_mask[..., :-1],
            }
            y_out = token_ids[..., 1:]
            sw_out = response_mask[..., 1:]

            if not batched:
                x_out["token_ids"] = np.squeeze(x_out["token_ids"], axis=0)
                x_out["padding_mask"] = np.squeeze(
                    x_out["padding_mask"], axis=0
                )
                y_out = np.squeeze(y_out, axis=0)
                sw_out = np.squeeze(sw_out, axis=0)

            return convert_preprocessing_outputs_python(
                keras.utils.pack_x_y_sample_weight(x_out, y_out, sw_out)
            )

        return self._format_multimodal_output_python(
            images=images,
            token_ids=token_ids,
            response_mask=response_mask,
            padding_mask=padding_mask,
            batched=batched,
            return_labels=True,
        )

    @preprocessing_function
    def _call_tf(
        self,
        x,
        y=None,
        sample_weight=None,
        sequence_length=None,
    ):
        sequence_length = sequence_length or self.sequence_length

        # === Input extraction and validation ===

        # Extract text part of the input.
        prompts, responses = x["prompts"], x["responses"]
        prompts = self._check_non_empty_prompts_tf(prompts)
        tf.debugging.assert_shapes([(prompts, ("N",)), (responses, ("N",))])

        # Find out if the input is batched/not batched. Uprank if not batched.
        # In other preprocessors, we don't have to do this, but here, all
        # the following logic (indices, etc.) uses tensors with a batch dim.
        # We will squeeze these back at the end.
        batched = True
        if isinstance(prompts, str):
            batched = False
            prompts = [prompts]
            responses = [responses]
        if isinstance(prompts, tf.Tensor) and len(prompts.shape) == 0:
            batched = False
            prompts = tf.expand_dims(prompts, axis=0)
            responses = tf.expand_dims(responses, axis=0)

        # Extract images from the input.
        images = x.get("images", None)

        # There are 8 cases, based on values of
        # a = `self.text_only_model`, b = `images` is `None`, and whether
        # c = `<start_of_image>` token is present in `prompts`.
        # F F F, F F T -> Raise error if #`<start_of_image>` <0,  or
        # > `max_images_per_prompt`.
        # F T F -> Return empty images and vision indices
        # F T T -> Return empty images and vision indices to the model.
        # T F F, T F T -> Raise error.
        # T T F -> Only token IDs and padding mask are returned.
        # T T T -> Only token IDs and padding mask are returned.

        if self.text_only_model and images is not None:
            raise ValueError(
                "The initialized preprocessor/model is text-only, but "
                " `images` is not `None`."
            )

        # Add image placeholder tokens. Replace `"<start_of_image>"` in
        # prompts with
        # `"\n\n<start_of_image> <img> * 256 <end_of_image>\n\n"`.
        if not self.text_only_model:
            prompts = tf.strings.regex_replace(
                prompts,
                self.start_of_image_token,
                self._image_token_replacement(),
            )

        # === Tokenization, padding, etc. ===

        # Tokenise the inputs.
        prompts = self.tokenizer(prompts)
        responses = self.tokenizer(responses)

        # Padding.
        token_ids, segment_ids = self.packer(
            (prompts, responses),
            sequence_length=sequence_length + 1,
            add_start_value=self.add_start_token,
            add_end_value=self.add_end_token,
        )
        response_mask = segment_ids == 1
        padding_mask = token_ids != self.tokenizer.pad_token_id

        # === Text Model ===
        if self.text_only_model:
            # The last token does not have a next token, so we truncate it out.
            x = {
                "token_ids": token_ids[..., :-1],
                "padding_mask": padding_mask[..., :-1],
            }

            # Target `y` will be the next token.
            y = token_ids[..., 1:]
            # Only compute the loss for labels in the response.
            sample_weight = response_mask[..., 1:]

            # Squeeze if not batched.
            if not batched:
                x["token_ids"] = tf.squeeze(x["token_ids"], axis=0)
                x["padding_mask"] = tf.squeeze(x["padding_mask"], axis=0)
                y = tf.squeeze(y, axis=0)
                sample_weight = tf.squeeze(sample_weight, axis=0)

            return keras.utils.pack_x_y_sample_weight(x, y, sample_weight)

        # === Vision processing ===

        batch_size = tf.shape(token_ids)[0]
        desired_height = self.image_converter.image_size[0]
        desired_width = self.image_converter.image_size[1]
        if images is None:
            # == Branch: vision model, with `None` value for `images` ==

            # To handle the text-only input case, we need to pass an empty
            # tensor so as to skip the vision layers of the model.

            # TODO: Once functional models accept `None` inputs, consider
            # passing this as `None` directly.
            images = tf.ones(
                shape=[
                    batch_size,
                    0,
                    desired_height,
                    desired_width,
                    3,
                ],
                dtype="float32",
            )

            vision_mask = tf.zeros_like(token_ids, dtype=bool)

            return self._format_output_tf(
                images=images,
                token_ids=token_ids,
                vision_mask=vision_mask,
                response_mask=response_mask,
                padding_mask=padding_mask,
                return_labels=True,
                text_only_input=True,
                batched=batched,
            )

        # == Branch: vision model, with non-`None` value for `images` ==

        images = self._preprocess_images_tf(
            images=images, batched=batched, batch_size=batch_size
        )

        vision_mask = token_ids == self.tokenizer.image_placeholder_id

        return self._format_output_tf(
            images=images,
            token_ids=token_ids,
            vision_mask=vision_mask,
            response_mask=response_mask,
            padding_mask=padding_mask,
            return_labels=True,
            text_only_input=False,
            batched=batched,
        )

    def _generate_preprocess_python(
        self,
        x,
        sequence_length=None,
    ):
        if not self.built:
            self.build(None)

        if isinstance(x, dict):
            images = x.get("images", None)
            responses = x.get("responses", None)
            prompts = x["prompts"]
        else:
            images = None
            responses = None
            prompts = x

        if responses is not None:
            prompts, responses, batched = self._validate_text_pair_python(
                prompts, responses
            )
        else:
            prompts, batched = self._canonicalize_text_python(
                prompts, name="prompts"
            )

        if self.text_only_model and images is not None:
            raise ValueError(
                "The initialized preprocessor/model is text-only, but "
                " `images` is not `None`."
            )

        if not self.text_only_model:
            replacement = self._image_token_replacement()
            prompts = [
                p.replace(self.start_of_image_token, replacement)
                for p in prompts
            ]

        prompts = self.tokenizer(prompts)

        if responses is not None:
            responses = self.tokenizer(responses)
            segments = (prompts, responses)
        else:
            segments = (prompts,)

        token_ids, segment_ids = self.packer(
            segments,
            sequence_length=sequence_length,
            add_start_value=self.add_start_token,
            add_end_value=False,
        )
        token_ids = convert_to_numpy(token_ids)
        segment_ids = convert_to_numpy(segment_ids)
        response_mask = segment_ids == 1
        padding_mask = token_ids != self.tokenizer.pad_token_id

        if self.text_only_model:
            return convert_preprocessing_outputs_python(
                {
                    "token_ids": (
                        token_ids if batched else np.squeeze(token_ids, axis=0)
                    ),
                    "padding_mask": (
                        padding_mask
                        if batched
                        else np.squeeze(padding_mask, axis=0)
                    ),
                }
            )

        return self._format_multimodal_output_python(
            images=images,
            token_ids=token_ids,
            response_mask=response_mask,
            padding_mask=padding_mask,
            batched=batched,
            return_labels=False,
        )

    @preprocessing_function
    def _generate_preprocess_tf(
        self,
        x,
        sequence_length=None,
    ):
        if not self.built:
            self.build(None)

        # Extract inputs.
        if isinstance(x, dict):
            images = x.get("images", None)

            # TODO: do we even need `responses` for generation? Makes sense for
            # finetuning only (i.e., `call()`).
            responses = x.get("responses", None)
            prompts = x["prompts"]
        else:
            images = None
            responses = None
            prompts = x

        prompts = self._check_non_empty_prompts_tf(prompts)

        # Find out if the input is batched/not batched. Uprank if not batched.
        # In other preprocessors, we don't have to do this, but here, all
        # the following logic (indices, etc.) uses tensors with a batch dim.
        # We will squeeze these back at the end.
        batched = True
        if isinstance(prompts, str):
            batched = False
            prompts = [prompts]
            if responses is not None:
                responses = [responses]
        if isinstance(prompts, tf.Tensor) and len(prompts.shape) == 0:
            batched = False
            prompts = tf.expand_dims(prompts, axis=0)
            if responses is not None:
                responses = tf.expand_dims(responses, axis=0)

        # We have the same 8 cases here, as in `call()`.
        if self.text_only_model and images is not None:
            raise ValueError(
                "The initialized preprocessor/model is text-only, but "
                " `images` is not `None`."
            )

        # Add image placeholder tokens. Replace `"<start_of_image>"` in
        # prompts with
        # `"\n\n<start_of_image> <img> * 256 <end_of_image>\n\n"`.
        if not self.text_only_model:
            prompts = tf.strings.regex_replace(
                prompts,
                self.start_of_image_token,
                self._image_token_replacement(),
            )

        # === Tokenization, padding, etc. ===
        prompts = self.tokenizer(prompts)

        if responses is not None:
            responses = self.tokenizer(responses)
            segments = (prompts, responses)
        else:
            segments = (prompts,)

        # Padding.
        token_ids, segment_ids = self.packer(
            segments,
            sequence_length=sequence_length,
            add_start_value=self.add_start_token,
            add_end_value=False,
        )
        response_mask = segment_ids == 1
        padding_mask = token_ids != self.tokenizer.pad_token_id

        # === Text Model ===
        if self.text_only_model:
            return {
                "token_ids": (
                    token_ids if batched else tf.squeeze(token_ids, axis=0)
                ),
                "padding_mask": (
                    padding_mask
                    if batched
                    else tf.squeeze(padding_mask, axis=0)
                ),
            }

        # === Vision processing ===

        batch_size = tf.shape(token_ids)[0]
        desired_height = self.image_converter.image_size[0]
        desired_width = self.image_converter.image_size[1]
        if images is None:
            # == Branch: vision model, with `None` value for `images` ==

            # To handle the text-only input case, we need to pass an empty
            # tensor so as to skip the vision layers of the model.

            # TODO: Once functional models accept `None` inputs, consider
            # passing this as `None` directly.
            images = tf.ones(
                shape=[
                    batch_size,
                    0,
                    desired_height,
                    desired_width,
                    3,
                ],
                dtype="float32",
            )

            vision_mask = tf.zeros_like(token_ids, dtype=bool)

            return self._format_output_tf(
                images=images,
                token_ids=token_ids,
                vision_mask=vision_mask,
                response_mask=response_mask,
                padding_mask=padding_mask,
                return_labels=False,
                text_only_input=True,
                batched=batched,
            )

        # == Branch: vision model, with non-`None` value for `images` ==
        images = self._preprocess_images_tf(
            images=images, batched=batched, batch_size=batch_size
        )

        vision_mask = token_ids == self.tokenizer.image_placeholder_id

        return self._format_output_tf(
            images=images,
            token_ids=token_ids,
            vision_mask=vision_mask,
            response_mask=response_mask,
            padding_mask=padding_mask,
            return_labels=False,
            text_only_input=False,
            batched=batched,
        )

    def get_config(self):
        config = super().get_config()

        config.update(
            {
                "num_vision_tokens_per_image": self.num_vision_tokens_per_image,
                "max_images_per_prompt": self.max_images_per_prompt,
            }
        )
        return config

    def _generate_postprocess_python(self, x):
        if not self.built:
            self.build(None)

        token_ids, padding_mask = x["token_ids"], x["padding_mask"]
        token_ids = strip_to_ragged_python(
            token_ids, padding_mask, self._ids_to_strip()
        )
        return self.tokenizer.detokenize(token_ids)

    @preprocessing_function
    def _generate_postprocess_tf(self, x):
        if not self.built:
            self.build(None)

        token_ids, padding_mask = x["token_ids"], x["padding_mask"]
        token_ids = strip_to_ragged(
            token_ids, padding_mask, self._ids_to_strip()
        )
        return self.tokenizer.detokenize(token_ids)

    @property
    def max_images_per_prompt(self):
        return self._max_images_per_prompt

    @max_images_per_prompt.setter
    def max_images_per_prompt(self, value):
        self._max_images_per_prompt = value
