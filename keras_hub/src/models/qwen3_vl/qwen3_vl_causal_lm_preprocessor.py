import itertools
import math
import re

import keras
import numpy as np
from keras import ops

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.causal_lm_preprocessor import CausalLMPreprocessor
from keras_hub.src.models.qwen3_vl.qwen3_vl_backbone import Qwen3VLBackbone
from keras_hub.src.models.qwen3_vl.qwen3_vl_image_converter import (
    Qwen3VLImageConverter,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_tokenizer import Qwen3VLTokenizer
from keras_hub.src.models.qwen3_vl.qwen3_vl_video_converter import (
    Qwen3VLVideoConverter,
)
from keras_hub.src.utils.tensor_utils import canonicalize_python_string_inputs
from keras_hub.src.utils.tensor_utils import (
    convert_preprocessing_outputs_python,
)
from keras_hub.src.utils.tensor_utils import convert_to_list
from keras_hub.src.utils.tensor_utils import convert_to_numpy
from keras_hub.src.utils.tensor_utils import in_tf_function
from keras_hub.src.utils.tensor_utils import no_convert_scope
from keras_hub.src.utils.tensor_utils import tf

# Values of `mm_token_type_ids` in the HF implementation.
TEXT_TOKEN, IMAGE_TOKEN, VIDEO_TOKEN = 0, 1, 2


def _text_position_ids(padding_mask):
    """1D positions repeated on the (T, H, W) channels, `(..., seq_len, 3)`.

    Padding positions are set to 0, as in HF `get_rope_index`. The result has
    the same tensor type as `padding_mask`, or a NumPy array in a Grain
    pipeline.
    """
    if tf is not None and isinstance(padding_mask, tf.Tensor):
        mask = tf.cast(padding_mask, "int32")
        positions = (tf.cumsum(mask, axis=-1) - 1) * mask
        return tf.repeat(positions[..., None], 3, axis=-1)
    mask = ops.cast(padding_mask, "int32")
    positions = (ops.cumsum(mask, axis=-1) - 1) * mask
    return convert_preprocessing_outputs_python(
        ops.repeat(positions[..., None], 3, axis=-1)
    )


def _mrope_positions(token_types, image_grids, video_grids, merge_size):
    """Port of HF `get_rope_index` for one unpadded sequence.

    Args:
        token_types: list of `seq_len` ints with 0 for text, 1 for image and
            2 for video placeholder tokens.
        image_grids: list of `(t, h, w)` grids, one per image run.
        video_grids: list of `(t, h, w)` grids, one per video run. Videos are
            already split into one grid per temporal patch.
        merge_size: int. Spatial merge size of the vision encoder.

    Returns:
        A list with the `[t, h, w]` positions of every token.
    """
    grids = {IMAGE_TOKEN: iter(image_grids), VIDEO_TOKEN: iter(video_grids)}
    positions = []
    current = 0
    for kind, run in itertools.groupby(token_types):
        length = len(list(run))
        if kind == TEXT_TOKEN:
            positions += [[current + i] * 3 for i in range(length)]
            current += length
            continue
        _, height, width = next(grids[kind])
        if length != (height // merge_size) * (width // merge_size):
            raise ValueError(
                "Two images or videos have no text between them. Give every "
                "image and video its own `<|vision_start|>` and "
                "`<|vision_end|>` pair."
            )
        for row in range(height // merge_size):
            for col in range(width // merge_size):
                positions.append([current, current + row, current + col])
        current += max(height, width) // merge_size
    return positions


def _bucket(size, unit):
    """Round `size` up to `unit` times `2**k` or `1.5 * 2**k`."""
    units = -(-size // unit)
    if units <= 2:
        return units * unit
    power = 2
    while power * 2 < units:
        power *= 2
    bucket = power * 3 // 2 if units <= power * 3 // 2 else power * 2
    return bucket * unit


def _to_rgb(array, ndim):
    """Convert grayscale and RGBA pixels to RGB, as PIL `convert("RGB")`."""
    if array.ndim == ndim - 1:
        array = array[..., None]
    if array.shape[-1] == 1:
        return np.repeat(array, 3, axis=-1)
    if array.shape[-1] == 4:
        return array[..., :3]
    return array


def _is_ragged(x):
    return tf is not None and isinstance(x, tf.RaggedTensor)


def _dense(x):
    return convert_to_numpy(x.to_tensor() if _is_ragged(x) else x)


def _media_list(item, ndim):
    """Normalize the media of one sample to a list of RGB numpy arrays.

    A single image is `(height, width, channels)` or a 2D grayscale
    `(height, width)` array, and a single video adds a leading frame axis.
    """
    if item is None:
        return []
    if _is_ragged(item):
        # Media of different sizes. Each row holds one item, and the rows
        # of an item all have the same length.
        items = [_dense(row) for row in item]
    elif isinstance(item, (list, tuple)):
        items = [convert_to_numpy(m) for m in item]
    else:
        array = convert_to_numpy(item)
        # One fewer axis is a single grayscale item, never a list.
        single = array.ndim in (ndim, ndim - 1)
        items = [array] if single else list(array)
    return [_to_rgb(m, ndim) for m in items]


def _fps_list(item, count, default):
    """Normalize the source frame rates of one sample to one per video."""
    if item is None:
        return [default] * count
    if isinstance(item, (list, tuple)):
        item = [convert_to_numpy(fps).tolist() for fps in item]
    else:
        item = convert_to_numpy(item).tolist()
    if not isinstance(item, list):
        return [float(item)] * count
    if len(item) != count:
        raise ValueError(
            "`video_fps` must have one entry per video. Received "
            f"{len(item)} entries for {count} videos."
        )
    return [float(f) for f in item]


@keras_hub_export("keras_hub.models.Qwen3VLCausalLMPreprocessor")
class Qwen3VLCausalLMPreprocessor(CausalLMPreprocessor):
    """Qwen3-VL Causal LM preprocessor.

    This preprocessor turns text, images and videos into the inputs of
    `Qwen3VLBackbone`. With plain strings it behaves like the base
    `CausalLMPreprocessor` and also returns text `position_ids`, which works
    inside `tf.data`. With a dictionary that holds `"images"` and/or
    `"videos"`, the media is processed on the host in Python. Inside a
    `tf.data` map, that path runs in `tf.py_function`.

    A prompt marks where each image goes with `<|image_pad|>` and where each
    video goes with `<|video_pad|>`. Media are consumed in the order of the
    markers. Like the HF processor (`transformers >= 5.25.0`), each image
    marker is expanded to one pad token per merged patch, and a video marker
    (including the `<|vision_start|><|video_pad|><|vision_end|>` wrapper that
    the chat template puts around it) is replaced as a whole by the per-chunk
    timestamped vision blocks below. Each video is cut into chunks of
    `temporal_patch_size` frames, and each chunk gets a `<t seconds>` text
    prefix, where `t` is the mean timestamp of the frames in the chunk,
    followed by its own vision start, pad tokens and vision end.

    Args:
        tokenizer: A `keras_hub.models.Qwen3VLTokenizer` instance.
        image_converter: A `keras_hub.layers.Qwen3VLImageConverter` instance
            or `None`. Required to pass images.
        video_converter: A `keras_hub.layers.Qwen3VLVideoConverter` instance
            or `None`. Required to pass videos.
        sequence_length: int. The length of the packed inputs. Defaults to
            `1024`.
        add_start_token: bool. Whether to prepend the tokenizer start token.
            Defaults to `False`.
        add_end_token: bool. Whether to append the tokenizer end token when
            calling the layer for training. Defaults to `True`.
        default_video_fps: float. Frame rate assumed for a video that comes
            without `"video_fps"`. Defaults to `24.0`, the HF fallback.

    Call arguments:
        x: A string, a list of strings, or a dict with these keys:
            `"prompts"`: a string or a list of strings.
            `"images"`: optional. For a string prompt, an image or a list of
            images, as `(height, width, 3)` arrays. For a list of prompts, one
            such entry per prompt.
            `"videos"`: optional. Same layout as `"images"`, with
            `(frames, height, width, 3)` arrays holding every decoded frame.
            Frames are chosen with `video_converter.sample_frame_indices`.
            `"video_fps"`: optional. Frame rate of each source video, laid
            out like `"videos"`.
        y: Label data. Should always be `None`, as the layer generates labels.
        sample_weight: Label weights. Should always be `None`.
        sequence_length: Pass to override the configured sequence length.

    Returns:
        A dict with `"token_ids"` and `"padding_mask"` of shape `(batch,
        sequence_length)` and `"position_ids"` of shape `(batch,
        sequence_length, 3)`. When the preprocessor has an image or video
        converter, the dict also holds `"pixel_values"` `(batch, num_patches,
        temporal_patch_size, patch_size, patch_size, 3)`, with a time axis of
        `1` when the batch has no video, `"image_grid_thw"` `(batch, num_items,
        3)` with images and videos in prompt order, and `"vision_indices"`
        `(batch, num_vision_tokens)`. The vision indices are the positions of
        the vision tokens within each sample. Samples with fewer vision tokens
        than the longest one are padded with zero patches and zero grids, and
        their extra indices point at padding positions. The batch axis is
        dropped for a single string prompt. Calling the layer returns `(x, y,
        sample_weight)` as in the base class. Text-only inputs get these vision
        keys with zero patches, zero items and zero vision tokens, so they fit a
        multimodal backbone.

    Examples:
    ```python
    preprocessor = keras_hub.models.Qwen3VLCausalLMPreprocessor.from_preset(
        "qwen3_vl_2b_instruct"
    )
    prompt = (
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        "Describe the image.<|im_end|>\n<|im_start|>assistant\n"
    )
    inputs = preprocessor.generate_preprocess(
        {"prompts": prompt, "images": [np.zeros((224, 224, 3))]}
    )
    ```
    """

    backbone_cls = Qwen3VLBackbone
    tokenizer_cls = Qwen3VLTokenizer
    image_converter_cls = Qwen3VLImageConverter
    video_converter_cls = Qwen3VLVideoConverter

    def __init__(
        self,
        tokenizer,
        image_converter=None,
        video_converter=None,
        sequence_length=1024,
        add_start_token=False,
        add_end_token=True,
        default_video_fps=24.0,
        **kwargs,
    ):
        super().__init__(
            tokenizer=tokenizer,
            sequence_length=sequence_length,
            add_start_token=add_start_token,
            add_end_token=add_end_token,
            **kwargs,
        )
        self.image_converter = image_converter
        self.video_converter = video_converter
        self.default_video_fps = default_video_fps

    _INPUT_KEYS = ("prompts", "images", "videos", "video_fps")

    def _check_inputs(self, x):
        """Raise on unknown keys and on media without a converter."""
        if not isinstance(x, dict):
            return
        unknown = sorted(set(x) - set(self._INPUT_KEYS))
        if unknown:
            raise ValueError(
                f"Unexpected input keys {unknown}. The supported keys are "
                f"{list(self._INPUT_KEYS)}."
            )
        for key, name in (
            ("images", "image_converter"),
            ("videos", "video_converter"),
        ):
            if x.get(key) is not None and getattr(self, name) is None:
                raise ValueError(
                    f"`{key}` were passed, but the preprocessor has no "
                    f"`{name}`."
                )

    @property
    def _merge_size(self):
        converter = self.image_converter or self.video_converter
        return converter.spatial_merge_size

    @staticmethod
    def _has_media(x):
        return isinstance(x, dict) and (
            x.get("images") is not None or x.get("videos") is not None
        )

    def _empty_vision_inputs(self, padding_mask):
        """Zero-size vision inputs, so text-only data fits a vision model."""
        converter = self.image_converter or self.video_converter
        if converter is None:
            return {}
        patch = (
            converter.temporal_patch_size,
            converter.patch_size,
            converter.patch_size,
            3,
        )
        if tf is not None and isinstance(padding_mask, tf.Tensor):
            lead = tf.shape(padding_mask)[:-1]

            def zeros(tail, dtype):
                return tf.zeros(tf.concat([lead, tail], 0), dtype)

        else:
            lead = tuple(padding_mask.shape[:-1])

            def zeros(tail, dtype):
                return convert_preprocessing_outputs_python(
                    ops.zeros(lead + tuple(tail), dtype)
                )

        return {
            "pixel_values": zeros((0,) + patch, "float32"),
            "image_grid_thw": zeros((0, 3), "int32"),
            "vision_indices": zeros((0,), "int32"),
        }

    def _generate_preprocess_python(self, x, sequence_length=None):
        if isinstance(x, dict):
            x = x["prompts"]
        output = super()._generate_preprocess_python(
            x, sequence_length=sequence_length
        )
        output["position_ids"] = _text_position_ids(output["padding_mask"])
        output.update(self._empty_vision_inputs(output["padding_mask"]))
        return output

    def _call_python(self, x, y=None, sample_weight=None, sequence_length=None):
        if isinstance(x, dict):
            x = x["prompts"]
        output = super()._call_python(
            x, y=y, sample_weight=sample_weight, sequence_length=sequence_length
        )
        x, y, sample_weight = keras.utils.unpack_x_y_sample_weight(output)
        x["position_ids"] = _text_position_ids(x["padding_mask"])
        x.update(self._empty_vision_inputs(x["padding_mask"]))
        return keras.utils.pack_x_y_sample_weight(x, y, sample_weight)

    def generate_preprocess(self, x, sequence_length=None):
        """Convert prompts, images and videos to model inputs for generation.

        Unlike calling the layer for training, this does not compute labels
        and never appends the end token.
        """
        self._check_inputs(x)
        if not self._has_media(x):
            return super().generate_preprocess(
                x, sequence_length=sequence_length
            )
        if in_tf_function():
            return self._preprocess_media_tf(
                x, sequence_length or self.sequence_length, training=False
            )
        outputs = self._preprocess_media(
            x, sequence_length or self.sequence_length, training=False
        )
        return convert_preprocessing_outputs_python(outputs)

    def call(self, x, y=None, sample_weight=None, sequence_length=None):
        self._check_inputs(x)
        if not self._has_media(x):
            return super().call(
                x,
                y=y,
                sample_weight=sample_weight,
                sequence_length=sequence_length,
            )
        if in_tf_function():
            return self._preprocess_media_tf(
                x, sequence_length or self.sequence_length, training=True
            )
        outputs = self._preprocess_media(
            x, sequence_length or self.sequence_length, training=True
        )
        return convert_preprocessing_outputs_python(outputs)

    def _preprocess_media_tf(self, x, sequence_length, training):
        """Run `_preprocess_media` inside `tf.py_function`.

        The media path needs concrete values, which a `tf.data` map or a
        `tf.function` does not have.
        """
        x = {k: v for k, v in x.items() if v is not None}
        flat = tf.nest.flatten(x)
        lead = [None] * tf.convert_to_tensor(x["prompts"]).shape.rank
        sequence_length = int(sequence_length)
        size = (self.image_converter or self.video_converter).patch_size
        specs = {
            "token_ids": ([sequence_length], tf.int32),
            "padding_mask": ([sequence_length], tf.bool),
            "position_ids": ([sequence_length, 3], tf.int32),
            "pixel_values": ([None, None, size, size, 3], tf.float32),
            "image_grid_thw": ([None, 3], tf.int32),
            "vision_indices": ([None], tf.int32),
        }
        if training:
            specs["y"] = ([sequence_length], tf.int32)
            specs["sample_weight"] = ([sequence_length], tf.bool)

        def run(*values):
            inputs = tf.nest.pack_sequence_as(x, list(values))
            outputs = self._preprocess_media(inputs, sequence_length, training)
            if training:
                outputs, y, sample_weight = outputs
                outputs = {**outputs, "y": y, "sample_weight": sample_weight}
            return [convert_to_numpy(outputs[k]) for k in specs]

        results = tf.py_function(
            run, flat, Tout=[dtype for _, dtype in specs.values()]
        )
        outputs = {}
        for key, result in zip(specs, results):
            result.set_shape(lead + specs[key][0])
            outputs[key] = result
        if not training:
            return outputs
        y, sample_weight = outputs.pop("y"), outputs.pop("sample_weight")
        return keras.utils.pack_x_y_sample_weight(outputs, y, sample_weight)

    def _split_media(self, x):
        """Return `(prompts, images, videos, fps, batched)` per sample."""
        prompts, batched, _ = canonicalize_python_string_inputs(x["prompts"])

        def per_sample(key):
            value = x.get(key)
            if value is None:
                return [None] * len(prompts)
            if _is_ragged(value):
                value = list(value)
            value = value if batched else [value]
            if len(value) != len(prompts):
                raise ValueError(
                    f"`{key}` must have one entry per prompt. Received "
                    f"{len(value)} entries for {len(prompts)} prompts."
                )
            return value

        images = [_media_list(m, 3) for m in per_sample("images")]
        videos = [_media_list(m, 4) for m in per_sample("videos")]
        fps = [
            _fps_list(f, len(v), self.default_video_fps)
            for f, v in zip(per_sample("video_fps"), videos)
        ]
        return prompts, images, videos, fps, batched

    def _timestamps(self, indices, source_fps):
        """Timestamp in seconds of every temporal patch of frames.

        As in HF, this is the mean of the first and last frame of the patch.
        """
        size = self.video_converter.temporal_patch_size
        indices = list(indices)
        indices += [indices[-1]] * (-len(indices) % size)
        seconds = [index / source_fps for index in indices]
        return [
            (seconds[i] + seconds[i + size - 1]) / 2
            for i in range(0, len(seconds), size)
        ]

    def _expand_sample(self, prompt, images, videos, fps, repeat_frames):
        """Expand the markers of one prompt and process its media.

        Returns:
            The expanded prompt and a dict with the patches, the grids in
            prompt order, and the image and per-chunk video grids.
        """
        tok = self.tokenizer
        wrapped_video = (
            tok.vision_start_token + tok.video_token + tok.vision_end_token
        )
        pattern = re.compile(
            f"(?P<video>{re.escape(wrapped_video)}|{re.escape(tok.video_token)})"
            f"|(?P<image>{re.escape(tok.image_token)})"
        )
        merge = self._merge_size
        sample = {"patches": [], "grids": [], "images": [], "videos": []}
        images, videos, fps = list(images), list(videos), list(fps)

        def expand(match):
            if match.lastgroup == "image":
                if not images or self.image_converter is None:
                    raise ValueError(
                        "The prompt has more image markers than images, or "
                        "images were passed without an `image_converter`."
                    )
                image = images.pop(0)
                out = self.image_converter(image, repeat_frames=repeat_frames)
                grid = self.image_converter._grid_thw(*image.shape[:2])
                sample["images"].append(grid)
                text = tok.image_token * (math.prod(grid) // merge**2)
            else:
                if not videos or self.video_converter is None:
                    raise ValueError(
                        "The prompt has more video markers than videos, or "
                        "videos were passed without a `video_converter`."
                    )
                video, video_fps = videos.pop(0), fps.pop(0)
                indices = convert_to_list(
                    self.video_converter.sample_frame_indices(
                        len(video), video_fps
                    )
                )
                out = self.video_converter(video[indices])
                grid = self.video_converter._grid_thw(
                    len(indices), *video.shape[1:3]
                )
                count = grid[1] * grid[2] // merge**2
                text = ""
                for seconds in self._timestamps(indices, video_fps):
                    text += f"<{seconds:.1f} seconds>" + tok.vision_start_token
                    text += tok.video_token * count + tok.vision_end_token
                    sample["videos"].append([1, grid[1], grid[2]])
            sample["patches"].append(out["patches"])
            sample["grids"].append(grid)
            return text

        expanded = pattern.sub(expand, prompt)
        if images or videos:
            raise ValueError(
                "The prompt has fewer image or video markers than the media "
                "that was passed."
            )
        return expanded, sample

    def _preprocess_media(self, x, sequence_length, training):
        # This path runs eagerly on Python lists, so a tensor length must
        # become an int.
        sequence_length = int(sequence_length)
        prompts, images, videos, fps, batched = self._split_media(x)
        if not prompts:
            raise ValueError("`prompts` must not be empty.")
        # Images without video keep one frame per patch and the vision
        # encoder repeats it on the device. A batch with video needs the
        # repeated frames to share one tensor with it, and a batch without
        # media keeps the shape of `_empty_vision_inputs`.
        repeat_frames = any(videos) or not any(images)
        expanded, samples = zip(
            *[
                self._expand_sample(*args, repeat_frames)
                for args in zip(prompts, images, videos, fps)
            ]
        )
        if not self.built:
            self.build(None)

        def pack(prompts):
            return self.packer(
                self.tokenizer(prompts),
                sequence_length=sequence_length + int(training),
                add_start_value=self.add_start_token,
                add_end_value=training and self.add_end_token,
            )

        # Keep the ids on the host. Backend tensors would upload them only
        # for them to be read straight back.
        with no_convert_scope():
            token_ids, padding_mask = pack(list(expanded))
        token_ids = convert_to_list(token_ids)
        padding_mask = convert_to_list(padding_mask)
        batch_size, total = len(samples), len(token_ids[0])

        # The model sees the first `sequence_length` tokens. Training labels
        # are the same tokens shifted by one.
        image_id = self.tokenizer.image_token_id
        video_id = self.tokenizer.video_token_id
        types = [
            [
                IMAGE_TOKEN
                if token == image_id
                else VIDEO_TOKEN
                if token == video_id
                else TEXT_TOKEN
                for token in row
            ]
            for row in token_ids
        ]
        num_patches = max(sum(len(p) for p in s["patches"]) for s in samples)
        max_items = max(len(s["grids"]) for s in samples)
        if not training and all(
            not all(row[:sequence_length]) for row in padding_mask
        ):
            # Each new vision input shape compiles `generate` again, so round
            # the shapes up. Padded features go to padding positions, so this
            # needs a padding position in every sample.
            num_patches = _bucket(num_patches, self._merge_size**2)
            max_items = _bucket(max_items, 1)
        vision_indices = self._vision_indices(
            [row[:sequence_length] for row in types],
            [row[:sequence_length] for row in padding_mask],
            samples,
            width=num_patches // self._merge_size**2,
        )

        position_ids = []
        for b, sample in enumerate(samples):
            length = sum(padding_mask[b])
            positions = _mrope_positions(
                types[b][:length],
                sample["images"],
                sample["videos"],
                self._merge_size,
            )
            position_ids.append(positions + [[0, 0, 0]] * (total - length))

        converter = self.image_converter or self.video_converter
        patch_shape = (
            converter.temporal_patch_size if repeat_frames else 1,
            converter.patch_size,
            converter.patch_size,
            3,
        )
        # The outputs are assembled as NumPy arrays on the host. The eager
        # path moves them to the device once, and `tf.data` and Grain use
        # them as they are. The patches of every sample and their zero
        # padding are joined in one concatenate, so the pixels are copied
        # once.
        pieces, grids = [], []
        for sample in samples:
            pieces += [
                convert_to_numpy(p).astype("float32") for p in sample["patches"]
            ]
            missing = num_patches - sum(len(p) for p in sample["patches"])
            if missing:
                pieces.append(np.zeros((missing,) + patch_shape, "float32"))
            grids.append(
                sample["grids"]
                + [[0, 0, 0]] * (max_items - len(sample["grids"]))
            )

        def to_tensor(rows, dtype):
            return np.asarray(rows, dtype=dtype)

        x = {
            "token_ids": to_tensor(
                [r[:sequence_length] for r in token_ids], "int32"
            ),
            "padding_mask": to_tensor(
                [r[:sequence_length] for r in padding_mask], "bool"
            ),
            "position_ids": to_tensor(
                [r[:sequence_length] for r in position_ids], "int32"
            ),
            "pixel_values": np.reshape(
                np.concatenate(pieces)
                if pieces
                else np.zeros((0,) + patch_shape, "float32"),
                (batch_size, num_patches) + patch_shape,
            ),
            "image_grid_thw": np.reshape(
                to_tensor(grids, "int32"), (batch_size, max_items, 3)
            ),
            "vision_indices": to_tensor(vision_indices, "int32"),
        }
        if not training:
            return x if batched else {k: v[0] for k, v in x.items()}
        y = to_tensor([r[1:] for r in token_ids], "int32")
        # Vision placeholders are replaced by vision features, so the model
        # is not trained to predict them.
        sample_weight = to_tensor(
            [
                [keep and not kind for keep, kind in zip(mask[1:], row[1:])]
                for mask, row in zip(padding_mask, types)
            ],
            "bool",
        )
        if not batched:
            x = {k: v[0] for k, v in x.items()}
            y, sample_weight = y[0], sample_weight[0]
        return keras.utils.pack_x_y_sample_weight(x, y, sample_weight)

    def _vision_indices(self, types, padding_mask, samples, width):
        """Positions of the vision tokens in each sample, padded to `width`."""
        indices = []
        for b, sample in enumerate(samples):
            expected = sum(len(p) for p in sample["patches"])
            found = [i for i, kind in enumerate(types[b]) if kind]
            if len(found) * self._merge_size**2 != expected:
                raise ValueError(
                    "The vision tokens do not fit in `sequence_length`. "
                    f"Sample {b} needs {expected // self._merge_size**2} "
                    f"vision tokens but only {len(found)} are left after "
                    "truncation."
                )
            indices.append(found)
        for b in range(len(samples)):
            missing = width - len(indices[b])
            if missing:
                # Padded features are written to padding positions of the
                # sample, so they never overwrite a real token.
                free = [i for i, keep in enumerate(padding_mask[b]) if not keep]
                if not free:
                    raise ValueError(
                        f"Sample {b} has no padding position left for the "
                        "padded vision features. Increase `sequence_length`."
                    )
                indices[b] += [free[i % len(free)] for i in range(missing)]
        return indices

    def get_config(self):
        config = super().get_config()
        config["default_video_fps"] = self.default_video_fps
        return config
