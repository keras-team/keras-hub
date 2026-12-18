import itertools
import math
import re

import keras
import numpy as np
from keras import ops

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.causal_lm_preprocessor import CausalLMPreprocessor
from keras_hub.src.models.qwen3_asr.qwen3_asr_audio_encoder import (
    _cnn_output_length,
)
from keras_hub.src.models.qwen3_asr.qwen3_asr_causal_lm_preprocessor import (
    _is_1d_audio_list,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_audio_converter import (
    Qwen3OmniAudioConverter,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_backbone import (
    Qwen3OmniBackbone,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_image_converter import (
    Qwen3OmniImageConverter,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_tokenizer import (
    Qwen3OmniTokenizer,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_video_converter import (
    Qwen3OmniVideoConverter,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_causal_lm_preprocessor import (
    _bucket,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_causal_lm_preprocessor import _dense
from keras_hub.src.models.qwen3_vl.qwen3_vl_causal_lm_preprocessor import (
    _fps_list,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_causal_lm_preprocessor import (
    _is_ragged,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_causal_lm_preprocessor import (
    _to_rgb,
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

# Values for the token types, as in HF `get_rope_index`.
TEXT_TOKEN, IMAGE_TOKEN, VIDEO_TOKEN, AUDIO_TOKEN = 0, 1, 2, 3


def _get_feat_extract_output_length(input_length, chunk_len):
    """Number of audio encoder output tokens for `input_length` mel frames.

    The audio is processed in chunks of `chunk_len` frames, and each chunk
    is downsampled by three stride-2 convolutions.
    """

    chunks, rest = divmod(int(input_length), chunk_len)
    return chunks * _cnn_output_length(chunk_len) + _cnn_output_length(rest)


def _text_position_ids(padding_mask):
    """1D positions repeated on the (T, H, W) channels, `(..., seq_len, 3)`.

    Padding positions are set to 0, as in HF `get_rope_index`.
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


def _vision_positions(start, t_index, grid_h, grid_w, merge):
    """`(3, t*llm_h*llm_w)` M-RoPE positions of one vision clip."""
    llm_h, llm_w = grid_h // merge, grid_w // merge
    t_index = np.asarray(t_index, dtype=np.int64)
    t_rep = np.repeat(t_index, llm_h * llm_w)
    h_rep = np.tile(
        np.repeat(np.arange(llm_h, dtype=np.int64), llm_w), len(t_index)
    )
    w_rep = np.tile(np.arange(llm_w, dtype=np.int64), len(t_index) * llm_h)
    return np.stack([t_rep, h_rep, w_rep], axis=0) + start


def _const_positions(length, start):
    """`(3, length)` block of `arange(length) + start` on all channels."""
    return (
        np.broadcast_to(np.arange(length, dtype=np.int64), (3, length)).copy()
        + start
    )


def _mrope_positions_hf(
    types,
    images,
    videos,
    audio_token_counts,
    second_per_grids,
    merge,
    position_id_per_seconds,
):
    """Port of HF `get_rope_index` for one unpadded sequence.

    Same contract as `_mrope_positions`; media blocks advance the text
    position by `max(t, h, w)` of the block's last token plus one, as in
    HF.
    """
    grids = {IMAGE_TOKEN: iter(images), VIDEO_TOKEN: iter(videos)}
    audio_counts = iter(audio_token_counts)
    positions = []
    current = 0
    for kind, run in itertools.groupby(types):
        length = len(list(run))
        if kind in (TEXT_TOKEN, AUDIO_TOKEN):
            if kind == AUDIO_TOKEN:
                expected = next(audio_counts)
                if length != expected:
                    raise ValueError(
                        "Two media items have no text between them. Give "
                        "every image, video and audio its own marker pair."
                    )
            positions += [[current + i] * 3 for i in range(length)]
            current += length
            continue
        grid_t, grid_h, grid_w = next(grids[kind])
        llm_h, llm_w = grid_h // merge, grid_w // merge
        if length != grid_t * llm_h * llm_w:
            raise ValueError(
                "Two images or videos have no text between them. Give "
                "every image and video its own `<|vision_start|>` and "
                "`<|vision_end|>` pair."
            )
        if kind == IMAGE_TOKEN:
            t_index = (
                np.arange(grid_t, dtype=np.float64) * position_id_per_seconds
            ).astype(np.int64)
        else:
            seconds = second_per_grids.pop(0)
            t_index = (
                np.arange(grid_t, dtype=np.float64)
                * float(seconds)
                * position_id_per_seconds
            ).astype(np.int64)
        block = _vision_positions(current, t_index, grid_h, grid_w, merge)
        positions += [list(map(int, row)) for row in block.T]
        # Text resumes after the maximum position of the block.
        current = int(block.max()) + 1
    return positions


def _media_list(item, ndim):
    """Normalize the media of one sample to a list of RGB numpy arrays."""
    if item is None:
        return []
    if _is_ragged(item):
        items = [_dense(row) for row in item]
    elif isinstance(item, (list, tuple)):
        items = [convert_to_numpy(m) for m in item]
    else:
        array = convert_to_numpy(item)
        single = array.ndim in (ndim, ndim - 1)
        items = [array] if single else list(array)
    return [_to_rgb(m, ndim) for m in items]


def _audio_list(item):
    """Normalize the audio of one sample to a list of 1-D waveforms."""
    if item is None:
        return []
    if isinstance(item, tuple):
        item = list(item)
    if _is_ragged(item):
        clips = [_dense(row) for row in item]
    elif _is_1d_audio_list(item):
        clips = [convert_to_numpy(item)]
    elif isinstance(item, list):
        clips = [convert_to_numpy(a) for a in item]
    else:
        array = convert_to_numpy(item)
        clips = [array] if array.ndim == 1 else list(array)
    for clip in clips:
        if clip.ndim != 1:
            raise ValueError(
                "Audio clips must be rank 1 waveforms. Received a clip "
                f"with shape {clip.shape}."
            )
    return clips


@keras_hub_export("keras_hub.models.Qwen3OmniCausalLMPreprocessor")
class Qwen3OmniCausalLMPreprocessor(CausalLMPreprocessor):
    """Qwen3-Omni causal LM preprocessor.

    This preprocessor turns text, images, videos and audio into the inputs
    of `Qwen3OmniBackbone`. With plain strings it behaves like the base
    `CausalLMPreprocessor` and also returns text `position_ids`, which
    works inside `tf.data`. With a dictionary that holds `"images"`,
    `"videos"` and/or `"audio"`, the media is processed on the host in
    Python. Inside a `tf.data` map, that path runs in `tf.py_function`.

    A prompt marks where each image goes with `<|image_pad|>`, each video
    with `<|video_pad|>` and each clip with `<|audio_pad|>`. Media are
    consumed in the order of the markers. Each image or video marker is
    expanded to one pad token per merged patch, and each audio marker to
    one pad token per downsampled encoder frame. Video and audio markers
    must not be interleaved: there is no equivalent of Hugging Face's
    `use_audio_in_video`, so video and audio go in separate blocks with
    text between them.

    Args:
        tokenizer: A `keras_hub.models.Qwen3OmniTokenizer` instance.
        image_converter: A `keras_hub.layers.Qwen3OmniImageConverter`
            instance or `None`. Required to pass images.
        video_converter: A `keras_hub.layers.Qwen3OmniVideoConverter`
            instance or `None`. Required to pass videos.
        audio_converter: A `keras_hub.layers.Qwen3OmniAudioConverter`
            instance or `None`. Required to pass audio.
        sequence_length: int. The length of the packed inputs. Defaults to
            `1024`, matching the other vision-language preprocessors.
            Large images and videos can need more tokens than that; pass a
            larger value per call when they do not fit. Media feature rows
            that do not correspond to tokens scatter into padding positions,
            so a prompt whose media exactly fills `sequence_length` can still
            fail. Leave at least one token of padding slack for media prompts.
        add_start_token: bool. Whether to prepend the tokenizer start
            token. Defaults to `False`.
        add_end_token: bool. Whether to append the tokenizer end token
            when calling the layer for training. Defaults to `True`.
        default_video_fps: float. Frame rate assumed for a video that
            comes without `"video_fps"`. Defaults to `1.0`, the HF
            fallback.
        position_id_per_seconds: float. Number of temporal M-RoPE position
            ids per second of video media. Defaults to `13.0`.

    Call arguments:
        x: A string, a list of strings, or a dict with these keys:
            `"prompts"`: a string or a list of strings.
            `"images"`: optional. For a string prompt, an image or a list
            of images, as `(height, width, 3)` arrays. For a list of
            prompts, one such entry per prompt.
            `"videos"`: optional. Same layout as `"images"`, with
            `(frames, height, width, 3)` arrays holding every decoded
            frame. Frames are chosen with
            `video_converter.sample_frame_indices`.
            `"video_fps"`: optional. Frame rate of each source video, laid
            out like `"videos"`.
            `"audio"`: optional. Same layout as `"images"`, with rank-1
            arrays of mono waveform samples at 16 kHz. A bare list or
            tuple of numbers is a single clip.
        y: Label data. Should always be `None`, as the layer generates
            labels.
        sample_weight: Label weights. Should always be `None`.
        sequence_length: Pass to override the configured sequence length.

    Returns:
        A dict with `"token_ids"` and `"padding_mask"` of shape `(batch,
        sequence_length)` and `"position_ids"` of shape `(batch,
        sequence_length, 3)`. When the preprocessor has an image or video
        converter, the dict also holds `"pixel_values"`, `"image_grid_thw"`
        and `"vision_indices"` as in `Qwen3VLCausalLMPreprocessor`. When it
        has an audio converter, the dict also holds:
        `"audio_features"`: float array `(num_clips, num_frames, num_mels)`.
            The mel features of every clip, flattened across the batch in
            sample order and zero-padded to the longest clip. Unlike the
            per-sample keys, this and `"audio_lengths"` carry no batch
            axis.
        `"audio_lengths"`: int array `(num_clips,)`. The number of valid
            mel frames of each flattened clip.
        `"audio_indices"`: int tensor `(batch, num_audio_tokens)`. The
            positions of the audio tokens within each sample, in the same
            order the clips are flattened in `"audio_features"`. Samples
            with fewer clips than the longest one are padded with
            zero-length clips, and their extra indices point at padding
            positions. The batch axis is dropped for a single string
            prompt. Calling the layer returns `(x, y, sample_weight)` as
            in the base class. Text-only inputs get the media keys with
            zero-size media, so they fit a multimodal backbone.

    Examples:
    ```python
    preprocessor = keras_hub.models.Qwen3OmniCausalLMPreprocessor.from_preset(
        "qwen3_omni_30b_a3b_en"
    )
    prompt = (
        "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|>"
        "Transcribe the audio.<|im_end|>\n<|im_start|>assistant\n"
    )
    audio = np.zeros((16000,), dtype="float32")
    inputs = preprocessor.generate_preprocess(
        {"prompts": prompt, "audio": [audio]}
    )
    ```
    """

    backbone_cls = Qwen3OmniBackbone
    tokenizer_cls = Qwen3OmniTokenizer
    image_converter_cls = Qwen3OmniImageConverter
    video_converter_cls = Qwen3OmniVideoConverter
    audio_converter_cls = Qwen3OmniAudioConverter

    def __init__(
        self,
        tokenizer,
        image_converter=None,
        video_converter=None,
        audio_converter=None,
        sequence_length=1024,
        add_start_token=False,
        add_end_token=True,
        default_video_fps=1.0,
        position_id_per_seconds=13.0,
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
        self.audio_converter = audio_converter
        self.default_video_fps = default_video_fps
        self.position_id_per_seconds = position_id_per_seconds

    _INPUT_KEYS = (
        "prompts",
        "images",
        "videos",
        "video_fps",
        "audio",
    )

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
            ("audio", "audio_converter"),
        ):
            if x.get(key) is not None and getattr(self, name) is None:
                raise ValueError(
                    f"`{key}` were passed, but the preprocessor has no "
                    f"`{name}`."
                )

    @property
    def _merge_size(self):
        converter = self.image_converter or self.video_converter
        if converter is None:
            # No vision inputs: the merge only scales vision tokens.
            return 1
        merge = getattr(converter, "spatial_merge_size", None)
        return merge or converter.merge_size

    @property
    def _chunk_len(self):
        converter = self.audio_converter
        return converter.n_window * 2

    @staticmethod
    def _has_media(x):
        return isinstance(x, dict) and (
            x.get("images") is not None
            or x.get("videos") is not None
            or x.get("audio") is not None
        )

    def _empty_media_inputs(self, padding_mask):
        """Zero-size media inputs, so text-only data fits a media model."""
        outputs = {}
        converter = self.image_converter or self.video_converter
        if converter is not None:
            patch = (
                converter.temporal_patch_size,
                converter.patch_size,
                converter.patch_size,
                3,
            )
            shapes = {
                "pixel_values": ((0,) + patch, "float32"),
                "image_grid_thw": ((0, 3), "int32"),
                "vision_indices": ((0,), "int32"),
            }
        else:
            shapes = {}
        if self.audio_converter is not None:
            mel = self.audio_converter.num_mels
            shapes.update(
                {
                    "audio_features": ((0, 0, mel), "float32"),
                    "audio_lengths": ((0,), "int32"),
                    "audio_indices": ((0,), "int32"),
                }
            )
        # `audio_features` and `audio_lengths` are flattened across the
        # batch, so unlike the per-sample keys they have no leading dims.
        flat = {"audio_features", "audio_lengths"}
        for key, (tail, dtype) in shapes.items():
            if tf is not None and isinstance(padding_mask, tf.Tensor):
                lead = (
                    tf.zeros((0,), dtype="int32")
                    if key in flat
                    else tf.shape(padding_mask)[:-1]
                )
                outputs[key] = tf.zeros(
                    tf.concat([lead, tf.constant(tail)], 0), dtype=dtype
                )
            else:
                lead = () if key in flat else tuple(padding_mask.shape[:-1])
                outputs[key] = convert_preprocessing_outputs_python(
                    ops.zeros(lead + tuple(tail), dtype=dtype)
                )
        return outputs

    def _generate_preprocess_python(self, x, sequence_length=None):
        if isinstance(x, dict):
            x = x["prompts"]
        output = super()._generate_preprocess_python(
            x, sequence_length=sequence_length
        )
        output["position_ids"] = _text_position_ids(output["padding_mask"])
        output.update(self._empty_media_inputs(output["padding_mask"]))
        return output

    def _call_python(self, x, y=None, sample_weight=None, sequence_length=None):
        if isinstance(x, dict):
            x = x["prompts"]
        output = super()._call_python(
            x, y=y, sample_weight=sample_weight, sequence_length=sequence_length
        )
        x, y, sample_weight = keras.utils.unpack_x_y_sample_weight(output)
        x["position_ids"] = _text_position_ids(x["padding_mask"])
        x.update(self._empty_media_inputs(x["padding_mask"]))
        return keras.utils.pack_x_y_sample_weight(x, y, sample_weight)

    def generate_preprocess(self, x, sequence_length=None):
        """Convert prompts and media to model inputs for generation.

        Unlike calling the layer for training, this does not compute
        labels and never appends the end token.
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
        converter = self.image_converter or self.video_converter
        mel = (
            self.audio_converter.num_mels
            if self.audio_converter is not None
            else 0
        )
        specs = {
            "token_ids": ([sequence_length], tf.int32),
            "padding_mask": ([sequence_length], tf.bool),
            "position_ids": ([sequence_length, 3], tf.int32),
        }
        if converter is not None:
            size = converter.patch_size
            specs.update(
                {
                    "pixel_values": ([None, None, size, size, 3], tf.float32),
                    "image_grid_thw": ([None, 3], tf.int32),
                    "vision_indices": ([None], tf.int32),
                }
            )
        if self.audio_converter is not None:
            specs.update(
                {
                    "audio_features": ([None, None, mel], tf.float32),
                    "audio_lengths": ([None], tf.int32),
                    "audio_indices": ([None], tf.int32),
                }
            )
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
        # `audio_features` and `audio_lengths` are flattened across the
        # batch; they carry no batch axis and get no leading batch dim.
        flat = ("audio_features", "audio_lengths")
        for key, result in zip(specs, results):
            shape = specs[key][0] if key in flat else lead + specs[key][0]
            result.set_shape(shape)
            outputs[key] = result
        if not training:
            return outputs
        y, sample_weight = outputs.pop("y"), outputs.pop("sample_weight")
        return keras.utils.pack_x_y_sample_weight(outputs, y, sample_weight)

    def _split_media(self, x):
        """Return `(prompts, images, videos, fps, audios, batched)`."""
        prompts, batched, _ = canonicalize_python_string_inputs(x["prompts"])

        def per_sample(key):
            value = x.get(key)
            if value is None:
                return [None] * len(prompts)
            if _is_ragged(value):
                value = list(value)
            if batched:
                try:
                    len(value)
                except TypeError:
                    # A bare scalar (e.g. one `video_fps` for all videos)
                    # broadcasts across the batch.
                    value = [value] * len(prompts)
            else:
                value = [value]
            if len(value) != len(prompts):
                raise ValueError(
                    f"`{key}` must have one entry per prompt. Received "
                    f"{len(value)} entries for {len(prompts)} prompts."
                )
            return value

        images = [_media_list(m, 3) for m in per_sample("images")]
        videos = [_media_list(m, 4) for m in per_sample("videos")]
        audios = [_audio_list(a) for a in per_sample("audio")]
        fps = [
            _fps_list(f, len(v), self.default_video_fps)
            for f, v in zip(per_sample("video_fps"), videos)
        ]
        return prompts, images, videos, fps, audios, batched

    def _expand_sample(self, prompt, images, videos, fps, audios):
        """Expand the markers of one prompt and process its media.

        Returns:
            The expanded prompt and a dict with the vision patches, the
            grids in prompt order, the image and video grids, the audio
            features with their lengths, and the token counts per audio.
        """
        tok = self.tokenizer
        pattern = re.compile(
            f"(?P<video>{re.escape(tok.video_token)})"
            f"|(?P<image>{re.escape(tok.image_token)})"
            f"|(?P<audio>{re.escape(tok.audio_token)})"
        )
        va = tok.video_token + tok.audio_token
        av = tok.audio_token + tok.video_token
        if va in prompt or av in prompt:
            raise ValueError(
                "Interleaved video and audio markers are not supported; "
                "Hugging Face's `use_audio_in_video` has no equivalent "
                "here. Pass video and audio as separate blocks with "
                "text between them."
            )
        merge = self._merge_size
        sample = {
            "patches": [],
            "grids": [],
            "images": [],
            "videos": [],
            "audio": [],
            "second_per_grids": [],
        }
        images, videos, fps, audios = (
            list(images),
            list(videos),
            list(fps),
            list(audios),
        )

        def expand(match):
            kind = match.lastgroup
            if kind == "image":
                if not images:
                    raise ValueError(
                        "The prompt has more image markers than images."
                    )
                image = images.pop(0)
                out = self.image_converter(image)
                grid = [int(g) for g in convert_to_numpy(out["grid_thw"])[0]]
                sample["images"].append(grid)
                sample["patches"].append(out["patches"])
                sample["grids"].append(grid)
                return tok.image_token * (math.prod(grid) // merge**2)
            if kind == "video":
                if not videos:
                    raise ValueError(
                        "The prompt has more video markers than videos."
                    )
                video, video_fps = videos.pop(0), fps.pop(0)
                out = self.video_converter(video)
                grid = [int(g) for g in convert_to_numpy(out["grid_thw"])[0]]
                sample["videos"].append(grid)
                sample["patches"].append(out["patches"])
                sample["grids"].append(grid)
                temporal = self.video_converter.temporal_patch_size
                sample["second_per_grids"].append(temporal / video_fps)
                return tok.video_token * (math.prod(grid) // merge**2)
            # audio
            if not audios:
                raise ValueError(
                    "The prompt has more audio markers than audio clips."
                )
            audio = audios.pop(0)
            features = convert_to_numpy(self.audio_converter(audio))
            num_frames = features.shape[0]
            tokens = _get_feat_extract_output_length(
                num_frames, self._chunk_len
            )
            sample["audio"].append((features, num_frames, tokens))
            return tok.audio_token * tokens

        expanded = pattern.sub(expand, prompt)
        if images or videos or audios:
            raise ValueError(
                "The prompt has fewer media markers than the media "
                "that was passed."
            )
        return expanded, sample

    def _preprocess_media(self, x, sequence_length, training):
        # This path runs eagerly on Python lists, so a tensor length must
        # become an int.
        sequence_length = int(sequence_length)
        prompts, images, videos, fps, audios, batched = self._split_media(x)
        if not prompts:
            raise ValueError("`prompts` must not be empty.")
        expanded, samples = zip(
            *[
                self._expand_sample(*args)
                for args in zip(prompts, images, videos, fps, audios)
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
        image_id = self.tokenizer.image_token_id
        video_id = self.tokenizer.video_token_id
        audio_id = self.tokenizer.audio_token_id
        types = [
            [
                IMAGE_TOKEN
                if token == image_id
                else VIDEO_TOKEN
                if token == video_id
                else AUDIO_TOKEN
                if token == audio_id
                else TEXT_TOKEN
                for token in row
            ]
            for row in token_ids
        ]
        # == vision shapes ==
        num_patches = max(
            [sum(len(p) for p in s["patches"]) for s in samples] + [0]
        )
        max_items = max([len(s["grids"]) for s in samples] + [0])
        # == audio shapes ==
        chunk_len = self._chunk_len if self.audio_converter else 100
        max_clips = max([len(s["audio"]) for s in samples] + [0])
        max_frames = max([a[1] for s in samples for a in s["audio"]] + [0])
        chunk_rows = (
            _cnn_output_length(min(chunk_len, max_frames)) if max_frames else 0
        )
        chunks_per_clip = -(-max_frames // chunk_len) if max_frames else 0
        rows_per_clip = chunks_per_clip * chunk_rows
        if not training and all(
            not all(row[:sequence_length]) for row in padding_mask
        ):
            # Each new media shape compiles `generate` again, so round the
            # shapes up. Padded rows go to padding positions, which needs a
            # padding position in every sample.
            num_patches = _bucket(num_patches, self._merge_size**2)
            max_items = _bucket(max_items, 1)
            max_clips = _bucket(max_clips, 1)
        vision_indices = self._vision_indices(
            [row[:sequence_length] for row in types],
            [row[:sequence_length] for row in padding_mask],
            samples,
            width=num_patches // self._merge_size**2 if num_patches else 0,
        )
        audio_indices = self._audio_indices(
            [row[:sequence_length] for row in types],
            [row[:sequence_length] for row in padding_mask],
            samples,
            max_clips,
            rows_per_clip,
        )
        # == positions ==
        position_ids = []
        for b, sample in enumerate(samples):
            length = sum(padding_mask[b])
            positions = _mrope_positions_hf(
                types[b][:length],
                [list(g) for g in sample["images"]],
                [list(g) for g in sample["videos"]],
                [a[2] for a in sample["audio"]],
                list(sample["second_per_grids"]),
                self._merge_size,
                self.position_id_per_seconds,
            )
            if len(positions) < length:
                raise ValueError(
                    "The media tokens do not fit in `sequence_length`. "
                    "Pass a larger `sequence_length`."
                )
            positions = positions[:length]
            position_ids.append(positions + [[0, 0, 0]] * (total - length))

        # == assemble host outputs ==
        converter = self.image_converter or self.video_converter
        pieces, grids = [], []
        if converter is not None:
            patch_shape = (
                converter.temporal_patch_size,
                converter.patch_size,
                converter.patch_size,
                3,
            )
            for sample in samples:
                pieces += [
                    convert_to_numpy(p).astype("float32")
                    for p in sample["patches"]
                ]
                missing = num_patches - sum(len(p) for p in sample["patches"])
                if missing:
                    pieces.append(np.zeros((missing,) + patch_shape, "float32"))
                grids.append(
                    sample["grids"]
                    + [[0, 0, 0]] * (max_items - len(sample["grids"]))
                )
        mel = (
            self.audio_converter.num_mels
            if self.audio_converter is not None
            else 0
        )
        # Clips are flattened across the batch in sample order, with
        # zero-length padding clips filling every sample up to `max_clips`,
        # so every sample owns exactly `max_clips` row blocks.
        total_clips = batch_size * max_clips
        audio_features = np.zeros(
            (total_clips, max_frames, mel), dtype="float32"
        )
        audio_lengths = np.zeros((total_clips,), dtype="int32")
        for b, sample in enumerate(samples):
            for c, (features, num_frames, _) in enumerate(sample["audio"]):
                row = b * max_clips + c
                audio_features[row, :num_frames] = features.astype("float32")
                audio_lengths[row] = num_frames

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
        }
        if converter is not None:
            x.update(
                {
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
            )
        if self.audio_converter is not None:
            x.update(
                {
                    "audio_features": audio_features,
                    "audio_lengths": audio_lengths,
                    "audio_indices": to_tensor(audio_indices, "int32"),
                }
            )
        if not training:
            return x if batched else self._unbatch(x)
        y = to_tensor([r[1:] for r in token_ids], "int32")
        # Media placeholders are replaced by media features, so the model
        # is not trained to predict them.
        sample_weight = to_tensor(
            [
                [keep and not kind for keep, kind in zip(mask[1:], row[1:])]
                for mask, row in zip(padding_mask, types)
            ],
            "bool",
        )
        if not batched:
            x = self._unbatch(x)
            y, sample_weight = y[0], sample_weight[0]
        return keras.utils.pack_x_y_sample_weight(x, y, sample_weight)

    @staticmethod
    def _unbatch(x):
        # `audio_features` and `audio_lengths` are flattened across the
        # batch and carry no batch axis; with a single sample they are
        # already in their unbatched layout.
        flat = ("audio_features", "audio_lengths")
        return {k: v if k in flat else v[0] for k, v in x.items()}

    def _vision_indices(self, types, padding_mask, samples, width):
        """Positions of the vision tokens in each sample, padded to `width`."""
        indices = []
        for b, sample in enumerate(samples):
            expected = sum(len(p) for p in sample["patches"])
            found = [
                i
                for i, kind in enumerate(types[b])
                if kind in (IMAGE_TOKEN, VIDEO_TOKEN)
            ]
            if len(found) * self._merge_size**2 != expected:
                raise ValueError(
                    "The vision tokens do not fit in `sequence_length`. "
                    f"Sample {b} needs {expected // self._merge_size**2} "
                    f"vision tokens but only {len(found)} are left after "
                    "truncation. Pass a larger `sequence_length`."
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
                        "padded vision features. Increase `sequence_length`; "
                        "media that fits exactly still needs padding slack."
                    )
                indices[b] += [free[i % len(free)] for i in range(missing)]
        return indices

    def _audio_indices(
        self, types, padding_mask, samples, clips_per_sample, rows_per_clip
    ):
        """Positions for the audio feature rows of each sample.

        The rows of every clip are contiguous in the encoder output, with
        the valid rows first. Every clip contributes its audio token
        positions followed by padding positions for the rows its valid
        tokens do not use, so the row order matches the indices.
        `clips_per_sample` and `rows_per_clip` are the feature layout
        values, including any generation-time bucketing.
        """
        indices = []
        for b, sample in enumerate(samples):
            runs = []
            for i, kind in enumerate(types[b]):
                is_run_start = i == 0 or types[b][i - 1] != AUDIO_TOKEN
                if kind == AUDIO_TOKEN and is_run_start:
                    j = i
                    while j < len(types[b]) and types[b][j] == AUDIO_TOKEN:
                        j += 1
                    runs.append(list(range(i, j)))
            expected_clips = len(sample["audio"])
            if len(runs) != expected_clips:
                raise ValueError(
                    "The audio tokens do not fit in `sequence_length`. "
                    f"Sample {b} has {expected_clips} audio clips but only "
                    f"{len(runs)} audio runs are left after truncation. "
                    "Pass a larger `sequence_length`."
                )
            free = [i for i, keep in enumerate(padding_mask[b]) if not keep]
            sample_indices = []
            free_idx = 0
            for clip_idx in range(clips_per_sample):
                if clip_idx < len(runs):
                    run = runs[clip_idx]
                    expected = sample["audio"][clip_idx][2]
                    if len(run) != expected:
                        raise ValueError(
                            "The audio tokens do not fit in `sequence_length`."
                        )
                    sample_indices += run
                    padding = rows_per_clip - len(run)
                else:
                    padding = rows_per_clip
                if padding:
                    if not free:
                        raise ValueError(
                            f"Sample {b} has no padding position left for "
                            "the padded audio features. Increase "
                            "`sequence_length`; media that fits exactly "
                            "still needs padding slack."
                        )
                    for _ in range(padding):
                        sample_indices.append(free[free_idx % len(free)])
                        free_idx += 1
            indices.append(sample_indices)
        return indices

    def get_config(self):
        config = super().get_config()
        config["default_video_fps"] = self.default_video_fps
        config["position_id_per_seconds"] = self.position_id_per_seconds
        return config
