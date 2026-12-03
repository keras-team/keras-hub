import math
import re

import keras
import numpy as np

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.gemma4.gemma4_causal_lm_preprocessor import (
    Gemma4CausalLMPreprocessor,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_audio_converter import (
    Gemma4UnifiedAudioConverter,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_backbone import (
    Gemma4UnifiedBackbone,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_image_converter import (
    Gemma4UnifiedImageConverter,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_tokenizer import (
    Gemma4UnifiedTokenizer,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_video_converter import (
    Gemma4UnifiedVideoConverter,
)
from keras_hub.src.utils.tensor_utils import (
    convert_preprocessing_outputs_python,
)
from keras_hub.src.utils.tensor_utils import convert_to_numpy
from keras_hub.src.utils.tensor_utils import in_tf_function
from keras_hub.src.utils.tensor_utils import strip_to_ragged_python
from keras_hub.src.utils.tensor_utils import tf


def _get_num_vision_tokens(
    h, w, patch_size, max_soft_tokens, pooling_kernel_size
):
    """Compute merged vision soft-token count matching HF aspect-ratio cap."""
    total_px = h * w
    max_patches = max_soft_tokens * (pooling_kernel_size**2)
    target_px = max_patches * (patch_size**2)
    factor = math.sqrt(target_px / total_px)
    side_mult = pooling_kernel_size * patch_size
    max_side = max_soft_tokens * side_mult

    target_h = int(math.floor(factor * h / side_mult)) * side_mult
    target_w = int(math.floor(factor * w / side_mult)) * side_mult
    if target_h == 0 and target_w == 0:
        target_h = target_w = side_mult
    elif target_h == 0:
        target_h = side_mult
        target_w = max(min((w // h) * side_mult, max_side), side_mult)
    elif target_w == 0:
        target_w = side_mult
        target_h = max(min((h // w) * side_mult, max_side), side_mult)

    return ((target_h // patch_size) * (target_w // patch_size)) // (
        pooling_kernel_size**2
    )


def _decode_str(x):
    return x.decode("utf-8") if isinstance(x, bytes) else str(x)


def _backend_tensors_to_numpy(x):
    """Move eager backend tensors in `x` to NumPy without touching TF graphs."""
    has_tf_tensor = tf is not None and hasattr(tf, "Tensor")
    if has_tf_tensor and hasattr(tf, "RaggedTensor"):
        if isinstance(x, tf.RaggedTensor):
            return x
    if has_tf_tensor and isinstance(x, tf.Tensor) and not hasattr(x, "numpy"):
        return x
    if isinstance(x, dict):
        return {k: _backend_tensors_to_numpy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_backend_tensors_to_numpy(v) for v in x)
    if keras.ops.is_tensor(x):
        arr = keras.ops.convert_to_numpy(x)
        if arr.dtype == object or arr.dtype.kind == "S":
            val = arr.tolist()
            if isinstance(val, bytes):
                return val.decode("utf-8")
            if isinstance(val, list):
                return [_decode_str(v) for v in val]
            return val
        return arr
    return x


def _indices_from_mask_numpy(mask, max_tokens=None):
    """Compute per-row indices where `mask` is True, zero-padded to width."""
    rows = [np.flatnonzero(row).astype(np.int32) for row in mask]
    width = (
        max_tokens
        if max_tokens is not None
        else max((len(r) for r in rows), default=0)
    )
    out = np.zeros((len(rows), width), dtype=np.int32)
    for idx, row in enumerate(rows):
        n = min(len(row), width)
        if n > 0:
            out[idx, :n] = row[:n]
    return out


def _maybe_to_tf(obj):
    if tf is not None and hasattr(tf, "convert_to_tensor"):
        return keras.tree.map_structure(tf.convert_to_tensor, obj)
    return obj


@keras_hub_export("keras_hub.models.Gemma4UnifiedCausalLMPreprocessor")
class Gemma4UnifiedCausalLMPreprocessor(Gemma4CausalLMPreprocessor):
    """Gemma4 Unified Causal LM preprocessor.

    Subclasses `Gemma4CausalLMPreprocessor` for `Gemma4UnifiedBackbone`:
    inherits `build`, `get_config`, `from_config`, TF `call`,
    `generate_preprocess`, `generate_postprocess`, `_format_output`, and
    `_get_vision_indices`, overriding only the unified-model hooks and
    providing a TF-free pure-Python/NumPy path outside `tf.data`.

    Args:
        tokenizer: A `keras_hub.models.Gemma4UnifiedTokenizer` instance.
        audio_input_feat_size: int. Number of raw audio samples per audio
            soft-token frame. Defaults to `640`.
        **kwargs: Additional keyword arguments forwarded to
            `Gemma4CausalLMPreprocessor` (including `image_converter`,
            `audio_converter`, `video_converter`, `sequence_length`,
            `add_start_token`, `add_end_token`).

    Examples:

    ```python
    import keras_hub

    preprocessor = (
        keras_hub.models.Gemma4UnifiedCausalLMPreprocessor.from_preset(
            "gemma4_unified_instruct_12b"
        )
    )
    preprocessor({"prompts": ["Hello world"], "responses": ["Hi!"]})
    ```
    """

    backbone_cls = Gemma4UnifiedBackbone
    tokenizer_cls = Gemma4UnifiedTokenizer
    image_converter_cls = Gemma4UnifiedImageConverter
    audio_converter_cls = Gemma4UnifiedAudioConverter
    video_converter_cls = Gemma4UnifiedVideoConverter

    def _check_tf_installed(self):
        pass

    def _format_text_only_position_ids(self, position_ids, batched):
        return position_ids if batched else tf.squeeze(position_ids, axis=0)

    def _prepare_postprocess_inputs(self, x):
        return x["token_ids"], x["padding_mask"]

    def _get_postprocess_strip_ids(self):
        return list(self.tokenizer.special_token_ids)

    def __init__(self, tokenizer, audio_input_feat_size=640, **kwargs):
        super().__init__(
            tokenizer=tokenizer,
            audio_input_feat_size=audio_input_feat_size,
            **kwargs,
        )

    def _image_patch_dim(self):
        conv = self.image_converter or getattr(
            self.video_converter, "image_converter", None
        )
        if conv is not None:
            ps = getattr(conv, "model_patch_size", conv.patch_size)
            return 3 * (ps**2)
        return 48

    def _max_vision_tokens(self, vision_mask, has_videos=False, use_tf=True):
        if has_videos and self.video_converter is not None:
            if use_tf:
                return tf.reduce_max(
                    tf.reduce_sum(tf.cast(vision_mask, tf.int32), axis=-1)
                )
            return int(np.max(np.sum(vision_mask, axis=-1)))
        if self.image_converter is not None:
            return self.max_images_per_prompt * self.num_vision_tokens_per_image
        if self.video_converter is not None:
            return (
                self.num_frames_per_video * self.video_converter.max_soft_tokens
            )
        return None

    def _audio_output_lengths(self, row_lengths, stride):
        return tf.cast((row_lengths + stride - 1) // stride, tf.int32)

    def _validate_multimodal_inputs(self, images, videos):
        if images is not None and videos is not None:
            raise ValueError(
                "Cannot process both `images` and `videos` in the same call."
            )

    def _prepare_vision_and_expand_prompts(
        self,
        prompts,
        images,
        videos,
        pixel_values,
        pixel_position_ids,
        batched,
    ):
        if (
            images is not None
            and self.image_converter is not None
            and pixel_position_ids is None
        ):
            vision_dict = self._preprocess_images(images, batched)
            pixel_values = vision_dict["pixel_values"]
            pixel_position_ids = vision_dict["pixel_position_ids"]
        elif (
            videos is not None
            and self.video_converter is not None
            and pixel_position_ids is None
        ):
            videos_dict = self._preprocess_videos(videos, batched)
            pixel_values = videos_dict["pixel_values"]
            pixel_position_ids = videos_dict["pixel_position_ids"]

        expected_vision_tokens = None
        if self.image_converter is not None:
            prompts, expected_vision_tokens = self._expand_image_prompt(
                prompts, pixel_position_ids, batched=batched
            )
        if self.video_converter is not None:
            prompts = self._expand_video_prompt(prompts, videos)
        return prompts, pixel_values, pixel_position_ids, expected_vision_tokens

    def _expand_audio_prompt(
        self, prompts, audio, audio_mel, audio_mel_mask, batched
    ):
        exact_tokens = None
        if audio is not None and audio_mel is None:
            audio_mel, audio_mel_mask = self._preprocess_audio(audio, batched)
            output_lengths = tf.reduce_sum(audio_mel_mask, axis=[1, 2])
            sub = self.audio_converter.audio_subsampling_factor
            exact_tokens = (output_lengths + sub - 1) // sub
            aud_pattern = re.escape(self.audio_placeholder)

            def _expand_one(args):
                prompt, count = args
                count = tf.maximum(tf.cast(count, tf.int32), 1)
                joined = tf.strings.reduce_join(
                    tf.repeat(self.audio_placeholder, count), axis=0
                )
                repl = tf.strings.join(
                    [
                        self.start_of_audio_token,
                        joined,
                        self.end_of_audio_token,
                    ]
                )
                return tf.strings.regex_replace(prompt, aud_pattern, repl)

            prompts = tf.map_fn(
                _expand_one,
                (prompts, exact_tokens),
                fn_output_signature=tf.string,
            )
        return prompts, audio_mel, audio_mel_mask, exact_tokens

    def _preprocess_images_python(self, images, batched):
        """Convert images per item without spatial zero-padding."""
        if isinstance(images, (list, tuple)):
            if not images:
                raise ValueError("`images` list cannot be empty.")
            first = images[0]
            if not batched:
                samples = [
                    list(first)
                    if isinstance(first, (list, tuple))
                    else list(images)
                ]
            elif isinstance(first, (list, tuple)):
                samples = [list(s) for s in images]
            elif np.asarray(convert_to_numpy(first)).ndim == 4:
                samples = [
                    list(np.asarray(convert_to_numpy(s))) for s in images
                ]
            else:
                samples = [[s] for s in images]
        else:
            arr = np.asarray(convert_to_numpy(images))
            if arr.ndim == 3:
                arr = arr[np.newaxis, np.newaxis, ...]
            elif arr.ndim == 4:
                arr = arr[np.newaxis, ...] if not batched else arr[:, None, ...]
            samples = [list(arr[b]) for b in range(arr.shape[0])]

        samples = [s[: self.max_images_per_prompt] for s in samples]
        num_slots = max((len(s) for s in samples), default=0)
        patch_dim = self._image_patch_dim()
        max_soft = self.image_converter.max_soft_tokens

        batch_pvs, batch_pos = [], []
        for s in samples:
            pvs, poss = [], []
            for img in s:
                img_arr = np.asarray(convert_to_numpy(img), dtype="float32")
                out = self.image_converter._call_python(img_arr)
                pv = np.asarray(convert_to_numpy(out["pixel_values"]))
                pos = np.asarray(convert_to_numpy(out["pixel_position_ids"]))
                pvs.append(pv[0] if pv.ndim == 3 else pv)
                poss.append(pos[0] if pos.ndim == 3 else pos)
            while len(pvs) < num_slots:
                pvs.append(np.zeros((max_soft, patch_dim), dtype="float32"))
                poss.append(np.full((max_soft, 2), -1, dtype="int32"))
            batch_pvs.append(np.stack(pvs, axis=0))
            batch_pos.append(np.stack(poss, axis=0))

        return {
            "pixel_values": np.stack(batch_pvs, axis=0).astype("float32"),
            "pixel_position_ids": np.stack(batch_pos, axis=0).astype("int32"),
        }

    def _preprocess_images(self, images, batched):
        if not in_tf_function():
            return _maybe_to_tf(self._preprocess_images_python(images, batched))
        if isinstance(images, tf.Tensor) and len(images.shape) == 5:
            images = images[:, : self.max_images_per_prompt]
        return super()._preprocess_images(images, batched)

    def _preprocess_audio_python(self, audio, batched):
        if isinstance(audio, (list, tuple)):
            if not batched and (
                not audio or isinstance(audio[0], (int, float, np.number))
            ):
                clips = [np.asarray(convert_to_numpy(audio), dtype="float32")]
            else:
                clips = [
                    np.asarray(convert_to_numpy(c), dtype="float32")
                    for c in audio
                ]
        else:
            arr = np.asarray(convert_to_numpy(audio), dtype="float32")
            clips = [arr] if arr.ndim == 1 else list(arr)

        row_lengths = np.array([c.shape[-1] for c in clips], dtype="int32")
        mel = np.asarray(
            convert_to_numpy(self.audio_converter._call_python(clips)),
            dtype="float32",
        )
        if mel.ndim == 2:
            mel = mel[np.newaxis, ...]
        mel = mel[:, np.newaxis, :, :]
        stride = self.audio_converter.stride
        out_lens = (row_lengths + stride - 1) // stride
        mask = (
            np.arange(mel.shape[2], dtype="int32")[np.newaxis, :]
            < out_lens[:, np.newaxis]
        ).astype("int32")[:, np.newaxis, :]
        return mel, mask

    def _preprocess_audio(self, audio, batched):
        if not in_tf_function():
            return _maybe_to_tf(self._preprocess_audio_python(audio, batched))
        return super()._preprocess_audio(audio, batched)

    def _preprocess_videos_python(self, videos, batched):
        """Convert each video individually without temporal black-frame pad."""
        if isinstance(videos, (list, tuple)):
            if not videos:
                raise ValueError("`videos` cannot be empty.")
            first = videos[0]
            if not batched:
                if isinstance(first, (list, tuple)):
                    vid_list = [first]
                else:
                    is_frames = np.asarray(convert_to_numpy(first)).ndim == 3
                    vid_list = [videos] if is_frames else [first]
            else:
                vid_list = list(videos)
        else:
            arr = np.asarray(convert_to_numpy(videos))
            vid_list = [arr] if arr.ndim == 4 else list(arr)

        outs = [
            self.video_converter._process_single_video_python(v)
            for v in vid_list
        ]
        max_f = max(o["pixel_values"].shape[1] for o in outs)
        pvs, poss = [], []
        for o in outs:
            pv, pos = o["pixel_values"], o["pixel_position_ids"]
            pad_f = max_f - pv.shape[1]
            if pad_f > 0:
                pv = np.pad(pv, ((0, 0), (0, pad_f), (0, 0), (0, 0)))
                pos = np.pad(
                    pos,
                    ((0, 0), (0, pad_f), (0, 0), (0, 0)),
                    constant_values=-1,
                )
            pvs.append(pv)
            poss.append(pos)
        return {
            "pixel_values": np.concatenate(pvs, axis=0).astype("float32"),
            "pixel_position_ids": np.concatenate(poss, axis=0).astype("int32"),
        }

    def _preprocess_videos(self, videos, batched):
        if not in_tf_function():
            return _maybe_to_tf(self._preprocess_videos_python(videos, batched))
        return super()._preprocess_videos(videos, batched)

    def _single_video_n_tokens(self, video):
        v = video
        while isinstance(v, (list, tuple)):
            if not v:
                return self.num_vision_tokens_per_frame
            v = v[0]
        if not hasattr(v, "shape"):
            raise ValueError(
                f"Cannot determine video dimensions from {type(v)}."
            )
        shape = tuple(v.shape)
        if len(shape) < 3:
            raise ValueError(f"Expected >= 3-D video, got shape {shape}.")
        if shape[-3] is None or shape[-2] is None:
            return self.num_vision_tokens_per_frame
        return _get_num_vision_tokens(
            int(shape[-3]),
            int(shape[-2]),
            self.video_converter.patch_size,
            self.video_converter.max_soft_tokens,
            self.video_converter.pooling_kernel_size,
        )

    def _compute_video_n_tokens(self, videos):
        """Return per-frame vision token count(s) without int(None)/.numpy()."""
        if isinstance(videos, (list, tuple)):
            if not videos:
                return self.num_vision_tokens_per_frame
            if len(videos) > 1:
                first = videos[0]
                if isinstance(first, (list, tuple)) or (
                    hasattr(first, "shape") and len(first.shape) >= 4
                ):
                    return [self._single_video_n_tokens(v) for v in videos]
        return self._single_video_n_tokens(videos)

    def _expand_image_prompt_python(
        self, prompts, pixel_position_ids, batched=True
    ):
        if pixel_position_ids is not None:
            pos = np.asarray(convert_to_numpy(pixel_position_ids))
            if not batched and pos.ndim == 3:
                pos = pos[np.newaxis, ...]
            if pos.ndim == 3:
                pos = pos[:, np.newaxis, ...]
            counts_mat = np.sum(pos[..., 0] >= 0, axis=-1).astype("int32")
            n_imgs = np.sum(counts_mat > 0, axis=-1)
        else:
            counts_mat = np.full(
                (len(prompts), self.max_images_per_prompt),
                self.num_vision_tokens_per_image,
                dtype="int32",
            )
            n_imgs = np.zeros((len(prompts),), dtype="int32")

        expanded, totals = [], []
        for b, prompt in enumerate(prompts):
            parts = prompt.split(self.image_placeholder)
            n_occ = len(parts) - 1
            if n_imgs[b] < n_occ:
                raise ValueError(
                    f"Expected at least {n_occ} images for the placeholders "
                    f"in prompt {b}, but only received {int(n_imgs[b])} valid "
                    "images."
                )
            counts = counts_mat[b, :n_occ]
            totals.append(int(np.sum(counts)))
            chunks = [parts[0]]
            for i in range(n_occ):
                c = max(int(counts[i]), 1)
                chunks.append(
                    f"{self.start_of_image_token}"
                    f"{self.image_placeholder * c}{self.end_of_image_token}"
                )
                chunks.append(parts[i + 1])
            expanded.append("".join(chunks))
        return expanded, np.array(totals, dtype="int32")

    def _expand_image_prompt(self, prompts, pixel_position_ids, batched=True):
        if not in_tf_function() and hasattr(prompts, "numpy"):
            p_list = [_decode_str(p) for p in prompts.numpy()]
            exp, totals = self._expand_image_prompt_python(
                p_list, pixel_position_ids, batched=batched
            )
            return tf.constant(exp, dtype=tf.string), tf.constant(
                totals, dtype=tf.int32
            )

        if pixel_position_ids is not None:
            pos_ids = pixel_position_ids
            if not batched:
                pos_ids = tf.expand_dims(pos_ids, 0)
            if len(pos_ids.shape) == 3:
                pos_ids = tf.expand_dims(pos_ids, 1)
            tokens_per_image = tf.reduce_sum(
                tf.cast(pos_ids[..., 0] >= 0, tf.int32), axis=-1
            )
            num_images_provided = tf.reduce_sum(
                tf.cast(tokens_per_image > 0, tf.int32), axis=-1
            )
        else:
            tokens_per_image = tf.fill(
                [tf.shape(prompts)[0], self.max_images_per_prompt],
                self.num_vision_tokens_per_image,
            )
            num_images_provided = tf.zeros([tf.shape(prompts)[0]], tf.int32)

        parts_per_prompt = tf.strings.split(prompts, self.image_placeholder)
        num_placeholders = tf.cast(
            parts_per_prompt.row_lengths() - 1
            if hasattr(parts_per_prompt, "row_lengths")
            else tf.expand_dims(tf.shape(parts_per_prompt)[0] - 1, 0),
            tf.int32,
        )
        assert_op = tf.debugging.Assert(
            tf.reduce_all(num_images_provided >= num_placeholders),
            ["Not enough images for the <|image|> placeholders."],
        )
        with tf.control_dependencies([assert_op]):
            prompts = tf.identity(prompts)

        def _replace_one(args):
            prompt, counts = args
            parts = tf.strings.split(prompt, self.image_placeholder)
            n_occ = tf.shape(parts)[0] - 1
            valid_counts = counts[:n_occ]

            def _repl(c):
                joined = tf.strings.reduce_join(
                    tf.repeat(self.image_placeholder, tf.maximum(c, 1))
                )
                return tf.strings.join(
                    [
                        self.start_of_image_token,
                        joined,
                        self.end_of_image_token,
                    ]
                )

            repls = tf.map_fn(
                _repl, valid_counts, fn_output_signature=tf.string
            )
            tail = tf.map_fn(
                lambda i: tf.strings.join([repls[i], parts[i + 1]]),
                tf.range(n_occ),
                fn_output_signature=tf.string,
            )
            return (
                tf.strings.join([parts[0], tf.strings.reduce_join(tail)]),
                tf.reduce_sum(valid_counts),
            )

        return tf.map_fn(
            _replace_one,
            (prompts, tokens_per_image),
            fn_output_signature=(tf.string, tf.int32),
        )

    def _video_num_frames(self, videos, batch_index=None):
        """Return kept frame count min(total_frames, num_frames_per_video)."""
        if videos is None:
            return self.num_frames_per_video
        v = videos
        if isinstance(v, (list, tuple)):
            if not v:
                return self.num_frames_per_video
            if batch_index is not None and batch_index < len(v):
                first = v[0]
                is_multi = isinstance(first, (list, tuple)) or (
                    hasattr(first, "shape") and len(first.shape) >= 4
                )
                if is_multi:
                    v = v[batch_index]
        if isinstance(v, (list, tuple)):
            total_f = len(v)
        elif hasattr(v, "shape") and len(v.shape) >= 4:
            f_dim = v.shape[-4]
            if f_dim is None:
                return self.num_frames_per_video
            total_f = int(f_dim)
        else:
            return self.num_frames_per_video
        return min(total_f, self.num_frames_per_video)

    def _expand_video_prompt_python(self, prompts, videos):
        n_tokens = (
            self._compute_video_n_tokens(videos)
            if videos is not None
            else self.num_vision_tokens_per_frame
        )
        vid_re = re.compile(re.escape(self.video_placeholder))
        meta_list = getattr(self, "video_metadata", None)
        if meta_list is not None and not isinstance(meta_list, (list, tuple)):
            meta_list = [meta_list]
        out = []
        for b, prompt in enumerate(prompts):
            nt = n_tokens[b] if isinstance(n_tokens, list) else n_tokens
            if meta_list is not None and b < len(meta_list):
                f_idx = meta_list[b]["frames_indices"]
                fps = meta_list[b].get("fps", self.video_fps)
            else:
                nf = self._video_num_frames(videos, batch_index=b)
                f_idx = list(range(nf))
                fps = self.video_fps
            rep = self._build_video_replacement(nt, f_idx, fps)
            out.append(vid_re.sub(rep, prompt, count=1))
        return out

    def _expand_video_prompt(self, prompts, videos):
        n_tokens = (
            self._compute_video_n_tokens(videos)
            if videos is not None
            else self.num_vision_tokens_per_frame
        )
        vid_pattern = re.escape(self.video_placeholder)
        meta_list = getattr(self, "video_metadata", None)

        if meta_list is None and not isinstance(n_tokens, list):
            nf = self._video_num_frames(videos)
            replacement = self._build_video_replacement(
                n_tokens, list(range(nf)), self.video_fps
            )
            return tf.strings.regex_replace(prompts, vid_pattern, replacement)

        if not in_tf_function() and hasattr(prompts, "numpy"):
            p_list = [_decode_str(p) for p in prompts.numpy()]
            return tf.constant(
                self._expand_video_prompt_python(p_list, videos),
                dtype=tf.string,
            )

        # Graph-safe path for >=2 videos inside tf.function / tf.data: build
        # per-sample replacement strings and map tf.strings.regex_replace.
        if meta_list is not None and not isinstance(meta_list, (list, tuple)):
            meta_list = [meta_list]
        num_items = (
            len(n_tokens)
            if isinstance(n_tokens, list)
            else (len(meta_list) if meta_list is not None else 1)
        )
        repls = []
        for b in range(num_items):
            nt = n_tokens[b] if isinstance(n_tokens, list) else n_tokens
            if meta_list is not None and b < len(meta_list):
                f_idx = meta_list[b]["frames_indices"]
                fps = meta_list[b].get("fps", self.video_fps)
            else:
                nf = self._video_num_frames(videos, batch_index=b)
                f_idx = list(range(nf))
                fps = self.video_fps
            repls.append(self._build_video_replacement(nt, f_idx, fps))
        repl_tensor = tf.constant(repls, dtype=tf.string)
        return tf.map_fn(
            lambda args: tf.strings.regex_replace(
                args[0], vid_pattern, args[1]
            ),
            (prompts, repl_tensor),
            fn_output_signature=tf.string,
        )

    def __call__(self, *args, **kwargs):
        if args:
            args = (_backend_tensors_to_numpy(args[0]),) + args[1:]
        if "x" in kwargs:
            kwargs["x"] = _backend_tensors_to_numpy(kwargs["x"])
        return super().__call__(*args, **kwargs)

    def _unpack_python_inputs(self, x):
        is_dict = isinstance(x, dict)
        prompts = x["prompts"] if is_dict else x
        responses = x.get("responses") if is_dict else None
        pixel_values = x.get("pixel_values") if is_dict else None
        pixel_position_ids = x.get("pixel_position_ids") if is_dict else None
        images = x.get("images") if is_dict else None
        videos = x.get("videos") if is_dict else None
        audio = x.get("audio") if is_dict else None
        audio_mel = x.get("audio_mel") if is_dict else None
        audio_mel_mask = x.get("audio_mel_mask") if is_dict else None

        batched = not isinstance(prompts, (str, bytes))
        prompts = (
            [_decode_str(prompts)]
            if not batched
            else [_decode_str(p) for p in prompts]
        )
        if responses is not None:
            responses = (
                [_decode_str(responses)]
                if not batched
                else [_decode_str(r) for r in responses]
            )
            if len(prompts) != len(responses):
                raise ValueError(
                    f"Batch mismatch: {len(prompts)} vs {len(responses)}."
                )

        if self.text_only_model and (
            pixel_values is not None or images is not None or audio is not None
        ):
            raise ValueError(
                "Text-only preprocessor received multimodal inputs."
            )
        self._validate_multimodal_inputs(images, videos)
        return (
            prompts,
            responses,
            pixel_values,
            pixel_position_ids,
            images,
            videos,
            audio,
            audio_mel,
            audio_mel_mask,
            batched,
        )

    def _preprocess_python_media(
        self,
        prompts,
        images,
        videos,
        audio,
        pixel_values,
        pixel_position_ids,
        audio_mel,
        audio_mel_mask,
        batched,
    ):
        has_videos = False
        if (
            images is not None
            and self.image_converter is not None
            and pixel_position_ids is None
        ):
            vision_dict = self._preprocess_images_python(images, batched)
            pixel_values = vision_dict["pixel_values"]
            pixel_position_ids = vision_dict["pixel_position_ids"]
        elif (
            videos is not None
            and self.video_converter is not None
            and pixel_position_ids is None
        ):
            has_videos = True
            video_dict = self._preprocess_videos_python(videos, batched)
            pixel_values = video_dict["pixel_values"]
            pixel_position_ids = video_dict["pixel_position_ids"]

        expected_vision_tokens = None
        if self.image_converter is not None:
            prompts, expected_vision_tokens = self._expand_image_prompt_python(
                prompts, pixel_position_ids, batched=batched
            )
        if self.video_converter is not None:
            prompts = self._expand_video_prompt_python(prompts, videos)
        if (
            self.audio_converter is not None
            and audio is not None
            and audio_mel is None
        ):
            audio_mel, audio_mel_mask = self._preprocess_audio_python(
                audio, batched
            )
            subsampling = self.audio_converter.audio_subsampling_factor
            exact_audio_tokens = (
                np.sum(audio_mel_mask, axis=(1, 2)) + subsampling - 1
            ) // subsampling
            prompts = [
                prompt.replace(
                    self.audio_placeholder,
                    f"{self.start_of_audio_token}"
                    f"{self.audio_placeholder * max(int(count), 1)}"
                    f"{self.end_of_audio_token}",
                )
                for prompt, count in zip(prompts, exact_audio_tokens)
            ]
        return (
            prompts,
            pixel_values,
            pixel_position_ids,
            audio_mel,
            audio_mel_mask,
            expected_vision_tokens,
            has_videos,
        )

    def _finalize_python_audio(self, token_ids, audio_mel, audio_mel_mask):
        audio_mel = np.asarray(convert_to_numpy(audio_mel), dtype="float32")
        audio_mel_mask = np.asarray(
            convert_to_numpy(audio_mel_mask), dtype="int32"
        )
        placeholder_id = self._audio_placeholder_id
        subsampling = self.audio_converter.audio_subsampling_factor
        max_frames = (
            int(np.max(np.sum(token_ids == placeholder_id, axis=1)))
            * subsampling
        )
        audio_mel = audio_mel[:, :, :max_frames, :]
        audio_mel_mask = audio_mel_mask[:, :, :max_frames]
        audio_mask = token_ids == placeholder_id
        audio_indices = _indices_from_mask_numpy(audio_mask)
        return audio_mel, audio_mel_mask, audio_mask, audio_indices

    def _format_python_output(
        self,
        token_ids,
        padding_mask,
        response_mask,
        pixel_values,
        pixel_position_ids,
        images,
        videos,
        audio_mel,
        audio_mel_mask,
        audio_mask,
        audio_indices,
        expected_vision_tokens,
        has_videos,
        batched,
        return_labels,
        for_generate,
        y,
        sample_weight,
    ):
        def _maybe_squeeze(array):
            return array if batched else array[0]

        if self.text_only_model:
            if for_generate:
                return convert_preprocessing_outputs_python(
                    {
                        "token_ids": _maybe_squeeze(token_ids),
                        "padding_mask": _maybe_squeeze(padding_mask),
                    }
                )
            y_out = token_ids[..., 1:] if return_labels else y
            sw_out = response_mask[..., 1:] if return_labels else sample_weight
            token_out = token_ids[..., :-1] if return_labels else token_ids
            pad_out = padding_mask[..., :-1] if return_labels else padding_mask
            position_ids = np.tile(
                np.arange(token_out.shape[-1], dtype="int32")[np.newaxis, :],
                (token_out.shape[0], 1),
            )
            outputs = {
                "token_ids": _maybe_squeeze(token_out),
                "padding_mask": _maybe_squeeze(pad_out),
                "position_ids": _maybe_squeeze(position_ids),
            }
            if return_labels:
                return convert_preprocessing_outputs_python(
                    keras.utils.pack_x_y_sample_weight(
                        outputs, _maybe_squeeze(y_out), _maybe_squeeze(sw_out)
                    )
                )
            if y_out is not None:
                return convert_preprocessing_outputs_python(
                    keras.utils.pack_x_y_sample_weight(outputs, y_out, sw_out)
                )
            return convert_preprocessing_outputs_python(outputs)

        batch_size = token_ids.shape[0]
        if images is not None and self.image_converter is not None:
            vision_mask = token_ids == self.tokenizer.image_placeholder_id
        elif videos is not None and self.video_converter is not None:
            vision_mask = token_ids == self.tokenizer.video_placeholder_id
        elif pixel_values is not None:
            pixel_values = np.asarray(
                convert_to_numpy(pixel_values), dtype="float32"
            )
            pixel_position_ids = np.asarray(
                convert_to_numpy(pixel_position_ids), dtype="int32"
            )
            if not batched:
                pixel_values = pixel_values[np.newaxis, ...]
                pixel_position_ids = pixel_position_ids[np.newaxis, ...]
            vision_mask = token_ids == self.tokenizer.image_placeholder_id
        else:
            num_patches = 0 if self.image_converter is not None else 1
            pixel_values = np.zeros(
                (batch_size, 0, num_patches, self._image_patch_dim()),
                dtype="float32",
            )
            pixel_position_ids = np.zeros(
                (batch_size, 0, num_patches, 2), dtype="int32"
            )
            vision_mask = np.zeros_like(token_ids, dtype=bool)

        if return_labels:
            y_out, sw_out = token_ids[..., 1:], response_mask[..., 1:]
            token_ids = token_ids[..., :-1]
            vision_mask = vision_mask[..., :-1]
            padding_mask = padding_mask[..., :-1]
            if audio_mask is not None:
                audio_mask = audio_mask[..., :-1]
                audio_indices = _indices_from_mask_numpy(audio_mask)

        if expected_vision_tokens is not None and np.any(
            np.sum(vision_mask, axis=1) < expected_vision_tokens
        ):
            raise ValueError(
                "Image placeholders were truncated. "
                "Please raise `sequence_length`."
            )

        max_vision_tokens = self._max_vision_tokens(
            vision_mask, has_videos=has_videos, use_tf=False
        )
        vision_indices = _indices_from_mask_numpy(
            vision_mask, max_tokens=max_vision_tokens
        )
        seq_len = token_ids.shape[-1]
        position_ids = np.tile(
            np.arange(seq_len, dtype="int32")[np.newaxis, :], (batch_size, 1)
        )
        outputs = {
            "pixel_values": _maybe_squeeze(pixel_values),
            "pixel_position_ids": _maybe_squeeze(pixel_position_ids),
            "token_ids": _maybe_squeeze(token_ids),
            "vision_indices": _maybe_squeeze(vision_indices),
            "vision_mask": _maybe_squeeze(vision_mask),
            "padding_mask": _maybe_squeeze(padding_mask),
            "position_ids": _maybe_squeeze(position_ids),
        }
        if audio_mel is not None:
            outputs.update(
                {
                    "audio_mel": _maybe_squeeze(audio_mel),
                    "audio_mel_mask": _maybe_squeeze(audio_mel_mask),
                    "audio_indices": _maybe_squeeze(audio_indices),
                    "audio_mask": _maybe_squeeze(audio_mask),
                }
            )
        elif self.audio_input_feat_size > 0:
            outputs.update(
                {
                    "audio_mel": _maybe_squeeze(
                        np.zeros(
                            (batch_size, 0, 1, self.audio_input_feat_size),
                            "float32",
                        )
                    ),
                    "audio_mel_mask": _maybe_squeeze(
                        np.zeros((batch_size, 0, 1), "int32")
                    ),
                    "audio_indices": _maybe_squeeze(
                        np.zeros((batch_size, 0), "int32")
                    ),
                    "audio_mask": _maybe_squeeze(
                        np.zeros((batch_size, seq_len), bool)
                    ),
                }
            )

        if return_labels:
            return convert_preprocessing_outputs_python(
                keras.utils.pack_x_y_sample_weight(
                    outputs, _maybe_squeeze(y_out), _maybe_squeeze(sw_out)
                )
            )
        if (not for_generate) and y is not None:
            return convert_preprocessing_outputs_python(
                keras.utils.pack_x_y_sample_weight(outputs, y, sample_weight)
            )
        return convert_preprocessing_outputs_python(outputs)

    def _call_python(
        self,
        x,
        y=None,
        sample_weight=None,
        sequence_length=None,
        for_generate=False,
    ):
        if not self.built:
            self.build(None)
        target_seq_len = sequence_length or self.sequence_length
        (
            prompts,
            responses,
            pixel_values,
            pixel_position_ids,
            images,
            videos,
            audio,
            audio_mel,
            audio_mel_mask,
            batched,
        ) = self._unpack_python_inputs(x)
        (
            prompts,
            pixel_values,
            pixel_position_ids,
            audio_mel,
            audio_mel_mask,
            expected_vision_tokens,
            has_videos,
        ) = self._preprocess_python_media(
            prompts,
            images,
            videos,
            audio,
            pixel_values,
            pixel_position_ids,
            audio_mel,
            audio_mel_mask,
            batched,
        )

        tokenized_prompts = self.tokenizer(prompts)
        segments = (
            (tokenized_prompts, self.tokenizer(responses))
            if responses is not None
            else (tokenized_prompts,)
        )
        return_labels = (not for_generate) and (responses is not None)
        pack_length = target_seq_len + 1 if return_labels else target_seq_len
        token_ids, segment_ids = self.packer(
            segments,
            sequence_length=pack_length,
            add_start_value=self.add_start_token,
            add_end_value=False if for_generate else self.add_end_token,
        )
        token_ids = np.asarray(convert_to_numpy(token_ids), dtype="int32")
        segment_ids = np.asarray(convert_to_numpy(segment_ids), dtype="int32")
        response_mask = segment_ids == 1
        padding_mask = token_ids != self.tokenizer.pad_token_id

        audio_indices, audio_mask = None, None
        if (
            audio is not None or audio_mel is not None
        ) and self.audio_converter is not None:
            audio_mel, audio_mel_mask, audio_mask, audio_indices = (
                self._finalize_python_audio(
                    token_ids, audio_mel, audio_mel_mask
                )
            )

        return self._format_python_output(
            token_ids=token_ids,
            padding_mask=padding_mask,
            response_mask=response_mask,
            pixel_values=pixel_values,
            pixel_position_ids=pixel_position_ids,
            images=images,
            videos=videos,
            audio_mel=audio_mel,
            audio_mel_mask=audio_mel_mask,
            audio_mask=audio_mask,
            audio_indices=audio_indices,
            expected_vision_tokens=expected_vision_tokens,
            has_videos=has_videos,
            batched=batched,
            return_labels=return_labels,
            for_generate=for_generate,
            y=y,
            sample_weight=sample_weight,
        )

    def call(self, x, y=None, sample_weight=None, sequence_length=None):
        if self._use_tf_workflow():
            return super().call(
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
            for_generate=False,
        )

    def generate_preprocess(self, x, sequence_length=None):
        """Convert strings and media to integer/tensor inputs for generation."""
        x = _backend_tensors_to_numpy(x)
        if self._use_tf_workflow():
            return super().generate_preprocess(
                x, sequence_length=sequence_length
            )
        return self._call_python(
            x, sequence_length=sequence_length, for_generate=True
        )

    def _generate_postprocess_python(self, x):
        if not self.built:
            self.build(None)
        ids_to_strip = list(self.tokenizer.special_token_ids)
        if self.audio_converter is not None:
            for tid in (
                self._audio_placeholder_id,
                self.tokenizer.token_to_id(self.start_of_audio_token),
                self.tokenizer.token_to_id(self.end_of_audio_token),
            ):
                if tid is not None and tid not in ids_to_strip:
                    ids_to_strip.append(tid)
        stripped = strip_to_ragged_python(
            x["token_ids"], x["padding_mask"], ids_to_strip
        )
        output = self.tokenizer.detokenize(stripped)
        if self.audio_converter is not None:
            if (
                tf is not None
                and hasattr(tf, "Tensor")
                and isinstance(output, tf.Tensor)
            ):
                output = convert_to_numpy(output).tolist()
            toks = [
                t
                for t in (
                    self.audio_placeholder,
                    self.start_of_audio_token,
                    self.end_of_audio_token,
                )
                if t is not None
            ]
            pat = "|".join(re.escape(t) for t in toks)
            if isinstance(output, (str, bytes)):
                return re.sub(pat, "", _decode_str(output))
            return [re.sub(pat, "", _decode_str(s)) for s in output]
        return output

    def generate_postprocess(self, x):
        """Convert integer token output to strings for generation."""
        if self._use_tf_workflow():
            return super().generate_postprocess(x)
        return self._generate_postprocess_python(x)
