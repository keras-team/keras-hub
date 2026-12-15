import re

import grain
import keras
import numpy as np
import pytest

from keras_hub.src.models.qwen3_asr.qwen3_asr_audio_encoder import (
    Qwen3ASRAudioEncoder,
)
from keras_hub.src.models.qwen3_asr.qwen3_asr_audio_encoder import (
    Qwen3ASRMultiModalProjector,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_audio_converter import (
    Qwen3OmniAudioConverter,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_backbone import (
    Qwen3OmniBackbone,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_causal_lm_preprocessor import (
    Qwen3OmniCausalLMPreprocessor,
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
from keras_hub.src.models.qwen3_vl.qwen3_vl_vision_encoder import (
    Qwen3VLVisionEncoder,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tests.test_case import assert_grain_safe_types
from keras_hub.src.tokenizers.byte_pair_tokenizer import bytes_to_unicode

try:
    import torch
    import torchvision  # noqa: F401
    import transformers
    from tokenizers import Tokenizer
    from tokenizers import decoders
    from tokenizers import models
    from tokenizers import pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from transformers import Qwen2VLImageProcessor
    from transformers import Qwen2VLVideoProcessor
    from transformers import Qwen3OmniMoeProcessor
    from transformers import WhisperFeatureExtractor
    from transformers.models.qwen3_omni_moe import Qwen3OmniMoeThinkerConfig
    from transformers.models.qwen3_omni_moe import Qwen3OmniMoeThinkerModel
    from transformers.video_utils import VideoMetadata
except ImportError:
    torch = None
    transformers = None

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
]
IMAGE_PROMPT = "air <|vision_start|><|image_pad|><|vision_end|> at"
VIDEO_PROMPT = "air <|vision_start|><|video_pad|><|vision_end|> at"
AUDIO_PROMPT = "air <|audio_start|><|audio_pad|><|audio_end|> at"
MIXED_PROMPT = (
    "air <|vision_start|><|image_pad|><|vision_end|>"
    " <|audio_start|><|audio_pad|><|audio_end|> at"
)


def build_vocabulary():
    """Byte-level vocabulary, so that any ASCII text can be tokenized."""
    merges = [("Ġ", "a"), ("Ġ", "t"), ("a", "i"), ("ai", "r"), ("Ġa", "t")]
    vocabulary = {}
    for char in bytes_to_unicode()[1]:
        vocabulary[char] = len(vocabulary)
    for left, right in merges:
        vocabulary[left + right] = len(vocabulary)
    for token in SPECIAL_TOKENS:
        vocabulary[token] = len(vocabulary)
    return vocabulary, [f"{left} {right}" for left, right in merges]


class Qwen3OmniCausalLMPreprocessorTest(TestCase):
    def setUp(self):
        self.vocabulary, self.merges = build_vocabulary()
        self.tokenizer = Qwen3OmniTokenizer(
            vocabulary=self.vocabulary, merges=self.merges
        )
        # 4 pixel patches, 2x2 merge: a 16x16 image is a 4x4 patch grid.
        self.image_converter = Qwen3OmniImageConverter(
            patch_size=4,
            temporal_patch_size=2,
            merge_size=2,
            min_pixels=16,
            max_pixels=1000,
        )
        self.video_converter = Qwen3OmniVideoConverter(
            image_converter=self.image_converter,
            min_pixels=16,
            max_pixels=1000,
        )
        # 4 mel bins keep the feature arrays small. `n_window=50` chunks
        # audio at 100 mel frames, so one second of 16kHz audio (100
        # frames) is one chunk: `_get_feat_extract_output_length(100, 100)`
        # is 13 tokens after the three stride-2 convolutions.
        self.audio_converter = Qwen3OmniAudioConverter(num_mels=4)
        self.init_kwargs = {
            "tokenizer": self.tokenizer,
            "image_converter": self.image_converter,
            "video_converter": self.video_converter,
            "audio_converter": self.audio_converter,
            "sequence_length": 64,
        }
        self.preprocessor = Qwen3OmniCausalLMPreprocessor(**self.init_kwargs)
        rng = np.random.RandomState(0)
        self.image = rng.randint(0, 255, (16, 16, 3)).astype("uint8")
        self.video = rng.randint(0, 255, (4, 16, 16, 3)).astype("uint8")
        # 16000 samples at 16kHz is exactly 100 mel frames.
        self.audio = np.ones((16000,), dtype="float32") * 0.5

    def tok(self, name):
        return self.vocabulary[name]

    def test_preprocessor_basics(self):
        tokens = self.tokenizer("airplane at airport").tolist()
        padded = tokens + [self.tok("<|endoftext|>")] * (8 - len(tokens))
        end = self.tok("<|im_end|>")
        # Only the image converter: `run_preprocessor_test` maps per-sample
        # over tf.data, which the batch-flattened audio keys cannot survive.
        init_kwargs = {
            "tokenizer": self.tokenizer,
            "image_converter": self.image_converter,
            "sequence_length": 8,
        }
        self.run_preprocessor_test(
            cls=Qwen3OmniCausalLMPreprocessor,
            init_kwargs=init_kwargs,
            input_data=["airplane at airport"],
            expected_output=(
                {
                    "token_ids": [padded[:7] + [padded[7]]],
                    "padding_mask": [[1] * 8],
                    "position_ids": [[[i] * 3 for i in range(8)]],
                    "pixel_values": np.zeros((1, 0, 2, 4, 4, 3), "float32"),
                    "image_grid_thw": np.zeros((1, 0, 3), "int32"),
                    "vision_indices": np.zeros((1, 0), "int32"),
                },
                [padded[1:8] + [end]],
                [[1] * 8],
            ),
        )

    def test_text_only_generate_preprocess(self):
        x = self.preprocessor.generate_preprocess(["airplane at airport"])
        # "airplane at airport" is 14 tokens: "air" merges, the rest is
        # byte-level pieces and the two "Ġa"+"t" style merges.
        tokens = self.tokenizer("airplane at airport").tolist()
        self.assertLen(tokens, 14)
        token_ids = keras.ops.convert_to_numpy(x["token_ids"])
        self.assertAllEqual(token_ids[0, :14], tokens)
        self.assertAllEqual(token_ids[0, 14:], [self.tok("<|endoftext|>")] * 50)
        # Positions increment by one on all three channels; padding is 0.
        positions = keras.ops.convert_to_numpy(x["position_ids"])
        expected = np.zeros((64, 3), "int32")
        expected[:14] = np.arange(14)[:, None]
        self.assertAllEqual(positions[0], expected)
        # The media inputs are empty but present.
        self.assertEqual(x["pixel_values"].shape, (1, 0, 2, 4, 4, 3))
        self.assertEqual(x["image_grid_thw"].shape, (1, 0, 3))
        self.assertEqual(x["vision_indices"].shape, (1, 0))
        # Audio features are flattened across the batch: no leading dim.
        self.assertEqual(x["audio_features"].shape, (0, 0, 4))
        self.assertEqual(x["audio_lengths"].shape, (0,))
        self.assertEqual(x["audio_indices"].shape, (1, 0))

    def test_scalar_prompt_rank_normalization(self):
        # A scalar prompt drops the batch axis in both entry points.
        x = self.preprocessor.generate_preprocess("air at")
        length = len(self.tokenizer("air at"))
        self.assertEqual(x["token_ids"].shape, (64,))
        self.assertEqual(x["padding_mask"].shape, (64,))
        self.assertEqual(x["position_ids"].shape, (64, 3))
        positions = keras.ops.convert_to_numpy(x["position_ids"])
        expected = np.zeros((64, 3), "int32")
        expected[:length] = np.arange(length)[:, None]
        self.assertAllEqual(positions, expected)
        self.assertEqual(x["pixel_values"].shape, (0, 2, 4, 4, 3))
        self.assertEqual(x["image_grid_thw"].shape, (0, 3))
        self.assertEqual(x["vision_indices"].shape, (0,))
        self.assertEqual(x["audio_features"].shape, (0, 0, 4))
        self.assertEqual(x["audio_lengths"].shape, (0,))
        self.assertEqual(x["audio_indices"].shape, (0,))
        # Same for the training path.
        x, y, sw = self.preprocessor("air at")
        self.assertEqual(x["token_ids"].shape, (64,))
        self.assertEqual(x["position_ids"].shape, (64, 3))
        self.assertEqual(y.shape, (64,))
        self.assertEqual(sw.shape, (64,))

    def test_image(self):
        x = self.preprocessor.generate_preprocess(
            {"prompts": [IMAGE_PROMPT], "images": [[self.image]]}
        )
        image_id = self.tok("<|image_pad|>")
        token_ids = keras.ops.convert_to_numpy(x["token_ids"])[0]
        # A 4x4 patch grid merges into 2x2 = 4 tokens.
        self.assertEqual(int((token_ids == image_id).sum()), 4)
        self.assertAllEqual(
            token_ids[:9],
            [
                self.tok("air"),
                self.tok("Ġ"),
                self.tok("<|vision_start|>"),
                image_id,
                image_id,
                image_id,
                image_id,
                self.tok("<|vision_end|>"),
                self.tok("Ġat"),
            ],
        )
        self.assertAllEqual(x["vision_indices"], [[3, 4, 5, 6]])
        self.assertAllEqual(x["image_grid_thw"], [[[1, 4, 4]]])
        # One frame repeated over the temporal patch size of 2.
        self.assertEqual(x["pixel_values"].shape, (1, 16, 2, 4, 4, 3))
        patches = self.image_converter(self.image)["patches"]
        self.assertAllClose(
            keras.ops.convert_to_numpy(x["pixel_values"])[0],
            patches,
            atol=1e-6,
            rtol=0,
        )
        positions = keras.ops.convert_to_numpy(x["position_ids"])[0]
        # The image sits after 3 text tokens. `grid_t` is 1 for an image,
        # so `position_id_per_seconds` never shows; the merged block is
        # 2x2, and text resumes at the block maximum plus one.
        self.assertAllEqual(
            positions[:9],
            [
                [0, 0, 0],
                [1, 1, 1],
                [2, 2, 2],
                [3, 3, 3],
                [3, 3, 4],
                [3, 4, 3],
                [3, 4, 4],
                [5, 5, 5],
                [6, 6, 6],
            ],
        )
        self.assertFalse(positions[9:].any())
        # No audio: the flattened audio inputs are empty.
        self.assertEqual(x["audio_features"].shape, (0, 0, 4))
        self.assertEqual(x["audio_lengths"].shape, (0,))
        self.assertEqual(x["audio_indices"].shape, (1, 0))

    def test_two_images_one_prompt(self):
        prompt = (
            "air <|vision_start|><|image_pad|><|vision_end|>"
            " at <|vision_start|><|image_pad|><|vision_end|>"
        )
        other = self.image[::-1].copy()
        x = self.preprocessor.generate_preprocess(
            {"prompts": [prompt], "images": [[self.image, other]]}
        )
        # Indices follow the prompt order, one grid row per image.
        self.assertAllEqual(x["vision_indices"], [[3, 4, 5, 6, 11, 12, 13, 14]])
        self.assertAllEqual(x["image_grid_thw"], [[[1, 4, 4], [1, 4, 4]]])
        # And so do the patch rows: the first image comes first.
        patches = keras.ops.convert_to_numpy(x["pixel_values"])[0]
        first = self.image_converter(self.image)["patches"]
        second = self.image_converter(other)["patches"]
        self.assertAllClose(patches[:16], first, atol=1e-6, rtol=0)
        self.assertAllClose(patches[16:32], second, atol=1e-6, rtol=0)
        positions = keras.ops.convert_to_numpy(x["position_ids"])[0]
        self.assertAllEqual(
            positions[:16],
            [
                [0, 0, 0],
                [1, 1, 1],
                [2, 2, 2],
                [3, 3, 3],
                [3, 3, 4],
                [3, 4, 3],
                [3, 4, 4],
                [5, 5, 5],
                [6, 6, 6],
                [7, 7, 7],
                [8, 8, 8],
                [9, 9, 9],
                [9, 9, 10],
                [9, 10, 9],
                [9, 10, 10],
                [11, 11, 11],
            ],
        )

    def test_video(self):
        x = self.preprocessor.generate_preprocess(
            {"prompts": [VIDEO_PROMPT], "videos": [[self.video]]}
        )
        video_id = self.tok("<|video_pad|>")
        token_ids = keras.ops.convert_to_numpy(x["token_ids"])[0]
        # 4 frames with temporal patch 2: a (2, 4, 4) grid, 8 tokens.
        self.assertEqual(int((token_ids == video_id).sum()), 8)
        self.assertAllEqual(x["image_grid_thw"], [[[2, 4, 4]]])
        self.assertAllEqual(x["vision_indices"], [[3, 4, 5, 6, 7, 8, 9, 10]])
        self.assertEqual(x["pixel_values"].shape, (1, 32, 2, 4, 4, 3))
        positions = keras.ops.convert_to_numpy(x["position_ids"])[0]
        # The default fps is 1.0, so one temporal patch covers
        # `temporal_patch_size / fps = 2` seconds, and the second chunk's
        # time channel jumps by `2 * position_id_per_seconds = 26`.
        self.assertAllEqual(
            positions[:13],
            [
                [0, 0, 0],
                [1, 1, 1],
                [2, 2, 2],
                [3, 3, 3],
                [3, 3, 4],
                [3, 4, 3],
                [3, 4, 4],
                [29, 3, 3],
                [29, 3, 4],
                [29, 4, 3],
                [29, 4, 4],
                [30, 30, 30],
                [31, 31, 31],
            ],
        )

    def test_video_fps_scales_temporal_positions(self):
        x = self.preprocessor.generate_preprocess(
            {
                "prompts": [VIDEO_PROMPT],
                "videos": [[self.video]],
                "video_fps": [2.0],
            }
        )
        positions = keras.ops.convert_to_numpy(x["position_ids"])[0]
        # At fps 2.0 one temporal patch is 1 second, so the jump is
        # `1 * position_id_per_seconds = 13` instead of 26.
        self.assertAllEqual(
            positions[3:13],
            [
                [3, 3, 3],
                [3, 3, 4],
                [3, 4, 3],
                [3, 4, 4],
                [16, 3, 3],
                [16, 3, 4],
                [16, 4, 3],
                [16, 4, 4],
                [17, 17, 17],
                [18, 18, 18],
            ],
        )
        # The token stream does not depend on fps.
        video_id = self.tok("<|video_pad|>")
        token_ids = keras.ops.convert_to_numpy(x["token_ids"])[0]
        self.assertEqual(int((token_ids == video_id).sum()), 8)

    def test_audio(self):
        x = self.preprocessor.generate_preprocess(
            {"prompts": [AUDIO_PROMPT], "audio": [[self.audio]]}
        )
        audio_id = self.tok("<|audio_pad|>")
        token_ids = keras.ops.convert_to_numpy(x["token_ids"])[0]
        # 16000 samples are exactly 100 mel frames, one full chunk, which
        # the three stride-2 convolutions downsample to 13 tokens.
        self.assertEqual(int((token_ids == audio_id).sum()), 13)
        self.assertAllEqual(
            token_ids[:5],
            [
                self.tok("air"),
                self.tok("Ġ"),
                self.tok("<|audio_start|>"),
                audio_id,
                audio_id,
            ],
        )
        # The clip is exactly one chunk, so the indices are just the
        # token positions, with no padding rows after them.
        self.assertAllEqual(
            x["audio_indices"], [[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]]
        )
        # One clip, flattened across the batch: no leading batch dim.
        self.assertEqual(x["audio_features"].shape, (1, 100, 4))
        self.assertAllEqual(x["audio_lengths"], [100])
        features = keras.ops.convert_to_numpy(self.audio_converter(self.audio))
        self.assertAllClose(
            keras.ops.convert_to_numpy(x["audio_features"])[0],
            features,
            atol=1e-6,
            rtol=0,
        )
        # Audio positions increment by one like text, on all channels.
        positions = keras.ops.convert_to_numpy(x["position_ids"])[0]
        self.assertAllEqual(positions[:18], [[i] * 3 for i in range(18)])
        self.assertFalse(positions[18:].any())
        # No vision media: the vision inputs are empty.
        self.assertEqual(x["pixel_values"].shape, (1, 0, 2, 4, 4, 3))
        self.assertEqual(x["image_grid_thw"].shape, (1, 0, 3))
        self.assertEqual(x["vision_indices"].shape, (1, 0))

    def test_audio_rows_use_longest_chunk_width(self):
        # 8000 samples are 50 mel frames, so the longest chunk is 50 frames
        # wide and its three stride-2 convolutions produce exactly 7 rows.
        audio = np.ones((8000,), dtype="float32") * 0.5
        x = self.preprocessor.generate_preprocess(
            {"prompts": [AUDIO_PROMPT], "audio": [[audio]]}
        )
        audio_id = self.tok("<|audio_pad|>")
        token_ids = keras.ops.convert_to_numpy(x["token_ids"])[0]
        self.assertEqual(int((token_ids == audio_id).sum()), 7)
        mask = keras.ops.convert_to_numpy(x["padding_mask"])[0]
        self.assertEqual(int(mask.sum()), 12)
        self.assertAllEqual(x["audio_indices"], [[3, 4, 5, 6, 7, 8, 9]])
        indices = keras.ops.convert_to_numpy(x["audio_indices"])[0]
        self.assertTrue(mask[indices].all())
        self.assertAllEqual(x["audio_lengths"], [50])
        self.assertEqual(x["audio_features"].shape, (1, 50, 4))

    def test_short_audio_clip_keeps_natural_length(self):
        # 4800 samples are 30 mel frames; the converter must not pad the
        # clip up to a minimum length.
        audio = np.ones((4800,), dtype="float32") * 0.5
        x = self.preprocessor.generate_preprocess(
            {"prompts": [AUDIO_PROMPT], "audio": [[audio]]}
        )
        self.assertAllEqual(x["audio_lengths"], [30])
        self.assertEqual(x["audio_features"].shape, (1, 30, 4))

    def test_exact_fit_audio_needs_padding_slack(self):
        # 20800 samples are 130 mel frames: 17 audio tokens but 26 encoder
        # rows, so exact-fit packing leaves no positions for padding rows.
        audio = np.ones((20800,), dtype="float32") * 0.5
        inputs = {"prompts": ["<|audio_pad|>"], "audio": [[audio]]}
        with self.assertRaisesRegex(ValueError, "padding slack"):
            self.preprocessor.generate_preprocess(inputs, sequence_length=17)
        x = self.preprocessor.generate_preprocess(inputs, sequence_length=18)
        self.assertEqual(x["token_ids"].shape, (1, 18))

    def test_audio_1d_python_list_is_single_waveform(self):
        as_list = self.preprocessor.generate_preprocess(
            {"prompts": [AUDIO_PROMPT], "audio": [[0.5] * 16000]}
        )
        as_array = self.preprocessor.generate_preprocess(
            {"prompts": [AUDIO_PROMPT], "audio": [[self.audio]]}
        )
        self.assertAllEqual(as_list["audio_lengths"], [100])
        self.assertAllClose(
            as_list["audio_features"], as_array["audio_features"]
        )

    def test_interleaved_video_audio_markers_raise(self):
        prompt = (
            "air <|vision_start|><|video_pad|><|audio_pad|>"
            "<|video_pad|><|vision_end|> at"
        )
        with self.assertRaisesRegex(ValueError, "Interleaved"):
            self.preprocessor.generate_preprocess(
                {
                    "prompts": [prompt],
                    "videos": [[self.video]],
                    "audio": [[self.audio]],
                }
            )

    def test_mixed_image_and_audio(self):
        x = self.preprocessor.generate_preprocess(
            {
                "prompts": [MIXED_PROMPT],
                "images": [[self.image]],
                "audio": [[self.audio]],
            }
        )
        positions = keras.ops.convert_to_numpy(x["position_ids"])[0]
        # The text after the image resumes at the block maximum plus one
        # (position 5), and the audio positions increment like text.
        self.assertAllEqual(
            positions[:25],
            [
                [0, 0, 0],
                [1, 1, 1],
                [2, 2, 2],
                [3, 3, 3],
                [3, 3, 4],
                [3, 4, 3],
                [3, 4, 4],
                [5, 5, 5],
                [6, 6, 6],
                [7, 7, 7],
                [8, 8, 8],
                [9, 9, 9],
                [10, 10, 10],
                [11, 11, 11],
                [12, 12, 12],
                [13, 13, 13],
                [14, 14, 14],
                [15, 15, 15],
                [16, 16, 16],
                [17, 17, 17],
                [18, 18, 18],
                [19, 19, 19],
                [20, 20, 20],
                [21, 21, 21],
                [22, 22, 22],
            ],
        )
        self.assertAllEqual(x["vision_indices"], [[3, 4, 5, 6]])
        self.assertAllEqual(
            x["audio_indices"],
            [[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]],
        )
        self.assertAllEqual(x["image_grid_thw"], [[[1, 4, 4]]])
        self.assertAllEqual(x["audio_lengths"], [100])
        self.assertEqual(x["pixel_values"].shape, (1, 16, 2, 4, 4, 3))
        self.assertEqual(x["audio_features"].shape, (1, 100, 4))

    def test_training_call_excludes_media_placeholders(self):
        x, y, sw = self.preprocessor(
            {
                "prompts": [MIXED_PROMPT],
                "images": [[self.image]],
                "audio": [[self.audio]],
            }
        )
        token_ids = keras.ops.convert_to_numpy(x["token_ids"])[0]
        y = keras.ops.convert_to_numpy(y)[0]
        sw = keras.ops.convert_to_numpy(sw)[0]
        end = self.tok("<|im_end|>")
        # `y` is `token_ids` shifted by one, with the end token last: the
        # prompt is 25 tokens, so `<|im_end|>` is target 24.
        self.assertAllEqual(y[:25], token_ids[1:26])
        self.assertEqual(int(y[24]), end)
        # The sample weight is zero exactly where the target is an image
        # or audio placeholder: targets 2-5 (image tokens 3-6) and 9-21
        # (audio tokens 10-22).
        self.assertAllEqual(
            sw[:26].astype("int32"),
            [
                1,
                1,
                0,
                0,
                0,
                0,
                1,
                1,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                1,
                1,
                1,
                0,
            ],
        )
        self.assertFalse(sw[26:].any())
        self.assertEqual(int(sw.sum()), 8)
        image_id = self.tok("<|image_pad|>")
        audio_id = self.tok("<|audio_pad|>")
        self.assertFalse(sw[np.isin(y, [image_id, audio_id])].any())

    def test_unknown_keys_raise(self):
        with self.assertRaisesRegex(ValueError, "responses"):
            self.preprocessor.generate_preprocess(
                {"prompts": "air", "responses": "at"}
            )

    def test_media_without_converter_raises(self):
        preprocessor = Qwen3OmniCausalLMPreprocessor(self.tokenizer)
        with self.assertRaisesRegex(ValueError, "image_converter"):
            preprocessor.generate_preprocess(
                {"prompts": IMAGE_PROMPT, "images": [self.image]}
            )
        with self.assertRaisesRegex(ValueError, "video_converter"):
            preprocessor.generate_preprocess(
                {"prompts": VIDEO_PROMPT, "videos": [self.video]}
            )
        with self.assertRaisesRegex(ValueError, "audio_converter"):
            preprocessor.generate_preprocess(
                {"prompts": AUDIO_PROMPT, "audio": [self.audio]}
            )

    def test_marker_and_media_counts_must_match(self):
        with self.assertRaisesRegex(ValueError, "more image markers"):
            self.preprocessor.generate_preprocess(
                {
                    "prompts": [IMAGE_PROMPT + "<|image_pad|>"],
                    "images": [[self.image]],
                }
            )
        with self.assertRaisesRegex(ValueError, "more audio markers"):
            self.preprocessor.generate_preprocess(
                {
                    "prompts": [AUDIO_PROMPT + "<|audio_pad|>"],
                    "audio": [[self.audio]],
                }
            )
        with self.assertRaisesRegex(ValueError, "fewer media markers"):
            self.preprocessor.generate_preprocess(
                {"prompts": [IMAGE_PROMPT], "images": [[self.image] * 2]}
            )
        with self.assertRaisesRegex(ValueError, "fewer media markers"):
            self.preprocessor.generate_preprocess(
                {"prompts": ["air"], "images": [[self.image]]}
            )
        with self.assertRaisesRegex(ValueError, "one entry per prompt"):
            self.preprocessor.generate_preprocess(
                {"prompts": ["air", "at"], "images": [[self.image]]}
            )
        with self.assertRaisesRegex(ValueError, "one entry per video"):
            self.preprocessor.generate_preprocess(
                {
                    "prompts": [VIDEO_PROMPT],
                    "videos": [[self.video]],
                    "video_fps": [[2.0, 4.0]],
                }
            )

    def test_empty_media_entries_drop_out(self):
        empty = self.preprocessor.generate_preprocess(
            {
                "prompts": [IMAGE_PROMPT, "air"],
                "images": [[self.image], []],
            }
        )
        none = self.preprocessor.generate_preprocess(
            {
                "prompts": [IMAGE_PROMPT, "air"],
                "images": [[self.image], None],
            }
        )
        for key in empty:
            self.assertAllEqual(empty[key], none[key])
        # The empty sample contributes no grid row and no patches.
        self.assertAllEqual(empty["image_grid_thw"], [[[1, 4, 4]], [[0, 0, 0]]])
        self.assertEqual(empty["pixel_values"].shape, (2, 16, 2, 4, 4, 3))
        self.assertFalse(
            keras.ops.convert_to_numpy(empty["pixel_values"])[1].any()
        )
        # Its padded vision indices point at its own padding positions.
        indices = keras.ops.convert_to_numpy(empty["vision_indices"])
        self.assertEqual(indices.shape, (2, 4))
        mask = keras.ops.convert_to_numpy(empty["padding_mask"])
        self.assertAllEqual(indices[0], [3, 4, 5, 6])
        self.assertFalse(mask[1][indices[1]].any())

    def test_generate_rounds_vision_shapes_up(self):
        prompt = " ".join(["<|vision_start|><|image_pad|><|vision_end|>"] * 5)
        x = self.preprocessor.generate_preprocess(
            {"prompts": [prompt], "images": [[self.image] * 5]}
        )
        # 5 images of 16 patches (4 tokens) round up to 24 tokens and 6
        # grid rows, so `generate` does not recompile per media shape.
        self.assertEqual(x["pixel_values"].shape, (1, 96, 2, 4, 4, 3))
        self.assertEqual(x["image_grid_thw"].shape, (1, 6, 3))
        indices = keras.ops.convert_to_numpy(x["vision_indices"])
        self.assertEqual(indices.shape, (1, 24))
        mask = keras.ops.convert_to_numpy(x["padding_mask"])[0]
        self.assertFalse(mask[indices[0, 20:]].any())
        # Training keeps the exact shapes.
        x, _, _ = self.preprocessor(
            {"prompts": [prompt], "images": [[self.image] * 5]}
        )
        self.assertEqual(x["pixel_values"].shape, (1, 80, 2, 4, 4, 3))
        self.assertEqual(x["image_grid_thw"].shape, (1, 5, 3))
        self.assertEqual(x["vision_indices"].shape, (1, 20))

    def test_media_path_in_grain(self):
        self.preprocessor.build(None)
        sample = {"prompts": [IMAGE_PROMPT], "images": [[self.image]]}
        expected = self.preprocessor.generate_preprocess(sample)
        ds = grain.MapDataset.source([sample, sample])
        for x in ds.map(self.preprocessor.generate_preprocess):
            assert_grain_safe_types(x)
            for key in expected:
                self.assertAllClose(x[key], expected[key])
        audio = {"prompts": [AUDIO_PROMPT], "audio": [[self.audio]]}
        x, y, sw = next(
            iter(grain.MapDataset.source([audio]).map(self.preprocessor))
        )
        assert_grain_safe_types((x, y, sw))
        self.assertEqual(y.shape, (1, 64))

    def test_scalar_prompt_with_audio_media(self):
        # Scalar media prompts must unbatch correctly even though the audio
        # keys are flat and carry no batch axis to drop.
        x = self.preprocessor.generate_preprocess(
            {"prompts": AUDIO_PROMPT, "audio": [self.audio]}
        )
        self.assertEqual(x["token_ids"].shape, (64,))
        self.assertEqual(x["position_ids"].shape, (64, 3))
        audio_id = self.tok("<|audio_pad|>")
        token_ids = keras.ops.convert_to_numpy(x["token_ids"])
        self.assertEqual(int((token_ids == audio_id).sum()), 13)
        # One clip, exactly one chunk: flat audio keys unchanged.
        self.assertEqual(x["audio_features"].shape, (1, 100, 4))
        self.assertAllEqual(x["audio_lengths"], [100])
        self.assertAllEqual(
            x["audio_indices"], [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        )
        # Same for the training path.
        x, y, sw = self.preprocessor(
            {"prompts": AUDIO_PROMPT, "audio": [self.audio]}
        )
        self.assertEqual(x["token_ids"].shape, (64,))
        self.assertEqual(x["audio_features"].shape, (1, 100, 4))

    def test_scalar_video_fps_broadcasts(self):
        # A bare scalar `video_fps` broadcasts across batched prompts.
        scalar = self.preprocessor.generate_preprocess(
            {
                "prompts": [VIDEO_PROMPT, VIDEO_PROMPT],
                "videos": [[self.video], [self.video]],
                "video_fps": 2.0,
            }
        )
        explicit = self.preprocessor.generate_preprocess(
            {
                "prompts": [VIDEO_PROMPT, VIDEO_PROMPT],
                "videos": [[self.video], [self.video]],
                "video_fps": [2.0, 2.0],
            }
        )
        for key in scalar:
            self.assertAllClose(scalar[key], explicit[key])

    def test_config_roundtrip_full_converters(self):
        config = self.preprocessor.get_config()
        clone = Qwen3OmniCausalLMPreprocessor.from_config(config)
        self.assertIsInstance(clone.video_converter, Qwen3OmniVideoConverter)
        self.assertIsInstance(clone.image_converter, Qwen3OmniImageConverter)
        self.assertIsInstance(clone.audio_converter, Qwen3OmniAudioConverter)
        self.assertEqual(
            clone.video_converter.cap_pixels_per_frame,
            self.video_converter.cap_pixels_per_frame,
        )
        # The converters themselves must round-trip their behavior.
        self.assertAllClose(
            clone.image_converter(self.image),
            self.image_converter(self.image),
        )
        self.assertAllClose(
            clone.audio_converter(self.audio),
            self.audio_converter(self.audio),
        )

    @pytest.mark.requires_tf
    def test_batched_tf_data_mapping_with_audio(self):
        from keras_hub.src.utils.tensor_utils import tf

        sample = {"prompts": [AUDIO_PROMPT], "audio": [[self.audio]]}
        expected = self.preprocessor.generate_preprocess(sample)
        tensors = {
            "prompts": tf.constant([AUDIO_PROMPT]),
            "audio": tf.constant([[self.audio]]),
        }
        ds = tf.data.Dataset.from_tensors(tensors)
        for batch in ds.map(lambda b: self.preprocessor.generate_preprocess(b)):
            for key in expected:
                self.assertEqual(
                    tuple(batch[key].shape), tuple(expected[key].shape)
                )
                self.assertAllClose(batch[key], expected[key])

    def test_save_to_preset_writes_correct_converter_classes(self):
        # The video converter nests image converters internally. Saving must
        # write the preprocessor's own converters, not the nested ones nor
        # the base-class default the video converter carries.
        import json
        import os
        import tempfile

        nested = Qwen3OmniImageConverter(
            patch_size=4,
            temporal_patch_size=2,
            merge_size=2,
            min_pixels=32,
            max_pixels=1000,
        )
        video_converter = Qwen3OmniVideoConverter(
            image_converter=nested,
            min_pixels=16,
            max_pixels=1000,
        )
        preprocessor = Qwen3OmniCausalLMPreprocessor(
            tokenizer=self.tokenizer,
            image_converter=self.image_converter,
            video_converter=video_converter,
            audio_converter=self.audio_converter,
        )
        with tempfile.TemporaryDirectory() as preset_dir:
            preprocessor.save_to_preset(preset_dir)
            with open(os.path.join(preset_dir, "image_converter.json")) as f:
                config = json.load(f)
            self.assertEqual(config["class_name"], "Qwen3OmniImageConverter")
            self.assertEqual(config["config"]["min_pixels"], 16)
            with open(os.path.join(preset_dir, "video_converter.json")) as f:
                config = json.load(f)
            self.assertEqual(config["class_name"], "Qwen3OmniVideoConverter")

    def test_audio_only_preprocessor(self):
        # Without vision converters the audio path must not touch vision
        # geometry, mirroring `_empty_media_inputs`.
        preprocessor = Qwen3OmniCausalLMPreprocessor(
            tokenizer=self.tokenizer,
            audio_converter=self.audio_converter,
            sequence_length=64,
        )
        sample = {"prompts": [AUDIO_PROMPT], "audio": [[self.audio]]}
        x = preprocessor.generate_preprocess(sample)
        self.assertNotIn("pixel_values", x)
        self.assertNotIn("vision_indices", x)
        self.assertIn("audio_indices", x)
        audio_id = self.tok("<|audio_pad|>")
        token_ids = keras.ops.convert_to_numpy(x["token_ids"])[0]
        self.assertEqual(int((token_ids == audio_id).sum()), 13)
        self.assertAllEqual(
            x["audio_indices"], [[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]]
        )
        self.assertAllEqual(x["audio_lengths"], [100])
        self.assertEqual(x["audio_features"].shape, (1, 100, 4))
        features = keras.ops.convert_to_numpy(self.audio_converter(self.audio))
        self.assertAllClose(
            keras.ops.convert_to_numpy(x["audio_features"])[0],
            features,
            atol=1e-6,
            rtol=0,
        )
        positions = keras.ops.convert_to_numpy(x["position_ids"])[0]
        self.assertAllEqual(positions[:18], [[i] * 3 for i in range(18)])
        x, y, sample_weight = keras.utils.unpack_x_y_sample_weight(
            preprocessor(sample)
        )
        self.assertNotIn("pixel_values", x)
        self.assertIn("audio_indices", x)
        self.assertEqual(x["token_ids"].shape, (1, 64))
        self.assertEqual(y.shape, (1, 64))
        self.assertEqual(sample_weight.shape, (1, 64))
        self.assertAllEqual(
            x["audio_indices"], [[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]]
        )

    def test_generate_postprocess(self):
        x = self.preprocessor.generate_preprocess(["airplane at airport"])
        output = self.preprocessor.generate_postprocess(x)
        self.assertEqual(output[0], "airplane at airport")

    def test_audio_clip_must_be_rank_1(self):
        # A 2D clip inside the per-sample list.
        clip = np.ones((2, 1600), dtype="float32")
        with self.assertRaisesRegex(ValueError, "rank 1 waveforms"):
            self.preprocessor.generate_preprocess(
                {"prompts": [AUDIO_PROMPT], "audio": [[clip]]}
            )
        # A 3D array iterates into 2D clips.
        array = np.ones((2, 3, 1600), dtype="float32")
        with self.assertRaisesRegex(ValueError, "rank 1 waveforms"):
            self.preprocessor.generate_preprocess(
                {"prompts": [AUDIO_PROMPT], "audio": [array]}
            )

    def test_audio_clip_longer_than_one_chunk(self):
        audio = np.ones((20800,), dtype="float32") * 0.5
        x = self.preprocessor.generate_preprocess(
            {"prompts": [AUDIO_PROMPT], "audio": [[audio]]}
        )
        audio_id = self.tok("<|audio_pad|>")
        token_ids = keras.ops.convert_to_numpy(x["token_ids"])[0]
        self.assertEqual(int((token_ids == audio_id).sum()), 17)
        self.assertAllEqual(
            x["audio_indices"],
            [
                [
                    3,
                    4,
                    5,
                    6,
                    7,
                    8,
                    9,
                    10,
                    11,
                    12,
                    13,
                    14,
                    15,
                    16,
                    17,
                    18,
                    19,
                    22,
                    23,
                    24,
                    25,
                    26,
                    27,
                    28,
                    29,
                    30,
                ]
            ],
        )
        mask = keras.ops.convert_to_numpy(x["padding_mask"])[0]
        indices = keras.ops.convert_to_numpy(x["audio_indices"])[0]
        self.assertTrue(mask[indices[:17]].all())
        self.assertFalse(mask[indices[17:]].any())
        self.assertAllEqual(x["audio_lengths"], [130])
        self.assertEqual(x["audio_features"].shape, (1, 130, 4))

    def test_audio_batch_of_clips_with_different_lengths(self):
        short = np.ones((8000,), dtype="float32") * 0.5
        x = self.preprocessor.generate_preprocess(
            {
                "prompts": [AUDIO_PROMPT, AUDIO_PROMPT],
                "audio": [[self.audio], [short]],
            }
        )
        audio_id = self.tok("<|audio_pad|>")
        token_ids = keras.ops.convert_to_numpy(x["token_ids"])
        self.assertEqual(int((token_ids[0] == audio_id).sum()), 13)
        self.assertEqual(int((token_ids[1] == audio_id).sum()), 7)
        self.assertAllEqual(x["audio_lengths"], [100, 50])
        self.assertEqual(x["audio_features"].shape, (2, 100, 4))
        self.assertFalse(
            keras.ops.convert_to_numpy(x["audio_features"])[1, 50:].any()
        )
        self.assertAllEqual(
            x["audio_indices"],
            [
                [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
                [3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17],
            ],
        )
        mask = keras.ops.convert_to_numpy(x["padding_mask"])[1]
        indices = keras.ops.convert_to_numpy(x["audio_indices"])[1]
        self.assertTrue(mask[indices[:7]].all())
        self.assertFalse(mask[indices[7:]].any())

    @pytest.mark.requires_tf
    def test_text_path_in_tf_data(self):
        from keras_hub.src.utils.tensor_utils import tf

        ds = tf.data.Dataset.from_tensor_slices(["air at", "air"]).batch(2)
        x = next(iter(ds.map(self.preprocessor.generate_preprocess)))
        self.assertEqual(x["position_ids"].shape, (2, 64, 3))
        length = len(self.tokenizer("air at"))
        self.assertAllEqual(x["position_ids"][0, :length, 0], range(length))
        ds = tf.data.Dataset.from_tensor_slices({"prompts": ["air at", "air"]})
        x, y, sw = next(iter(ds.batch(2).map(self.preprocessor)))
        self.assertEqual(x["position_ids"].shape, (2, 64, 3))
        self.assertEqual(y.shape, (2, 64))

    @pytest.mark.requires_tf
    def test_media_path_in_tf_data(self):
        from keras_hub.src.utils.tensor_utils import tf

        cases = [
            ("images", IMAGE_PROMPT, self.image, {}),
            ("videos", VIDEO_PROMPT, self.video, {"video_fps": 4.0}),
        ]
        for key, prompt, media, extra in cases:
            sample = {"prompts": prompt, key: media, **extra}
            batch = {k: [v, v] for k, v in sample.items()}
            # Each sample of the dataset matches the eager call.
            ds = tf.data.Dataset.from_tensors(sample)
            expected = self.preprocessor.generate_preprocess(sample)
            x = next(iter(ds.map(self.preprocessor.generate_preprocess)))
            self.assertAllClose(x, expected)
            expected = self.preprocessor(sample)
            self.assertAllClose(next(iter(ds.map(self.preprocessor))), expected)
            # So does a batch of samples.
            ds = tf.data.Dataset.from_tensor_slices(batch).batch(2)
            expected = self.preprocessor(batch)
            self.assertAllClose(next(iter(ds.map(self.preprocessor))), expected)

    def test_outputs_run_through_backbone(self):
        vision_encoder = Qwen3VLVisionEncoder(
            depth=3,
            hidden_size=16,
            num_heads=2,
            intermediate_size=32,
            out_hidden_size=16,
            patch_size=4,
            temporal_patch_size=2,
            spatial_merge_size=2,
            num_position_embeddings=64,
            deepstack_visual_indexes=(1, 2),
        )
        audio_encoder = Qwen3ASRAudioEncoder(
            num_mel_bins=4,
            num_layers=1,
            num_attention_heads=2,
            intermediate_dim=16,
            d_model=8,
            n_window=50,
            n_window_infer=100,
            downsample_hidden_size=4,
            max_position_embeddings=13,
            pad_to_longest_chunk=True,
        )
        backbone = Qwen3OmniBackbone(
            vocabulary_size=len(self.vocabulary),
            num_layers=3,
            num_query_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            hidden_dim=16,
            intermediate_dim=32,
            moe_intermediate_dim=16,
            num_experts=4,
            top_k=2,
            mrope_section=(2, 1, 1),
            vision_encoder=vision_encoder,
            audio_encoder=audio_encoder,
            audio_projector=Qwen3ASRMultiModalProjector(
                d_model=8, output_dim=16
            ),
        )
        x = self.preprocessor.generate_preprocess(
            {
                "prompts": [MIXED_PROMPT, VIDEO_PROMPT],
                "images": [[self.image], None],
                "audio": [[self.audio], None],
                "videos": [None, [self.video]],
            }
        )
        output = backbone(x)
        self.assertEqual(tuple(output.shape), (2, 64, 16))
        self.assertTrue(np.isfinite(keras.ops.convert_to_numpy(output)).all())

    def build_hf_reference(self):
        """HF processor and thinker model sharing this test's configuration."""
        merges = [tuple(m.split(" ")) for m in self.merges]
        plain = {
            k: v for k, v in self.vocabulary.items() if k not in SPECIAL_TOKENS
        }
        backend = Tokenizer(models.BPE(vocab=plain, merges=merges))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        backend.add_special_tokens(SPECIAL_TOKENS)
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            eos_token="<|im_end|>",
            pad_token="<|endoftext|>",
            image_token="<|image_pad|>",
            video_token="<|video_pad|>",
            audio_token="<|audio_pad|>",
            vision_bos_token="<|vision_start|>",
            vision_eos_token="<|vision_end|>",
            audio_bos_token="<|audio_start|>",
            audio_eos_token="<|audio_end|>",
        )
        shared = dict(
            patch_size=4,
            temporal_patch_size=2,
            merge_size=2,
            size={"shortest_edge": 16, "longest_edge": 1000},
            image_mean=[0.5] * 3,
            image_std=[0.5] * 3,
        )
        processor = Qwen3OmniMoeProcessor(
            image_processor=Qwen2VLImageProcessor(**shared),
            video_processor=Qwen2VLVideoProcessor(**shared),
            feature_extractor=WhisperFeatureExtractor(
                feature_size=4, sampling_rate=16000, hop_length=160, n_fft=400
            ),
            tokenizer=tokenizer,
        )
        config = Qwen3OmniMoeThinkerConfig(
            text_config=dict(
                vocab_size=len(self.vocabulary),
                hidden_size=8,
                intermediate_size=8,
                num_hidden_layers=1,
                num_attention_heads=1,
                num_key_value_heads=1,
                head_dim=8,
            ),
            position_id_per_seconds=int(
                self.preprocessor.position_id_per_seconds
            ),
            audio_token_id=self.tok("<|audio_pad|>"),
            image_token_id=self.tok("<|image_pad|>"),
            video_token_id=self.tok("<|video_pad|>"),
            audio_start_token_id=self.tok("<|audio_start|>"),
            vision_start_token_id=self.tok("<|vision_start|>"),
        )
        return processor, Qwen3OmniMoeThinkerModel(config)

    def assert_matches_hf(self, prompts, images, videos, audio, video_fps):
        if not hasattr(self, "_hf_reference"):
            self._hf_reference = self.build_hf_reference()
        processor, model = self._hf_reference
        sampled, metadata = [], []
        for per_sample, fps_list in zip(videos, video_fps):
            for video, fps in zip(per_sample or [], fps_list or []):
                sampled.append(video)
                metadata.append(
                    VideoMetadata(
                        total_num_frames=len(video),
                        fps=fps,
                        duration=len(video) / fps,
                        frames_indices=list(range(len(video))),
                    )
                )
        flat_images = [i for per_sample in images for i in per_sample or []]
        flat_audio = [a for per_sample in audio for a in per_sample or []]
        kwargs = {"padding": True, "return_tensors": "pt"}
        if flat_images:
            kwargs["images"] = flat_images
        if sampled:
            kwargs["videos"] = sampled
            kwargs["videos_kwargs"] = {
                "video_metadata": metadata,
                "do_sample_frames": False,
                "fps": metadata[0]["fps"],
                "size": {"shortest_edge": 16, "longest_edge": 1000},
            }
        if flat_audio:
            kwargs["audio"] = flat_audio
        hf = processor(text=list(prompts), **kwargs)

        rope_kwargs = {
            "input_ids": hf["input_ids"],
            "attention_mask": hf["attention_mask"],
        }
        if "image_grid_thw" in hf:
            rope_kwargs["image_grid_thw"] = hf["image_grid_thw"]
        if "video_grid_thw" in hf:
            rope_kwargs["video_grid_thw"] = hf["video_grid_thw"]

            rope_kwargs["second_per_grids"] = hf[
                "video_second_per_grid"
            ].float()
        if flat_audio:
            pad_id = self.tok("<|audio_pad|>")
            audio_counts = []
            for row in hf["input_ids"].tolist():
                run = 0
                for token in row:
                    if token == pad_id:
                        run += 1
                    elif run:
                        audio_counts.append(run)
                        run = 0
                if run:
                    audio_counts.append(run)
            rope_kwargs["audio_seqlens"] = torch.tensor(
                audio_counts, dtype=torch.long
            )
        positions, _ = model.get_rope_index(**rope_kwargs)

        preprocessor_kwargs = {
            "prompts": list(prompts),
            "images": images,
            "videos": videos,
            "audio": audio,
        }
        if any(fps is not None for row in video_fps for fps in (row or [])):
            preprocessor_kwargs["video_fps"] = video_fps
        x = self.preprocessor.generate_preprocess(
            preprocessor_kwargs, sequence_length=160
        )
        # HF does left padding while KerasHub pads right
        keras_ids = keras.ops.convert_to_numpy(x["token_ids"])
        keras_mask = keras.ops.convert_to_numpy(x["padding_mask"]).astype(bool)
        keras_positions = keras.ops.convert_to_numpy(x["position_ids"])
        hf_ids = hf["input_ids"].numpy()
        hf_mask = hf["attention_mask"].numpy().astype(bool)
        hf_positions = positions.numpy().transpose(1, 2, 0)
        for b in range(len(prompts)):
            self.assertAllEqual(
                keras_ids[b][keras_mask[b]], hf_ids[b][hf_mask[b]]
            )
            self.assertAllEqual(
                keras_positions[b][keras_mask[b]].astype("int64"),
                hf_positions[b][hf_mask[b]].astype("int64"),
            )
        self.assert_media_match_hf(prompts, hf, x)
        return hf, x

    def assert_media_match_hf(self, prompts, hf, x):
        """Compare media features item by item, in per-sample prompt order.

        HF stacks all images, then all videos, then all audio; KerasHub
        keeps each sample's media in prompt order.
        """
        p, t = 4, 2

        def hf_patches(key):
            if key not in hf:
                return None
            patches = hf[key].numpy().reshape(-1, 3, t, p, p)
            return patches.transpose(0, 2, 3, 4, 1)

        sources = {
            "image": hf_patches("pixel_values"),
            "video": hf_patches("pixel_values_videos"),
        }
        cursor = {"image": 0, "video": 0}
        pixels = keras.ops.convert_to_numpy(x["pixel_values"])
        grids = keras.ops.convert_to_numpy(x["image_grid_thw"])
        for b, prompt in enumerate(prompts):
            offset = 0
            kinds = re.findall(r"<\|(image|video)_pad\|>", prompt)
            for item, kind in enumerate(kinds):
                count = int(np.prod(grids[b, item]))
                start = cursor[kind]
                expected = sources[kind][start : start + count]
                actual = pixels[b, offset : offset + count]
                expected = expected[:, : actual.shape[1]]
                self.assertAllClose(actual, expected, atol=1e-6, rtol=0)
                cursor[kind] += count
                offset += count

        if "input_features" in hf:
            hf_features = hf["input_features"].numpy()
            keras_features = keras.ops.convert_to_numpy(x["audio_features"])
            keras_lengths = keras.ops.convert_to_numpy(x["audio_lengths"])
            # Skip the zero-length slots of samples without clips.
            valid = [i for i, n in enumerate(keras_lengths) if int(n) > 0]
            self.assertLen(valid, hf_features.shape[0])
            for row, clip in enumerate(valid):
                frames = int(hf["feature_attention_mask"][row].sum())
                expected = hf_features[row, :, :frames].T
                actual = keras_features[clip, :frames]
                self.assertAllClose(actual, expected, atol=1e-5, rtol=0)
                self.assertEqual(int(keras_lengths[clip]), frames)

    @pytest.mark.skipif(
        torch is None, reason="Requires torch, torchvision and transformers."
    )
    def test_matches_hf(self):
        rng = np.random.RandomState(1)

        def resized(shape):
            return rng.randint(0, 255, shape).astype("uint8")

        cases = {
            "image": (
                [IMAGE_PROMPT],
                [[self.image]],
                [None],
                [None],
                [None],
            ),
            "audio": (
                [AUDIO_PROMPT],
                [None],
                [None],
                [[self.audio]],
                [None],
            ),
            "video": (
                [VIDEO_PROMPT],
                [None],
                [[self.video]],
                [None],
                [[1.0]],
            ),
            "mixed_image_audio": (
                [MIXED_PROMPT],
                [[self.image]],
                [None],
                [[self.audio]],
                [None],
            ),
            # Not square.
            "nonsquare_image": (
                [IMAGE_PROMPT],
                [[resized((8, 12, 3))]],
                [None],
                [None],
                [None],
            ),
            # Below `min_pixels`, so upscaled.
            "upscaled_image": (
                [IMAGE_PROMPT],
                [[resized((2, 3, 3))]],
                [None],
                [None],
                [None],
            ),
            # Above `max_pixels`, so downscaled.
            "downscaled_image": (
                [IMAGE_PROMPT],
                [[resized((40, 40, 3))]],
                [None],
                [None],
                [None],
            ),
            # Heterogeneous rows: two images plus a video, a text-only row,
            # and an audio-only row, with empty media mixed in.
            "mixed_batch": (
                [
                    IMAGE_PROMPT + " " + VIDEO_PROMPT + " " + IMAGE_PROMPT,
                    "air at",
                    AUDIO_PROMPT,
                ],
                [[self.image, self.image[::-1].copy()], None, []],
                [[self.video], None, []],
                [[], None, [self.audio]],
                [[1.0], None, []],
            ),
        }
        for name, args in cases.items():
            with self.subTest(case=name):
                self.assert_matches_hf(*args)
