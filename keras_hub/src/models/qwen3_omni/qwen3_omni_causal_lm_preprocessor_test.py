import grain
import keras
import numpy as np

from keras_hub.src.models.qwen3_omni.qwen3_omni_audio_converter import (
    Qwen3OmniAudioConverter,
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
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tests.test_case import assert_grain_safe_types
from keras_hub.src.tokenizers.byte_pair_tokenizer import bytes_to_unicode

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

    def test_audio_rows_pad_to_chunks(self):
        # 8000 samples are 50 mel frames: half a chunk, 7 tokens, but the
        # clip still owns a full 13-row chunk block. The 6 rows its tokens
        # do not use point at padding positions of the sample.
        audio = np.ones((8000,), dtype="float32") * 0.5
        x = self.preprocessor.generate_preprocess(
            {"prompts": [AUDIO_PROMPT], "audio": [[audio]]}
        )
        audio_id = self.tok("<|audio_pad|>")
        token_ids = keras.ops.convert_to_numpy(x["token_ids"])[0]
        self.assertEqual(int((token_ids == audio_id).sum()), 7)
        mask = keras.ops.convert_to_numpy(x["padding_mask"])[0]
        self.assertEqual(int(mask.sum()), 12)
        self.assertAllEqual(
            x["audio_indices"],
            [[3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17]],
        )
        indices = keras.ops.convert_to_numpy(x["audio_indices"])[0]
        # The first 7 entries are the audio token positions, the rest
        # land on padding.
        self.assertTrue(mask[indices[:7]].all())
        self.assertFalse(mask[indices[7:]].any())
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

    def test_batched_tf_data_mapping_with_audio(self):
        from keras_hub.src.utils.tensor_utils import tf

        if tf is None:
            self.skipTest("tensorflow is not installed")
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
        x, y, sample_weight = keras.utils.unpack_x_y_sample_weight(
            preprocessor(sample)
        )
        self.assertNotIn("pixel_values", x)
        self.assertIn("audio_indices", x)
