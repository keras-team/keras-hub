from unittest import mock

import grain
import numpy as np
import pytest
from keras import ops
from packaging import version

from keras_hub.src.layers.preprocessing.video_converter import VideoConverter
from keras_hub.src.models.qwen3_vl import qwen3_vl_video_converter
from keras_hub.src.models.qwen3_vl.qwen3_vl_video_converter import (
    Qwen3VLVideoConverter,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_video_converter import smart_resize
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tests.test_case import assert_grain_safe_types
from keras_hub.src.utils.tensor_utils import tf

try:
    import torch
    import torchvision  # noqa: F401
    import transformers
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import (
        Qwen3VLVideoProcessor,
    )
except ImportError:
    torch = None
    transformers = None


def _smooth_video(frames, height, width):
    ts, ys, xs = np.mgrid[:frames, :height, :width]
    channels = [
        40 + 150 * ys / height,
        40 + 100 * xs / width + 5 * ts,
        40 + 75 * (ys / height + xs / width),
    ]
    return np.stack(channels, axis=-1).astype("float32")


def _hf_processor():
    return Qwen3VLVideoProcessor(
        size={"shortest_edge": 2048, "longest_edge": 16384},
        patch_size=4,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
        do_sample_frames=False,
    )


class Qwen3VLVideoConverterTest(TestCase):
    # Eager calls take the Keras ops path here. The subclass below takes the
    # TensorFlow path, which JAX uses when TensorFlow is installed.
    eager_tf = False

    def setUp(self):
        patcher = mock.patch.object(
            qwen3_vl_video_converter,
            "eager_tf_preprocessing",
            return_value=self.eager_tf,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.init_kwargs = {
            "patch_size": 4,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "min_pixels": 2048,
            "max_pixels": 16384,
        }
        self.converter = Qwen3VLVideoConverter(**self.init_kwargs)

    def test_defaults(self):
        converter = Qwen3VLVideoConverter()
        self.assertEqual(converter.interpolation, "bicubic")
        self.assertAllClose(converter.scale, 2.0 / 255.0)
        self.assertAllClose(converter.offset, -1.0)
        self.assertEqual(converter.min_pixels, 4096)
        self.assertEqual(converter.max_pixels, 25165824)
        self.assertEqual(converter.fps, 2.0)
        self.assertEqual(converter.min_frames, 4)
        self.assertEqual(converter.max_frames, 768)

    def test_smart_resize_counts_frames(self):
        # 6 frames of 48x48: volume 13824 fits; 12 frames do not.
        self.assertEqual(smart_resize(6, 48, 48, 2, 8, 2048, 16384), (48, 48))
        self.assertEqual(smart_resize(12, 48, 48, 2, 8, 2048, 16384), (32, 32))
        # Odd frames pad to t_bar=4 in beta for both shrink and grow.
        self.assertEqual(smart_resize(3, 60, 90, 2, 8, 2048, 16384), (48, 72))
        self.assertEqual(smart_resize(3, 20, 20, 2, 8, 2048, 16384), (24, 24))
        with self.assertRaises(ValueError):
            smart_resize(4, 4, 48, 2, 8, 2048, 16384)

    def test_odd_frames_budget_uses_padded_t_bar(self):
        # Shrink: t_bar=4, 4*64*88 > 16384 -> (48, 72) -> grid [2, 12, 18].
        shrunk = self.converter(_smooth_video(3, 60, 90))
        self.assertAllEqual(shrunk["grid_thw"], [2, 12, 18])
        # Grow: t_bar=4, 4*16*16 < 2048 -> (24, 24) -> grid [2, 6, 6].
        grown = self.converter(_smooth_video(3, 20, 20))
        self.assertAllEqual(grown["grid_thw"], [2, 6, 6])

    @pytest.mark.requires_tf
    def test_tf_dataset_map_odd_frames_budget(self):
        for shape, expected_grid in (
            ((3, 60, 90), [2, 12, 18]),
            ((3, 20, 20), [2, 6, 6]),
        ):
            ds = tf.data.Dataset.from_tensor_slices([_smooth_video(*shape)])
            outputs = next(iter(ds.map(self.converter)))
            self.assertAllEqual(outputs["grid_thw"], expected_grid)

    def test_cap_pixels_per_frame(self):
        # 6 frames of 48x48 fit the shared budget. With the per-frame cap,
        # each frame gets at most 4 tokens, 256 pixels, so 16x16.
        kwargs = {**self.init_kwargs, "min_pixels": 64, "max_video_tokens": 4}
        video = _smooth_video(6, 48, 48)
        uncapped = Qwen3VLVideoConverter(**kwargs)
        self.assertAllEqual(uncapped(video)["grid_thw"], [3, 12, 12])
        capped = Qwen3VLVideoConverter(cap_pixels_per_frame=True, **kwargs)
        self.assertAllEqual(capped(video)["grid_thw"], [3, 4, 4])
        self.assertEqual(capped._grid_thw(6, 48, 48), [3, 4, 4])
        # The floor of `1.05 * min_pixels` per frame wins over the cap.
        floor = Qwen3VLVideoConverter(
            cap_pixels_per_frame=True, **{**kwargs, "min_pixels": 512}
        )
        self.assertEqual(floor._max_pixels(6), 537 * 6)
        self.assertEqual(floor._grid_thw(6, 48, 48), [3, 4, 4])

    @pytest.mark.requires_tf
    def test_cap_pixels_per_frame_tf_dataset_map(self):
        converter = Qwen3VLVideoConverter(
            cap_pixels_per_frame=True,
            max_video_tokens=4,
            **{**self.init_kwargs, "min_pixels": 64},
        )
        video = _smooth_video(6, 48, 48)
        ds = tf.data.Dataset.from_tensor_slices([video])
        outputs = next(iter(ds.map(converter)))
        self.assertAllEqual(outputs["grid_thw"], [3, 4, 4])
        self.assertAllEqual(outputs["grid_thw"], converter._grid_thw(6, 48, 48))

    def _assert_matches_hf(self, hf, video, atol=1e-6):
        expected = hf(
            videos=[torch.from_numpy(video).permute(0, 3, 1, 2)],
            return_tensors="np",
            return_metadata=False,
        )
        outputs = self.converter(video)
        # HF flattens each patch as (channels, time, rows, cols).
        pixels = expected["pixel_values_videos"]
        hf_patches = pixels.reshape(pixels.shape[0], 3, 2, 4, 4)
        hf_patches = hf_patches.transpose(0, 2, 3, 4, 1)
        self.assertAllEqual(outputs["grid_thw"], expected["video_grid_thw"][0])
        self.assertAllClose(outputs["patches"], hf_patches, atol=atol, rtol=0)

    def test_output_shapes_and_grid(self):
        outputs = self.converter(np.ones((4, 32, 48, 3), "float32"))
        self.assertEqual(outputs["patches"].shape, (2 * 8 * 12, 2, 4, 4, 3))
        self.assertAllEqual(outputs["grid_thw"], [2, 8, 12])

    def test_invalid_shapes_raise(self):
        for shape in ((32, 48, 3), (1, 4, 32, 48, 3), (4, 32, 48, 1)):
            with self.assertRaisesRegex(ValueError, "3 channels"):
                self.converter(np.ones(shape, "float32"))
        with self.assertRaisesRegex(ValueError, "positive"):
            self.converter.sample_frame_indices(30, video_fps=0)

    def test_invalid_sizes_raise(self):
        with self.assertRaisesRegex(ValueError, "must be positive"):
            self.converter(np.ones((2, 0, 40, 3), "float32"))
        with self.assertRaisesRegex(ValueError, "at least factor"):
            self.converter(np.ones((2, 4, 48, 3), "float32"))
        with self.assertRaisesRegex(ValueError, "aspect ratio"):
            self.converter(np.ones((2, 8, 2000, 3), "float32"))

    @pytest.mark.requires_tf
    def test_tf_dataset_map_invalid_size_raises(self):
        ds = tf.data.Dataset.from_tensor_slices([np.ones((2, 4, 48, 3))])
        with self.assertRaisesRegex(tf.errors.InvalidArgumentError, "factor"):
            next(iter(ds.map(self.converter)))

    def test_patches_use_compute_dtype(self):
        converter = Qwen3VLVideoConverter(
            patch_size=4, temporal_patch_size=2, dtype="bfloat16"
        )
        outputs = converter(np.ones((2, 32, 32, 3), "float32"))
        self.assertDTypeEqual(outputs["patches"], "bfloat16")

    def test_single_frame(self):
        video = _smooth_video(1, 32, 32)
        outputs = self.converter(video)
        self.assertAllEqual(outputs["grid_thw"], [1, 8, 8])
        repeated = self.converter(np.repeat(video, 2, axis=0))
        self.assertAllClose(outputs["patches"], repeated["patches"])

    def test_frames_resized_in_chunks(self):
        # More frames than one resize chunk, with a partial last chunk.
        video = np.random.RandomState(0).randint(0, 256, (20, 30, 50, 3))
        video = video.astype("uint8")
        chunked = self.converter(video)
        self.assertAllEqual(chunked["grid_thw"], [10, 4, 8])
        with mock.patch.object(qwen3_vl_video_converter, "_FRAME_CHUNK", 64):
            whole = self.converter(video)
        self.assertAllClose(chunked["patches"], whole["patches"])

    def test_odd_frames_repeat_last_frame(self):
        video = _smooth_video(3, 32, 32)
        outputs = self.converter(video)
        self.assertAllEqual(outputs["grid_thw"], [2, 8, 8])
        padded = self.converter(np.concatenate([video, video[-1:]], axis=0))
        self.assertAllClose(outputs["patches"], padded["patches"])

    def test_merge_block_order(self):
        converter = Qwen3VLVideoConverter(
            patch_size=1,
            spatial_merge_size=2,
            min_pixels=1,
            max_pixels=1000,
            scale=1.0,
            offset=0.0,
        )
        video = np.arange(2 * 16, dtype="float32").reshape(2, 4, 4, 1)
        video = np.repeat(video, 3, axis=-1)
        patches = ops.convert_to_numpy(converter(video)["patches"])
        # Within a patch, the time axis holds frame 0 then frame 1.
        self.assertAllEqual(
            patches[:, 0, 0, 0, 0],
            [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15],
        )
        self.assertAllEqual(patches[:, 1, 0, 0, 0], patches[:, 0, 0, 0, 0] + 16)

    def test_sample_frame_indices(self):
        # 10s at 30 fps sampled at 2 fps gives 20 frames.
        indices = self.converter.sample_frame_indices(300, video_fps=30.0)
        self.assertEqual(len(indices), 20)
        self.assertEqual((indices[0], indices[-1]), (0, 299))
        # Short clips are padded up to min_frames, capped by the clip length.
        self.assertEqual(len(self.converter.sample_frame_indices(48, 24.0)), 4)
        self.assertEqual(len(self.converter.sample_frame_indices(3, 24.0)), 3)
        long = Qwen3VLVideoConverter(max_frames=8)
        self.assertEqual(len(long.sample_frame_indices(2400, 24.0)), 8)
        # Rounded like HF's float64 NumPy linspace.
        converter = Qwen3VLVideoConverter(fps=15.0)
        self.assertAllEqual(
            converter.sample_frame_indices(30, video_fps=30.0),
            np.linspace(0, 29, 15).round().astype(int),
        )

    def test_get_config_round_trip(self):
        self.run_serialization_test(self.converter)
        config = self.converter.get_config()
        for key, value in self.init_kwargs.items():
            self.assertEqual(config[key], value)
        self.assertEqual(config["fps"], 2.0)
        self.assertFalse(config["cap_pixels_per_frame"])
        capped = Qwen3VLVideoConverter(
            cap_pixels_per_frame=True, max_video_tokens=4, **self.init_kwargs
        )
        self.run_serialization_test(capped)
        config = capped.get_config()
        self.assertTrue(config["cap_pixels_per_frame"])
        self.assertEqual(config["max_video_tokens"], 4)

    def test_grain_map(self):
        video = np.ones((4, 32, 48, 3), "uint8") * 7
        expected = self.converter(video)
        ds = grain.MapDataset.source([video, video]).map(self.converter)
        for element in ds:
            assert_grain_safe_types(element)
            self.assertAllClose(element["patches"], expected["patches"])
            self.assertAllEqual(element["grid_thw"], [2, 8, 12])

    @pytest.mark.requires_tf
    def test_tf_dataset_map(self):
        video = np.random.RandomState(0).randint(
            0, 256, (3, 70, 50, 3), dtype="uint8"
        )
        ds = tf.data.Dataset.from_tensor_slices([video])
        outputs = next(iter(ds.map(self.converter)))
        eager = self.converter(video)
        self.assertAllEqual(outputs["grid_thw"], eager["grid_thw"])
        # Both paths run the same integer resize, so the pixels match.
        self.assertAllClose(
            outputs["patches"], eager["patches"], atol=1e-6, rtol=0
        )

    @pytest.mark.skipif(
        torch is None, reason="Requires torch, torchvision and transformers."
    )
    def test_matches_hf_video_processor(self):
        hf = _hf_processor()
        # Aligned, odd frame count, downscaled, and upscaled inputs.
        for shape in [(4, 32, 48), (3, 32, 32), (12, 48, 48), (2, 20, 36)]:
            self._assert_matches_hf(hf, _smooth_video(*shape), atol=1e-4)

    @pytest.mark.skipif(
        torch is None, reason="Requires torch, torchvision and transformers."
    )
    def test_uint8_matches_hf_video_processor(self):
        hf = _hf_processor()
        rng = np.random.default_rng(0)
        # The 20 frame video spans two resize chunks. Newer HF versions
        # reject videos with fewer frames than `temporal_patch_size`.
        shapes = [(4, 130, 170), (20, 30, 50)]
        # HF fixed odd-frame `beta` to use padded `t_bar` in 5.26.0.
        if version.parse(transformers.__version__) >= version.parse("5.26.0"):
            shapes.append((3, 60, 90))
        for shape in shapes:
            video = rng.integers(0, 256, (*shape, 3)).astype("uint8")
            self._assert_matches_hf(hf, video)

    @pytest.mark.large
    def test_from_preset(self):
        converter = VideoConverter.from_preset(
            "hf://yujiepan/qwen3-vl-tiny-random"
        )
        self.assertIsInstance(converter, Qwen3VLVideoConverter)
        # From the preset's `video_preprocessor_config.json`.
        self.assertEqual(converter.patch_size, 16)
        self.assertEqual(converter.temporal_patch_size, 2)
        self.assertEqual(converter.spatial_merge_size, 2)
        self.assertEqual(converter.min_pixels, 4096)
        self.assertEqual(converter.max_pixels, 25165824)
        self.assertEqual(converter.fps, 2)
        self.assertEqual(converter.min_frames, 4)
        self.assertEqual(converter.max_frames, 768)


@pytest.mark.requires_tf
class Qwen3VLVideoConverterTFTest(Qwen3VLVideoConverterTest):
    """Run the eager calls through TensorFlow."""

    eager_tf = True
