import grain
import keras
import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.gemma4_unified.gemma4_unified_backbone import (
    Gemma4UnifiedBackbone,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_image_converter import (
    Gemma4UnifiedImageConverter,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_video_converter import (
    Gemma4UnifiedVideoConverter,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tests.test_case import assert_grain_safe_types
from keras_hub.src.utils.tensor_utils import tf


class Gemma4UnifiedVideoConverterTest(TestCase):
    def test_video_converter_range(self):
        converter = Gemma4UnifiedVideoConverter(
            patch_size=4,
            max_soft_tokens=1,
            scale=[1 / 255.0, 1 / 255.0, 1 / 255.0],
            offset=[0.0, 0.0, 0.0],
            num_frames=2,
        )

        # Shape: (batch, total_frames, height, width, channels)
        video = np.random.randint(0, 256, size=(1, 3, 12, 12, 3)).astype(
            "float32"
        )

        outputs = converter(video)
        pixel_values = ops.convert_to_numpy(outputs["pixel_values"])

        # Verify normalised values are in [0, 1]
        self.assertAllInRange(pixel_values, 0.0, 1.0)

    def test_video_converter_shapes(self):
        converter = Gemma4UnifiedVideoConverter(
            patch_size=4,
            max_soft_tokens=1,
            num_frames=2,
        )

        # Shape: (batch, total_frames, height, width, channels)
        video = np.random.randint(0, 256, size=(2, 3, 12, 12, 3)).astype(
            "float32"
        )

        outputs = converter(video)

        self.assertIn("pixel_values", outputs)
        self.assertIn("pixel_position_ids", outputs)
        self.assertEqual(
            ops.shape(outputs["pixel_values"]),
            (2, 2, 1, 432),
        )
        self.assertEqual(
            ops.shape(outputs["pixel_position_ids"]),
            (2, 2, 1, 2),
        )

    def test_video_converter_list_input(self):
        converter = Gemma4UnifiedVideoConverter(
            patch_size=4,
            max_soft_tokens=1,
            num_frames=2,
        )

        # List of two videos with different frame counts.
        video1 = np.random.randint(0, 256, size=(3, 12, 12, 3)).astype(
            "float32"
        )
        video2 = np.random.randint(0, 256, size=(4, 12, 12, 3)).astype(
            "float32"
        )
        videos = [video1, video2]

        outputs = converter(videos)

        # A list of videos returns the same dict layout as a 5-D batch.
        self.assertIsInstance(outputs, dict)
        self.assertEqual(ops.shape(outputs["pixel_values"]), (2, 2, 1, 432))
        self.assertEqual(ops.shape(outputs["pixel_position_ids"]), (2, 2, 1, 2))

    def test_list_of_4d_videos_returns_padded_dict(self):
        converter = Gemma4UnifiedVideoConverter(
            patch_size=4, max_soft_tokens=1, num_frames=4
        )
        short = np.random.randint(0, 256, size=(2, 12, 12, 3)).astype("float32")
        long = np.random.randint(0, 256, size=(6, 12, 12, 3)).astype("float32")
        outputs = converter([short, long])
        pv = ops.convert_to_numpy(outputs["pixel_values"])
        pos = ops.convert_to_numpy(outputs["pixel_position_ids"])
        self.assertEqual(pv.shape, (2, 4, 1, 432))
        # The 2-frame video is padded to 4 frames with -1 positions.
        self.assertTrue(np.all(pos[0, 2:] == -1))
        self.assertTrue(np.all(pv[0, 2:] == 0))
        self.assertTrue(np.all(pos[0, :2] >= 0))
        self.assertTrue(np.all(pos[1] >= 0))
        # Rows match converting each video on its own.
        alone = converter(short[np.newaxis])
        self.assertAllClose(
            pv[0, :2], ops.convert_to_numpy(alone["pixel_values"])[0]
        )

    def test_child_converter_name_and_image_kwargs(self):
        kwargs = {"patch_size": 4, "max_soft_tokens": 1, "num_frames": 2}
        converter = Gemma4UnifiedVideoConverter(
            name="vc", interpolation="bilinear", **kwargs
        )
        self.assertEqual(converter.name, "vc")
        self.assertNotEqual(converter.image_converter.name, "vc")
        restored = Gemma4UnifiedVideoConverter.from_config(
            converter.get_config()
        )
        self.assertNotEqual(restored.image_converter.name, restored.name)
        # The per-frame aspect-ratio resizing ignores resize arguments, so
        # non-default values are rejected rather than silently dropped.
        with self.assertRaisesRegex(ValueError, "interpolation"):
            Gemma4UnifiedVideoConverter(interpolation="nearest", **kwargs)

    def test_explicit_image_converter_rejects_unused_kwargs(self):
        kwargs = {"patch_size": 4, "max_soft_tokens": 1, "num_frames": 2}
        child = Gemma4UnifiedImageConverter(
            patch_size=4, max_soft_tokens=1, scale=None
        )
        with self.assertRaisesRegex(ValueError, "interpolation"):
            Gemma4UnifiedVideoConverter(
                image_converter=child, interpolation="nearest", **kwargs
            )
        with self.assertRaisesRegex(ValueError, "scale"):
            Gemma4UnifiedVideoConverter(
                image_converter=child, scale=0.5, **kwargs
            )
        # Default values are accepted; scaling comes from the child.
        converter = Gemma4UnifiedVideoConverter(
            image_converter=child,
            image_size=None,
            interpolation="bilinear",
            **kwargs,
        )
        self.assertIsNone(converter.scale)
        restored = Gemma4UnifiedVideoConverter.from_config(
            converter.get_config()
        )
        self.assertIsNone(restored.scale)
        self.assertIsNone(restored.image_converter.scale)

    def test_default_scale_divides_by_255(self):
        converter = Gemma4UnifiedVideoConverter(
            patch_size=4, max_soft_tokens=1, num_frames=2
        )
        video = np.ones((1, 2, 12, 12, 3), dtype="float32")
        pv = ops.convert_to_numpy(converter(video)["pixel_values"])
        self.assertAllClose(pv, np.full_like(pv, 1 / 255.0))

    def test_symbolic_input(self):
        converter = Gemma4UnifiedVideoConverter(
            patch_size=4, max_soft_tokens=1, num_frames=2
        )
        outputs = converter(keras.Input((8, 12, 12, 3), batch_size=2))
        self.assertEqual(tuple(outputs["pixel_values"].shape), (2, 2, 1, 432))
        self.assertEqual(
            tuple(outputs["pixel_position_ids"].shape), (2, 2, 1, 2)
        )
        outputs = converter(keras.Input((None, 12, 12, 3)))
        self.assertEqual(
            tuple(outputs["pixel_values"].shape), (None, None, 1, 432)
        )

    def test_serialization_and_grain(self):
        init_kwargs = {"patch_size": 4, "max_soft_tokens": 1, "num_frames": 2}
        converter = Gemma4UnifiedVideoConverter(**init_kwargs)
        self.run_serialization_test(converter)
        # A 4-D input is one video and returns a batch of one, so the
        # per-sample comparison in `run_preprocessing_layer_test` does not
        # apply; check a batched Grain record directly.
        video = np.random.randint(0, 256, size=(2, 3, 12, 12, 3)).astype(
            "float32"
        )
        expected = converter(video)
        (grain_output,) = list(grain.MapDataset.source([video]).map(converter))
        assert_grain_safe_types(grain_output)
        self.assertAllClose(expected, grain_output)

    def test_video_converter_single_video_and_frame_list(self):
        converter = Gemma4UnifiedVideoConverter(
            patch_size=4,
            max_soft_tokens=1,
            num_frames=2,
        )

        # Single 4D video
        video_4d = ops.convert_to_tensor(
            np.random.randint(0, 256, size=(3, 12, 12, 3)).astype("float32")
        )
        outputs_4d = converter(video_4d)
        self.assertEqual(ops.shape(outputs_4d["pixel_values"]), (1, 2, 1, 432))

        # List of 3D frames
        frame_list = [
            ops.convert_to_tensor(
                np.random.randint(0, 256, size=(12, 12, 3)).astype("float32")
            )
            for _ in range(3)
        ]
        outputs_frames = converter(frame_list)
        self.assertEqual(
            ops.shape(outputs_frames["pixel_values"]), (1, 2, 1, 432)
        )

    def test_backbone_cls(self):
        self.assertIs(
            Gemma4UnifiedVideoConverter.backbone_cls, Gemma4UnifiedBackbone
        )

    @pytest.mark.requires_tf
    def test_tf_data_map(self):
        converter = Gemma4UnifiedVideoConverter(
            patch_size=4, max_soft_tokens=1, num_frames=2
        )
        video = np.random.randint(0, 256, size=(1, 3, 12, 12, 3)).astype(
            "float32"
        )
        ds = tf.data.Dataset.from_tensor_slices(video).batch(1).map(converter)
        for batch in ds.take(1):
            self.assertEqual(tuple(batch["pixel_values"].shape), (1, 2, 1, 432))

    def test_short_video_keeps_unique_frames(self):
        """Short videos keep total_frames unique frames (no duplication)."""
        converter = Gemma4UnifiedVideoConverter(
            patch_size=4, max_soft_tokens=1, num_frames=4
        )
        short_video = np.random.randint(0, 256, size=(1, 2, 12, 12, 3)).astype(
            "float32"
        )
        out = converter(short_video)
        self.assertEqual(ops.shape(out["pixel_values"]), (1, 2, 1, 432))

    def test_empty_tuple_and_nested_frame_lists(self):
        converter = Gemma4UnifiedVideoConverter(
            patch_size=4, max_soft_tokens=1, num_frames=2
        )
        with self.assertRaises(ValueError):
            converter([])
        with self.assertRaises(ValueError):
            converter(())

        frame = np.random.randint(0, 256, size=(12, 12, 3)).astype("float32")
        out_tuple = converter((frame, frame, frame))
        self.assertEqual(ops.shape(out_tuple["pixel_values"]), (1, 2, 1, 432))

        out_nested = converter([[frame, frame], [frame, frame, frame]])
        self.assertIsInstance(out_nested, dict)
        self.assertEqual(ops.shape(out_nested["pixel_values"]), (2, 2, 1, 432))

    def test_frame_sampling_matches_hf_rule(self):
        """Pin arange(num_frames) * total // num_frames for T >= num_frames."""
        converter = Gemma4UnifiedVideoConverter(
            patch_size=4, max_soft_tokens=1, num_frames=32
        )
        # Derivation: for T < 32 keep all T unique frames [0..T-1];
        # for T >= 32 match HF default_sample_indices_fn:
        # indices[i] = (i * T) // 32 for i in 0..31.
        expected = {
            8: [0, 1, 2, 3, 4, 5, 6, 7],
            32: list(range(32)),
            33: list(range(32)),
            240: [
                0,
                7,
                15,
                22,
                30,
                37,
                45,
                52,
                60,
                67,
                75,
                82,
                90,
                97,
                105,
                112,
                120,
                127,
                135,
                142,
                150,
                157,
                165,
                172,
                180,
                187,
                195,
                202,
                210,
                217,
                225,
                232,
            ],
            301: [
                0,
                9,
                18,
                28,
                37,
                47,
                56,
                65,
                75,
                84,
                94,
                103,
                112,
                122,
                131,
                141,
                150,
                159,
                169,
                178,
                188,
                197,
                206,
                216,
                225,
                235,
                244,
                253,
                263,
                272,
                282,
                291,
            ],
        }
        for total_frames, want in expected.items():
            got = converter._sample_indices_numpy(total_frames).tolist()
            self.assertEqual(got, want, f"Mismatch for T={total_frames}")
