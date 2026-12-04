import numpy as np
from keras import ops

from keras_hub.src.models.gemma4_unified.gemma4_unified_backbone import (
    Gemma4UnifiedBackbone,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_video_converter import (
    Gemma4UnifiedVideoConverter,
)
from keras_hub.src.tests.test_case import TestCase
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

        self.assertIsInstance(outputs, list)
        self.assertEqual(len(outputs), 2)

        # Each video gets a batch dim of 1 added by _process_single_video.
        self.assertEqual(
            ops.shape(outputs[0]["pixel_values"]),
            (1, 2, 1, 432),
        )
        self.assertEqual(
            ops.shape(outputs[0]["pixel_position_ids"]),
            (1, 2, 1, 2),
        )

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
        self.assertIsInstance(out_nested, list)
        self.assertEqual(len(out_nested), 2)
        self.assertEqual(
            ops.shape(out_nested[0]["pixel_values"]), (1, 2, 1, 432)
        )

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
