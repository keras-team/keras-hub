from keras_hub.src.models.qwen2_vl import qwen2_vl_video_converter_test
from keras_hub.src.models.qwen2_vl.qwen2_vl_image_converter import (
    Qwen2VLImageConverter,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_video_converter import (
    Qwen3OmniVideoConverter,
)


class Qwen3OmniVideoConverterTest(
    qwen2_vl_video_converter_test.Qwen2VLVideoConverterTest,
):
    """Qwen3-Omni runs the shared video-converter suite against
    ``Qwen3OmniVideoConverter``, plus the defaults and serialization
    paths specific to this subclass."""

    video_converter_cls = Qwen3OmniVideoConverter
    image_converter_cls = Qwen2VLImageConverter

    def test_default_video_bounds(self):
        """Unlike Qwen2-VL, the Omni defaults are a fixed per-frame
        budget (128k/768k pixels), not the image converter's bounds."""
        converter = self.video_converter_cls()
        self.assertEqual(converter.min_pixels, 128 * 1024)
        self.assertEqual(converter.max_pixels, 768 * 1024)

    def test_default_builds_qwen2_image_converter(self):
        converter = Qwen3OmniVideoConverter()
        self.assertIsInstance(converter.image_converter, Qwen2VLImageConverter)

    def test_cap_pixels_per_frame_roundtrip(self):
        """`cap_pixels_per_frame` must survive the round-trip — the
        subclass passes it explicitly, which used to collide with the
        inherited config key in `from_config`."""
        converter = self.video_converter_cls(
            cap_pixels_per_frame=True, max_video_tokens=64
        )
        self.run_serialization_test(converter)
        revived = self.video_converter_cls.from_config(converter.get_config())
        self.assertTrue(revived.cap_pixels_per_frame)
        self.assertEqual(revived.max_video_tokens, 64)

    def test_patch_properties_delegate_to_image_converter(self):
        converter = self._make_converter()
        self.assertEqual(converter.patch_size, 14)
        self.assertEqual(converter.temporal_patch_size, 2)
        self.assertEqual(converter.spatial_merge_size, 2)
