import keras

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.qwen2_vl.qwen2_vl_backbone import Qwen2VLBackbone
from keras_hub.src.models.qwen2_vl.qwen2_vl_image_converter import (
    Qwen2VLImageConverter,
)
from keras_hub.src.models.qwen2_vl.qwen2_vl_video_converter import (
    Qwen2VLVideoConverter,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_backbone import (
    Qwen3OmniBackbone,
)


@keras_hub_export("keras_hub.layers.Qwen3OmniVideoConverter")
class Qwen3OmniVideoConverter(Qwen2VLVideoConverter):
    """Qwen3-Omni video converter.

    Hugging Face processes Qwen3-Omni videos with `Qwen2VLVideoProcessor`:
    every frame is smart-resized on its own within the video pixel budget,
    and all frames are used, without frame sampling. The conversion logic
    is therefore shared with `Qwen2VLVideoConverter`; this subclass only
    carries the Qwen3-Omni defaults: a per-frame budget of
    128*1024/768*1024 pixels, and patchified frames in the merge-block
    order of the vision encoder.
    """

    backbone_cls = Qwen3OmniBackbone
    # Kept for `VideoConverter` validation in shared tooling.
    base_backbone_cls = Qwen2VLBackbone

    def __init__(
        self,
        image_converter=None,
        min_pixels=128 * 1024,
        max_pixels=768 * 1024,
        cap_pixels_per_frame=False,
        **kwargs,
    ):
        if image_converter is None:
            image_converter = Qwen2VLImageConverter(
                patch_size=16,
                image_mean=(0.5, 0.5, 0.5),
                image_std=(0.5, 0.5, 0.5),
            )
        super().__init__(
            image_converter=image_converter,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            cap_pixels_per_frame=cap_pixels_per_frame,
            **kwargs,
        )

    @property
    def patch_size(self):
        return self.image_converter.patch_size

    @property
    def temporal_patch_size(self):
        return self.image_converter.temporal_patch_size

    @property
    def spatial_merge_size(self):
        return self.image_converter.merge_size

    @classmethod
    def from_config(cls, config):
        config = dict(config)
        config["image_converter"] = keras.layers.deserialize(
            config["image_converter"]
        )
        return cls(**config)
