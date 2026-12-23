from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.qwen2_vl.qwen2_vl_image_converter import (
    Qwen2VLImageConverter,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_backbone import (
    Qwen3OmniBackbone,
)


@keras_hub_export("keras_hub.layers.Qwen3OmniImageConverter")
class Qwen3OmniImageConverter(Qwen2VLImageConverter):
    """Qwen3-Omni image converter layer.

    Hugging Face processes Qwen3-Omni images with `Qwen2VLImageProcessor`,
    so the conversion logic is shared with `Qwen2VLImageConverter`; this
    subclass resolves `ImageConverter.from_preset()` for Qwen3-Omni
    presets and carries the Qwen3-Omni defaults: `patch_size` 16, and
    0.5 `image_mean`/`image_std` normalization.
    """

    backbone_cls = Qwen3OmniBackbone

    def __init__(
        self,
        *args,
        patch_size=16,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        **kwargs,
    ):

        super().__init__(
            *args,
            patch_size=patch_size,
            image_mean=image_mean,
            image_std=image_std,
            **kwargs,
        )
