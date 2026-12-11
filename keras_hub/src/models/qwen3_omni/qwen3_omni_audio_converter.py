from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.qwen3_asr.qwen3_asr_audio_converter import (
    Qwen3ASRAudioConverter,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_backbone import (
    Qwen3OmniBackbone,
)


@keras_hub_export("keras_hub.layers.Qwen3OmniAudioConverter")
class Qwen3OmniAudioConverter(Qwen3ASRAudioConverter):
    """Qwen3-Omni audio converter layer.

    Shares the conversion logic of `Qwen3ASRAudioConverter`; `min_length`
    defaults to 0 since the Hugging Face processor has no minimum clip
    length.
    """

    backbone_cls = Qwen3OmniBackbone

    def __init__(self, *args, min_length=0, **kwargs):
        super().__init__(*args, min_length=min_length, **kwargs)
