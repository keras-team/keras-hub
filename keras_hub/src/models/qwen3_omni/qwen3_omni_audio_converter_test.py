import numpy as np

from keras_hub.src.models.qwen3_asr.qwen3_asr_audio_converter import (
    Qwen3ASRAudioConverter,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_audio_converter import (
    Qwen3OmniAudioConverter,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_backbone import (
    Qwen3OmniBackbone,
)
from keras_hub.src.tests.test_case import TestCase


class Qwen3OmniAudioConverterTest(TestCase):
    def test_feature_extractor_basics(self):
        audio = np.stack(
            [
                np.pad(np.zeros((4000,), dtype="float32"), (0, 4000)),
                np.zeros((8000,), dtype="float32"),
            ]
        )
        self.run_preprocessing_layer_test(
            cls=Qwen3OmniAudioConverter,
            init_kwargs={"num_mels": 4, "min_length": 8000},
            input_data=audio,
        )

    def test_serialization(self):
        converter = Qwen3OmniAudioConverter(
            num_mels=4,
            num_fft_bins=400,
            stride=160,
            sampling_rate=16000,
            n_window=25,
            min_length=4000,
        )
        self.run_serialization_test(converter)
        revived = Qwen3OmniAudioConverter.from_config(converter.get_config())
        self.assertEqual(revived.num_mels, 4)
        self.assertEqual(revived.n_window, 25)
        self.assertEqual(revived.min_length, 4000)

    def test_backbone_cls(self):
        self.assertIs(Qwen3OmniAudioConverter.backbone_cls, Qwen3OmniBackbone)

    def test_min_length_defaults_to_zero(self):
        converter = Qwen3OmniAudioConverter(num_mels=4)
        self.assertEqual(converter.min_length, 0)
        self.assertEqual(converter.get_config()["min_length"], 0)

        output = converter(np.ones((4000,), dtype="float32"))

        # Without the ASR converter's 8000-sample minimum, 4000 samples at
        # hop length 160 produce 25 mel frames.
        self.assertEqual(output.shape, (25, 4))

    def test_matches_asr_converter_with_zero_min_length(self):
        audio = (
            np.random.RandomState(0)
            .uniform(-1.0, 1.0, size=(2, 4000))
            .astype("float32")
        )
        omni = Qwen3OmniAudioConverter(num_mels=4)
        asr = Qwen3ASRAudioConverter(num_mels=4, min_length=0)
        self.assertAllClose(omni(audio), asr(audio), atol=0.0, rtol=0.0)
