"""Encoder-free audio converter for Gemma 4 Unified.

Chunks raw 16 kHz waveforms into fixed-length frames of
`audio_samples_per_token` samples. Each frame becomes one audio
soft-token whose feature vector is the raw waveform samples.
"""

import numpy as np

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.layers.preprocessing.audio_converter import AudioConverter
from keras_hub.src.models.gemma4_unified.gemma4_unified_backbone import (
    Gemma4UnifiedBackbone,
)
from keras_hub.src.utils.tensor_utils import (
    convert_preprocessing_outputs_python,
)
from keras_hub.src.utils.tensor_utils import convert_to_numpy
from keras_hub.src.utils.tensor_utils import in_tf_function
from keras_hub.src.utils.tensor_utils import preprocessing_function
from keras_hub.src.utils.tensor_utils import tf


@keras_hub_export("keras_hub.layers.Gemma4UnifiedAudioConverter")
class Gemma4UnifiedAudioConverter(AudioConverter):
    """Encoder-free audio feature extraction for Gemma 4 Unified.

    Chunks raw 16 kHz audio into fixed-length frames of
    `audio_samples_per_token` samples. Each frame corresponds to one
    audio soft-token with the raw waveform samples as features.

    Args:
        audio_samples_per_token: int. Number of raw audio samples per
            output token. At 16 kHz, 640 samples = 40 ms. Defaults to `640`.
        sampling_rate: int. Expected sample rate of the input waveform in
            Hz. Defaults to `16000`.

    Examples:

    ```python
    import numpy as np
    import keras_hub

    converter = keras_hub.layers.Gemma4UnifiedAudioConverter()
    waveform = np.zeros((16000,), dtype="float32")
    features = converter(waveform)
    ```
    """

    backbone_cls = Gemma4UnifiedBackbone

    def __init__(
        self,
        audio_samples_per_token=640,
        sampling_rate=16000,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self._convert_input_args = False
        self._allow_non_tensor_positional_args = True

        self.audio_samples_per_token = audio_samples_per_token
        self.sampling_rate = sampling_rate

        # For compatibility with the preprocessor's output length
        # calculation: output_length = ceil(waveform_samples / stride).
        self.stride = audio_samples_per_token

        self.built = True

    @property
    def audio_subsampling_factor(self):
        """Output frames per audio soft-token (always 1, no subsampling)."""
        return 1

    def _call_python(self, audio):
        spt = self.audio_samples_per_token
        if (
            isinstance(audio, (list, tuple))
            and len(audio) > 0
            and not isinstance(audio[0], (int, float, np.number))
        ):
            clips = [
                np.asarray(convert_to_numpy(c), dtype=self.compute_dtype)
                for c in audio
            ]
            max_len = max(c.shape[-1] for c in clips)
            pad_rem = (spt - max_len % spt) % spt
            target_len = max_len + pad_rem
            padded = [np.pad(c, (0, target_len - c.shape[-1])) for c in clips]
            audio_np = np.stack(padded, axis=0)
            rank_1_input = False
        else:
            audio_np = np.asarray(
                convert_to_numpy(audio), dtype=self.compute_dtype
            )
            rank_1_input = audio_np.ndim == 1
            if rank_1_input:
                audio_np = np.expand_dims(audio_np, axis=0)
            current_len = audio_np.shape[1]
            pad_len = (spt - current_len % spt) % spt
            if pad_len > 0:
                audio_np = np.pad(audio_np, ((0, 0), (0, pad_len)))

        batch_size = audio_np.shape[0]
        num_tokens = audio_np.shape[1] // spt
        features = audio_np.reshape(batch_size, num_tokens, spt)

        if rank_1_input:
            features = np.squeeze(features, axis=0)

        return convert_preprocessing_outputs_python(features)

    @preprocessing_function
    def _call_tf(self, audio):
        audio = tf.cast(audio, self.compute_dtype)
        rank_1_input = len(audio.shape) == 1
        if rank_1_input:
            audio = tf.expand_dims(audio, axis=0)

        spt = self.audio_samples_per_token
        current_len = tf.shape(audio)[1]
        pad_len = (spt - current_len % spt) % spt
        audio = tf.pad(audio, [[0, 0], [0, pad_len]])

        total_len = tf.shape(audio)[1]
        batch_size = tf.shape(audio)[0]
        num_tokens = total_len // spt
        features = tf.reshape(audio, [batch_size, num_tokens, spt])

        if rank_1_input:
            features = tf.squeeze(features, axis=0)

        return features

    def call(self, audio):
        """Chunk raw waveform(s) into fixed-length frames."""
        # Dispatch on in_tf_function() rather than _use_tf_workflow() so eager
        # ragged waveform lists bypass @preprocessing_function input coercion.
        if in_tf_function():
            return self._call_tf(audio)
        return self._call_python(audio)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "audio_samples_per_token": self.audio_samples_per_token,
                "sampling_rate": self.sampling_rate,
            }
        )
        return config
