import keras
from keras import ops


class Qwen3OmniAudioFeatureMask(keras.layers.Layer):
    """`(clips, frames)` mask from per-clip frame counts.

    The arithmetic needs the runtime shape, so it cannot live in the
    functional wiring of the backbone, where time dimensions are `None`.
    """

    def call(self, audio_features, audio_lengths):
        frames = ops.shape(audio_features)[1]
        steps = ops.arange(frames, dtype="int32")[None, :]
        return ops.cast(
            steps < ops.cast(audio_lengths, "int32")[:, None], "int32"
        )

    def compute_output_spec(self, audio_features, audio_lengths):
        return keras.KerasTensor(
            shape=(audio_features.shape[0], audio_features.shape[1]),
            dtype="int32",
        )
