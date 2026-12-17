import keras

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.layers.preprocessing.start_end_packer import StartEndPacker
from keras_hub.src.models.audio_to_text_preprocessor import (
    AudioToTextPreprocessor,
)
from keras_hub.src.models.moonshine.moonshine_backbone import MoonshineBackbone
from keras_hub.src.models.moonshine.moonshine_tokenizer import (
    MoonshineTokenizer,
)
from keras_hub.src.utils.tensor_utils import (
    convert_preprocessing_outputs_python,
)
from keras_hub.src.utils.tensor_utils import in_grain_data_pipeline
from keras_hub.src.utils.tensor_utils import preprocessing_function
from keras_hub.src.utils.tensor_utils import strip_to_ragged
from keras_hub.src.utils.tensor_utils import strip_to_ragged_python
from keras_hub.src.utils.tensor_utils import tf


@keras_hub_export("keras_hub.models.MoonshineAudioToTextPreprocessor")
class MoonshineAudioToTextPreprocessor(AudioToTextPreprocessor):
    """Moonshine Seq2Seq LM preprocessor for audio-to-text tasks.

    This preprocessor converts raw audio and text inputs into a format suitable
    for the `MoonshineAudioToText` model. It processes audio waveforms using
    `MoonshineAudioConverter` for basic preprocessing (padding, normalization)
    and tokenizes text using `MoonshineTokenizer` for the decoder. It supports
    training and generation.

    Args:
        audio_converter: A `MoonshineAudioConverter` instance to process audio.
        tokenizer: A `MoonshineTokenizer` instance to tokenize text.
        decoder_sequence_length: int, optional. Maximum length for decoder token
            sequences. Defaults to 1024.
        **kwargs: Additional keyword arguments for the parent class.

    Examples:
    ```python
    import keras
    from keras_hub.layers import MoonshineAudioConverter
    from keras_hub.models import MoonshineTokenizer

    # Create audio converter and tokenizer instances.
    audio_converter = MoonshineAudioConverter()
    tokenizer = MoonshineTokenizer.from_preset("moonshine_base")

    # Initialize the preprocessor.
    preprocessor = keras_hub.models.MoonshineAudioToTextPreprocessor(
        audio_converter=audio_converter,
        tokenizer=tokenizer,
        decoder_sequence_length=8
    )

    # Prepare input data (audio tensor and text).
    inputs = {
        "audio": keras.random.normal((1, 16000)),
        "text": ["the quick brown fox"]
    }

    # Process the inputs for training.
    x, y, sample_weight = preprocessor(inputs)

    # Check output keys and shapes (shapes depend on padding/truncation).
    print(x.keys())
    # dict_keys(['encoder_input_values', 'encoder_padding_mask',
    # 'decoder_token_ids', 'decoder_padding_mask']).
    print(x["encoder_input_values"].shape) # e.g., (1, 16000, 1) / padded length
    print(x["encoder_padding_mask"].shape) # e.g., (1, 16000) or padded length
    print(x["decoder_token_ids"].shape) # (1, 8)
    print(x["decoder_padding_mask"].shape) # (1, 8)
    print(y.shape) # (1, 8) - Labels
    print(sample_weight.shape) # (1, 8) - Sample weights

    # Process inputs for generation.
    gen_inputs = preprocessor.generate_preprocess(inputs)
    print(gen_inputs.keys())
    # dict_keys(['encoder_input_values', 'encoder_padding_mask',
    # 'decoder_token_ids', 'decoder_padding_mask']).
    ```
    """

    backbone_cls = MoonshineBackbone
    tokenizer_cls = MoonshineTokenizer

    def __init__(
        self,
        audio_converter,
        tokenizer,
        decoder_sequence_length=1024,
        **kwargs,
    ):
        super().__init__(tokenizer=tokenizer, **kwargs)
        self.audio_converter = audio_converter
        self.decoder_sequence_length = decoder_sequence_length
        self.decoder_packer = None
        self._special_token_ids_set = None

    def build(self, input_shape):
        self.decoder_packer = StartEndPacker(
            start_value=self.tokenizer.start_token_id,
            end_value=self.tokenizer.end_token_id,
            pad_value=self.tokenizer.pad_token_id,
            sequence_length=self.decoder_sequence_length,
            return_padding_mask=True,
        )
        self._special_token_ids_set = set(self.tokenizer.special_token_ids)
        if self.tokenizer.pad_token_id is not None:
            self._special_token_ids_set.add(self.tokenizer.pad_token_id)
        self.built = True

    @preprocessing_function
    def call(
        self,
        x,
        y=None,
        sample_weight=None,
        decoder_sequence_length=None,
        sequence_length=None,
    ):
        if not self.built:
            self.build(None)
        if isinstance(x, tuple) and len(x) == 1:
            x = x[0]
        decoder_sequence_length = (
            decoder_sequence_length
            or sequence_length
            or self.decoder_sequence_length
        )
        text = x["text"]
        encoder_inputs = self.audio_converter(
            x["audio"],
            padding="longest",
        )
        encoder_inputs_shape = keras.ops.shape(encoder_inputs)
        if len(encoder_inputs_shape) == 2:
            encoder_inputs = keras.ops.expand_dims(encoder_inputs, axis=-1)
        squeezed_inputs = encoder_inputs[:, :, 0]
        is_tf_symbolic = (
            tf is not None
            and hasattr(squeezed_inputs, "graph")
            and hasattr(squeezed_inputs.graph, "as_graph_def")
        )
        if is_tf_symbolic and keras.config.backend() != "tensorflow":
            encoder_padding_mask = tf.logical_not(
                tf.math.equal(
                    squeezed_inputs, float(self.audio_converter.padding_value)
                )
            )
        else:
            encoder_padding_mask = keras.ops.logical_not(
                keras.ops.equal(
                    squeezed_inputs, self.audio_converter.padding_value
                )
            )
        decoder_inputs = self.tokenizer(text)
        decoder_token_ids, decoder_padding_mask = self.decoder_packer(
            decoder_inputs,
            sequence_length=decoder_sequence_length + 1,
            add_end_value=True,
        )
        x_out = {
            "encoder_input_values": encoder_inputs,
            "encoder_padding_mask": encoder_padding_mask,
            "decoder_token_ids": decoder_token_ids[..., :-1],
            "decoder_padding_mask": decoder_padding_mask[..., :-1],
        }
        y_out = decoder_token_ids[..., 1:]
        sample_weight_out = decoder_padding_mask[..., 1:]

        return convert_preprocessing_outputs_python(
            keras.utils.pack_x_y_sample_weight(x_out, y_out, sample_weight_out)
        )

    def generate_preprocess(
        self,
        x,
        decoder_sequence_length=None,
        sequence_length=None,
    ):
        if in_grain_data_pipeline():
            with keras.device("cpu"):
                return self._generate_preprocess(
                    x,
                    decoder_sequence_length=decoder_sequence_length,
                    sequence_length=sequence_length,
                )
        return self._generate_preprocess(
            x,
            decoder_sequence_length=decoder_sequence_length,
            sequence_length=sequence_length,
        )

    @preprocessing_function
    def _generate_preprocess(
        self,
        x,
        decoder_sequence_length=None,
        sequence_length=None,
    ):
        if not self.built:
            self.build(None)
        if isinstance(x, tuple) and len(x) == 1:
            x = x[0]
        decoder_sequence_length = (
            decoder_sequence_length
            or sequence_length
            or self.decoder_sequence_length
        )
        encoder_inputs = self.audio_converter(
            x["audio"],
            padding="longest",
        )
        encoder_inputs_shape = keras.ops.shape(encoder_inputs)
        if len(encoder_inputs_shape) == 2:
            encoder_inputs = keras.ops.expand_dims(encoder_inputs, axis=-1)
        squeezed_inputs = encoder_inputs[:, :, 0]
        is_tf_symbolic = (
            tf is not None
            and hasattr(squeezed_inputs, "graph")
            and hasattr(squeezed_inputs.graph, "as_graph_def")
        )
        if is_tf_symbolic and keras.config.backend() != "tensorflow":
            encoder_padding_mask = tf.logical_not(
                tf.math.equal(
                    squeezed_inputs, float(self.audio_converter.padding_value)
                )
            )
        else:
            encoder_padding_mask = keras.ops.logical_not(
                keras.ops.equal(
                    squeezed_inputs, self.audio_converter.padding_value
                )
            )
        audio_batch_size = keras.ops.shape(x["audio"])[0]
        decoder_text = x.get("text", None)
        if decoder_text is None:
            decoder_token_ids = [
                [self.tokenizer.start_token_id]
            ] * audio_batch_size
        else:
            if tf is not None and isinstance(decoder_text, tf.Tensor):
                text_batch_size = (
                    None
                    if not decoder_text.shape.rank
                    else decoder_text.shape[0]
                )
                if (
                    isinstance(audio_batch_size, int)
                    and isinstance(text_batch_size, int)
                    and text_batch_size not in (1, audio_batch_size)
                ):
                    raise ValueError(
                        f"Batch size mismatch between audio "
                        f"({audio_batch_size}) and text prompts "
                        f"({text_batch_size})"
                    )
                tf_audio_batch_size = (
                    audio_batch_size
                    if isinstance(audio_batch_size, int)
                    else tf.shape(x["audio"])[0]
                )
                text_size = tf.size(decoder_text)
                check = tf.debugging.assert_equal(
                    tf.where(
                        tf.equal(text_size, 1), tf_audio_batch_size, text_size
                    ),
                    tf_audio_batch_size,
                    message=(
                        "Batch size mismatch between audio and text prompts."
                    ),
                )
                with tf.control_dependencies([] if check is None else [check]):
                    decoder_text = tf.broadcast_to(
                        decoder_text, [tf_audio_batch_size]
                    )
            else:
                if isinstance(decoder_text, (str, bytes)):
                    decoder_text = [decoder_text] * audio_batch_size
                else:
                    if hasattr(decoder_text, "ndim"):
                        decoder_text = (
                            [decoder_text.item()]
                            if decoder_text.ndim == 0
                            else decoder_text.tolist()
                        )
                    else:
                        decoder_text = list(decoder_text)
                    if len(decoder_text) != audio_batch_size:
                        if len(decoder_text) == 1:
                            decoder_text = decoder_text * audio_batch_size
                        else:
                            raise ValueError(
                                f"Batch size mismatch between audio "
                                f"({audio_batch_size}) and text prompts "
                                f"({len(decoder_text)})"
                            )
            decoder_token_ids = self.tokenizer(decoder_text)
        decoder_token_ids, decoder_padding_mask = self.decoder_packer(
            decoder_token_ids,
            sequence_length=decoder_sequence_length,
            add_end_value=False,
        )

        return convert_preprocessing_outputs_python(
            {
                "encoder_input_values": encoder_inputs,
                "encoder_padding_mask": encoder_padding_mask,
                "decoder_token_ids": decoder_token_ids,
                "decoder_padding_mask": decoder_padding_mask,
            }
        )

    def _generate_postprocess_python(self, x):
        if not self.built:
            self.build(None)
        token_ids = strip_to_ragged_python(
            x["decoder_token_ids"],
            x["decoder_padding_mask"],
            self._special_token_ids_set,
        )
        vocab_size = self.tokenizer.vocabulary_size()
        if token_ids and isinstance(token_ids[0], list):
            token_ids = [
                [t for t in row if 0 <= t < vocab_size] for row in token_ids
            ]
        else:
            token_ids = [t for t in token_ids if 0 <= t < vocab_size]
        return self.tokenizer.detokenize(token_ids)

    @preprocessing_function
    def _generate_postprocess_tf(self, x):
        if not self.built:
            self.build(None)
        token_ids = strip_to_ragged(
            x["decoder_token_ids"],
            x["decoder_padding_mask"],
            self._special_token_ids_set,
        )
        vocab_size = self.tokenizer.vocabulary_size()
        in_vocab = (token_ids >= 0) & (token_ids < vocab_size)
        token_ids = tf.ragged.boolean_mask(token_ids, in_vocab)
        return self.tokenizer.detokenize(token_ids)
