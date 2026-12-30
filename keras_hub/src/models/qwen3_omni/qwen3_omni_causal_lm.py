from keras import ops

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.qwen3_omni.qwen3_omni_backbone import (
    Qwen3OmniBackbone,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_causal_lm_preprocessor import (
    Qwen3OmniCausalLMPreprocessor,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_causal_lm import Qwen3VLCausalLM
from keras_hub.src.models.qwen3_vl.qwen3_vl_layers import flat_vision_indices


@keras_hub_export("keras_hub.models.Qwen3OmniCausalLM")
class Qwen3OmniCausalLM(Qwen3VLCausalLM):
    """An end-to-end Qwen3-Omni model for causal language modeling.

    A causal language model (LM) predicts the next token based on previous
    tokens. When the backbone has a vision encoder and an audio tower, the
    model also takes images, videos and audio, which the preprocessor turns
    into the media inputs of `Qwen3OmniBackbone`.

    This model has a `generate()` method, which generates text based on a
    prompt. The media towers run once on the prompt. Decoding only uses the
    KV cache.

    Args:
        backbone: A `keras_hub.models.Qwen3OmniBackbone` instance.
        preprocessor: A `keras_hub.models.Qwen3OmniCausalLMPreprocessor` or
            `None`. If `None`, this model will not apply preprocessing, and
            inputs should be preprocessed before calling the model.

    Examples:

    Use `generate()` to do text generation.
    ```python
    qwen3_omni_lm = keras_hub.models.Qwen3OmniCausalLM.from_preset(
        "qwen3_omni_30b_a3b_en"
    )
    qwen3_omni_lm.generate("What is Keras?", max_length=64)
    ```

    Generate from an image. The prompt marks the image with
    `<|image_pad|>`.
    ```python
    prompt = (
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        "Describe the image.<|im_end|>\n<|im_start|>assistant\n"
    )
    image = np.random.randint(0, 256, (224, 224, 3), dtype="uint8")
    qwen3_omni_lm.generate({"prompts": prompt, "images": [image]})
    ```

    Generate from a video, given every decoded frame and the source frame
    rate. The preprocessor samples the frames.
    ```python
    prompt = (
        "<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>"
        "Describe the video.<|im_end|>\n<|im_start|>assistant\n"
    )
    video = np.random.randint(0, 256, (48, 224, 224, 3), dtype="uint8")
    qwen3_omni_lm.generate(
        {"prompts": prompt, "videos": [video], "video_fps": [24.0]}
    )
    ```

    Generate from audio. The prompt marks the clip with `<|audio_pad|>` and
    the audio is a mono waveform sampled at 16 kHz.
    ```python
    prompt = (
        "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|>"
        "Transcribe the audio.<|im_end|>\n<|im_start|>assistant\n"
    )
    audio = np.zeros((16000,), dtype="float32")
    qwen3_omni_lm.generate({"prompts": prompt, "audio": [audio]})
    ```

    Call `fit()` on a single batch.
    ```python
    qwen3_omni_lm.fit(x=["The quick brown fox", "Keras is fun"], batch_size=2)
    ```
    """

    backbone_cls = Qwen3OmniBackbone
    preprocessor_cls = Qwen3OmniCausalLMPreprocessor

    def _media_features(self, inputs):
        """Run the media towers on the preprocessor output.

        Extends the vision features of `Qwen3VLCausalLM` with the audio
        tower: clips are flattened across the batch, and the encoder rows
        of every clip are contiguous in the same order `audio_indices`
        enumerates them per sample.
        """
        media = super()._media_features(inputs)
        audio_indices = inputs.get("audio_indices", None)
        audio_features = inputs.get("audio_features", None)
        audio_embeddings = None
        # Text-only prompts carry zero clips. The shape is static while
        # tracing, so the audio tower stays out of the graph for them.
        if (
            self.backbone.audio_encoder is not None
            and audio_features is not None
            and audio_features.shape[0] != 0
        ):
            mask = self.backbone.audio_feature_mask(
                audio_features, inputs["audio_lengths"]
            )
            hidden = self.backbone.audio_encoder(audio_features, mask)
            audio_embeddings = self.backbone.audio_projector(hidden)
        media["audio_embeddings"] = audio_embeddings
        media["audio_indices"] = audio_indices
        return media

    def _embed_score_inputs(self, inputs, media):
        """`Qwen3VLCausalLM._embed_score_inputs` with the audio scatter."""
        x, deepstack_features = super()._embed_score_inputs(inputs, media)
        audio_embeddings = media["audio_embeddings"]
        audio_indices = media["audio_indices"]
        if audio_embeddings is not None:
            x = self.backbone.interleave_audio(
                image_embeddings=audio_embeddings,
                text_embeddings=x,
                vision_indices=audio_indices,
            )
        return x, deepstack_features

    def _embed_prompt(self, token_ids, media):
        """`Qwen3VLCausalLM._embed_prompt` with the audio scatter."""
        x, updates = super()._embed_prompt(token_ids, media)
        if media["audio_embeddings"] is not None:
            x = self.backbone.interleave_audio(
                image_embeddings=media["audio_embeddings"],
                text_embeddings=x,
                vision_indices=media["audio_indices"],
            )
        return x, updates

    def _media_rows(self, media, max_length):
        """`Qwen3VLCausalLM._media_rows` with the audio rows added."""
        media_rows, deepstack_rows = super()._media_rows(media, max_length)
        audio_embeddings = media["audio_embeddings"]
        audio_indices = media["audio_indices"]
        # Audio rows have no DeepStack features, so their updates stay zero.
        if audio_embeddings is not None:
            media_rows = media_rows + [
                (
                    flat_vision_indices(audio_indices, max_length)[None, :],
                    ops.reshape(
                        audio_embeddings,
                        (-1, ops.shape(audio_embeddings)[-1]),
                    ),
                    False,
                )
            ]
        return media_rows, deepstack_rows
