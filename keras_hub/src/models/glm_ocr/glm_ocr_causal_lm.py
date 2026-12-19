from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.glm_ocr.glm_ocr_backbone import GlmOcrBackbone
from keras_hub.src.models.glm_ocr.glm_ocr_causal_lm_preprocessor import (
    GlmOcrCausalLMPreprocessor,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_causal_lm import Qwen3VLCausalLM


@keras_hub_export("keras_hub.models.GlmOcrCausalLM")
class GlmOcrCausalLM(Qwen3VLCausalLM):
    """GLM-OCR model for causal language modeling with text and images.

    Args:
        backbone: A `keras_hub.models.GlmOcrBackbone` instance.
        preprocessor: A `keras_hub.models.GlmOcrCausalLMPreprocessor` instance.
            Defaults to `None`. Pass preprocessed inputs when no preprocessor
            is attached.

    Call arguments:
        inputs: A dictionary of preprocessed tokens, padding mask, positions
            and optional image inputs.

    Returns:
        Next-token logits of shape
        `(batch_size, sequence_length, vocabulary_size)`.

    Examples:

    Given a GLM-OCR backbone, preprocessor and RGB image, read the image.
    ```python
    model = keras_hub.models.GlmOcrCausalLM(backbone, preprocessor)
    prompt = (
        "[gMASK]<sop><|user|>\\n"
        "<|begin_of_image|><|image|><|end_of_image|>\\n"
        "Text Recognition:<|assistant|>\\n"
    )
    model.generate({"prompts": prompt, "images": image}, strip_prompt=True)
    ```

    Train on an image and its transcription.
    ```python
    model.fit(x={"prompts": [prompt + transcription], "images": [image]})
    ```
    """

    backbone_cls = GlmOcrBackbone
    preprocessor_cls = GlmOcrCausalLMPreprocessor

    def compile(
        self,
        optimizer="auto",
        loss="auto",
        *,
        weighted_metrics="auto",
        sampler="greedy",
        **kwargs,
    ):
        super().compile(
            optimizer=optimizer,
            loss=loss,
            weighted_metrics=weighted_metrics,
            sampler=sampler,
            **kwargs,
        )
