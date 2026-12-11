import numpy as np
from keras import ops

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.gemma4.gemma4_causal_lm import Gemma4CausalLM
from keras_hub.src.models.gemma4_unified.gemma4_unified_backbone import (
    Gemma4UnifiedBackbone,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_causal_lm_preprocessor import (  # noqa: E501
    Gemma4UnifiedCausalLMPreprocessor,
)
from keras_hub.src.utils.tensor_utils import tf


@keras_hub_export("keras_hub.models.Gemma4UnifiedCausalLM")
class Gemma4UnifiedCausalLM(Gemma4CausalLM):
    """Multimodal Gemma4 Unified model for causal language modeling.

    Subclasses `Gemma4CausalLM` for `Gemma4UnifiedBackbone` and
    `Gemma4UnifiedCausalLMPreprocessor`, inheriting single final-logit
    soft-capping and speculative-decoding support.

    Args:
        preprocessor: A `keras_hub.models.Gemma4UnifiedCausalLMPreprocessor` or
            `None`. If `None`, this model will not apply preprocessing, and
            inputs should be preprocessed before calling the model.
        backbone: A `keras_hub.models.Gemma4UnifiedBackbone` instance.

    Examples:

    Text generation from a text prompt.
    ```python
    gemma4_lm = keras_hub.models.Gemma4UnifiedCausalLM.from_preset(
        "gemma4_unified_instruct_12b",
    )
    gemma4_lm.generate("What is the capital of France?")
    ```
    """

    backbone_cls = Gemma4UnifiedBackbone
    preprocessor_cls = Gemma4UnifiedCausalLMPreprocessor

    def _normalize_generate_inputs(self, inputs):
        """Normalize generate() inputs without mutating caller dicts."""
        if tf and isinstance(inputs, tf.data.Dataset):
            return inputs.as_numpy_iterator(), False

        if self.preprocessor is None:
            return [inputs], False

        def normalize(x):
            if isinstance(x, str):
                return [x], True
            if tf and isinstance(x, tf.Tensor) and x.shape.rank == 0:
                return x[tf.newaxis], True
            return x, False

        if isinstance(inputs, dict):
            inputs = dict(inputs)
            inputs["prompts"], input_is_scalar = normalize(inputs["prompts"])

            if input_is_scalar and "images" in inputs:
                x = inputs["images"]
                if isinstance(x, np.ndarray) and len(x.shape) == 3:
                    inputs["images"] = [x]
                elif ops.is_tensor(x) and len(ops.shape(x)) == 3:
                    inputs["images"] = ops.expand_dims(x, axis=0)
                elif isinstance(x, list):
                    inputs["images"] = [x]

            if input_is_scalar and "audio" in inputs:
                x = inputs["audio"]
                if isinstance(x, np.ndarray) and len(x.shape) == 1:
                    inputs["audio"] = [x]
                elif ops.is_tensor(x) and len(ops.shape(x)) == 1:
                    inputs["audio"] = ops.expand_dims(x, axis=0)
                elif (
                    isinstance(x, list)
                    and len(x) > 0
                    and not isinstance(x[0], (list, np.ndarray))
                    and not ops.is_tensor(x[0])
                ):
                    inputs["audio"] = [x]

            if input_is_scalar and "videos" in inputs:
                # One video for the scalar prompt given as a list of 3-D
                # frames gains a batch axis. A 4-D array or tensor is already
                # read as one video by the preprocessor, and a list whose
                # items are 4-D videos or frame lists is already batched.
                x = inputs["videos"]
                if (
                    isinstance(x, (list, tuple))
                    and len(x) > 0
                    and not isinstance(x[0], (list, tuple))
                    and len(getattr(x[0], "shape", ())) == 3
                ):
                    inputs["videos"] = [list(x)]

            if "responses" in inputs:
                inputs["responses"], _ = normalize(inputs["responses"])
        else:
            inputs, input_is_scalar = normalize(inputs)

        return [inputs], input_is_scalar

    def generate(
        self,
        inputs,
        max_length=None,
        stop_token_ids="auto",
        strip_prompt=False,
        assistant_model=None,
    ):
        self._check_max_length_without_preprocessor(max_length)

        if stop_token_ids == "auto" and self.preprocessor is not None:
            tokenizer = self.preprocessor.tokenizer
            stop_ids = [tokenizer.end_token_id]
            try:
                unk_id = tokenizer.token_to_id("<unk>")
            except (KeyError, ValueError):
                unk_id = None
            for tok in ("<turn|>", "<|tool_response>"):
                try:
                    tok_id = tokenizer.token_to_id(tok)
                except (KeyError, ValueError):
                    continue
                if (
                    tok_id is not None
                    and tok_id != unk_id
                    and tok_id not in stop_ids
                ):
                    stop_ids.append(tok_id)
            stop_token_ids = stop_ids

        return super().generate(
            inputs,
            max_length=max_length,
            stop_token_ids=stop_token_ids,
            strip_prompt=strip_prompt,
            assistant_model=assistant_model,
        )
