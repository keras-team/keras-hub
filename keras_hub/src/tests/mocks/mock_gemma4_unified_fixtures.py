import os

from keras_hub.src.models.gemma4_unified.gemma4_unified_backbone import (
    Gemma4UnifiedBackbone,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_causal_lm import (
    Gemma4UnifiedCausalLM,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_causal_lm_preprocessor import (  # noqa: E501
    Gemma4UnifiedCausalLMPreprocessor,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_image_converter import (
    Gemma4UnifiedImageConverter,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_tokenizer import (
    Gemma4UnifiedTokenizer,
)


def raw_image_preprocessor_kwargs():
    """Raw-image preprocessor configuration shared by the unified tests.

    `patch_size=4` with `pooling_kernel_size=3` gives 432-dim patches, four
    soft tokens per image, two images per prompt and a 64-token sequence.
    `gemma4_unified_causal_lm_test.py` and
    `gemma4_unified_causal_lm_preprocessor_test.py` build their raw-image
    preprocessor from this dict, so the converter and preprocessor side is
    written once. The backbone side of the LM test (`model_patch_size=12`,
    `num_soft_tokens=4`) is still set there and must match these numbers.
    """
    return {
        "image_converter": Gemma4UnifiedImageConverter(
            image_size=(16, 16),
            patch_size=4,
            pooling_kernel_size=3,
            max_soft_tokens=4,
        ),
        "sequence_length": 64,
        "max_images_per_prompt": 2,
        "num_vision_tokens_per_image": 4,
    }


def save_tiny_unified_preset(preset_dir, test_data_dir, include_task=False):
    """Save a tiny text-only unified Gemma4 preset for `from_preset` tests.

    Returns `(preset_dir, tokenizer, backbone, preprocessor, task)` where
    `task` is `None` unless `include_task=True`.
    """
    tokenizer = Gemma4UnifiedTokenizer(
        proto=os.path.join(test_data_dir, "gemma4_test_vocab.spm")
    )
    backbone = Gemma4UnifiedBackbone(
        vocabulary_size=tokenizer.vocabulary_size(),
        image_size=None,
        num_layers=2,
        num_query_heads=2,
        num_key_value_heads=1,
        hidden_dim=8,
        intermediate_dim=16,
        head_dim=4,
        vision_encoder=None,
    )
    preprocessor = Gemma4UnifiedCausalLMPreprocessor(
        tokenizer=tokenizer,
        image_converter=None,
        sequence_length=16,
        max_images_per_prompt=0,
        num_vision_tokens_per_image=0,
    )
    task = None
    if include_task:
        task = Gemma4UnifiedCausalLM(
            preprocessor=preprocessor, backbone=backbone
        )
        task.save_to_preset(preset_dir)
    else:
        backbone.save_to_preset(preset_dir)
        preprocessor.save_to_preset(preset_dir)
    return preset_dir, tokenizer, backbone, preprocessor, task
