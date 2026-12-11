import os

import numpy as np

from keras_hub.src.models.gemma4_unified.gemma4_unified_audio_converter import (
    Gemma4UnifiedAudioConverter,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_audio_embedder import (
    Gemma4UnifiedAudioEmbedder,
)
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
from keras_hub.src.models.gemma4_unified.gemma4_unified_video_converter import (
    Gemma4UnifiedVideoConverter,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_vision_embedder import (
    Gemma4UnifiedVisionEmbedder,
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
            patch_size=4,
            pooling_kernel_size=3,
            max_soft_tokens=4,
        ),
        "sequence_length": 64,
        "max_images_per_prompt": 2,
        "num_vision_tokens_per_image": 4,
    }


def save_tiny_unified_preset(
    preset_dir, test_data_dir, include_task=False, include_multimodal=False
):
    """Save a tiny unified Gemma4 preset for `from_preset` tests.

    Text-only by default. With `include_multimodal=True` the backbone gets a
    vision and an audio embedder and the preprocessor image, audio and video
    converters, so `save_to_preset` / `from_preset` cover every sub-model.

    Returns `(preset_dir, tokenizer, backbone, preprocessor, task)` where
    `task` is `None` unless `include_task=True`.
    """
    tokenizer = Gemma4UnifiedTokenizer(
        proto=os.path.join(test_data_dir, "gemma4_test_vocab.spm")
    )
    vision_encoder, audio_encoder = None, None
    preprocessor_kwargs = {
        "image_converter": None,
        "sequence_length": 16,
        "max_images_per_prompt": 0,
        "num_vision_tokens_per_image": 0,
    }
    if include_multimodal:
        # Matches `raw_image_preprocessor_kwargs`: 4 soft tokens of
        # 3 * 12 * 12 = 432 dims per image.
        vision_encoder = Gemma4UnifiedVisionEmbedder(
            hidden_dim=8,
            model_patch_size=12,
            mm_posemb_size=4,
            num_soft_tokens=4,
        )
        audio_encoder = Gemma4UnifiedAudioEmbedder(
            hidden_dim=8, audio_embed_dim=8
        )
        preprocessor_kwargs = {
            **raw_image_preprocessor_kwargs(),
            "audio_converter": Gemma4UnifiedAudioConverter(
                audio_samples_per_token=8, sampling_rate=100
            ),
            "video_converter": Gemma4UnifiedVideoConverter(
                patch_size=4,
                max_soft_tokens=4,
                pooling_kernel_size=3,
                num_frames=2,
            ),
            "audio_input_feat_size": 8,
            "num_frames_per_video": 2,
            "num_vision_tokens_per_frame": 4,
        }
    backbone = Gemma4UnifiedBackbone(
        vocabulary_size=tokenizer.vocabulary_size(),
        num_layers=2,
        num_query_heads=2,
        num_key_value_heads=1,
        hidden_dim=8,
        intermediate_dim=16,
        head_dim=4,
        vision_encoder=vision_encoder,
        audio_encoder=audio_encoder,
    )
    preprocessor = Gemma4UnifiedCausalLMPreprocessor(
        tokenizer=tokenizer, **preprocessor_kwargs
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


def tiny_hf_unified_text_config(**overrides):
    """A tiny HF `Gemma4UnifiedTextConfig` dict for converter tests."""
    config = {
        "vocab_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_global_key_value_heads": 1,
        "hidden_size": 16,
        "intermediate_size": 32,
        "head_dim": 8,
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 16,
        "rms_norm_eps": 1e-6,
        "attention_k_eq_v": True,
        # Keys the converter indexes (present in every published config);
        # the values keep the converter's former `.get` defaults.
        "global_head_dim": None,
        "final_logit_softcapping": None,
        "num_kv_shared_layers": 0,
        "rope_parameters": {
            "full_attention": {
                "rope_type": "proportional",
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.5,
            },
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 10000.0,
            },
        },
    }
    config.update(overrides)
    return config


def multi_audio_clip_inputs(sequence_length, valid_frames, max_frames=5):
    """Two audio clips padded to `max_frames` with `valid_frames` real ones.

    Returns `(inputs, mutated)`: backbone-style inputs whose audio tokens sit
    at positions 10.., and a copy whose clip-0 padding frames are changed.
    Padding compaction must make both produce the same output.
    """
    feat = 8
    rng = np.random.default_rng(11)
    audio_mel = rng.standard_normal((1, 2, max_frames, feat)).astype("float32")
    audio_mel_mask = np.zeros((1, 2, max_frames), dtype="int32")
    for clip, n in enumerate(valid_frames):
        audio_mel_mask[0, clip, :n] = 1
    total = sum(valid_frames)
    audio_mask = np.zeros((1, sequence_length), dtype=bool)
    audio_mask[0, 10 : 10 + total] = True
    inputs = {
        "token_ids": np.ones((1, sequence_length), dtype="int32"),
        "padding_mask": np.ones((1, sequence_length), dtype=bool),
        "audio_mel": audio_mel,
        "audio_mel_mask": audio_mel_mask,
        "audio_indices": np.arange(10, 10 + total, dtype="int32")[np.newaxis],
        "audio_mask": audio_mask,
    }
    mutated = {**inputs, "audio_mel": audio_mel.copy()}
    mutated["audio_mel"][0, 0, valid_frames[0] :, :] += 5.0
    return inputs, mutated
