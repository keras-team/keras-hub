"""Qwen3-VL model preset configurations."""

backbone_presets = {
    "qwen3_vl_2b_instruct": {
        "metadata": {
            "description": (
                "2 billion parameter Qwen3-VL vision-language model. "
                "Instruction-tuned for image and video understanding, "
                "with a 28-layer decoder and a 24-layer vision encoder."
            ),
            "params": 2127532032,
            "path": "qwen3_vl",
        },
        "kaggle_handle": "kaggle://keras/qwen3-vl/keras/qwen3_vl_2b_instruct/1",
    },
    "qwen3_vl_2b_thinking": {
        "metadata": {
            "description": (
                "2 billion parameter Qwen3-VL vision-language model. "
                "Thinking variant that reasons step by step before "
                "answering, for image and video understanding."
            ),
            "params": 2127532032,
            "path": "qwen3_vl",
        },
        "kaggle_handle": "kaggle://keras/qwen3-vl/keras/qwen3_vl_2b_thinking/1",
    },
    "qwen3_vl_4b_instruct": {
        "metadata": {
            "description": (
                "4 billion parameter Qwen3-VL vision-language model. "
                "Instruction-tuned for image and video understanding, "
                "with a 36-layer decoder and a 24-layer vision encoder."
            ),
            "params": 4437815808,
            "path": "qwen3_vl",
        },
        "kaggle_handle": "kaggle://keras/qwen3-vl/keras/qwen3_vl_4b_instruct/1",
    },
    "qwen3_vl_4b_thinking": {
        "metadata": {
            "description": (
                "4 billion parameter Qwen3-VL vision-language model. "
                "Thinking variant that reasons step by step before "
                "answering, for image and video understanding."
            ),
            "params": 4437815808,
            "path": "qwen3_vl",
        },
        "kaggle_handle": "kaggle://keras/qwen3-vl/keras/qwen3_vl_4b_thinking/1",
    },
    "qwen3_vl_8b_instruct": {
        "metadata": {
            "description": (
                "8 billion parameter Qwen3-VL vision-language model. "
                "Instruction-tuned for image and video understanding, "
                "with a 36-layer decoder and a 27-layer vision encoder."
            ),
            "params": 8767123696,
            "path": "qwen3_vl",
        },
        "kaggle_handle": "kaggle://keras/qwen3-vl/keras/qwen3_vl_8b_instruct/1",
    },
    "qwen3_vl_8b_thinking": {
        "metadata": {
            "description": (
                "8 billion parameter Qwen3-VL vision-language model. "
                "Thinking variant that reasons step by step before "
                "answering, for image and video understanding."
            ),
            "params": 8767123696,
            "path": "qwen3_vl",
        },
        "kaggle_handle": "kaggle://keras/qwen3-vl/keras/qwen3_vl_8b_thinking/1",
    },
    "qwen3_vl_32b_instruct": {
        "metadata": {
            "description": (
                "32 billion parameter Qwen3-VL vision-language model. "
                "Instruction-tuned for image and video understanding, "
                "with a 64-layer decoder and a 27-layer vision encoder."
            ),
            "params": 33357390064,
            "path": "qwen3_vl",
        },
        "kaggle_handle": "kaggle://keras/qwen3-vl/keras/qwen3_vl_32b_instruct/1",
    },
    "qwen3_vl_32b_thinking": {
        "metadata": {
            "description": (
                "32 billion parameter Qwen3-VL vision-language model. "
                "Thinking variant that reasons step by step before "
                "answering, for image and video understanding."
            ),
            "params": 33357390064,
            "path": "qwen3_vl",
        },
        "kaggle_handle": "kaggle://keras/qwen3-vl/keras/qwen3_vl_32b_thinking/1",
    },
}
