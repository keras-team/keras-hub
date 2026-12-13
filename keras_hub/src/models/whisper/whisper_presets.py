# Metadata for loading pretrained model weights.
backbone_presets = {
    "whisper_tiny_en": {
        "metadata": {
            "description": (
                "4-layer Whisper model. Trained on 438,000 hours of labelled "
                "English speech data."
            ),
            "params": 37760256,
            "path": "whisper",
        },
        "kaggle_handle": "kaggle://keras/whisper/keras/whisper_tiny_en/5",
    },
    "whisper_base_en": {
        "metadata": {
            "description": (
                "6-layer Whisper model. Trained on 438,000 hours of labelled "
                "English speech data."
            ),
            "params": 72593408,
            "path": "whisper",
        },
        "kaggle_handle": "kaggle://keras/whisper/keras/whisper_base_en/5",
    },
    "whisper_small_en": {
        "metadata": {
            "description": (
                "12-layer Whisper model. Trained on 438,000 hours of labelled "
                "English speech data."
            ),
            "params": 241734144,
            "path": "whisper",
        },
        "kaggle_handle": "kaggle://keras/whisper/keras/whisper_small_en/5",
    },
    "whisper_medium_en": {
        "metadata": {
            "description": (
                "24-layer Whisper model. Trained on 438,000 hours of labelled "
                "English speech data."
            ),
            "params": 763856896,
            "path": "whisper",
        },
        "kaggle_handle": "kaggle://keras/whisper/keras/whisper_medium_en/5",
    },
    "whisper_tiny_multi": {
        "metadata": {
            "description": (
                "4-layer Whisper model. Trained on 680,000 hours of labelled "
                "multilingual speech data."
            ),
            "params": 37760640,
            "path": "whisper",
        },
        "kaggle_handle": "kaggle://keras/whisper/keras/whisper_tiny_multi/5",
    },
    "whisper_base_multi": {
        "metadata": {
            "description": (
                "6-layer Whisper model. Trained on 680,000 hours of labelled "
                "multilingual speech data."
            ),
            "params": 72593920,
            "path": "whisper",
        },
        "kaggle_handle": "kaggle://keras/whisper/keras/whisper_base_multi/5",
    },
    "whisper_small_multi": {
        "metadata": {
            "description": (
                "12-layer Whisper model. Trained on 680,000 hours of labelled "
                "multilingual speech data."
            ),
            "params": 241734912,
            "path": "whisper",
        },
        "kaggle_handle": "kaggle://keras/whisper/keras/whisper_small_multi/5",
    },
    "whisper_medium_multi": {
        "metadata": {
            "description": (
                "24-layer Whisper model. Trained on 680,000 hours of labelled "
                "multilingual speech data."
            ),
            "params": 763857920,
            "path": "whisper",
        },
        "kaggle_handle": "kaggle://keras/whisper/keras/whisper_medium_multi/5",
    },
    "whisper_large_multi": {
        "metadata": {
            "description": (
                "32-layer Whisper model. Trained on 680,000 hours of labelled "
                "multilingual speech data."
            ),
            "params": 1543304960,
            "path": "whisper",
        },
        "kaggle_handle": "kaggle://keras/whisper/keras/whisper_large_multi/5",
    },
    "whisper_large_multi_v2": {
        "metadata": {
            "description": (
                "32-layer Whisper model. Trained for 2.5 epochs on 680,000  "
                "hours of labelled multilingual speech data. An improved "
                "of `whisper_large_multi`."
            ),
            "params": 1543304960,
            "path": "whisper",
        },
        "kaggle_handle": "kaggle://keras/whisper/keras/whisper_large_multi_v2/5",
    },
    "whisper_large_multi_v3": {
        "metadata": {
            "description": (
                "32-layer Whisper model. Trained on 1 million hours of weakly "
                "labelled and 4 million hours of pseudo-labelled multilingual "
                "speech data. An improved version of `whisper_large_multi_v2`."
            ),
            "params": 1543490560,
            "path": "whisper",
        },
        "kaggle_handle": "kaggle://keras/whisper/keras/whisper_large_multi_v3/1",
    },
    "whisper_large_multi_v3_turbo": {
        "metadata": {
            "description": (
                "Whisper large-v3 with the decoder pruned from 32 layers to 4 "
                "and fine-tuned. A smaller version of `whisper_large_multi_v3`."
            ),
            "params": 808878080,
            "path": "whisper",
        },
        "kaggle_handle": "kaggle://keras/whisper/keras/whisper_large_multi_v3_turbo/1",
    },
}
