"""Convert MiT (SegFormer encoder) checkpoints from Hugging Face to KerasHub.

The weight conversion is shared with `MiTBackbone.from_preset("hf://...")`
(see `keras_hub/src/utils/transformers/convert_mit.py`). This script:

1. Loads the reference `SegformerForSemanticSegmentation` checkpoint with
   `transformers` and re-saves it as safetensors, so that repositories that
   only publish PyTorch `.bin` weights can be converted too.
2. Converts the encoder with the KerasHub converter.
3. Validates the conversion against `transformers` in float32: parameter
   counts and all four pyramid outputs.
4. Saves the backbone as a KerasHub preset in `./<preset>`, reloads it to
   check that it is complete, and optionally uploads it.

Run it from an environment where this checkout is installed in editable mode
(`pip install -e .`). Python puts the script's own directory on `sys.path`,
not the repository root, so otherwise `import keras_hub` picks up another
installed KerasHub that may not have the MiT converter yet.

Usage:
    python tools/checkpoint_conversion/convert_mit_checkpoints.py \
        --preset mit_b0_ade20k_512

    # Also check that the weights match the published KerasHub preset.
    python tools/checkpoint_conversion/convert_mit_checkpoints.py \
        --preset mit_b0_ade20k_512 --compare_with_published_preset

    # Upload the converted preset.
    python tools/checkpoint_conversion/convert_mit_checkpoints.py \
        --preset mit_b0_ade20k_512 \
        --upload_uri kaggle://keras/mit/keras/mit_b0_ade20k_512
"""

import os
import tempfile

os.environ["KERAS_BACKEND"] = "torch"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import keras
import numpy as np
import torch
from absl import app
from absl import flags
from transformers import SegformerForSemanticSegmentation

import keras_hub

PRESET_MAP = {
    "mit_b0_ade20k_512": "nvidia/segformer-b0-finetuned-ade-512-512",
    "mit_b1_ade20k_512": "nvidia/segformer-b1-finetuned-ade-512-512",
    "mit_b2_ade20k_512": "nvidia/segformer-b2-finetuned-ade-512-512",
    "mit_b3_ade20k_512": "nvidia/segformer-b3-finetuned-ade-512-512",
    "mit_b4_ade20k_512": "nvidia/segformer-b4-finetuned-ade-512-512",
    "mit_b5_ade20k_640": "nvidia/segformer-b5-finetuned-ade-640-640",
    "mit_b0_cityscapes_1024": (
        "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
    ),
    "mit_b1_cityscapes_1024": (
        "nvidia/segformer-b1-finetuned-cityscapes-1024-1024"
    ),
    "mit_b2_cityscapes_1024": (
        "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
    ),
    "mit_b3_cityscapes_1024": (
        "nvidia/segformer-b3-finetuned-cityscapes-1024-1024"
    ),
    "mit_b4_cityscapes_1024": (
        "nvidia/segformer-b4-finetuned-cityscapes-1024-1024"
    ),
    "mit_b5_cityscapes_1024": (
        "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
    ),
}

FLAGS = flags.FLAGS
flags.DEFINE_string(
    "preset", None, f"Must be one of {', '.join(PRESET_MAP.keys())}"
)
flags.DEFINE_float(
    "atol",
    1e-2,
    "Max mean absolute difference accepted for each pyramid output. "
    "`MiTBackbone` uses the tanh approximation of GELU while SegFormer uses "
    "the exact GELU, which accounts for mean differences of ~1e-4 to 1e-3. "
    "Weight mapping errors give differences of order one.",
)
flags.DEFINE_bool(
    "compare_with_published_preset",
    False,
    "Also check that the converted weights match the published KerasHub "
    "preset with the same name (downloads it from Kaggle).",
)
flags.DEFINE_string(
    "upload_uri",
    None,
    'Optional URI to upload the preset to, e.g. "kaggle://keras/mit/keras/'
    'mit_b0_ade20k_512"',
)


def load_hf_model(hf_preset, save_dir):
    """Load the reference model and re-save it as safetensors."""
    print(f"-> Loading {hf_preset} with transformers...")
    hf_model = SegformerForSemanticSegmentation.from_pretrained(
        hf_preset, torch_dtype=torch.float32
    ).eval()
    hf_model.save_pretrained(save_dir)
    return hf_model


def check_parameter_count(keras_backbone, hf_model):
    keras_params = keras_backbone.count_params()
    hf_params = sum(
        p.numel()
        for name, p in hf_model.named_parameters()
        if name.startswith("segformer.")
    )
    print(f"   KerasHub params:   {keras_params:,}")
    print(f"   HF encoder params: {hf_params:,}")
    if keras_params != hf_params:
        raise AssertionError(
            f"Parameter count difference: {hf_params - keras_params:,}"
        )
    print("   ✓ Parameter counts match.")


def check_outputs(keras_backbone, hf_model, atol):
    image_size = keras_backbone.image_shape[0]
    rng = np.random.default_rng(0)
    # Normalized-image-like inputs.
    images = rng.normal(size=(2, image_size, image_size, 3)).astype("float32")
    with torch.no_grad():
        hf_outputs = hf_model.segformer(
            torch.tensor(images).permute(0, 3, 1, 2),
            output_hidden_states=True,
        )
    for i, hf_hidden in enumerate(hf_outputs.hidden_states):
        hf_hidden = hf_hidden.permute(0, 2, 3, 1).numpy()
        level = keras.Model(
            keras_backbone.input, keras_backbone.pyramid_outputs[f"P{i + 1}"]
        )
        keras_hidden = keras.ops.convert_to_numpy(level(images))
        if keras_hidden.shape != hf_hidden.shape:
            raise AssertionError(
                f"P{i + 1} shape {keras_hidden.shape} != {hf_hidden.shape}"
            )
        abs_diff = np.abs(keras_hidden - hf_hidden)
        print(
            f"   P{i + 1} {keras_hidden.shape}: mean |diff| "
            f"{abs_diff.mean():.2e}, max |diff| {abs_diff.max():.2e}, "
            f"HF std {hf_hidden.std():.2e}"
        )
        if abs_diff.mean() > atol:
            raise AssertionError(
                f"P{i + 1} mean absolute difference {abs_diff.mean():.2e} "
                f"exceeds atol={atol}."
            )
    print(f"   ✓ All pyramid outputs match (mean |diff| <= {atol}).")
    return images


def check_against_published_preset(keras_backbone, preset):
    published = keras_hub.models.MiTBackbone.from_preset(preset)
    published_weights = published.get_weights()
    converted_weights = keras_backbone.get_weights()
    if len(published_weights) != len(converted_weights):
        raise AssertionError(
            f"Number of weights differs: {len(published_weights)} published "
            f"vs {len(converted_weights)} converted."
        )
    max_diff = max(
        float(np.abs(a - b).max())
        for a, b in zip(published_weights, converted_weights)
    )
    print(f"   Max weight difference vs published preset: {max_diff:.2e}")
    if max_diff > 0.0:
        raise AssertionError("Converted weights differ from published preset.")
    print("   ✓ Weights match the published preset exactly.")


def main(_):
    preset = FLAGS.preset
    if preset not in PRESET_MAP:
        raise ValueError(
            f"Invalid preset '{preset}'. Must be one of "
            f"{', '.join(PRESET_MAP.keys())}"
        )
    hf_preset = PRESET_MAP[preset]

    with tempfile.TemporaryDirectory() as hf_dir:
        hf_model = load_hf_model(hf_preset, hf_dir)
        print("\n-> Converting with MiTBackbone.from_preset()...")
        keras_backbone = keras_hub.models.MiTBackbone.from_preset(hf_dir)

    print("\n-> Validating against transformers (float32)...")
    check_parameter_count(keras_backbone, hf_model)
    images = check_outputs(keras_backbone, hf_model, FLAGS.atol)
    if FLAGS.compare_with_published_preset:
        print("\n-> Comparing with the published preset...")
        check_against_published_preset(keras_backbone, preset)

    print(f"\n-> Saving the preset to ./{preset}...")
    keras_backbone.save_to_preset(f"./{preset}")
    reloaded = keras_hub.models.MiTBackbone.from_preset(f"./{preset}")
    np.testing.assert_array_equal(
        keras.ops.convert_to_numpy(reloaded(images)),
        keras.ops.convert_to_numpy(keras_backbone(images)),
    )
    print("   ✓ Saved preset reloads with identical outputs.")

    if FLAGS.upload_uri:
        keras_hub.upload_preset(uri=FLAGS.upload_uri, preset=f"./{preset}")
        print(f"   ✓ Preset uploaded to {FLAGS.upload_uri}")

    print("\n=== Done! ===")


if __name__ == "__main__":
    flags.mark_flag_as_required("preset")
    app.run(main)
