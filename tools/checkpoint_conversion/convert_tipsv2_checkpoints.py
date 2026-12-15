"""Convert TIPSv2 checkpoints.

python tools/checkpoint_conversion/convert_tipsv2_checkpoints.py \
    --preset tipsv2_b14
python tools/checkpoint_conversion/convert_tipsv2_checkpoints.py \
    --preset tipsv2_l14
python tools/checkpoint_conversion/convert_tipsv2_checkpoints.py \
    --preset tipsv2_so400m14
python tools/checkpoint_conversion/convert_tipsv2_checkpoints.py \
    --preset tipsv2_g14
"""

import gc
import os
from io import BytesIO

os.environ["KERAS_BACKEND"] = "torch"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import requests
import torch
from absl import app
from absl import flags
from keras import ops
from PIL import Image
from transformers import AutoModel

import keras_hub

FLAGS = flags.FLAGS

PRESET_MAP = {
    "tipsv2_b14": "google/tipsv2-b14",
    "tipsv2_l14": "google/tipsv2-l14",
    "tipsv2_so400m14": "google/tipsv2-so400m14",
    "tipsv2_g14": "google/tipsv2-g14",
}

TEXT_PROMPT = "a photo of a cat"
E2E_TEXT_PROMPTS = [
    "A Photo Of A Cat",
    "café naïve résumé 東京",
    " ".join(["long"] * 80),
    "",
]
SAMPLE_IMAGE_URL = (
    "https://storage.googleapis.com/keras-cv/models/paligemma/cow_beach_1.png"
)

flags.DEFINE_string(
    "preset",
    None,
    f"Must be one of {','.join(PRESET_MAP.keys())}",
    required=True,
)
flags.DEFINE_string(
    "upload_uri",
    None,
    'Could be "kaggle://kerashub/tipsv2/keras/{preset}"',
    required=False,
)


# ---------------------------------------------------------------
# 1. Precompute HF outputs (before freeing HF model)
# ---------------------------------------------------------------
def precompute_hf_outputs(
    hf_model,
    shared_img_np,
    shared_token_ids,
    shared_padding_mask,
    raw_images,
    raw_prompts,
):
    """Precompute HF outputs for shared-tensor and end-to-end parity.

    Runs all HF forward passes, returning results as numpy arrays so the
    HF model can be deleted to free memory before loading KerasHub.
    """
    results = {}

    # --- Shared-tensor vision encoder ---
    img_torch = torch.from_numpy(shared_img_np.transpose(0, 3, 1, 2))
    with torch.no_grad():
        hf_out = hf_model.encode_image(img_torch)
    results["vision_input"] = shared_img_np
    results["vision_cls"] = hf_out.cls_token.cpu().numpy()
    results["vision_reg"] = hf_out.register_tokens.cpu().numpy()
    results["vision_patch"] = hf_out.patch_tokens.cpu().numpy()

    # --- Shared-tensor text encoder ---
    # HF convention: paddings=1 means padding, 0 means valid.
    hf_paddings = 1 - shared_padding_mask
    with torch.no_grad():
        hf_text = hf_model.encode_text(
            torch.from_numpy(shared_token_ids.astype("int64")),
            padding_mask=torch.from_numpy(hf_paddings.astype("int32")),
        )
    results["text_token_ids"] = shared_token_ids
    results["text_padding_mask"] = shared_padding_mask
    results["text_embedding"] = hf_text.cpu().numpy()

    # --- End-to-end vision (HF PIL bilinear resize + /255.0) ---
    img_size = int(hf_model.config.img_size)
    e2e_vision = {}
    for name, pil_img in raw_images.items():
        resized = (
            np.asarray(
                pil_img.resize((img_size, img_size), Image.BILINEAR),
                dtype=np.float32,
            )
            / 255.0
        )
        with torch.no_grad():
            out = hf_model.encode_image(
                torch.from_numpy(resized.transpose(2, 0, 1)[None])
            )
        e2e_vision[name] = {
            "raw": np.asarray(pil_img, dtype=np.uint8),
            "cls": out.cls_token.cpu().numpy(),
            "patch": out.patch_tokens.cpu().numpy(),
        }
    results["e2e_vision"] = e2e_vision

    # --- End-to-end text (HF raw-string auto-tokenization) ---
    with torch.no_grad():
        e2e_text = hf_model.encode_text(raw_prompts).cpu().numpy()
    results["e2e_text"] = {
        "prompts": list(raw_prompts),
        "embeddings": e2e_text,
    }
    return results


# ---------------------------------------------------------------
# 2. Validate numerical parity
# ---------------------------------------------------------------
def validate_output(keras_backbone, hf_results, keras_preprocessor=None):
    """Compare KerasHub and HF outputs; raise SystemExit on mismatch."""
    print("\n" + "=" * 50)
    print("NUMERICAL PARITY VALIDATION")
    print("=" * 50)
    failures = []

    # --- Section 1: Shared-tensor backbone parity (atol=1e-4) ---
    print("\n--- Shared-tensor backbone parity (atol=1e-4) ---")
    img_np = hf_results["vision_input"]
    keras_out = keras_backbone.vision_encoder({"images": img_np})

    for name, hf_key, keras_key in [
        ("cls_token", "vision_cls", "cls_token"),
        ("register_tokens", "vision_reg", "register_tokens"),
        ("patch_tokens", "vision_patch", "patch_tokens"),
    ]:
        hf_val = hf_results[hf_key]
        keras_val = ops.convert_to_numpy(keras_out[keras_key])
        mean_diff = float(np.mean(np.abs(hf_val - keras_val)))
        max_diff = float(np.max(np.abs(hf_val - keras_val)))
        print(f"\n  Vision {name} (shape={keras_val.shape}):")
        print(f"    HF output:       {hf_val.flatten()[:5]}")
        print(f"    KerasHub output: {keras_val.flatten()[:5]}")
        print(f"    mean_diff={mean_diff:.2e}, max_diff={max_diff:.2e}")
        if np.allclose(hf_val, keras_val, atol=1e-4, rtol=1e-7):
            print("    ✓ Matches within atol=1e-4.")
        else:
            print("    ✗ Mismatch exceeds atol=1e-4.")
            failures.append(f"shared vision {name} (max_diff={max_diff:.2e})")

    keras_text = ops.convert_to_numpy(
        keras_backbone.text_encoder(
            {
                "token_ids": hf_results["text_token_ids"].astype("int32"),
                "padding_mask": hf_results["text_padding_mask"],
            }
        )
    )
    hf_text = hf_results["text_embedding"]
    mean_diff = float(np.mean(np.abs(hf_text - keras_text)))
    max_diff = float(np.max(np.abs(hf_text - keras_text)))
    print(f"\n  Text embedding (shape={keras_text.shape}):")
    print(f"    HF output:       {hf_text.flatten()[:5]}")
    print(f"    KerasHub output: {keras_text.flatten()[:5]}")
    print(f"    mean_diff={mean_diff:.2e}, max_diff={max_diff:.2e}")
    if np.allclose(hf_text, keras_text, atol=1e-4, rtol=1e-7):
        print("    ✓ Matches within atol=1e-4.")
    else:
        print("    ✗ Mismatch exceeds atol=1e-4.")
        failures.append(f"shared text (max_diff={max_diff:.2e})")

    # --- Section 2: End-to-end parity via TIPSv2Preprocessor ---
    if keras_preprocessor is not None and "e2e_text" in hf_results:
        print("\n--- End-to-end text parity via TIPSv2Preprocessor ---")
        prompts = hf_results["e2e_text"]["prompts"]
        hf_e2e_text = hf_results["e2e_text"]["embeddings"]
        pre_text = keras_preprocessor({"prompts": prompts})
        k_e2e_text = ops.convert_to_numpy(keras_backbone.text_encoder(pre_text))
        for idx, prompt in enumerate(prompts):
            h_row = hf_e2e_text[idx]
            k_row = k_e2e_text[idx]
            mean_diff = float(np.mean(np.abs(h_row - k_row)))
            max_diff = float(np.max(np.abs(h_row - k_row)))
            label = repr(prompt[:32])
            print(
                f"  Prompt {idx} ({label}): "
                f"mean_diff={mean_diff:.2e}, max_diff={max_diff:.2e}"
            )
            if not np.allclose(h_row, k_row, atol=1e-4, rtol=1e-7):
                failures.append(f"e2e text[{idx}] (max_diff={max_diff:.2e})")

    if keras_preprocessor is not None and "e2e_vision" in hf_results:
        print("\n--- End-to-end vision parity via TIPSv2Preprocessor ---")
        for name, entry in hf_results["e2e_vision"].items():
            raw = entry["raw"][None].astype("float32")
            pre_img = keras_preprocessor({"images": raw})
            k_out = keras_backbone.vision_encoder(pre_img)
            k_cls = ops.convert_to_numpy(k_out["cls_token"])
            k_patch = ops.convert_to_numpy(k_out["patch_tokens"])
            cls_mean = float(np.mean(np.abs(entry["cls"] - k_cls)))
            cls_max = float(np.max(np.abs(entry["cls"] - k_cls)))
            patch_mean = float(np.mean(np.abs(entry["patch"] - k_patch)))
            patch_max = float(np.max(np.abs(entry["patch"] - k_patch)))
            print(
                f"  Image '{name}' {entry['raw'].shape}: "
                f"CLS mean={cls_mean:.2e} max={cls_max:.2e} | "
                f"patch mean={patch_mean:.2e} max={patch_max:.2e}"
            )
            if cls_max >= 5e-2 or patch_mean >= 5e-2:
                failures.append(
                    f"e2e vision '{name}' "
                    f"(cls_max={cls_max:.2e}, patch_mean={patch_mean:.2e})"
                )

    if failures:
        raise SystemExit(
            f"\n❌ Parity validation failed: {', '.join(failures)}"
        )
    print("\n✅ Numerical parity validated.")


# ---------------------------------------------------------------
# 3. Save preset
# ---------------------------------------------------------------
def save_preset(keras_model, tokenizer, image_converter, preset_name):
    """Save the converted model as a KerasHub preset."""
    print(f"\n-> Saving KerasHub preset to ./{preset_name}...")
    keras_model.save_to_preset(f"./{preset_name}")
    tokenizer.save_to_preset(f"./{preset_name}")
    image_converter.save_to_preset(f"./{preset_name}")
    print(f"  ✓ Preset saved to ./{preset_name}")


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
def main(_):
    preset = FLAGS.preset
    if preset not in PRESET_MAP:
        raise ValueError(
            f"Invalid preset '{preset}'. Must be one of "
            f"{', '.join(PRESET_MAP.keys())}"
        )

    hf_preset = PRESET_MAP[preset]

    # --- Phase 1: Build TIPSv2Preprocessor from HF preset ---
    print("-> Loading TIPSv2Preprocessor from HF preset...")
    preprocessor = keras_hub.models.TIPSv2Preprocessor.from_preset(
        f"hf://{hf_preset}"
    )
    print(
        f"   Tokenizer vocab size: {preprocessor.tokenizer.vocabulary_size()}"
    )
    print(f"   Image size: {preprocessor.image_converter.image_size}")

    # Download raw sample image and build a non-square raw image.
    print("   Downloading sample image...")
    response = requests.get(SAMPLE_IMAGE_URL)
    cow_pil = Image.open(BytesIO(response.content)).convert("RGB")
    non_square_arr = (
        np.linspace(0, 255, 320 * 480 * 3, dtype=np.float32)
        .reshape(320, 480, 3)
        .astype(np.uint8)
    )
    raw_images = {
        "cow_beach_1": cow_pil,
        "non_square_320x480": Image.fromarray(non_square_arr),
    }

    # Build shared-tensor inputs through TIPSv2Preprocessor.
    shared_pre = preprocessor(
        {
            "images": np.asarray(cow_pil, dtype=np.float32)[None],
            "prompts": [TEXT_PROMPT],
        }
    )
    shared_img_np = ops.convert_to_numpy(shared_pre["images"]).astype("float32")
    shared_token_ids = ops.convert_to_numpy(shared_pre["token_ids"]).astype(
        "int32"
    )
    shared_padding_mask = ops.convert_to_numpy(
        shared_pre["padding_mask"]
    ).astype("int32")

    # --- Phase 2: Load HF model and precompute all outputs ---
    print("\n-> Loading HF reference model...")
    hf_model = AutoModel.from_pretrained(hf_preset, trust_remote_code=True)
    hf_model.eval()
    hf_params = sum(p.numel() for p in hf_model.parameters())
    print(f"   HF model loaded: {hf_params:,} params")

    print("\n-> Precomputing all HF outputs...")
    hf_results = precompute_hf_outputs(
        hf_model,
        shared_img_np,
        shared_token_ids,
        shared_padding_mask,
        raw_images,
        E2E_TEXT_PROMPTS,
    )
    print("   HF outputs precomputed!")

    # --- Phase 3: Free HF model to reclaim memory ---
    print("\n-> Releasing HF model to free memory...")
    del hf_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("   HF model released.")

    # --- Phase 4: Load KerasHub model via from_preset ---
    print("\n-> Loading KerasHub model from HF preset...")
    keras_model = keras_hub.models.TIPSv2Backbone.from_preset(
        f"hf://{hf_preset}", dtype="float32"
    )
    keras_params = keras_model.count_params()
    print(f"   KerasHub model loaded: {keras_params:,} params")

    # --- Phase 5: Validate against precomputed HF outputs ---
    validate_output(keras_model, hf_results, keras_preprocessor=preprocessor)

    # --- Phase 6: Save preset ---
    save_preset(
        keras_model,
        preprocessor.tokenizer,
        preprocessor.image_converter,
        preset,
    )

    # --- Phase 7: Upload if requested ---
    upload_uri = FLAGS.upload_uri
    if upload_uri:
        keras_hub.upload_preset(uri=upload_uri, preset=f"./{preset}")
        print(f"🏁 Preset uploaded to {upload_uri}")

    print("\n=== Done! ===")


if __name__ == "__main__":
    flags.mark_flag_as_required("preset")
    app.run(main)
