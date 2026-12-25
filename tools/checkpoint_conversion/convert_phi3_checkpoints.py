"""Convert Phi-3 checkpoints from Hugging Face to KerasHub format.

Usage:
```shell
python tools/checkpoint_conversion/convert_phi3_checkpoints.py \
    --preset phi3_mini_4k_instruct_en
```
"""

import gc
import os
import random

os.environ["KERAS_BACKEND"] = "torch"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch
from absl import app
from absl import flags
from keras import ops
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer

import keras_hub

random.seed(123)
np.random.seed(123)
torch.manual_seed(123)

PRESET_MAP = {
    "phi3_mini_4k_instruct_en": "microsoft/Phi-3-mini-4k-instruct",
    "phi3_mini_128k_instruct_en": "microsoft/Phi-3-mini-128k-instruct",
}

TEXT_PROMPT = "What is Keras?"

FLAGS = flags.FLAGS
flags.DEFINE_string(
    "preset", None, f"Must be one of {','.join(PRESET_MAP.keys())}"
)
flags.DEFINE_bool(
    "skip_generation",
    False,
    "If True, skip text generation and only run logit validation.",
)


def _count_keras_params(backbone):
    unique = {id(w): w for w in backbone.weights}.values()
    return sum(int(np.prod(w.shape)) for w in unique)


def precompute_hf_outputs(hf_model, hf_tokenizer):
    hf_ids = hf_tokenizer(TEXT_PROMPT, return_tensors="np")["input_ids"]
    hf_ids = hf_ids.astype(np.int32)

    with torch.no_grad():
        hf_out = hf_model(
            input_ids=torch.tensor(hf_ids, dtype=torch.long),
        )
    results = {
        "token_ids": hf_ids,
        "logits": hf_out.logits.detach().cpu().float().numpy(),
    }

    if not FLAGS.skip_generation:
        with torch.no_grad():
            hf_gen = hf_model.generate(
                input_ids=torch.tensor(hf_ids, dtype=torch.long),
                max_new_tokens=16,
                do_sample=False,
            )
        results["generated"] = hf_tokenizer.decode(
            hf_gen[0], skip_special_tokens=True
        )
    return results


def test_parameter_count(keras_backbone, hf_param_count):
    print("\n" + "=" * 50)
    print("PARAMETER COUNT COMPARISON")
    print("=" * 50)

    keras_params = _count_keras_params(keras_backbone)
    print(f"  KerasHub params: {keras_params:,}")
    print(f"  HF params:       {hf_param_count:,}")
    assert keras_params == hf_param_count, (
        f"Parameter count mismatch: KerasHub={keras_params:,}, "
        f"HF={hf_param_count:,}"
    )
    print("  ✓ Parameter counts match!")


def validate_text_output(keras_model, hf_results, label=""):
    print("\n" + "=" * 50)
    print(f"TEXT VALIDATION{label}")
    print("=" * 50)

    token_ids = ops.convert_to_tensor(hf_results["token_ids"])
    padding_mask = ops.ones_like(token_ids)
    keras_hidden = keras_model.backbone(
        {"token_ids": token_ids, "padding_mask": padding_mask}
    )
    keras_logits = keras_model.backbone.token_embedding(
        keras_hidden, reverse=True
    )
    keras_logits = ops.convert_to_numpy(keras_logits).astype(np.float32)

    hf_logits = hf_results["logits"]
    abs_diff = np.abs(keras_logits - hf_logits)
    print(f"  Logit mean absolute diff: {abs_diff.mean():.6f}")
    print(f"  Logit max absolute diff:  {abs_diff.max():.6f}")
    np.testing.assert_allclose(keras_logits, hf_logits, atol=1e-3)
    print("  ✓ Logits match within atol=1e-3.")

    if not FLAGS.skip_generation:
        print("\n  Generating text...")
        keras_output = keras_model.generate(TEXT_PROMPT, max_length=64)
        if isinstance(keras_output, list):
            keras_output = keras_output[0]
        print(f"  KerasHub: {keras_output}")
        print(f"  HF:       {hf_results.get('generated', 'N/A')}")
        print("  ✓ Text generation completed.")


def save_preset(keras_model, preset_name):
    print(f"\n-> Saving KerasHub preset to ./{preset_name}...")
    keras_model.save_to_preset(f"./{preset_name}")
    print(f"  ✓ Preset saved to ./{preset_name}")


def main(_):
    preset = FLAGS.preset
    if preset not in PRESET_MAP:
        raise ValueError(
            f"Invalid preset '{preset}'. Must be one of "
            f"{', '.join(PRESET_MAP.keys())}"
        )
    hf_preset = PRESET_MAP[preset]

    print("-> Loading HF model...")
    hf_model = AutoModelForCausalLM.from_pretrained(
        hf_preset,
        torch_dtype=torch.float32,
    )
    hf_model.eval()
    hf_tokenizer = AutoTokenizer.from_pretrained(hf_preset)
    hf_params = sum(p.numel() for p in hf_model.parameters())
    print(f"   HF model loaded: {hf_params:,} params")

    print("\n-> Precomputing HF outputs...")
    hf_results = precompute_hf_outputs(hf_model, hf_tokenizer)
    hf_results["hf_param_count"] = hf_params

    print("\n-> Releasing HF model to free memory...")
    del hf_model
    del hf_tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n-> Loading KerasHub model from HF preset...")
    keras_model = keras_hub.models.Phi3CausalLM.from_preset(
        f"hf://{hf_preset}", dtype="float32"
    )
    print("   KerasHub model loaded!")

    test_parameter_count(keras_model.backbone, hf_results["hf_param_count"])
    validate_text_output(keras_model, hf_results, label=" (hf:// preset)")

    save_preset(keras_model, preset)

    print("\n-> Loading saved KerasHub preset...")
    saved_model = keras_hub.models.Phi3CausalLM.from_preset(
        f"./{preset}", dtype="float32"
    )
    print("   Saved preset loaded!")

    test_parameter_count(saved_model.backbone, hf_results["hf_param_count"])
    validate_text_output(saved_model, hf_results, label=" (saved preset)")

    print("\n=== Done! ===")


if __name__ == "__main__":
    flags.mark_flag_as_required("preset")
    app.run(main)
