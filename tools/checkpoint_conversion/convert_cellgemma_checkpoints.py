"""Convert CellGemma HuggingFace checkpoints to the KerasHub preset format.

Usage:
    python tools/checkpoint_conversion/convert_cellgemma_checkpoints.py \
        --preset cellgemma_e4b 
"""

import gc
import os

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
from keras_hub.src.utils.preset_utils import load_json

np.random.seed(123)
torch.manual_seed(123)

device = torch.device("cpu")
torch.set_default_device(device)

PRESET_MAP = {
    "cellgemma_e4b": "google/cellgemma-e4b",
}

MAX_NEW_TOKENS = 64

CELLGEMMA_PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

TAHOE_PERTURBATION = (
    "Drug name: Panobinostat\n"
    "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
    "Concentration: 0.5 uM"
)

FLAGS = flags.FLAGS
flags.DEFINE_string(
    "preset", None, f"Must be one of {','.join(PRESET_MAP.keys())}"
)
flags.DEFINE_string(
    "save_dtype",
    "bfloat16",
    "Dtype to save the model in. Defaults to bfloat16.",
)
flags.DEFINE_boolean(
    "skip_generate",
    False,
    "Skip the generation comparison step.",
)


def _build_prompt(hf_preset, cell_idx=0, top_k=1000):
    """Build the model card's Tahoe Panobinostat prompt from the HF repo."""
    controls = load_json(hf_preset, "controls_sample.json")["tahoe"]
    mean_deltas = load_json(hf_preset, "decoders/tahoe/mean_delta_global.json")
    genes = [g.upper() for g in controls["genes"]]
    ctrl = np.array(controls["cells"][cell_idx]["expression"], dtype=np.float32)
    mean_deltas = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl + mean_vec)

    def _top_genes(vec):
        ranked = [genes[i] for i in np.argsort(vec)[::-1] if vec[i] > 0]
        return " ".join(ranked[:top_k])

    body = (
        f"{CELLGEMMA_PREAMBLE}\n\n"
        f"{TAHOE_PERTURBATION}\n\n"
        f"Source: {_top_genes(ctrl)}\n\n"
        f"Mean Global prediction: {_top_genes(baseline)}\n"
        "Target: "
    )
    return f"<|turn>user\n{body}<turn|>\n<|turn>model\n"


def _count_hf_params(hf_model):
    """Count HF parameters plus saved buffers, which KerasHub stores as
    variables."""
    num_params = sum(p.numel() for p in hf_model.parameters())
    state_keys = set(hf_model.state_dict().keys())
    num_buffers = sum(
        buf.numel()
        for name, buf in hf_model.named_buffers()
        if name in state_keys
    )
    return int(num_params + num_buffers)


def _truncate_at_stop(token_ids, stop_token_ids):
    """Drop the first stop token and everything after it."""
    for i, token_id in enumerate(token_ids):
        if token_id in stop_token_ids:
            return token_ids[:i]
    return token_ids


def _precompute_hf_outputs(hf_preset, prompt):
    """Run the HF reference once and return everything later steps need."""
    hf_tokenizer = AutoTokenizer.from_pretrained(hf_preset)
    # float64 on CPU: float32 PyTorch CPU logits vary between processes by
    # more than the 1e-3 tolerance.
    hf_model = AutoModelForCausalLM.from_pretrained(
        hf_preset, dtype=torch.float64, device_map="cpu"
    )
    hf_model.eval()

    stop_token_ids = (
        hf_tokenizer.eos_token_id,
        hf_tokenizer.convert_tokens_to_ids("<turn|>"),
    )
    hf_token_ids = hf_tokenizer.encode(
        "<bos>" + prompt, add_special_tokens=False
    )
    input_ids = torch.tensor([hf_token_ids], dtype=torch.long)

    with torch.no_grad():
        hf_logits = hf_model(input_ids=input_ids, use_cache=False).logits
    # Keep the float64 reference as float32: a full float64 copy is ~9 GB for
    # the ~4K-token prompt, and the cast error (~1e-6 for soft-capped logits)
    # is far below the 1e-3 tolerance.
    hf_logits = hf_logits[0].to(torch.float32).cpu().numpy()

    hf_generated_text = None
    if not FLAGS.skip_generate:
        with torch.no_grad():
            output_ids = hf_model.generate(
                input_ids=input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                eos_token_id=list(stop_token_ids),
            )
        new_ids = output_ids[0, len(hf_token_ids) :].tolist()
        hf_generated_text = hf_tokenizer.decode(
            _truncate_at_stop(new_ids, stop_token_ids),
            skip_special_tokens=False,
        )

    hf_params = _count_hf_params(hf_model)
    del hf_model
    gc.collect()
    return {
        "token_ids": hf_token_ids,
        "logits": hf_logits,
        "generated_text": hf_generated_text,
        "params": hf_params,
        "stop_token_ids": stop_token_ids,
    }


def _test_param_count(kh_model, hf_params):
    kh_params = kh_model.count_params()
    np.testing.assert_equal(kh_params, hf_params)
    print(f"✓ Parameter counts match ({kh_params:,}).")


def _test_token_ids(preprocessor, prompt, hf_token_ids):
    kh_inputs = preprocessor.generate_preprocess(
        {"prompts": [prompt]}, sequence_length=len(hf_token_ids)
    )
    kh_token_ids = ops.convert_to_numpy(kh_inputs["token_ids"])[0]
    np.testing.assert_array_equal(kh_token_ids, hf_token_ids)
    print(f"✓ Token IDs match ({len(hf_token_ids):,} tokens).")
    return kh_inputs


def _test_numerics(backbone, kh_inputs, hf_logits, chunk_size=256):
    """Assert logits match HF within atol=1e-3, a chunk of positions at a time.

    Full logits are `seq_len x 282240` (~4.7 GB in float32), so they are
    projected and compared per chunk to keep only one chunk in memory.
    """
    with torch.no_grad():
        # `generate_preprocess` returns only `token_ids` and `padding_mask`
        # for text-only models; use sequential positions like HF does.
        seq_len = kh_inputs["token_ids"].shape[-1]
        hidden = backbone(
            {
                "token_ids": kh_inputs["token_ids"],
                "padding_mask": kh_inputs["padding_mask"],
                "position_ids": ops.arange(seq_len, dtype="int32")[None, :],
            }
        )
        max_diff = 0.0
        sum_diff = 0.0
        first_failure = None
        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            kh_chunk = ops.convert_to_numpy(
                backbone.token_embedding(hidden[:, start:end], reverse=True)
            )[0].astype(np.float32)
            hf_chunk = hf_logits[start:end]
            abs_diff = np.abs(kh_chunk - hf_chunk)
            # `np.maximum` propagates NaN, so NaN logits show up as `nan`.
            max_diff = float(np.maximum(max_diff, abs_diff.max()))
            sum_diff += float(abs_diff.sum(dtype=np.float64))
            # Same criterion as `assert_allclose(..., atol=1e-3)`; NaN fails.
            if first_failure is None and not np.allclose(
                kh_chunk, hf_chunk, rtol=1e-7, atol=1e-3
            ):
                first_failure = (start, end, kh_chunk, hf_chunk)
            del kh_chunk, abs_diff
    mean_diff = sum_diff / hf_logits.size
    print(
        f"  Logits max abs diff {max_diff:.2e}, mean abs diff {mean_diff:.2e}"
    )
    if first_failure is not None:
        start, end, kh_chunk, hf_chunk = first_failure
        np.testing.assert_allclose(
            kh_chunk,
            hf_chunk,
            atol=1e-3,
            err_msg=f"Logits mismatch at positions {start}:{end}.",
        )
    print("✓ Logits within atol=1e-3.")


def _test_generate(kh_model, prompt, num_prompt_tokens, hf_data):
    kh_model.compile(sampler="greedy")
    kh_text = kh_model.generate(
        prompt,
        max_length=num_prompt_tokens + MAX_NEW_TOKENS,
        stop_token_ids=hf_data["stop_token_ids"],
        strip_prompt=True,
    )
    kh_text = kh_text.removesuffix("<turn|>").removesuffix("<eos>")
    print(f"  HF output: {hf_data['generated_text']!r}")
    print(f"  KH output: {kh_text!r}")
    np.testing.assert_equal(kh_text, hf_data["generated_text"])
    print("✓ Greedy generation matches.")


def _save_preset(keras_hub_preset, preset, preprocessor, save_dtype):
    """Re-convert the checkpoint in `save_dtype` and save it to `./{preset}`.

    Callers must drop their float32 model first so that only one copy of the
    weights is in memory.
    """
    preset_save_path = f"./{preset}"
    backbone = keras_hub.models.Gemma4Backbone.from_preset(
        keras_hub_preset, dtype=save_dtype
    )
    kh_model = keras_hub.models.Gemma4CausalLM(
        backbone=backbone, preprocessor=preprocessor, sampler="greedy"
    )
    kh_model.save_to_preset(preset_save_path)
    print(f"-> Saved {save_dtype} preset to {preset_save_path}")
    return preset_save_path


def main(_):
    preset = FLAGS.preset
    if preset not in PRESET_MAP:
        raise ValueError(
            f"Invalid preset {preset!r}. Must be one of "
            f"{', '.join(PRESET_MAP.keys())}"
        )
    hf_preset = PRESET_MAP[preset]
    keras_hub_preset = f"hf://{hf_preset}"

    prompt = _build_prompt(keras_hub_preset)
    print(f"-> Running HF reference for {hf_preset} ...")
    hf_data = _precompute_hf_outputs(hf_preset, prompt)

    print("-> Converting KerasHub model ...")
    kh_model = keras_hub.models.Gemma4CausalLM.from_preset(
        keras_hub_preset, dtype="float32"
    )

    _test_param_count(kh_model, hf_data["params"])
    kh_inputs = _test_token_ids(
        kh_model.preprocessor, prompt, hf_data["token_ids"]
    )
    _test_numerics(kh_model.backbone, kh_inputs, hf_data["logits"])
    del kh_inputs
    hf_data["logits"] = None
    gc.collect()

    num_prompt_tokens = len(hf_data["token_ids"])
    if not FLAGS.skip_generate:
        _test_generate(kh_model, prompt, num_prompt_tokens, hf_data)

    preprocessor = kh_model.preprocessor
    del kh_model
    gc.collect()
    save_path = _save_preset(
        keras_hub_preset, preset, preprocessor, FLAGS.save_dtype
    )
    gc.collect()

    if not FLAGS.skip_generate:
        print("-> Reloading saved preset ...")
        reloaded = keras_hub.models.Gemma4CausalLM.from_preset(
            save_path, dtype="float32"
        )
        _test_generate(reloaded, prompt, num_prompt_tokens, hf_data)


if __name__ == "__main__":
    flags.mark_flag_as_required("preset")
    app.run(main)
