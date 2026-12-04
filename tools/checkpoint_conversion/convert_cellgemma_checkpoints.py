"""Convert CellGemma HuggingFace checkpoints to the KerasHub preset format.

Usage:
    python tools/checkpoint_conversion/convert_cellgemma_checkpoints.py \
        --preset cellgemma_e4b \
        --save_dtype bfloat16
"""

import gc
import json
import os
import sys
import time

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from absl import app  # noqa: E402
from absl import flags  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

import keras  # noqa: E402
import keras_hub  # noqa: E402
from keras import ops  # noqa: E402

keras.config.set_floatx("float32")
np.random.seed(123)
torch.manual_seed(123)

PRESET_MAP = {
    "cellgemma_e4b": "google/cellgemma-e4b",
}

ATOL = 1e-3
MAX_NEW_TOKENS = 64
GENE_TOKEN_START_ID = 262144

_CELLGEMMA_PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

_TAHOE_PERTURBATION = (
    "Drug name: Panobinostat\n"
    "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
    "Concentration: 0.5 uM"
)

FLAGS = flags.FLAGS
flags.DEFINE_string(
    "preset",
    None,
    f"Must be one of: {', '.join(PRESET_MAP.keys())}",
)
flags.DEFINE_enum(
    "save_dtype",
    "bfloat16",
    ["bfloat16", "float32"],
    "Dtype to save the converted preset in. Defaults to bfloat16.",
)
flags.DEFINE_boolean(
    "skip_generate",
    False,
    "Skip generation and reload-generation checks.",
)


def _load_hf_json(hf_repo_id, filename):
    path = hf_hub_download(hf_repo_id, filename)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _build_cellgemma_prompt(hf_repo_id, cell_idx=0, top_k=1000):
    """Build the model card's Tahoe Panobinostat prompt from HF repo data."""
    controls = _load_hf_json(hf_repo_id, "controls_sample.json")["tahoe"]
    mean_deltas = _load_hf_json(
        hf_repo_id, "decoders/tahoe/mean_delta_global.json"
    )
    genes = [g.upper() for g in controls["genes"]]
    ctrl = np.array(controls["cells"][cell_idx]["expression"], dtype=np.float32)
    mean_deltas_upper = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([mean_deltas_upper[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl + mean_vec)

    def _top_genes(vec):
        ranked = [genes[i] for i in np.argsort(vec)[::-1] if vec[i] > 0]
        return " ".join(ranked[:top_k])

    body = (
        f"{_CELLGEMMA_PREAMBLE}\n\n"
        f"{_TAHOE_PERTURBATION}\n\n"
        f"Source: {_top_genes(ctrl)}\n\n"
        f"Mean Global prediction: {_top_genes(baseline)}\n"
        "Target: "
    )
    return f"<|turn>user\n{body}<turn|>\n<|turn>model\n"


def _count_hf_params(hf_model):
    """Return (param_count, saved_buffer_count) for like-for-like comparison."""
    num_params = int(sum(p.numel() for p in hf_model.parameters()))
    state_keys = set(hf_model.state_dict().keys())
    num_buffers = int(
        sum(
            buf.numel()
            for name, buf in hf_model.named_buffers()
            if name in state_keys
        )
    )
    return num_params, num_buffers


def _compare_logits(kh_logits, hf_logits, atol=ATOL, chunk_size=256):
    """Compare full-sequence logits in chunks under a flat `atol` threshold."""
    max_abs = 0.0
    worst_pos = -1
    sum_abs = 0.0
    total = 0
    violations = 0
    argmax_agree = 0
    seq_len = hf_logits.shape[0]

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        kh_chunk = kh_logits[start:end].astype(np.float64)
        hf_chunk = hf_logits[start:end]
        diff = np.abs(kh_chunk - hf_chunk)
        chunk_max = float(diff.max())
        if chunk_max > max_abs:
            max_abs = chunk_max
            local_pos = int(np.unravel_index(diff.argmax(), diff.shape)[0])
            worst_pos = start + local_pos
        sum_abs += float(diff.sum())
        total += diff.size
        violations += int(np.sum(diff > atol))
        argmax_agree += int(np.sum(kh_chunk.argmax(-1) == hf_chunk.argmax(-1)))

    return {
        "positions": int(seq_len),
        "vocab_size": int(hf_logits.shape[1]),
        "max_abs_diff": max_abs,
        "worst_position": worst_pos,
        "mean_abs_diff": sum_abs / total,
        "num_violations": violations,
        "total_elements": total,
        "argmax_agree": argmax_agree / seq_len,
    }


def _top_k_tokens(logits_row, hf_tokenizer, k=5):
    z = logits_row.astype(np.float64)
    probs = np.exp(z - z.max())
    probs /= probs.sum()
    idx = np.argsort(-z)[:k]
    return [
        (
            int(i),
            hf_tokenizer.convert_ids_to_tokens(int(i)),
            round(float(probs[i]), 4),
        )
        for i in idx
    ]


def _strip_stop_tokens(token_ids, stop_token_ids):
    stop_set = set(stop_token_ids)
    return [tok for tok in token_ids if tok not in stop_set]


def _hf_generate(hf_model, hf_ids, eos_token_ids):
    with torch.no_grad():
        output_ids = hf_model.generate(
            input_ids=torch.tensor([hf_ids], dtype=torch.long),
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            eos_token_id=list(eos_token_ids),
        )
    return output_ids[0, len(hf_ids) :].tolist()


def _kh_generate(kh_model, prompt, prompt_len, stop_token_ids):
    kh_model.compile(sampler="greedy")
    with torch.no_grad():
        text = kh_model.generate(
            prompt,
            max_length=prompt_len + MAX_NEW_TOKENS,
            stop_token_ids=stop_token_ids,
        )
    tokenizer = kh_model.preprocessor.tokenizer
    full_ids = ops.convert_to_numpy(tokenizer(text)).tolist()
    prompt_token_count = len(ops.convert_to_numpy(tokenizer(prompt)).tolist())
    new_ids = [
        int(x)
        for x in full_ids[
            prompt_token_count : prompt_token_count + MAX_NEW_TOKENS
        ]
    ]
    new_text = text[len(prompt) :] if text.startswith(prompt) else text
    return new_text, new_ids


def _read_saved_dtype(save_path):
    config_path = os.path.join(save_path, "config.json")
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)
    dtype_entry = cfg.get("config", {}).get("dtype")
    if isinstance(dtype_entry, dict):
        return dtype_entry.get("config", {}).get("name")
    return dtype_entry


def _save_preset(
    hf_preset, save_path, save_dtype, kh_model=None, preprocessor=None
):
    """Save the converted preset in `save_dtype` and return file stats."""
    if save_dtype == "bfloat16":
        backbone_bf16 = keras_hub.models.Gemma4Backbone.from_preset(
            hf_preset, dtype="bfloat16"
        )
        kh_save = keras_hub.models.Gemma4CausalLM(
            backbone=backbone_bf16,
            preprocessor=preprocessor,
            sampler="greedy",
        )
        kh_save.save_to_preset(save_path)
        del kh_save, backbone_bf16
        gc.collect()
    else:
        kh_model.save_to_preset(save_path)

    file_count = 0
    total_bytes = 0
    for root, _, names in os.walk(save_path):
        for name in names:
            file_count += 1
            total_bytes += os.path.getsize(os.path.join(root, name))

    saved_dtype = _read_saved_dtype(save_path)
    return file_count, total_bytes, saved_dtype


def _print_summary(results):
    print("\n" + "=" * 80, flush=True)
    print(f"{'Step':20s} | {'Status':6s} | Detail", flush=True)
    print("-" * 80, flush=True)
    for name, status, detail in results:
        print(f"{name:20s} | {status:6s} | {detail}", flush=True)
    print("=" * 80, flush=True)
    return any(status == "FAIL" for _, status, _ in results)


def main(_):
    preset = FLAGS.preset
    if preset not in PRESET_MAP:
        raise ValueError(
            f"Invalid preset {preset!r}. Must be one of: "
            f"{', '.join(PRESET_MAP.keys())}"
        )

    hf_repo_id = PRESET_MAP[preset]
    hf_preset = f"hf://{hf_repo_id}"
    save_path = f"./{preset}"
    results = []

    def record(name, status, detail):
        results.append((name, status, detail))
        print(f"[{status}] {name}\n      {detail}", flush=True)

    print(
        f"backend={keras.backend.backend()} | preset={preset} -> {hf_repo_id} "
        f"| save_dtype={FLAGS.save_dtype}",
        flush=True,
    )

    # ── 1. Load HF and precompute all reference outputs ───────────────────────
    hf_model = None
    hf_tokenizer = None
    hf_logits = None
    hf_gen_ids = None
    hf_gen_text = None
    try:
        t0 = time.time()
        prompt = _build_cellgemma_prompt(hf_repo_id)
        hf_tokenizer = AutoTokenizer.from_pretrained(hf_repo_id)
        # Run the HF reference in float64: PyTorch CPU float32 logits were
        # observed to vary between processes by more than the 1e-3 tolerance.
        hf_model = AutoModelForCausalLM.from_pretrained(
            hf_repo_id,
            dtype=torch.float64,
            device_map="cpu",
        )
        hf_model.double()
        hf_model.eval()
        t_load = time.time() - t0

        hf_param_count, hf_buffer_count = _count_hf_params(hf_model)
        eos_id = int(hf_tokenizer.eos_token_id)
        turn_end_id = int(hf_tokenizer.convert_tokens_to_ids("<turn|>"))
        stop_token_ids = (eos_id, turn_end_id)
        hf_ids = hf_tokenizer.encode("<bos>" + prompt, add_special_tokens=False)

        t_fwd0 = time.time()
        with torch.no_grad():
            hf_out = hf_model(
                input_ids=torch.tensor([hf_ids], dtype=torch.long),
                use_cache=False,
            )
            hf_logits = hf_out.logits[0].detach().cpu().numpy()
            del hf_out
        t_fwd = time.time() - t_fwd0
        hf_top5 = _top_k_tokens(hf_logits[-1], hf_tokenizer)

        t_gen = 0.0
        if not FLAGS.skip_generate:
            t_gen0 = time.time()
            hf_gen_ids = _hf_generate(hf_model, hf_ids, stop_token_ids)
            hf_gen_text = hf_tokenizer.decode(
                _strip_stop_tokens(hf_gen_ids, stop_token_ids),
                skip_special_tokens=False,
            )
            t_gen = time.time() - t_gen0

        del hf_model
        hf_model = None
        gc.collect()
        record(
            "load_hf",
            "PASS",
            f"loaded in {t_load:.0f}s (hf_dtype=float64) | "
            f"{len(hf_ids):,} tokens | fwd {t_fwd:.0f}s | gen {t_gen:.0f}s",
        )
    except Exception as exc:
        if hf_model is not None:
            del hf_model
            gc.collect()
        record("load_hf", "FAIL", repr(exc)[:300])
        for step in (
            "load_keras_hub",
            "parameter_count",
            "token_ids",
            "logits",
            "generation",
            "save_preset",
            "reload_generation",
        ):
            record(step, "SKIP", "load_hf failed")
        _print_summary(results)
        sys.exit(1)

    # ── 2. Load / convert KerasHub model ──────────────────────────────────────
    kh_model = None
    try:
        t0 = time.time()
        kh_model = keras_hub.models.Gemma4CausalLM.from_preset(
            hf_preset, dtype="float32"
        )
        tok = kh_model.preprocessor.tokenizer
        record(
            "load_keras_hub",
            "PASS",
            f"converted in {time.time() - t0:.0f}s | "
            f"{type(kh_model).__name__} / {type(kh_model.backbone).__name__} | "
            f"vocab={tok.vocabulary_size():,} "
            f"vision={tok.has_vision_tokens} audio={tok.has_audio_tokens} "
            f"video={tok.has_video_tokens}",
        )
    except Exception as exc:
        del hf_logits
        gc.collect()
        record("load_keras_hub", "FAIL", repr(exc)[:300])
        for step in (
            "parameter_count",
            "token_ids",
            "logits",
            "generation",
            "save_preset",
            "reload_generation",
        ):
            record(step, "SKIP", "KerasHub model failed to load")
        _print_summary(results)
        sys.exit(1)

    # ── 3. Parameter count ────────────────────────────────────────────────────
    try:
        kh_params = int(kh_model.count_params())
        hf_total = hf_param_count + hf_buffer_count
        record(
            "parameter_count",
            "PASS" if kh_params == hf_total else "FAIL",
            f"HF params {hf_param_count:,} + saved buffers "
            f"{hf_buffer_count:,} = {hf_total:,} | KH {kh_params:,} | "
            f"diff {kh_params - hf_total}",
        )
    except Exception as exc:
        record("parameter_count", "FAIL", repr(exc)[:300])

    # ── 4. Token IDs (via public preprocessor.__call__) ───────────────────────
    kh_inputs = None
    try:
        kh_inputs, _, _ = kh_model.preprocessor(
            {"prompts": [prompt], "responses": [""]},
            sequence_length=len(hf_ids),
        )
        kh_ids = ops.convert_to_numpy(kh_inputs["token_ids"])[0].tolist()
        n_gene = sum(1 for tok_id in hf_ids if tok_id >= GENE_TOKEN_START_ID)
        identical = kh_ids == hf_ids
        first_diff = next(
            (i for i, (a, b) in enumerate(zip(kh_ids, hf_ids)) if a != b),
            None,
        )
        record(
            "token_ids",
            "PASS" if identical else "FAIL",
            f"{len(hf_ids):,} tokens ({n_gene:,} added gene tokens) | "
            f"identical: {identical} | first_diff: {first_diff}",
        )
    except Exception as exc:
        record("token_ids", "FAIL", repr(exc)[:300])

    # ── 5. Logits (flat 1e-3, no rtol, chunked) ───────────────────────────────
    kh_logits = None
    try:
        if kh_inputs is None:
            record("logits", "FAIL", "preprocessor inputs unavailable")
        else:
            t0 = time.time()
            with torch.no_grad():
                kh_logits = ops.convert_to_numpy(
                    kh_model(kh_inputs, training=False)
                )[0].astype(np.float32)
            t_kh = time.time() - t0
            stats = _compare_logits(kh_logits, hf_logits, atol=ATOL)
            kh_top5 = _top_k_tokens(kh_logits[-1], hf_tokenizer)
            print(
                "      next-token candidates after 'Target: '\n"
                f"        HF      : {hf_top5}\n"
                f"        KerasHub: {kh_top5}",
                flush=True,
            )
            record(
                "logits",
                "PASS" if stats["num_violations"] == 0 else "FAIL",
                f"KH float32 vs HF float64 | flat atol={ATOL:.0e} (no rtol) | "
                f"violations: {stats['num_violations']:,}/"
                f"{stats['total_elements']:,} | "
                f"max_abs={stats['max_abs_diff']:.6e} "
                f"(pos {stats['worst_position']}) | "
                f"mean_abs={stats['mean_abs_diff']:.6e} | "
                f"argmax_agree={100.0 * stats['argmax_agree']:.2f}% | "
                f"fwd {t_kh:.0f}s",
            )
    except Exception as exc:
        record("logits", "FAIL", repr(exc)[:300])
    finally:
        del hf_logits
        if kh_logits is not None:
            del kh_logits
        gc.collect()

    # ── 6. Greedy generation ──────────────────────────────────────────────────
    if FLAGS.skip_generate:
        record("generation", "SKIP", "--skip_generate")
    else:
        try:
            t0 = time.time()
            kh_new_text, kh_gen_ids = _kh_generate(
                kh_model, prompt, len(hf_ids), stop_token_ids
            )
            t_gen = time.time() - t0
            hf_clean = _strip_stop_tokens(hf_gen_ids, stop_token_ids)
            kh_clean = _strip_stop_tokens(kh_gen_ids, stop_token_ids)
            ids_match = hf_clean == kh_clean
            text_match = hf_gen_text.strip() == kh_new_text.strip()
            first_diff = next(
                (
                    i
                    for i, (a, b) in enumerate(zip(hf_clean, kh_clean))
                    if a != b
                ),
                None,
            )
            print(f"      HF generated text: {hf_gen_text!r}", flush=True)
            print(f"      KH generated text: {kh_new_text!r}", flush=True)
            record(
                "generation",
                "PASS" if (ids_match and text_match) else "FAIL",
                f"new_tokens HF={len(hf_clean)} KH={len(kh_clean)} | "
                f"ids_match={ids_match} | text_match={text_match} | "
                f"first_diff={first_diff} | {t_gen:.0f}s",
            )
        except Exception as exc:
            record("generation", "FAIL", repr(exc)[:300])

    # ── 7. Save preset ────────────────────────────────────────────────────────
    pre_save_failed = any(status == "FAIL" for _, status, _ in results)
    saved_ok = False
    if pre_save_failed:
        del kh_model
        gc.collect()
        record("save_preset", "SKIP", "earlier validator failed")
    else:
        try:
            t0 = time.time()
            if FLAGS.save_dtype == "bfloat16":
                preprocessor_ref = kh_model.preprocessor
                del kh_model
                gc.collect()
                file_count, total_bytes, saved_dtype = _save_preset(
                    hf_preset,
                    save_path,
                    FLAGS.save_dtype,
                    preprocessor=preprocessor_ref,
                )
            else:
                file_count, total_bytes, saved_dtype = _save_preset(
                    hf_preset,
                    save_path,
                    FLAGS.save_dtype,
                    kh_model=kh_model,
                )
                del kh_model
                gc.collect()
            saved_ok = saved_dtype == FLAGS.save_dtype
            record(
                "save_preset",
                "PASS" if saved_ok else "FAIL",
                f"Saved {FLAGS.save_dtype} preset to {save_path} "
                f"({file_count} files, {total_bytes / 1e9:.2f} GB, "
                f"{time.time() - t0:.0f}s, config.json dtype={saved_dtype})",
            )
        except Exception as exc:
            record("save_preset", "FAIL", repr(exc)[:300])

    # ── 8. Reload from disk and verify greedy generation ──────────────────────
    if FLAGS.skip_generate:
        record("reload_generation", "SKIP", "--skip_generate")
    elif not saved_ok:
        record("reload_generation", "SKIP", "save_preset did not pass")
    else:
        re_model = None
        try:
            t0 = time.time()
            re_model = keras_hub.models.Gemma4CausalLM.from_preset(
                save_path, dtype="float32"
            )
            t_reload = time.time() - t0
            t_gen0 = time.time()
            re_new_text, re_gen_ids = _kh_generate(
                re_model, prompt, len(hf_ids), stop_token_ids
            )
            t_gen = time.time() - t_gen0
            hf_clean = _strip_stop_tokens(hf_gen_ids, stop_token_ids)
            re_clean = _strip_stop_tokens(re_gen_ids, stop_token_ids)
            ids_match = hf_clean == re_clean
            text_match = hf_gen_text.strip() == re_new_text.strip()
            print(f"      Reloaded generated text: {re_new_text!r}", flush=True)
            record(
                "reload_generation",
                "PASS" if (ids_match and text_match) else "FAIL",
                f"reloaded in {t_reload:.0f}s | gen {t_gen:.0f}s | "
                f"new_tokens HF={len(hf_clean)} reloaded={len(re_clean)} | "
                f"ids_match={ids_match} | text_match={text_match}",
            )
        except Exception as exc:
            record("reload_generation", "FAIL", repr(exc)[:300])
        finally:
            if re_model is not None:
                del re_model
                gc.collect()

    has_failure = _print_summary(results)
    sys.exit(1 if has_failure else 0)


if __name__ == "__main__":
    flags.mark_flag_as_required("preset")
    app.run(main)
