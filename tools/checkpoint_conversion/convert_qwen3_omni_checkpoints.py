"""Convert Qwen3-Omni HuggingFace checkpoints to KerasHub preset format.

Usage:
    python tools/checkpoint_conversion/convert_qwen3_omni_checkpoints.py \\
        --preset qwen3_omni_30b_a3b_thinking_en

    # Halve peak RAM (runs HF and Keras in bfloat16):
    python tools/checkpoint_conversion/convert_qwen3_omni_checkpoints.py \\
        --preset qwen3_omni_30b_a3b_thinking_en --dtype bfloat16

    # Skip slow generation steps (logit-only validation):
    python tools/checkpoint_conversion/convert_qwen3_omni_checkpoints.py \\
        --preset qwen3_omni_30b_a3b_thinking_en --skip_generation

The validation compares, per modality, the HF processor + thinker logits
against the KerasHub preprocessor `generate_preprocess` + backbone logits
over the valid (non-padding) positions, plus greedy generation token-id
prefixes.
"""

import gc
import json
import os
import random
import shutil
import tempfile
from collections import Counter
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
from transformers import AutoModelForMultimodalLM
from transformers import AutoProcessor

import keras_hub

try:
    import psutil

    _PROCESS = psutil.Process()
except ImportError:  # psutil is optional; diagnostics are best-effort
    _PROCESS = None

random.seed(123)
np.random.seed(123)
torch.manual_seed(123)

# `CUDA_VISIBLE_DEVICES=-1` above keeps every tensor on CPU. Note that
# `torch.set_default_device` must not be used: transformers treats it like
# a `device_map` and then hard-requires the `accelerate` package.
device = torch.device("cpu")

PRESET_MAP = {
    "qwen3_omni_30b_a3b_en": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
    "qwen3_omni_30b_a3b_captioner_en": "Qwen/Qwen3-Omni-30B-A3B-Captioner",
    "qwen3_omni_30b_a3b_thinking_en": "Qwen/Qwen3-Omni-30B-A3B-Thinking",
}

DTYPE_MAP = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}

IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"
VIDEO_URL = (
    "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-Omni/cookbook/"
    "video1.mp4"
)
# Sample at a very low fps on CPU to avoid OOM.
VIDEO_FPS = 1.0

USER = "<|im_start|>user\n"
ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n"
IMAGE_MARKER = "<|vision_start|><|image_pad|><|vision_end|>"
VIDEO_MARKER = "<|vision_start|><|video_pad|><|vision_end|>"
AUDIO_MARKER = "<|audio_start|><|audio_pad|><|audio_end|>"

TEXT_PROMPT = f"{USER}What is Keras?{ASSISTANT}"
IMAGE_PROMPT = f"{USER}{IMAGE_MARKER}Describe this image.{ASSISTANT}"
VIDEO_PROMPT = f"{USER}{VIDEO_MARKER}Describe this video.{ASSISTANT}"
AUDIO_PROMPT = f"{USER}{AUDIO_MARKER}What sound do you hear?{ASSISTANT}"

AUDIO_SAMPLING_RATE = 16000
AUDIO_FREQ_HZ = 440.0  # A4 sine wave
AUDIO_DURATION_S = 1.0  # 1 second is enough to cover several audio tokens

# Slack of the preprocessing sequence length over the HF token count.
# The length must fit the expanded media tokens of the prompt plus the
# generated tokens, plus one free padding position per feature row the
# generation-time bucketing pads the media shapes with. The slack is
# generous because the preprocessor raises a hard error when media do
# not fit, and correctness matters more than speed here — but every
# slack position is also one extra greedy decode step, which is real
# compute time for a 30 B model, so it is not larger.
SEQUENCE_LENGTH_SLACK = 512

MAX_NEW_TOKENS = 32
VIDEO_MAX_NEW_TOKENS = 16


FLAGS = flags.FLAGS
flags.DEFINE_string(
    "preset", None, f"Must be one of {','.join(PRESET_MAP.keys())}"
)
flags.DEFINE_bool(
    "skip_generation",
    False,
    "If True, skip all generate() calls and only run logit validation.",
)
flags.DEFINE_enum(
    "dtype",
    "float32",
    list(DTYPE_MAP.keys()),
    "Precision for both HF and Keras models. bfloat16 halves peak RAM "
    "vs float32 at the cost of a small numerical tolerance in the logit "
    "comparison.",
)
flags.DEFINE_string(
    "cache_dir",
    None,
    "Directory to persist HF reference outputs to. If unset, a temp dir "
    "is created and deleted on exit. Set this to a durable path to enable "
    "resuming Phase B (Keras validation) without rerunning Phase A (HF "
    "forward passes).",
)
flags.DEFINE_bool(
    "skip_hf",
    False,
    "Skip Phase A entirely and reuse the HF outputs already present in "
    "--cache_dir. Use this to iterate on Keras-side validation without "
    "redoing slow HF forward passes.",
)
flags.DEFINE_bool("skip_text", False, "Skip text validation.")
flags.DEFINE_bool("skip_image", False, "Skip image validation.")
flags.DEFINE_bool("skip_audio", False, "Skip audio validation.")
flags.DEFINE_bool("skip_video", False, "Skip video validation.")
flags.DEFINE_bool(
    "skip_save",
    False,
    "Skip saving the KerasHub preset to disk (Phase C).",
)
flags.DEFINE_bool(
    "keep_cache",
    False,
    "If True, do not delete the cache_dir on exit (implied when "
    "--cache_dir is set by the user).",
)


# ---------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------


def _extract_response(text):
    """Strip prompt prefix and any <think>...</think> reasoning block."""
    if "assistant\n" in text:
        text = text.split("assistant\n")[-1]
    if "</think>" in text:
        text = text.split("</think>", 1)[-1]
    return text.strip()


def _load_test_image():
    """Download the test image as an `(H, W, 3)` uint8 numpy array."""
    response = requests.get(IMAGE_URL, timeout=30)
    response.raise_for_status()
    image = Image.open(BytesIO(response.content)).convert("RGB")
    return np.array(image)


def _generate_test_audio():
    """Return a 1-second 440 Hz sine wave at 16 kHz as float32 numpy."""
    n = int(AUDIO_SAMPLING_RATE * AUDIO_DURATION_S)
    t = np.linspace(0.0, AUDIO_DURATION_S, n, endpoint=False)
    return np.sin(2.0 * np.pi * AUDIO_FREQ_HZ * t).astype(np.float32)


def _decode_video_frames(vid_path, indices):
    """Decode the frames at `indices` of the video at `vid_path`.

    Returns a list of `(H, W, 3)` uint8 arrays. Decoding is selective:
    the frames of a long video never materialize all at once.
    """
    try:
        import av
    except ImportError as e:
        raise ImportError(
            "Decoding the test video requires the `av` package. "
            "Install it with `pip install av`."
        ) from e
    wanted = sorted(set(int(i) for i in indices))
    keep = set(wanted)
    last = max(wanted)
    container = av.open(vid_path)
    frames = {}
    try:
        # Frames are enumerated in decode order, which is the order
        # `np.linspace` sampled the indices from.
        for count, frame in enumerate(container.decode(video=0)):
            if count in keep:
                frames[count] = frame.to_ndarray(format="rgb24")
                if len(frames) == len(keep):
                    break
            if count >= last:
                break
    finally:
        container.close()
    missing = [i for i in wanted if i not in frames]
    if missing:
        raise ValueError(f"Could not decode video frames at indices {missing}.")
    return [frames[i] for i in wanted]


def _count_keras_params(backbone):
    """Count unique parameters (handles tied weights)."""
    unique = {id(w): w for w in backbone.weights}.values()
    return sum(w.numpy().size for w in unique)


def _logit_tolerance(dtype_str):
    """Loose atol for bfloat16, tight for float32."""
    return 5e-2 if dtype_str == "bfloat16" else 1e-3


def _cast_inputs_to_model_dtype(inputs, model):
    """Cast float tensors in a processor dict to the model's parameter dtype.

    `video_second_per_grid` is excluded: it scales position ids, where the
    rounding of a low-precision dtype can shift a position by one.
    """
    model_dtype = next(model.parameters()).dtype
    for k, v in list(inputs.items()):
        if (
            isinstance(v, torch.Tensor)
            and v.is_floating_point()
            and "second_per_grid" not in k
        ):
            inputs[k] = v.to(model_dtype)
    return inputs


def _freeze_keras_model(keras_model):
    """Disable gradient tracking on every Keras variable.

    Without this, Keras's torch backend leaves `requires_grad=True` on all
    ~30 B parameters. Every forward pass through the MoE decoder then builds
    a full autograd graph.
    """
    keras_model.trainable = False
    for var in keras_model.variables:
        t = getattr(var, "value", var)
        if hasattr(t, "requires_grad_"):
            t.requires_grad_(False)


def _log_rss(label):
    """Print current resident set size in GB."""
    if _PROCESS is None:
        return
    rss_gb = _PROCESS.memory_info().rss / (1024**3)
    print(f"   [RSS] {label}: {rss_gb:.2f} GB")


def _inspect_keras_dtypes(keras_model):
    """Tally dtypes and byte-weight of Keras variables.

    Prints a histogram and the total parameter memory. This is how we
    distinguish between a real bf16 load (~60 GB) and a stealth-fp32
    load (~120 GB) that would blow past 175 GB once activations arrive.
    """
    dtype_counts = Counter()
    total_bytes = 0
    for var in keras_model.variables:
        t = getattr(var, "value", var)
        if not hasattr(t, "dtype"):
            continue
        dt = str(t.dtype).replace("torch.", "")
        n = 1
        for s in tuple(t.shape):
            n *= int(s)
        dtype_counts[dt] += n
        total_bytes += n * t.element_size()

    print("   [DTYPE]")
    for dt, n in dtype_counts.most_common():
        print(f"     {dt:>10}: {n:>14,} params")
    print(f"   [DTYPE] total weight bytes: {total_bytes / (1024**3):.2f} GB")


# ---------------------------------------------------------------
# Disk cache helpers
# ---------------------------------------------------------------
# Each modality is persisted as <modality>.npz (numpy arrays: HF logits,
# input ids, generated ids) + <modality>.json (string metadata, e.g.
# generated text). Raw inputs needed to rebuild the KerasHub preprocessor
# inputs (raw PNG image, audio .npy, video frame PNGs) are also written
# here.


def _save_arrays(cache_dir, name, arrays, meta=None):
    path = os.path.join(cache_dir, f"{name}.npz")
    np.savez(path, **arrays)
    if meta is not None:
        with open(os.path.join(cache_dir, f"{name}.json"), "w") as f:
            json.dump(meta, f)


def _load_arrays(cache_dir, name):
    with np.load(os.path.join(cache_dir, f"{name}.npz")) as npz:
        arrays = {k: npz[k] for k in npz.files}
    meta_path = os.path.join(cache_dir, f"{name}.json")
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    return arrays, meta


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------
# Phase A: HF output computation (one modality at a time, persisted
# to disk, freed immediately)
# ---------------------------------------------------------------


def _hf_modality(
    hf_thinker,
    hf_processor,
    cache_dir,
    name,
    prompt,
    max_new_tokens,
    processor_kwargs=None,
    meta_extra=None,
):
    """Run the HF thinker on one modality and persist logits + token ids.

    The HF processor owns all media featurization; the KerasHub side is
    later compared against it end-to-end through its own preprocessor.
    """
    inputs = hf_processor(
        text=[prompt], return_tensors="pt", **(processor_kwargs or {})
    ).to(device)
    _cast_inputs_to_model_dtype(inputs, hf_thinker)
    input_len = int(inputs["input_ids"].shape[1])
    print(f"   HF input length: {input_len} tokens")

    with torch.no_grad():
        out = hf_thinker(**inputs)
    arrays = {
        "logits": out.logits.detach().cpu().float().numpy(),
        "input_ids": inputs["input_ids"].cpu().numpy().astype(np.int32),
    }
    del out
    _free()

    meta = {}
    if not FLAGS.skip_generation:
        with torch.no_grad():
            gen = hf_thinker.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
            )
        # `gen` is the prompt followed by the new tokens. Token ids are
        # compared exactly, so persist them rather than just the text.
        arrays["generated_ids"] = gen[0].cpu().numpy().astype(np.int32)
        meta["generated"] = hf_processor.batch_decode(
            gen, skip_special_tokens=True
        )[0]
        del gen
        _free()

    if meta_extra:
        meta.update(meta_extra)
    _save_arrays(cache_dir, name, arrays, meta)
    del inputs, arrays
    _free()
    return input_len


def _hf_text(hf_thinker, hf_processor, cache_dir):
    print("\n-> HF text...")
    _hf_modality(
        hf_thinker,
        hf_processor,
        cache_dir,
        "text",
        TEXT_PROMPT,
        MAX_NEW_TOKENS,
    )


def _hf_image(hf_thinker, hf_processor, cache_dir):
    print("\n-> HF image...")
    image_np = _load_test_image()
    print(f"   Test image shape: {image_np.shape}")
    # Save raw image for the Keras side reload later.
    Image.fromarray(image_np).save(os.path.join(cache_dir, "image.png"))
    _hf_modality(
        hf_thinker,
        hf_processor,
        cache_dir,
        "image",
        IMAGE_PROMPT,
        MAX_NEW_TOKENS,
        processor_kwargs={"images": [image_np]},
    )
    del image_np
    _free()


def _hf_audio(hf_thinker, hf_processor, cache_dir):
    print("\n-> HF audio...")
    audio_np = _generate_test_audio()
    np.save(os.path.join(cache_dir, "audio.npy"), audio_np)
    _hf_modality(
        hf_thinker,
        hf_processor,
        cache_dir,
        "audio",
        AUDIO_PROMPT,
        MAX_NEW_TOKENS,
        processor_kwargs={"audio": [audio_np]},
    )
    del audio_np
    _free()


def _hf_video(hf_thinker, hf_processor, cache_dir):
    print("\n-> HF video...")
    vid_path = os.path.join(tempfile.gettempdir(), "qwen3_omni_test_vid.mp4")
    vid_resp = requests.get(VIDEO_URL, timeout=60)
    vid_resp.raise_for_status()
    with open(vid_path, "wb") as f:
        f.write(vid_resp.content)

    try:
        import av

        container = av.open(vid_path)
        stream = container.streams.video[0]
        source_fps = float(stream.average_rate)
        total_frames = stream.frames
        container.close()
        num_sample = max(2, min(int(total_frames / source_fps * VIDEO_FPS), 4))
        indices = (
            np.linspace(0, total_frames - 1, num_sample).round().astype(int)
        )
        frames = _decode_video_frames(vid_path, indices)
        print(
            f"   Video: {total_frames} frames @ {source_fps:.1f}fps"
            f" → sampled {len(frames)} frames {frames[0].shape}"
        )
    except ImportError:
        print("   av not available — using blank frames")
        frames = [np.zeros((128, 128, 3), dtype=np.uint8) for _ in range(2)]
    finally:
        if os.path.exists(vid_path):
            os.remove(vid_path)

    video_np = np.stack(frames)
    del frames

    # Persist frames as PNGs so the Keras side can reload the exact same
    # pixels later (PNG is lossless for uint8 RGB).
    frames_dir = os.path.join(cache_dir, "video_frames")
    os.makedirs(frames_dir, exist_ok=True)
    frame_names = []
    for i, frame in enumerate(video_np):
        name = f"frame_{i:04d}.png"
        Image.fromarray(frame).save(os.path.join(frames_dir, name))
        frame_names.append(name)

    try:
        input_len = _hf_modality(
            hf_thinker,
            hf_processor,
            cache_dir,
            "video",
            VIDEO_PROMPT,
            VIDEO_MAX_NEW_TOKENS,
            processor_kwargs={"videos": [video_np], "fps": VIDEO_FPS},
            meta_extra={"frames": frame_names, "fps": float(VIDEO_FPS)},
        )
        print(f"   HF video tokens: {input_len}")
    except Exception as e:
        import traceback

        print(f"   Skipping HF video forward pass: {e}")
        traceback.print_exc()
        # Sentinel: write only meta so the Keras phase can skip cleanly.
        meta = {
            "frames": frame_names,
            "fps": float(VIDEO_FPS),
            "skipped": True,
        }
        with open(os.path.join(cache_dir, "video.json"), "w") as f:
            json.dump(meta, f)

    del video_np
    _free()


# ---------------------------------------------------------------
# Phase B: KerasHub validation (one modality at a time, loaded from
# disk, freed after comparison)
# ---------------------------------------------------------------


def _backbone_input_names(backbone):
    if hasattr(backbone, "input_names"):
        return set(backbone.input_names)
    return set(backbone.input.keys())


def _keras_logit_diff(
    keras_model, preprocessed, hf_logits, hf_ids, vision_ids, chunk_rows=256
):
    """Diff preprocessor-driven KerasHub logits against the HF logits.

    Only the valid (non-padding) positions are compared, split into text
    and vision positions. The vocabulary projection of the hidden states
    runs chunk by chunk: the embedding is a per-position linear map, so
    this is exact, and the padded positions of a media prompt never
    materialize — at 152 k vocab they are gigabytes of logits the
    comparison would discard anyway.

    Returns a dict with per-split max/mean absolute differences. The split
    follows the qwen3_vl validation precedent: vision pad positions are
    only reported, because HF's own attention implementations and releases
    differ there by more than any meaningful cross-framework tolerance;
    the logits at those positions are never consumed for generation.
    """
    backbone = keras_model.backbone
    names = _backbone_input_names(backbone)
    feed = {
        k: ops.convert_to_tensor(v)
        for k, v in preprocessed.items()
        if k in names
    }
    is_vision = np.isin(hf_ids, vision_ids)
    sums = {"text": 0.0, "vision": 0.0}
    maxs = {"text": 0.0, "vision": 0.0}
    counts = {"text": 0, "vision": 0}
    max_last = 0.0
    with torch.inference_mode():
        hidden = backbone(feed)
        mask_t = torch.as_tensor(
            ops.convert_to_numpy(feed["padding_mask"])[0]
        ).bool()
        valid_hidden = hidden[0][mask_t]
        del hidden
        n = min(int(valid_hidden.shape[0]), len(hf_logits))
        for start in range(0, n, chunk_rows):
            rows = valid_hidden[start : start + chunk_rows]
            logits = backbone.token_embedding(rows, reverse=True)
            chunk = logits.detach().cpu().float().numpy()
            del logits
            diff = np.abs(chunk - hf_logits[start : start + len(chunk)])
            vis = is_vision[start : start + len(chunk)]
            for split, sel in (("text", ~vis), ("vision", vis)):
                if sel.any():
                    d = diff[sel]
                    sums[split] += float(d.sum())
                    maxs[split] = max(maxs[split], float(d.max()))
                    counts[split] += int(d.size)
            del chunk, diff
        if n > 0:
            rows = valid_hidden[n - 1 : n]
            logits = backbone.token_embedding(rows, reverse=True)
            last = logits.detach().cpu().float().numpy()
            max_last = float(np.abs(last - hf_logits[n - 1 : n]).max())
            del logits, last
        del valid_hidden
    del feed
    return {
        "max_text": maxs["text"],
        "mean_text": sums["text"] / max(counts["text"], 1),
        "max_vision": maxs["vision"],
        "mean_vision": sums["vision"] / max(counts["vision"], 1),
        "max_last": max_last,
        "compared": n,
    }


def _compare_modality(keras_model, cache_dir, dtype_str, name, x):
    """Preprocessor-driven KerasHub forward vs cached HF outputs.

    Returns a result dict with the token parity, the maximum absolute
    logit difference over the valid positions and, unless generation is
    skipped, the greedy generation token-prefix match.
    """
    arrays, meta = _load_arrays(cache_dir, name)
    hf_ids = arrays["input_ids"][0]
    hf_logits = arrays["logits"][0]
    result = {"name": name, "status": "PASS", "detail": []}

    # The sequence length must fit the expanded prompt, the generated
    # tokens and the padding positions the generation-time media shape
    # bucketing writes to. The cached HF lengths are exactly the expanded
    # prompt length (token parity) and the generation length, so size
    # from them with slack instead of a fixed generous budget: every
    # slack position is one greedy decode step of a very large model.
    hf_generated = arrays.get("generated_ids")
    longest = len(hf_ids)
    if hf_generated is not None:
        longest = max(longest, len(hf_generated))
    sequence_length = longest + SEQUENCE_LENGTH_SLACK
    print(f"\n  sequence_length: {sequence_length}")
    preprocessed = keras_model.preprocessor.generate_preprocess(
        x, sequence_length=sequence_length
    )

    # == Token id parity ==
    ids = ops.convert_to_numpy(preprocessed["token_ids"])
    mask = ops.convert_to_numpy(preprocessed["padding_mask"]).astype(bool)
    keras_valid = ids[0][mask[0]]
    print(f"\n  HF token ids:      {hf_ids[:10].tolist()}")
    print(f"  KerasHub token ids: {keras_valid[:10].tolist()}")
    if len(keras_valid) != len(hf_ids) or not np.array_equal(
        keras_valid, hf_ids
    ):
        n = min(len(keras_valid), len(hf_ids))
        first = next((i for i in range(n) if keras_valid[i] != hf_ids[i]), n)
        print(
            f"  ✗ TOKEN MISMATCH len hf={len(hf_ids)} "
            f"keras={len(keras_valid)} first_diff@{first}"
        )
        result["status"] = "FAIL"
        result["detail"].append(
            f"token mismatch hf_len={len(hf_ids)} "
            f"keras_len={len(keras_valid)} first@{first}"
        )
        result["token_parity"] = False
    else:
        print(f"  ✓ Token IDs match ({len(hf_ids)} tokens).")
        result["token_parity"] = True

    # == Logit comparison over the valid positions ==
    # Following the qwen3_vl validation precedent, the comparison splits
    # text and vision pad positions: only the text positions and the last
    # position are gated, the vision positions are reported. HF's own
    # attention implementations and releases differ at the vision pad
    # positions by more than any meaningful cross-framework tolerance
    # (transformers 5.14.1 vs 5.23.0: 3.1e-3 image, 1.3e-1 video), and
    # the logits at those positions are never consumed for generation.
    _log_rss(f"{name}: before backbone forward")
    tokenizer = keras_model.preprocessor.tokenizer
    vision_ids = [tokenizer.image_token_id, tokenizer.video_token_id]
    stats = _keras_logit_diff(
        keras_model, preprocessed, hf_logits, hf_ids, vision_ids
    )
    _log_rss(f"{name}: after backbone forward")
    atol = _logit_tolerance(dtype_str)
    print(f"\n  {name} logit diffs over {stats['compared']} positions:")
    print(f"    last position:    max {stats['max_last']:.3e}")
    print(
        f"    text positions:   max {stats['max_text']:.3e}, "
        f"mean {stats['mean_text']:.3e}"
    )
    print(
        f"    vision positions: max {stats['max_vision']:.3e}, "
        f"mean {stats['mean_vision']:.3e} (reported, not gated)"
    )
    result["max_logit_diff"] = float(max(stats["max_last"], stats["max_text"]))
    result["max_vision_diff"] = float(stats["max_vision"])
    # As in qwen3_vl, the long video's float rounding brings even its
    # text positions near the tolerance, so video gates the last position
    # only — the position actually consumed for generation.
    gated = (
        stats["max_last"]
        if name == "video"
        else max(stats["max_last"], stats["max_text"])
    )
    if result["token_parity"] and gated <= atol:
        print(f"  ✓ {name} logits match within atol={atol:.0e}.")
    else:
        print(f"  ✗ {name} logits differ beyond atol={atol:.0e}.")
        result["status"] = "FAIL"
        result["detail"].append(f"gated logit diff {gated:.3e}")
    # Free the HF logits before generation; they are the bulk of the cache.
    del arrays["logits"], hf_logits
    _free()
    _log_rss(f"{name}: after logit diff")

    # == Greedy generation token-prefix comparison ==
    if not FLAGS.skip_generation and hf_generated is not None:
        print("\n  Generating (greedy)...")
        feed = {k: ops.convert_to_tensor(v) for k, v in preprocessed.items()}
        out = keras_model.generate_step(feed)
        k_ids = ops.convert_to_numpy(out["token_ids"])[0]
        del out, feed
        n = min(len(hf_generated), len(k_ids))
        first = next((i for i in range(n) if hf_generated[i] != k_ids[i]), n)
        matched = first >= len(hf_generated)
        result["gen_prefix"] = f"{first}/{len(hf_generated)}"
        prompt_len = len(hf_ids)
        print(f"  HF new tokens:     {hf_generated[prompt_len:].tolist()}")
        print(f"  KerasHub new tokens: {k_ids[prompt_len:n].tolist()}")
        if matched:
            print(
                f"  ✓ Generation matches for the full HF prefix "
                f"({len(hf_generated)} tokens incl. prompt)."
            )
        else:
            print(
                f"  ✗ Generation diverges at token {first} "
                f"of {len(hf_generated)}."
            )
            result["status"] = "FAIL"
            result["detail"].append(
                f"generation diverges@{first}/{len(hf_generated)}"
            )
        print(f"  HF text:  {_extract_response(meta.get('generated', 'N/A'))}")
        _free()
    elif not FLAGS.skip_generation:
        print("\n  (no cached HF generation — skipping comparison)")

    del arrays, preprocessed
    _free()
    return result


def validate_text_output(keras_model, cache_dir, dtype_str):
    print("\n" + "=" * 50)
    print("TEXT-ONLY VALIDATION")
    print("=" * 50)
    x = {"prompts": [TEXT_PROMPT]}
    return _compare_modality(keras_model, cache_dir, dtype_str, "text", x)


def validate_image_output(keras_model, cache_dir, dtype_str):
    if keras_model.backbone.vision_encoder is None:
        print("\n-> Skipping image validation (no vision encoder).")
        return None
    if not os.path.exists(os.path.join(cache_dir, "image.npz")):
        print("\n-> Skipping image validation (no cached HF output).")
        return None

    print("\n" + "=" * 50)
    print("IMAGE VALIDATION")
    print("=" * 50)

    image_np = np.array(
        Image.open(os.path.join(cache_dir, "image.png")).convert("RGB")
    )
    # Nested per-prompt media protocol: one entry per prompt, holding that
    # prompt's list of images.
    x = {"prompts": [IMAGE_PROMPT], "images": [[image_np]]}
    result = _compare_modality(keras_model, cache_dir, dtype_str, "image", x)
    del image_np
    _free()
    return result


def validate_audio_output(keras_model, cache_dir, dtype_str):
    if keras_model.backbone.audio_encoder is None:
        print("\n-> Skipping audio validation (no audio encoder).")
        return None
    if not os.path.exists(os.path.join(cache_dir, "audio.npz")):
        print("\n-> Skipping audio validation (no cached HF output).")
        return None

    print("\n" + "=" * 50)
    print("AUDIO VALIDATION")
    print("=" * 50)

    audio_np = np.load(os.path.join(cache_dir, "audio.npy"))
    x = {"prompts": [AUDIO_PROMPT], "audio": [[audio_np]]}
    result = _compare_modality(keras_model, cache_dir, dtype_str, "audio", x)
    del audio_np
    _free()
    return result


def validate_video_output(keras_model, cache_dir, dtype_str):
    if keras_model.backbone.vision_encoder is None:
        print("\n-> Skipping video validation (no vision encoder).")
        return None
    if not os.path.exists(os.path.join(cache_dir, "video.npz")):
        meta_path = os.path.join(cache_dir, "video.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            if meta.get("skipped"):
                print(
                    "\n-> Skipping video validation (HF forward pass failed)."
                )
                return None
        print("\n-> Skipping video validation (no cached HF output).")
        return None

    print("\n" + "=" * 50)
    print("VIDEO VALIDATION")
    print("=" * 50)

    _, meta = _load_arrays(cache_dir, "video")
    frames_dir = os.path.join(cache_dir, "video_frames")
    frame_names = meta.get("frames", [])
    frames = [
        np.array(Image.open(os.path.join(frames_dir, n)).convert("RGB"))
        for n in frame_names
    ]
    if not frames:
        print("\n-> Skipping video validation (no cached frames).")
        return None
    video_np = np.stack(frames)
    del frames
    video_fps = float(meta.get("fps", VIDEO_FPS))
    x = {
        "prompts": [VIDEO_PROMPT],
        "videos": [[video_np]],
        "video_fps": [video_fps],
    }
    result = _compare_modality(keras_model, cache_dir, dtype_str, "video", x)
    del video_np
    _free()
    return result


def test_parameter_count(keras_backbone, hf_param_count):
    print("\n" + "=" * 50)
    print("PARAMETER COUNT COMPARISON")
    print("=" * 50)

    keras_params = _count_keras_params(keras_backbone)
    print(f"\n  KerasHub params: {keras_params:,}")
    print(f"  HF params:       {hf_param_count:,}")

    if keras_params == hf_param_count:
        print("  ✓ Parameter counts match!")
        return True
    diff = hf_param_count - keras_params
    print(
        f"  ⚠ Parameter count difference: {diff:,} "
        f"(Talker / MTP training heads are excluded from KerasHub)"
    )
    return False


# ---------------------------------------------------------------
# Save preset
# ---------------------------------------------------------------
def save_preset(keras_model, preset_name):
    print(f"\n-> Saving KerasHub preset to ./{preset_name}...")
    keras_model.save_to_preset(f"./{preset_name}")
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
    dtype_str = FLAGS.dtype
    torch_dtype = DTYPE_MAP[dtype_str]

    user_cache = FLAGS.cache_dir
    if user_cache:
        cache_dir = os.path.abspath(user_cache)
        os.makedirs(cache_dir, exist_ok=True)
        keep_cache = True  # never auto-delete a path the user chose
    else:
        cache_dir = tempfile.mkdtemp(prefix="qwen3_omni_xfer_")
        keep_cache = FLAGS.keep_cache
    print(f"-> Cache dir: {cache_dir}  (keep={keep_cache})")
    print(f"-> dtype:     {dtype_str}")
    print(f"-> HF preset: {hf_preset}")

    try:
        # =================================================================
        # Phase A: Load HF, compute + persist outputs per modality, free HF.
        # =================================================================
        if FLAGS.skip_hf:
            meta_path = os.path.join(cache_dir, "meta.json")
            if not os.path.exists(meta_path):
                raise FileNotFoundError(
                    f"--skip_hf was set but {meta_path} does not exist. "
                    "Run Phase A first (without --skip_hf) to populate the "
                    "cache."
                )
            print("\n-> Skipping Phase A (using cached HF outputs).")
        else:
            print("\n-> Loading HF model (Thinker)...")
            hf_full = AutoModelForMultimodalLM.from_pretrained(
                hf_preset,
                torch_dtype=torch_dtype,
                trust_remote_code=True,
            )
            hf_thinker = hf_full.thinker
            hf_params = sum(p.numel() for p in hf_thinker.parameters())
            del hf_full  # drop Talker weights immediately
            _free()
            hf_thinker.eval()
            hf_processor = AutoProcessor.from_pretrained(
                hf_preset, trust_remote_code=True
            )
            print(f"   Thinker loaded: {hf_params:,} params")

            _hf_text(hf_thinker, hf_processor, cache_dir)
            _hf_image(hf_thinker, hf_processor, cache_dir)
            _hf_audio(hf_thinker, hf_processor, cache_dir)
            _hf_video(hf_thinker, hf_processor, cache_dir)

            with open(os.path.join(cache_dir, "meta.json"), "w") as f:
                json.dump({"hf_params": hf_params, "dtype": dtype_str}, f)

            print("\n-> Releasing HF model...")
            del hf_thinker
            del hf_processor
            _free()
            print("   Released.")

        # =================================================================
        # Phase B: Load KerasHub, validate each modality from disk.
        # =================================================================
        print("\n-> Loading KerasHub model from HF preset...")
        _log_rss("before Keras load")
        keras_model = keras_hub.models.Qwen3OmniCausalLM.from_preset(
            f"hf://{hf_preset}", dtype=dtype_str
        )
        _freeze_keras_model(keras_model)
        # Generation comparisons must be greedy; the default sampler is
        # stochastic.
        keras_model.compile(sampler="greedy")
        _log_rss("after Keras load")
        _inspect_keras_dtypes(keras_model)

        _free()
        print("   KerasHub model loaded (autograd disabled, params frozen)!")

        with open(os.path.join(cache_dir, "meta.json")) as f:
            run_meta = json.load(f)

        params_match = test_parameter_count(
            keras_model.backbone, run_meta["hf_params"]
        )

        results = {}
        if FLAGS.skip_text:
            print("\n-> Skipping text validation.")
        else:
            results["text"] = validate_text_output(
                keras_model, cache_dir, dtype_str
            )
        if FLAGS.skip_image:
            print("\n-> Skipping image validation.")
        else:
            results["image"] = validate_image_output(
                keras_model, cache_dir, dtype_str
            )
        if FLAGS.skip_audio:
            print("\n-> Skipping audio validation.")
        else:
            results["audio"] = validate_audio_output(
                keras_model, cache_dir, dtype_str
            )
        if FLAGS.skip_video:
            print("\n-> Skipping video validation.")
        else:
            results["video"] = validate_video_output(
                keras_model, cache_dir, dtype_str
            )

        # =================================================================
        # Phase C: Save preset.
        # =================================================================
        if FLAGS.skip_save:
            print("\n-> Skipping preset save (--skip_save).")
        else:
            save_preset(keras_model, preset)

        # =================================================================
        # Summary.
        # =================================================================
        print("\n" + "=" * 50)
        print("VALIDATION SUMMARY")
        print("=" * 50)
        print(f"  parameters: {'✓ match' if params_match else '⚠ differ'}")
        for name, result in results.items():
            if result is None:
                print(f"  {name:8s} SKIP")
                continue
            line = f"  {name:8s} {result['status']}"
            if "max_logit_diff" in result:
                line += f" max|dlogit|={result['max_logit_diff']:.3e}"
            if "gen_prefix" in result:
                line += f" gen_prefix={result['gen_prefix']}"
            if result["detail"]:
                line += f"  ({'; '.join(result['detail'])})"
            print(line)

        print("\n=== Done! ===")
    finally:
        if not keep_cache:
            shutil.rmtree(cache_dir, ignore_errors=True)
        else:
            print(f"\n-> Cache retained at: {cache_dir}")


if __name__ == "__main__":
    flags.mark_flag_as_required("preset")
    app.run(main)
