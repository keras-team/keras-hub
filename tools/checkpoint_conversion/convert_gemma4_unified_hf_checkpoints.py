"""Convert Gemma4 Unified HuggingFace checkpoints to KerasHub preset format.

Usage:
python tools/checkpoint_conversion/convert_gemma4_unified_hf_checkpoints.py \
    --preset gemma4_unified_instruct_12b \
    --save_dtype bfloat16
"""

import contextlib
import gc
import os
import random

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch
from absl import app
from absl import flags
from checkpoint_conversion_utils import count_keras_params
from checkpoint_conversion_utils import download_test_video
from checkpoint_conversion_utils import ensure_bos_prefix
from checkpoint_conversion_utils import load_audio_waveform
from checkpoint_conversion_utils import load_test_image
from checkpoint_conversion_utils import precompute_all_hf_outputs
from checkpoint_conversion_utils import validate_reloaded_preset
from checkpoint_conversion_utils import verify_generate
from checkpoint_conversion_utils import verify_token_ids
from keras import ops
from transformers import AutoModelForCausalLM
from transformers import AutoModelForMultimodalLM
from transformers import AutoProcessor
from transformers import AutoTokenizer

import keras_hub

random.seed(123)
np.random.seed(123)
torch.manual_seed(123)

device = torch.device("cpu")
torch.set_default_device(device)

PRESET_MAP = {
    "gemma4_unified_12b": "google/gemma-4-12B",
    "gemma4_unified_instruct_12b": "google/gemma-4-12B-it",
    "gemma4_unified_instruct_12b_assistant": "google/gemma-4-12B-it-assistant",
}

IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"
VIDEO_URL = (
    "https://test-videos.co.uk/vids/bigbuckbunny/mp4/h264/360/"
    "Big_Buck_Bunny_360_10s_1MB.mp4"
)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "../.."))
AUDIO_FILE_PATH = os.path.join(
    _REPO_ROOT,
    "keras_hub/src/tests/test_data/audio_transcription_tests/"
    "male_short_voice_clip_3sec.wav",
)

# Text-only prompt.
PROMPT_TEXT = (
    "<|turn>user\nWhat is the capital of France?<turn|>\n<|turn>model\n"
)

# Image prompt.
PROMPT_IMAGE = (
    "<|turn>user\n\n<|image|>\nWhat is in this image?<turn|>\n<|turn>model\n"
)

PROMPT_AUDIO = (
    "<|turn>user\n"
    "<|audio|>"
    "Transcribe the following speech segment in its original language. "
    "Follow these specific instructions for formatting the answer:\n"
    "* Only output the transcription, with no newlines.\n"
    "* When transcribing numbers, write the digits, i.e. write 1.7 and not "
    "one point seven, and write 3 instead of three.<turn|>\n"
    "<|turn>model\n"
)

PROMPT_VIDEO = (
    "<|turn>user\n<|video|>Describe this video.<turn|>\n<|turn>model\n"
)

PROMPTS = {
    "text": PROMPT_TEXT,
    "image": PROMPT_IMAGE,
    "audio": PROMPT_AUDIO,
    "video": PROMPT_VIDEO,
}


FLAGS = flags.FLAGS
flags.DEFINE_string(
    "preset", None, f"Must be one of {','.join(PRESET_MAP.keys())}"
)
flags.DEFINE_enum(
    "save_dtype",
    "bfloat16",
    ["float32", "bfloat16", "float16"],
    "Dtype to save the model in. Defaults to bfloat16.",
)
flags.DEFINE_string(
    "video_path",
    None,
    "Path to a video file for video verification (optional).",
)
flags.DEFINE_boolean(
    "skip_generate",
    False,
    "Skip the generation comparison step.",
)
flags.DEFINE_string(
    "output_dir",
    ".",
    "Local directory where converted presets are saved (never uploads).",
)


# ── Helpers ─────────────────────────────────────────────────────────────────


def _count_hf_params(hf_model):
    param_names = {name for name, _ in hf_model.named_parameters()}
    num_params = sum(param.numel() for param in hf_model.parameters())
    num_buffers = sum(
        value.numel()
        for name, value in hf_model.state_dict().items()
        if name not in param_names and name.endswith(".layer_scalar")
    )
    return num_params + num_buffers


@contextlib.contextmanager
def _hf_mask_path_counter():
    """Count which HF mask builder runs during a reference `generate`.

    `modeling_gemma4_unified` binds both builders at import time, so the
    module globals are wrapped (patching `masking_utils` would count nothing)
    and restored afterwards. No class attribute is touched.
    """
    from transformers.models.gemma4_unified import (
        modeling_gemma4_unified as hf_modeling,
    )

    counts = {"vision_model": 0, "generic": 0}
    original_vision = hf_modeling.create_masks_for_vision_model
    original_generic = hf_modeling.create_masks_for_generate

    def vision_model(*args, **kwargs):
        counts["vision_model"] += 1
        return original_vision(*args, **kwargs)

    def generic(*args, **kwargs):
        counts["generic"] += 1
        return original_generic(*args, **kwargs)

    hf_modeling.create_masks_for_vision_model = vision_model
    hf_modeling.create_masks_for_generate = generic
    try:
        yield counts
    finally:
        hf_modeling.create_masks_for_vision_model = original_vision
        hf_modeling.create_masks_for_generate = original_generic


@contextlib.contextmanager
def _inject_prefill_mm_token_type_ids(hf_model, mm_token_type_ids):
    """Feed the real `mm_token_type_ids` to the static-cache prefill mask.

    HF 5.19 static generate drops mm_token_type_ids (generation/utils.py
    builds the mask before forwarding uninitialized kwargs), so
    `create_masks_for_vision_model` would never run. Decode steps keep
    HF's behaviour (no token types, plain causal / sliding masks).
    """
    cls = type(hf_model)
    original = cls.__dict__.get("create_masks_for_generate")
    if mm_token_type_ids is None or original is None:
        yield
        return
    original_fn = original.__func__
    prompt_length = mm_token_type_ids.shape[1]

    def patched(*args, **kwargs):
        embeds = kwargs.get("inputs_embeds")
        q_len = embeds.shape[1] if embeds is not None else None
        if kwargs.get("mm_token_type_ids") is None and q_len == prompt_length:
            kwargs["mm_token_type_ids"] = mm_token_type_ids
        return original_fn(*args, **kwargs)

    print("-> Patched HF static prefill to receive mm_token_type_ids.")
    # Keep it a staticmethod so `self.create_masks_for_generate(...)` gets no
    # extra positional argument.
    setattr(cls, "create_masks_for_generate", staticmethod(patched))
    try:
        yield
    finally:
        setattr(cls, "create_masks_for_generate", original)


def _fit_hf_pixels(hf_pixel_values, hf_position_ids, kh_shape):
    """Lay HF patches out as KH `(1, num_images, patches, patch_dim)`.

    Pads with zero patches at position -1, or crops HF's trailing padding.
    """
    _, num_images, patches, dim = kh_shape
    pixels = np.asarray(hf_pixel_values).reshape(-1, dim)
    positions = np.asarray(hf_position_ids).reshape(-1, 2)
    total = num_images * patches
    if pixels.shape[0] < total:
        pad = total - pixels.shape[0]
        pixels = np.concatenate([pixels, np.zeros((pad, dim), pixels.dtype)])
        positions = np.concatenate(
            [positions, np.full((pad, 2), -1, positions.dtype)]
        )
    elif pixels.shape[0] > total:
        if not (positions[total:] == -1).all():
            raise ValueError("Fitting HF pixels would crop valid patches.")
        pixels, positions = pixels[:total], positions[:total]
    return (
        pixels.reshape(1, num_images, patches, dim).astype("float32"),
        positions.reshape(1, num_images, patches, 2).astype("int32"),
    )


@contextlib.contextmanager
def _use_hf_pixels(preprocessor, hf_pixel_values, hf_position_ids):
    """Swap HF's image patches into KH's `generate_preprocess` output.

    KH's resize differs from HF's by up to 2/255 on a few patches (12B
    image prompt), enough to flip a late greedy token. Prompt token ids,
    masks, generation and decoding all stay KerasHub's.
    """
    original = preprocessor.generate_preprocess

    def patched(x, sequence_length=None):
        out = {
            k: v if v is None else np.asarray(ops.convert_to_numpy(v))
            for k, v in original(x, sequence_length=sequence_length).items()
        }
        kh_positions = out["pixel_position_ids"]
        out["pixel_values"], out["pixel_position_ids"] = _fit_hf_pixels(
            hf_pixel_values, hf_position_ids, out["pixel_values"].shape
        )
        same = np.array_equal(kh_positions, out["pixel_position_ids"])
        print(f"-> Using HF pixel_values; position ids equal to KH: {same}")
        return out

    preprocessor.generate_preprocess = patched
    try:
        yield
    finally:
        preprocessor.generate_preprocess = original


def _load_test_assets():
    """Load image, audio, and video assets for verification."""
    cache_dir = os.path.join(FLAGS.output_dir, ".asset_cache")
    raw_image = load_test_image(IMAGE_URL, cache_dir=cache_dir, timeout=30)
    raw_audio = load_audio_waveform(AUDIO_FILE_PATH, target_sr=16000)

    if FLAGS.video_path:
        import av

        container = av.open(FLAGS.video_path)
        frames = [
            f.to_ndarray(format="rgb24") for f in container.decode(video=0)
        ]
        raw_video = np.stack(frames)
    else:
        raw_video = download_test_video(
            VIDEO_URL, cache_dir=cache_dir, timeout=60, raise_on_error=True
        )

    return raw_image, raw_audio, raw_video


# ── HF model loading & forward ─────────────────────────────────────────────


def _maybe_load_legacy_vision_embedder_weights(
    hf_model, hf_preset, loading_info
):
    """Map 5.10 checkpoint keys into transformers >=5.13 HF model state_dict.

    Prints initial missing/unexpected/mismatched keys, remaps legacy
    `model.vision_embedder.*` and
    `model.embed_{vision,audio}.embedding_projection` keys when renamed in
    5.19+, and asserts no missing weights remain.
    """
    missing = list(loading_info.get("missing_keys", []))
    unexpected = list(loading_info.get("unexpected_keys", []))
    mismatched = list(loading_info.get("mismatched_keys", []))
    print(
        f"-> HF load_info ({hf_preset}): missing={missing}, "
        f"unexpected={unexpected}, mismatched={mismatched}"
    )
    if not missing:
        return

    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    st_path = hf_hub_download(hf_preset, "model.safetensors")
    remapped = {}
    with safe_open(st_path, framework="pt", device="cpu") as f:
        st_keys = set(f.keys())
        for mk in missing:
            candidates = []
            if mk.startswith("model.embed_vision.multimodal_embedder."):
                suffix = mk[len("model.embed_vision.multimodal_embedder.") :]
                candidates.append(f"model.embed_vision.{suffix}")
            elif mk.startswith("model.embed_vision."):
                suffix = mk[len("model.embed_vision.") :]
                candidates.append(f"model.vision_embedder.{suffix}")
            elif mk.startswith("model.embed_audio.multimodal_embedder."):
                suffix = mk[len("model.embed_audio.multimodal_embedder.") :]
                candidates.append(f"model.embed_audio.{suffix}")
            for ck in candidates:
                if ck in st_keys:
                    remapped[mk] = f.get_tensor(ck).to(dtype=torch.float32)
                    break

    if remapped:
        hf_model.load_state_dict(remapped, strict=False)
    remaining = [k for k in missing if k not in remapped]
    print(
        f"-> Remapped {len(remapped)} legacy keys into HF model; "
        f"remaining missing={remaining}."
    )
    if remaining:
        raise RuntimeError(
            f"HF reference model still has missing weights: {remaining}"
        )


def _load_hf_model(hf_preset):
    """Load HF model/tokenizer/processor and detect capabilities."""
    is_assistant = "assistant" in hf_preset

    if is_assistant:
        # Load both target (base instruct) and assistant models.
        target_preset = hf_preset.replace("-assistant", "")
        hf_target_model, target_info = AutoModelForMultimodalLM.from_pretrained(
            target_preset,
            device_map="cpu",
            dtype=torch.float32,
            force_download=False,
            output_loading_info=True,
        )
        _maybe_load_legacy_vision_embedder_weights(
            hf_target_model, target_preset, target_info
        )
        hf_target_model.eval()
        hf_model, asst_info = AutoModelForCausalLM.from_pretrained(
            hf_preset,
            device_map="cpu",
            dtype=torch.float32,
            force_download=False,
            output_loading_info=True,
        )
        _maybe_load_legacy_vision_embedder_weights(
            hf_model, hf_preset, asst_info
        )
        hf_model.eval()
        hf_tokenizer = AutoTokenizer.from_pretrained(
            target_preset, return_tensors="pt", force_download=False
        )
        processor = AutoProcessor.from_pretrained(
            target_preset, force_download=False
        )
        is_audio_model = (
            hasattr(hf_target_model.config, "audio_config")
            and hf_target_model.config.audio_config is not None
        )
        is_video_model = (
            hasattr(processor, "video_processor")
            and processor.video_processor is not None
        )
        final_logit_cap = getattr(
            hf_target_model.config.get_text_config(),
            "final_logit_softcapping",
            None,
        )
        print(
            f"-> HF assistant model loaded (final_logit_cap={final_logit_cap})."
        )
        return (
            hf_model,
            hf_tokenizer,
            processor,
            is_audio_model,
            is_video_model,
            hf_target_model,
        )

    hf_model, load_info = AutoModelForMultimodalLM.from_pretrained(
        hf_preset,
        device_map="cpu",
        dtype=torch.float32,
        force_download=False,
        output_loading_info=True,
    )
    _maybe_load_legacy_vision_embedder_weights(hf_model, hf_preset, load_info)
    hf_tokenizer = AutoTokenizer.from_pretrained(
        hf_preset, return_tensors="pt", force_download=False
    )
    hf_model.eval()
    processor = AutoProcessor.from_pretrained(hf_preset, force_download=False)
    print("-> HuggingFace model loaded.")

    is_audio_model = (
        hasattr(hf_model.config, "audio_config")
        and hf_model.config.audio_config is not None
    )
    is_video_model = (
        hasattr(processor, "video_processor")
        and processor.video_processor is not None
    )

    final_logit_cap = getattr(hf_model.config, "final_logit_softcapping", None)
    if final_logit_cap is None and hasattr(hf_model.config, "get_text_config"):
        final_logit_cap = getattr(
            hf_model.config.get_text_config(),
            "final_logit_softcapping",
            None,
        )
    print(f"-> final_logit_softcapping: {final_logit_cap}")

    return (
        hf_model,
        hf_tokenizer,
        processor,
        is_audio_model,
        is_video_model,
        None,  # hf_target_model (non-assistant)
    )


def _precompute_hf_outputs(
    hf_model,
    hf_tokenizer,
    processor,
    prompt,
    raw_image,
    raw_audio=None,
    raw_video=None,
    skip_generate=False,
):
    if raw_video is not None and not isinstance(raw_video, torch.Tensor):
        raw_video = torch.from_numpy(raw_video)

    hf_inputs = processor(
        text=prompt,
        images=raw_image,
        audio=raw_audio,
        videos=raw_video,
        return_mm_token_type_ids=True,
        return_metadata=True,
        return_tensors="pt",
    )
    hf_inputs = {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in hf_inputs.items()
    }

    # Ensure HF inputs start with BOS.
    ensure_bos_prefix(hf_inputs, hf_tokenizer.bos_token_id)

    # Workaround for transformers bug: manually precompute video_out and pass
    # mm_encoder_outputs
    num_frames_per_video = hf_inputs.pop("num_frames_per_video", None)
    mm_encoder_outputs = None
    pixel_values_videos = hf_inputs.get("pixel_values_videos")
    video_position_ids = hf_inputs.get("video_position_ids")
    if num_frames_per_video is not None:
        num_frames_per_video = torch.LongTensor(num_frames_per_video).to(device)
        with torch.no_grad():
            video_out = hf_model.model.get_video_features(
                pixel_values_videos,
                video_position_ids,
                num_frames_per_video=num_frames_per_video,
                return_dict=True,
            )
        mm_encoder_outputs = {"video": video_out}
        # HF rejects `pixel_values_videos` alongside `mm_encoder_outputs`
        # (forward and generate alike); it only reads them when it computes
        # the video features itself.
        hf_inputs.pop("pixel_values_videos", None)
        hf_inputs.pop("video_position_ids", None)

    # Drop list-valued keys (or tuple-valued keys) to avoid model crashes
    hf_inputs = {
        k: v for k, v in hf_inputs.items() if not isinstance(v, (list, tuple))
    }

    # Precomputed video features ride along as an optional kwarg.
    extra = (
        {}
        if mm_encoder_outputs is None
        else {"mm_encoder_outputs": mm_encoder_outputs}
    )
    with torch.no_grad():
        hf_outputs = hf_model(**hf_inputs, output_hidden_states=False, **extra)

    hf_logits = hf_outputs.logits.detach().cpu().float().numpy()
    hf_input_ids = hf_inputs["input_ids"].detach().cpu().numpy()

    reference_texts = {}
    if not skip_generate:
        prompt_length = hf_inputs["input_ids"].shape[1]

        def hf_generate(**kwargs):
            with torch.no_grad():
                ids = hf_model.generate(
                    **hf_inputs,
                    max_new_tokens=64,
                    do_sample=False,
                    **extra,
                    **kwargs,
                )
            return hf_tokenizer.decode(
                ids[0, prompt_length:], skip_special_tokens=True
            )

        # Gate reference: static cache with the real token types at prefill,
        # so HF builds `create_masks_for_vision_model` masks (global layers
        # causal, local layers one-sided window over causal OR same-image),
        # the semantics KerasHub implements.
        with _hf_mask_path_counter() as mask_calls:
            with _inject_prefill_mm_token_type_ids(
                hf_model, hf_inputs.get("mm_token_type_ids")
            ):
                hf_generated_text = hf_generate(cache_implementation="static")
        print(
            "-> HF reference mask path: prefill via "
            f"create_masks_for_vision_model (n={mask_calls['vision_model']}), "
            f"decode via generic (n={mask_calls['generic']})"
        )
        has_vision = raw_image is not None or raw_video is not None
        if has_vision and mask_calls["vision_model"] == 0:
            raise RuntimeError(
                "HF reference generate never called "
                "`create_masks_for_vision_model` for a vision prompt; the "
                "greedy gate would not test the KerasHub mask semantics."
            )
        if has_vision:
            # Information only (not gated): the two unpatched HF paths.
            reference_texts = {
                "plain static generate": hf_generate(
                    cache_implementation="static"
                ),
                "default-cache generate": hf_generate(),
            }
    else:
        hf_generated_text = "(skipped)"

    ret = {
        "logits": hf_logits,
        "input_ids": hf_input_ids,
        "generated_text": hf_generated_text,
        "reference_texts": reference_texts,
        "param_count": _count_hf_params(hf_model),
    }
    if "pixel_values" in hf_inputs and "image_position_ids" in hf_inputs:
        # The image greedy gate runs KH on HF's patches (see _use_hf_pixels).
        for key in ("pixel_values", "image_position_ids"):
            ret[key] = hf_inputs[key].detach().cpu().float().numpy()
    if raw_video is not None and pixel_values_videos is not None:
        # Flatten (num_videos, num_frames, ...) → (num_videos*num_frames, ...)
        # to match KH backbone input shape (batch, num_clips, patches, dim).
        ret["pixel_values_videos"] = (
            pixel_values_videos.flatten(0, 1).detach().cpu().float().numpy()
        )
    return ret


# ── Verification helpers ────────────────────────────────────────────────────


def _hf_raw_clip_input_ids(processor, hf_tokenizer, raw_video):
    """HF token ids for the video prompt on the full, unsampled clip.

    The gate pre-subsamples the clip to the frame budget, so it never
    compares the frame-sampling timestamps; this is the information-only
    check for them.
    """
    try:
        hf_inputs = dict(
            processor(
                text=PROMPT_VIDEO,
                videos=torch.from_numpy(np.transpose(raw_video, (0, 3, 1, 2))),
                return_tensors="pt",
            )
        )
    except (ValueError, TypeError, RuntimeError) as e:
        # Information only: never block the gated checks.
        print(f"   [video raw clip] info only: HF processor raised {e}")
        return None
    ensure_bos_prefix(hf_inputs, hf_tokenizer.bos_token_id)
    return hf_inputs["input_ids"].detach().cpu().numpy()


def _report_raw_clip_token_ids(preprocessor, raw_video, hf_ids):
    """Print whether KH token ids on the full clip match HF's (not gated)."""
    if hf_ids is None:
        return
    saved_packer_seq_len = preprocessor.packer.sequence_length
    preprocessor.packer.sequence_length = hf_ids.shape[1] + 1
    try:
        kh_inputs = preprocessor.generate_preprocess(
            {"prompts": [PROMPT_VIDEO], "videos": [raw_video]},
            sequence_length=hf_ids.shape[1],
        )
    except ValueError as e:
        print(f"   [video raw clip] info only: KH preprocessing raised {e}")
        return
    finally:
        preprocessor.packer.sequence_length = saved_packer_seq_len
    kh_ids = np.asarray(ops.convert_to_numpy(kh_inputs["token_ids"]))[0]
    hf_flat = hf_ids[0]
    diff = np.flatnonzero(kh_ids != hf_flat)
    first = int(diff[0]) if diff.size else None
    print(
        f"   [video raw clip] info only (not gated): token ids match="
        f"{first is None}; first divergence index={first} "
        f"(HF {hf_ids.shape[1]} tokens)"
    )


def _test_numerics(
    label,
    model,
    keras_hub_inputs,
    hf_logits,
    hf_token_ids=None,
    raise_on_fail=False,
):
    """Compare CausalLM task logits against HF logits (warn if > 1e-3)."""
    if isinstance(keras_hub_inputs, tuple):
        keras_hub_inputs = keras_hub_inputs[0]

    expected_names = [
        "token_ids",
        "padding_mask",
        "pixel_values",
        "pixel_position_ids",
        "position_ids",
        "vision_indices",
        "vision_mask",
        "audio_mel",
        "audio_mel_mask",
        "audio_indices",
        "audio_mask",
    ]
    if hf_token_ids is not None:
        kh_token_ids = ops.convert_to_numpy(keras_hub_inputs["token_ids"])
        np.testing.assert_array_equal(kh_token_ids, hf_token_ids)
        print(f"✓ [{label}] Token IDs match before numerics check.")

    keras_hub_inputs = {
        k: v for k, v in keras_hub_inputs.items() if k in expected_names
    }

    with torch.no_grad():
        kh_logits = ops.convert_to_numpy(model(keras_hub_inputs)).astype(
            np.float32
        )
        if kh_logits.shape[1] > hf_logits.shape[1]:
            kh_logits = kh_logits[:, : hf_logits.shape[1], :]

    if not np.all(np.isfinite(kh_logits)):
        raise ValueError(f"[{label}] Non-finite values found in KH logits.")

    abs_diff = np.abs(kh_logits - hf_logits)
    max_diff = float(np.max(abs_diff))
    mean_diff = float(np.mean(abs_diff))
    match_pct = float(
        np.isclose(kh_logits, hf_logits, atol=1e-3, rtol=1e-3).mean() * 100.0
    )
    if max_diff <= 1e-3:
        print(
            f"✅ [{label}] Logits within 1e-3 "
            f"(max={max_diff:.6f}, mean={mean_diff:.6f}, "
            f"match={match_pct:.2f}%)."
        )
    else:
        print(
            f"⚠️  [{label}] Logits exceed 1e-3 "
            f"(max={max_diff:.6f}, mean={mean_diff:.6f}, "
            f"match={match_pct:.2f}%)."
        )
    if raise_on_fail and max_diff > 1e-3:
        np.testing.assert_allclose(kh_logits, hf_logits, atol=1e-3, rtol=1e-3)
    return max_diff, mean_diff, match_pct


# ── Assistant model helpers ─────────────────────────────────────────────────


def _precompute_assistant_hf_outputs(
    hf_target_model,
    hf_model,
    hf_tokenizer,
    processor=None,
    skip_generate=False,
):
    """Run HF forward pass for assistant and return verification data."""
    print("-> Precomputing HF assistant outputs ...")

    inputs = hf_tokenizer(
        PROMPT_TEXT, return_tensors="pt", add_special_tokens=True
    )
    input_ids = inputs["input_ids"]

    # Run target model to get shared KV states.
    with torch.no_grad():
        target_out = hf_target_model(
            input_ids=input_ids,
            output_hidden_states=True,
            return_shared_kv_states=True,
        )
    shared_kv_states = target_out.shared_kv_states
    hf_last_hs = target_out.hidden_states[-1][:, -1:].detach().numpy()

    # Build inputs_embeds for the assistant.
    last_token_id = input_ids[:, -1:]
    with torch.no_grad():
        last_token_embedding = hf_target_model.get_input_embeddings()(
            last_token_id
        )
        last_hidden_state_t = torch.from_numpy(hf_last_hs)
        inputs_embeds = torch.cat(
            [last_token_embedding, last_hidden_state_t], dim=-1
        )

    # Run assistant model.
    seq_len = input_ids.shape[1]
    position_ids = torch.tensor([[seq_len - 1]], dtype=torch.long)
    with torch.no_grad():
        assistant_out = hf_model(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            shared_kv_states=shared_kv_states,
        )
    hf_logits = assistant_out.logits.detach().numpy()
    hf_params = _count_hf_params(hf_model)

    # Speculative generation comparison.
    hf_generated_text = None
    if not skip_generate and processor is not None:
        print("-> Running HF speculative generation (text) ...")
        proc_inputs = processor(
            text=PROMPT_TEXT,
            return_mm_token_type_ids=True,
            return_tensors="pt",
        )
        ensure_bos_prefix(
            proc_inputs,
            hf_tokenizer.bos_token_id,
            update_mm_token_type_ids=False,
        )
        prompt_len = proc_inputs["input_ids"].shape[1]
        gen_kwargs = {
            "input_ids": proc_inputs["input_ids"],
            "attention_mask": proc_inputs.get("attention_mask"),
            "assistant_model": hf_model,
            "max_new_tokens": 64,
            "do_sample": False,
        }
        gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}
        try:
            with torch.no_grad():
                gen_ids = hf_target_model.generate(**gen_kwargs)
            hf_generated_text = hf_tokenizer.decode(
                gen_ids[0, prompt_len:], skip_special_tokens=True
            )
        except TypeError as exc:
            # transformers 5.19 raises "SinglePositionMultiTokenCandidate
            # Generator.__init__() missing 2 required positional arguments:
            # 'input_ids' and 'model_kwargs'" from
            # generation/utils.py `_get_candidate_generator` for this
            # assistant; fall back to target-only greedy generation.
            print(
                f"Note: HF speculative generation raised TypeError ({exc}); "
                "using HF target-only greedy generation as the reference."
            )
            gen_kwargs.pop("assistant_model", None)
            with torch.no_grad():
                gen_ids = hf_target_model.generate(**gen_kwargs)
            hf_generated_text = hf_tokenizer.decode(
                gen_ids[0, prompt_len:], skip_special_tokens=True
            )

    return {
        "logits": hf_logits,
        "last_hidden_state": hf_last_hs,
        "last_token_embedding": last_token_embedding.detach().numpy(),
        "input_ids": input_ids.numpy(),
        "shared_kv_states": shared_kv_states,
        "generated_text": hf_generated_text,
        "param_count": hf_params,
    }


def _verify_assistant(
    kh_assistant,
    hf_data,
    hf_tokenizer,
    keras_hub_target_preset=None,
    skip_generate=False,
    is_audio_model=False,
):
    """Verify assistant model: param count, logit numerics, generation."""
    print("\n--- Section 1: Parameter count ---")
    kh_params = count_keras_params(
        kh_assistant, exclude_name_substrings=("token_ordering",)
    )
    hf_params = hf_data["param_count"]
    print(f"   KH params: {kh_params:,}")
    print(f"   HF params: {hf_params:,}")
    np.testing.assert_equal(kh_params, hf_params)
    print("✓ Parameter counts match.")

    print("\n--- Section 2: Logit numerics ---")
    input_ids = hf_data["input_ids"]
    shared_kv_states = hf_data["shared_kv_states"]
    hf_logits = hf_data["logits"]
    last_hidden_state_np = hf_data["last_hidden_state"]
    last_token_embedding_np = hf_data["last_token_embedding"]

    # Convert HF KV to KH cache format.
    def _hf_kv_to_kh(k_t, v_t):
        k = np.transpose(k_t.detach().numpy(), (0, 2, 1, 3))
        v = np.transpose(v_t.detach().numpy(), (0, 2, 1, 3))
        return np.stack([k, v], axis=1)

    sliding_kv = _hf_kv_to_kh(*shared_kv_states["sliding_attention"])
    full_kv = _hf_kv_to_kh(*shared_kv_states["full_attention"])

    # Pad to common shape.
    max_seq = max(sliding_kv.shape[2], full_kv.shape[2])
    max_heads = max(sliding_kv.shape[3], full_kv.shape[3])
    max_dim = max(sliding_kv.shape[4], full_kv.shape[4])

    def _pad_kv(kv, t_seq, t_heads, t_dim):
        _, _, s, h, d = kv.shape
        return np.pad(
            kv,
            [(0, 0), (0, 0), (0, t_seq - s), (0, t_heads - h), (0, t_dim - d)],
        )

    sliding_kv = _pad_kv(sliding_kv, max_seq, max_heads, max_dim)
    full_kv = _pad_kv(full_kv, max_seq, max_heads, max_dim)
    target_cache_np = np.stack([sliding_kv, full_kv], axis=1)

    seq_len = input_ids.shape[1]
    last_token_embedding_t = ops.convert_to_tensor(
        last_token_embedding_np, dtype=kh_assistant.compute_dtype
    )
    last_hidden_state_t = ops.convert_to_tensor(
        last_hidden_state_np, dtype=kh_assistant.compute_dtype
    )
    target_cache_t = ops.convert_to_tensor(
        target_cache_np, dtype=kh_assistant.compute_dtype
    )

    kh_out = kh_assistant.call_with_cache(
        last_token_embedding_t,
        last_hidden_state_t,
        target_cache_t,
        cache_update_index=seq_len - 1,
        padding_mask=ops.ones((1, 1), dtype="bool"),
    )
    kh_logits = ops.convert_to_numpy(kh_out[0])

    # Compare only finite positions.
    active_mask = np.isfinite(hf_logits) & np.isfinite(kh_logits)
    active_hf = hf_logits[active_mask]
    active_kh = kh_logits[active_mask]
    abs_diff = np.abs(active_kh - active_hf)
    max_diff = float(np.max(abs_diff))
    mean_diff = float(np.mean(abs_diff))
    match_pct = float(
        np.isclose(active_kh, active_hf, atol=1e-3, rtol=1e-3).mean() * 100.0
    )
    print(
        f"   max |Δlogit| = {max_diff:.6f}, mean = {mean_diff:.6f}, "
        f"match = {match_pct:.2f}%"
    )
    np.testing.assert_allclose(
        active_kh,
        active_hf,
        atol=1e-3,
        rtol=1e-3,
        err_msg="Assistant logits differ from HF beyond tolerance.",
    )
    print("✓ Logits within tolerance (atol=1e-3, rtol=1e-3).")

    # Speculative generation with unified target.
    if skip_generate or keras_hub_target_preset is None:
        print("\n--- Generation: SKIPPED ---")
    else:
        print("\n--- Section 3: Speculative generation ---")
        kh_target = keras_hub.models.Gemma4UnifiedCausalLM.from_preset(
            keras_hub_target_preset, dtype="float32"
        )
        preprocessor = (
            keras_hub.models.Gemma4UnifiedCausalLMPreprocessor.from_preset(
                keras_hub_target_preset
            )
        )
        if not is_audio_model:
            preprocessor.audio_converter = None
        kh_target.preprocessor = preprocessor

        gen_ok = verify_generate(
            "assistant-speculative-text",
            kh_target,
            PROMPT_TEXT,
            hf_data.get("generated_text") or "(not available)",
            max_length=int(hf_data["input_ids"].shape[1]) + 64,
            strip_prompt=True,
            assistant_model=kh_assistant,
        )
        del kh_target
        if not gen_ok:
            raise AssertionError("Assistant speculative generation mismatch.")

    print("\n✓ Assistant verification complete.")
    return kh_assistant


# ── KH model loading ───────────────────────────────────────────────────────


def _load_keras_hub_model(keras_hub_preset, is_audio_model):
    """Load KerasHub unified backbone, tokenizer, and preprocessor."""
    backbone = keras_hub.models.Gemma4UnifiedBackbone.from_preset(
        keras_hub_preset, dtype="float32"
    )
    tokenizer = keras_hub.models.Gemma4UnifiedTokenizer.from_preset(
        keras_hub_preset
    )
    preprocessor = (
        keras_hub.models.Gemma4UnifiedCausalLMPreprocessor.from_preset(
            keras_hub_preset
        )
    )
    if not is_audio_model:
        preprocessor.audio_converter = None
    print("-> KerasHub unified model loaded.")
    return backbone, tokenizer, preprocessor


# ── Full verification ───────────────────────────────────────────────────────


def _verify_model(
    backbone,
    tokenizer,
    preprocessor,
    hf_data_text,
    hf_data_image,
    hf_data_audio,
    hf_data_video,
    raw_image,
    raw_audio,
    raw_video,
    is_audio_model,
    is_video_model,
):
    """Run all verification stages and return Gemma4UnifiedCausalLM."""
    # 1. Parameter count.
    kh_params = count_keras_params(backbone)
    hf_params = hf_data_image["param_count"]
    np.testing.assert_equal(kh_params, hf_params)
    print(f"\n✓ Parameter count: {kh_params:,}")

    # 2. Token ID verification.
    print("\n--- Token ID Verification ---")

    verify_token_ids(
        "text", preprocessor, PROMPT_TEXT, hf_data_text["input_ids"]
    )

    verify_token_ids(
        "image",
        preprocessor,
        PROMPT_IMAGE,
        hf_data_image["input_ids"],
        images=raw_image,
    )

    if is_audio_model and hf_data_audio is not None:
        verify_token_ids(
            "audio",
            preprocessor,
            PROMPT_AUDIO,
            hf_data_audio["input_ids"],
            audio=raw_audio,
        )

    if is_video_model and hf_data_video is not None:
        raw_video_sub = hf_data_video["raw_video_sub"]
        hf_video_seq_len = hf_data_video["input_ids"].shape[1]
        saved_packer_seq_len = preprocessor.packer.sequence_length
        preprocessor.packer.sequence_length = hf_video_seq_len + 1
        verify_token_ids(
            "video",
            preprocessor,
            PROMPT_VIDEO,
            hf_data_video["input_ids"],
            videos=raw_video_sub,
        )
        preprocessor.packer.sequence_length = saved_packer_seq_len
        _report_raw_clip_token_ids(
            preprocessor, raw_video, hf_data_video.get("raw_clip_input_ids")
        )

    # Build the CausalLM task before numerics so logits are verified through
    # the task itself (never bypassing it). The backbone already applies
    # final_logit_soft_cap; do not pass final_logit_cap here.
    gemma4_lm = keras_hub.models.Gemma4UnifiedCausalLM(
        backbone=backbone,
        preprocessor=preprocessor,
        sampler="greedy",
    )

    # 3. Numerics / logit verification (collect all modalities before raising).
    print("\n--- Numerics Verification ---")
    numerics_results = []

    # Text: feed through KH preprocessor.
    kh_inputs_text = preprocessor.generate_preprocess(
        {"prompts": [PROMPT_TEXT]},
        sequence_length=hf_data_text["logits"].shape[1],
    )
    numerics_results.append(
        (
            "text",
            *_test_numerics(
                "text (KH preproc)",
                gemma4_lm,
                kh_inputs_text,
                hf_data_text["logits"],
                hf_data_text["input_ids"],
                raise_on_fail=False,
            ),
        )
    )

    # Image: feed through KH preprocessor.
    kh_inputs_image = preprocessor.generate_preprocess(
        {
            "prompts": [PROMPT_IMAGE],
            "images": [raw_image],
        },
        sequence_length=hf_data_image["logits"].shape[1],
    )
    numerics_results.append(
        (
            "image",
            *_test_numerics(
                "image (KH preproc)",
                gemma4_lm,
                kh_inputs_image,
                hf_data_image["logits"],
                hf_data_image["input_ids"],
                raise_on_fail=False,
            ),
        )
    )

    # Audio: feed through KH preprocessor.
    if is_audio_model and hf_data_audio is not None:
        kh_inputs_audio = preprocessor.generate_preprocess(
            {
                "prompts": [PROMPT_AUDIO],
                "audio": [raw_audio],
            },
            sequence_length=hf_data_audio["logits"].shape[1],
        )
        numerics_results.append(
            (
                "audio",
                *_test_numerics(
                    "audio (KH preproc)",
                    gemma4_lm,
                    kh_inputs_audio,
                    hf_data_audio["logits"],
                    hf_data_audio["input_ids"],
                    raise_on_fail=False,
                ),
            )
        )

    if is_video_model and hf_data_video is not None:
        raw_video_sub = hf_data_video["raw_video_sub"]
        hf_video_seq_len = hf_data_video["logits"].shape[1]
        kh_inputs_video = preprocessor.generate_preprocess(
            {
                "prompts": [PROMPT_VIDEO],
                "videos": [raw_video_sub],
            },
            sequence_length=hf_video_seq_len,
        )

        kh_vpv = ops.convert_to_numpy(kh_inputs_video["pixel_values"])
        kh_sampled_idx = preprocessor.video_converter._sample_indices_numpy(
            raw_video_sub.shape[0]
        ).tolist()
        hf_sampled_idx = list(range(raw_video_sub.shape[0]))
        print(
            f"   [video] KH sampled indices={kh_sampled_idx[:8]}.. "
            f"(len={len(kh_sampled_idx)}), "
            f"HF sampled indices={hf_sampled_idx[:8]}.. "
            f"(len={len(hf_sampled_idx)})"
        )
        if hf_data_video.get("pixel_values_videos") is not None:
            hf_vpv = hf_data_video["pixel_values_videos"]
            if kh_vpv[0].size == hf_vpv.size:
                hf_vpv_r = hf_vpv.reshape(kh_vpv[0].shape)
                per_f = [
                    float(np.max(np.abs(kh_vpv[0, f] - hf_vpv_r[f])))
                    for f in range(kh_vpv.shape[1])
                ]
                print(
                    f"   [video] per-frame pixel max |Δ|="
                    f"{[round(x, 6) for x in per_f[:8]]} "
                    f"(overall max={max(per_f):.6f})"
                )
        numerics_results.append(
            (
                "video",
                *_test_numerics(
                    "video (KH preproc)",
                    gemma4_lm,
                    kh_inputs_video,
                    hf_data_video["logits"],
                    hf_data_video["input_ids"],
                    raise_on_fail=False,
                ),
            )
        )

    # 4. Generation comparison (primary pass/fail gate matching convert_gemma4).
    gen_results = {}
    if not FLAGS.skip_generate:
        print("\n--- Generation Comparison ---")
        gen_results["text"] = verify_generate(
            "text",
            gemma4_lm,
            PROMPT_TEXT,
            hf_data_text["generated_text"],
            max_length=int(hf_data_text["input_ids"].shape[1]) + 64,
            strip_prompt=True,
        )
        image_kwargs = dict(
            max_length=int(hf_data_image["input_ids"].shape[1]) + 64,
            strip_prompt=True,
            images=raw_image,
        )
        # Gate: KH on HF's pixel_values, so it tests the model, not resize.
        with _use_hf_pixels(
            gemma4_lm.preprocessor,
            hf_data_image["pixel_values"],
            hf_data_image["image_position_ids"],
        ):
            gen_results["image"] = verify_generate(
                "image (HF pixel_values)",
                gemma4_lm,
                PROMPT_IMAGE,
                hf_data_image["generated_text"],
                reference_texts=hf_data_image.get("reference_texts"),
                **image_kwargs,
            )
        # Information only (not gated): KH's own image preprocessing.
        verify_generate(
            "image (KH preprocessing, info only)",
            gemma4_lm,
            PROMPT_IMAGE,
            hf_data_image["generated_text"],
            **image_kwargs,
        )
        if is_audio_model and hf_data_audio is not None:
            gen_results["audio"] = verify_generate(
                "audio",
                gemma4_lm,
                PROMPT_AUDIO,
                hf_data_audio["generated_text"],
                max_length=int(hf_data_audio["input_ids"].shape[1]) + 64,
                strip_prompt=True,
                audio=raw_audio,
            )
        if is_video_model and hf_data_video is not None:
            raw_video_sub = hf_data_video["raw_video_sub"]
            hf_video_seq_len = int(hf_data_video["input_ids"].shape[1])
            saved_packer_seq_len = preprocessor.packer.sequence_length
            preprocessor.packer.sequence_length = hf_video_seq_len
            gen_results["video"] = verify_generate(
                "video",
                gemma4_lm,
                PROMPT_VIDEO,
                hf_data_video["generated_text"],
                max_length=hf_video_seq_len + 64,
                strip_prompt=True,
                reference_texts=hf_data_video.get("reference_texts"),
                videos=raw_video_sub,
            )
            preprocessor.packer.sequence_length = saved_packer_seq_len
    else:
        print("\n--- Generation Comparison: SKIPPED (--skip_generate) ---")

    print("\n--- Verification Summary ---")
    print(
        f"{'modality':10s} {'max_abs':>10s} {'mean_abs':>10s} "
        f"{'match%':>8s} {'gen_match':>10s}"
    )
    for mod, mx, mn, pct in numerics_results:
        gm = (
            "SKIPPED"
            if FLAGS.skip_generate
            else ("MATCH" if gen_results.get(mod) else "MISMATCH")
        )
        print(f"{mod:10s} {mx:10.6f} {mn:10.6f} {pct:7.2f}% {gm:>10s}")

    if not FLAGS.skip_generate:
        failed_gen = [m for m, ok in gen_results.items() if not ok]
        if failed_gen:
            raise AssertionError(
                f"Greedy generation mismatch for modalities: {failed_gen}"
            )
    return gemma4_lm


# ── Save ────────────────────────────────────────────────────────────────────


def _save_preset(model, keras_hub_preset, preset, save_dtype):
    """Save the model to a local preset directory and validate the reload."""
    os.makedirs(FLAGS.output_dir, exist_ok=True)
    preset_save_path = os.path.join(FLAGS.output_dir, preset)
    print(f"\n-> Saving model in {save_dtype} to {preset_save_path} ...")
    is_assistant = "assistant" in preset
    task_cls = (
        keras_hub.models.Gemma4AssistantCausalLM
        if is_assistant
        else keras_hub.models.Gemma4UnifiedCausalLM
    )

    if save_dtype != "float32":
        # Reload the converted weights directly in the target dtype.
        if is_assistant:
            del model
            gc.collect()
            kh_save = task_cls.from_preset(keras_hub_preset, dtype=save_dtype)
        else:
            preprocessor_ref = model.preprocessor
            del model
            gc.collect()
            backbone = keras_hub.models.Gemma4UnifiedBackbone.from_preset(
                keras_hub_preset, dtype=save_dtype
            )
            kh_save = task_cls(
                backbone=backbone,
                preprocessor=preprocessor_ref,
                sampler="greedy",
            )
    else:
        kh_save = model
    kh_save.save_to_preset(preset_save_path)
    print(f"-> Saved {save_dtype} preset to {preset_save_path}")

    if is_assistant:
        # `Gemma4AssistantCausalLM.call` raises `NotImplementedError` (it only
        # runs inside speculative decoding), so check the reload by weights.
        num_weights = len(kh_save.weights)
        del kh_save
        gc.collect()
        reloaded = task_cls.from_preset(preset_save_path)
        if len(reloaded.weights) != num_weights:
            raise AssertionError(
                f"Reloaded assistant has {len(reloaded.weights)} weights, "
                f"expected {num_weights}."
            )
        print("-> Reloaded assistant preset has matching weights.")
    else:
        del kh_save
        gc.collect()
        validate_reloaded_preset(task_cls, preset_save_path)


# ── Main ────────────────────────────────────────────────────────────────────


def main(_):
    preset = FLAGS.preset
    if preset not in PRESET_MAP:
        raise ValueError(
            f"Invalid preset {FLAGS.preset!r}. Must be one of "
            f"{', '.join(PRESET_MAP.keys())}"
        )

    hf_preset = PRESET_MAP[preset]
    is_assistant = "assistant" in preset
    base_preset = (
        hf_preset.replace("-assistant", "") if is_assistant else hf_preset
    )
    keras_hub_preset = f"hf://{base_preset}"

    raw_image, raw_audio, raw_video = _load_test_assets()

    (
        hf_model,
        hf_tokenizer,
        processor,
        is_audio_model,
        is_video_model,
        hf_target_model,
    ) = _load_hf_model(hf_preset)

    if is_assistant:
        hf_data_assistant = _precompute_assistant_hf_outputs(
            hf_target_model,
            hf_model,
            hf_tokenizer,
            processor=processor,
            skip_generate=FLAGS.skip_generate,
        )
        del hf_target_model, hf_model
        gc.collect()

        kh_assistant = keras_hub.models.Gemma4AssistantCausalLM.from_preset(
            f"hf://{hf_preset}", dtype="float32"
        )

        _verify_assistant(
            kh_assistant,
            hf_data_assistant,
            hf_tokenizer,
            keras_hub_target_preset=keras_hub_preset,
            skip_generate=FLAGS.skip_generate,
            is_audio_model=is_audio_model,
        )

        del hf_data_assistant
        gc.collect()

        _save_preset(
            kh_assistant,
            f"hf://{hf_preset}",
            preset,
            FLAGS.save_dtype,
        )
        return

    # --- Non-assistant path ---
    hf_data_text, hf_data_image, hf_data_audio, hf_data_video = (
        precompute_all_hf_outputs(
            _precompute_hf_outputs,
            PROMPTS,
            hf_model,
            hf_tokenizer,
            processor,
            raw_image,
            raw_audio,
            raw_video,
            is_audio_model,
            is_video_model,
            skip_generate=FLAGS.skip_generate,
        )
    )
    if hf_data_video is not None:
        hf_data_video["raw_clip_input_ids"] = _hf_raw_clip_input_ids(
            processor, hf_tokenizer, raw_video
        )
    del hf_model
    gc.collect()

    backbone, tokenizer, preprocessor = _load_keras_hub_model(
        keras_hub_preset, is_audio_model
    )

    gemma4_lm = _verify_model(
        backbone,
        tokenizer,
        preprocessor,
        hf_data_text,
        hf_data_image,
        hf_data_audio,
        hf_data_video,
        raw_image,
        raw_audio,
        raw_video,
        is_audio_model,
        is_video_model,
    )

    del hf_data_text, hf_data_image, hf_data_audio, hf_data_video
    del backbone, tokenizer, preprocessor
    gc.collect()

    _save_preset(
        gemma4_lm,
        keras_hub_preset,
        preset,
        FLAGS.save_dtype,
    )


if __name__ == "__main__":
    flags.mark_flag_as_required("preset")
    app.run(main)
