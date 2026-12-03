"""Convert Gemma4 Unified HuggingFace checkpoints to KerasHub preset format.

Usage:
python tools/checkpoint_conversion/convert_gemma4_unified_hf_checkpoints.py \
    --preset gemma4_unified_instruct_12b \
    --save_dtype bfloat16
"""

import gc
import os
import random
from io import BytesIO

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import requests
import torch
from absl import app
from absl import flags
from keras import ops
from PIL import Image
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
    "<start_of_turn>user\nWhat is the capital of France?"
    "<end_of_turn>\n<start_of_turn>model\n"
)

# Image prompt.
PROMPT_IMAGE = (
    "<start_of_turn>user\n\n<|image|>\nWhat is in this image?"
    "<end_of_turn>\n<start_of_turn>model\n"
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


FLAGS = flags.FLAGS
flags.DEFINE_string(
    "preset", None, f"Must be one of {','.join(PRESET_MAP.keys())}"
)
flags.DEFINE_string(
    "save_dtype",
    "bfloat16",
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


def _download_with_retry(url, cache_name, timeout=60, retries=3):
    """Download `url` with retries, caching locally under `--output_dir`."""
    import time

    cache_dir = os.path.join(FLAGS.output_dir, ".asset_cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, cache_name)
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return f.read()
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            data = response.content
            with open(cache_path, "wb") as f:
                f.write(data)
            return data
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(2 * attempt)
    raise last_err


def _load_test_image():
    data = _download_with_retry(IMAGE_URL, "coco_000000039769.jpg", timeout=30)
    return Image.open(BytesIO(data)).convert("RGB")


def _download_test_video():
    """Download test clip and decode to (T, H, W, C) uint8."""
    try:
        import av
    except ImportError:
        print("Warning: PyAV not installed; skipping video download.")
        return None
    data = _download_with_retry(
        VIDEO_URL, "Big_Buck_Bunny_360_10s_1MB.mp4", timeout=60
    )
    container = av.open(BytesIO(data))
    frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    return np.stack(frames)


def _count_hf_params(hf_model):
    param_names = {name for name, _ in hf_model.named_parameters()}
    num_params = sum(param.numel() for param in hf_model.parameters())
    num_buffers = sum(
        value.numel()
        for name, value in hf_model.state_dict().items()
        if name not in param_names and name.endswith(".layer_scalar")
    )
    return num_params + num_buffers


def _count_keras_hub_params(backbone):
    unique_weights = {
        id(weight): weight for weight in backbone.weights
    }.values()
    return sum(weight.numpy().size for weight in unique_weights)


def _load_test_assets():
    """Load image, audio, and video assets for verification."""
    raw_image = _load_test_image()

    import soundfile as sf

    raw_audio, sr = sf.read(AUDIO_FILE_PATH)
    if sr != 16000:
        from scipy import signal

        raw_audio = signal.resample(raw_audio, int(len(raw_audio) * 16000 / sr))

    if FLAGS.video_path:
        import av

        container = av.open(FLAGS.video_path)
        frames = [
            f.to_ndarray(format="rgb24") for f in container.decode(video=0)
        ]
        raw_video = np.stack(frames)
    else:
        raw_video = _download_test_video()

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
            torch_dtype=torch.float32,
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
            torch_dtype=torch.float32,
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
            final_logit_cap,
            hf_target_model,
        )

    hf_model, load_info = AutoModelForMultimodalLM.from_pretrained(
        hf_preset,
        device_map="cpu",
        torch_dtype=torch.float32,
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
        final_logit_cap,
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
    bos_id = hf_tokenizer.bos_token_id
    if bos_id is not None and hf_inputs["input_ids"][0, 0].item() != bos_id:
        bos = torch.full(
            (hf_inputs["input_ids"].shape[0], 1),
            bos_id,
            dtype=hf_inputs["input_ids"].dtype,
            device=hf_inputs["input_ids"].device,
        )
        hf_inputs["input_ids"] = torch.cat([bos, hf_inputs["input_ids"]], dim=1)
        if "attention_mask" in hf_inputs:
            hf_inputs["attention_mask"] = torch.ones_like(
                hf_inputs["input_ids"]
            )
        if "mm_token_type_ids" in hf_inputs:
            mm_pad = torch.zeros(
                (hf_inputs["mm_token_type_ids"].shape[0], 1),
                dtype=hf_inputs["mm_token_type_ids"].dtype,
                device=hf_inputs["mm_token_type_ids"].device,
            )
            hf_inputs["mm_token_type_ids"] = torch.cat(
                [mm_pad, hf_inputs["mm_token_type_ids"]], dim=1
            )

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
    hf_attention_mask = hf_inputs["attention_mask"].detach().cpu().numpy()

    hf_pixel_values = (
        hf_inputs["pixel_values"].detach().cpu().float().numpy()
        if "pixel_values" in hf_inputs
        else None
    )
    hf_image_position_ids = (
        hf_inputs["image_position_ids"].detach().cpu().numpy()
        if "image_position_ids" in hf_inputs
        else None
    )

    if not skip_generate:
        with torch.no_grad():
            generated_ids = hf_model.generate(
                **hf_inputs,
                max_new_tokens=64,
                do_sample=False,
                **extra,
            )
        prompt_length = hf_inputs["input_ids"].shape[1]
        hf_generated_text = hf_tokenizer.decode(
            generated_ids[0, prompt_length:], skip_special_tokens=True
        )
    else:
        hf_generated_text = "(skipped)"

    ret = {
        "logits": hf_logits,
        "input_ids": hf_input_ids,
        "attention_mask": hf_attention_mask,
        "pixel_values": hf_pixel_values,
        "image_position_ids": hf_image_position_ids,
        "generated_text": hf_generated_text,
        "param_count": _count_hf_params(hf_model),
    }

    if "input_features" in hf_inputs:
        ret["input_features"] = (
            hf_inputs["input_features"].detach().cpu().numpy()
        )
    if "mm_token_type_ids" in hf_inputs:
        ret["mm_token_type_ids"] = (
            hf_inputs["mm_token_type_ids"].detach().cpu().numpy()
        )
    if raw_video is not None and pixel_values_videos is not None:
        pv = pixel_values_videos
        ret["num_video_frames"] = int(pv.shape[1])
        # Flatten (num_videos, num_frames, ...) → (num_videos*num_frames, ...)
        # to match KH backbone input shape (batch, num_clips, patches, dim).
        ret["pixel_values_videos"] = (
            pv.flatten(0, 1).detach().cpu().float().numpy()
        )
    if raw_video is not None and video_position_ids is not None:
        vp = video_position_ids
        ret["video_position_ids"] = vp.flatten(0, 1).detach().cpu().numpy()
    return ret


def _precompute_all_hf_outputs(
    hf_model,
    hf_tokenizer,
    processor,
    raw_image,
    raw_audio,
    raw_video,
    is_audio_model,
    is_video_model,
    skip_generate=False,
):
    """Run HF forward passes for all applicable modalities."""
    print("-> Precomputing HF outputs for text prompt...")
    hf_data_text = _precompute_hf_outputs(
        hf_model,
        hf_tokenizer,
        processor,
        PROMPT_TEXT,
        raw_image=None,
        skip_generate=skip_generate,
    )

    print("-> Precomputing HF outputs for image prompt...")
    hf_data_image = _precompute_hf_outputs(
        hf_model,
        hf_tokenizer,
        processor,
        PROMPT_IMAGE,
        raw_image,
        skip_generate=skip_generate,
    )

    hf_data_audio = None
    if is_audio_model:
        print("-> Precomputing HF outputs for audio prompt...")
        hf_data_audio = _precompute_hf_outputs(
            hf_model,
            hf_tokenizer,
            processor,
            PROMPT_AUDIO,
            raw_image=None,
            raw_audio=raw_audio,
            skip_generate=skip_generate,
        )

    hf_data_video = None
    if is_video_model and raw_video is not None:
        print("-> Precomputing HF outputs for video prompt...")
        hf_num_frames = getattr(processor.video_processor, "num_frames", 32)
        T = raw_video.shape[0]
        if T > hf_num_frames:
            sub_indices = np.arange(0, T, T / hf_num_frames).astype(int)[
                :hf_num_frames
            ]
            raw_video_sub = raw_video[sub_indices]
        else:
            raw_video_sub = raw_video
        # HF expects channels-first (T, C, H, W).
        raw_video_hf = np.transpose(raw_video_sub, (0, 3, 1, 2))
        hf_data_video = _precompute_hf_outputs(
            hf_model,
            hf_tokenizer,
            processor,
            PROMPT_VIDEO,
            raw_image=None,
            raw_audio=None,
            raw_video=raw_video_hf,
            skip_generate=skip_generate,
        )
        hf_data_video["raw_video_sub"] = raw_video_sub

    return hf_data_text, hf_data_image, hf_data_audio, hf_data_video


# ── Verification helpers ────────────────────────────────────────────────────


def _test_token_ids(label, preprocessor, prompt, hf_token_ids, **media_kwargs):
    """Assert KH-preprocessed token IDs match HF token IDs."""
    kh_inputs = preprocessor.generate_preprocess(
        {"prompts": [prompt], **{k: [v] for k, v in media_kwargs.items()}},
        sequence_length=hf_token_ids.shape[1],
    )
    kh_token_ids = ops.convert_to_numpy(kh_inputs["token_ids"])
    np.testing.assert_array_equal(kh_token_ids, hf_token_ids)
    print(f"✓ [{label}] Token IDs match.")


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


def _test_generate(
    label,
    kh_model,
    prompt,
    hf_generated_text,
    max_length=2048 + 64,
    assistant_model=None,
    **media_kwargs,
):
    """Run KH .generate() and compare output against HF-generated text."""
    generate_kwargs = {"max_length": max_length, "strip_prompt": True}
    if assistant_model is not None:
        generate_kwargs["assistant_model"] = assistant_model
    kh_output = kh_model.generate(
        {"prompts": [prompt], **{k: [v] for k, v in media_kwargs.items()}},
        **generate_kwargs,
    )
    kh_text = kh_output[0] if isinstance(kh_output, list) else kh_output

    matched = str(kh_text).strip() == (hf_generated_text or "").strip()
    print(f"\n[{label}]🔶 HF generate output: {hf_generated_text!r}")
    print(f"[{label}]🔶 KH generate output: {kh_text!r} (match={matched})")
    return matched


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
        bos_id = hf_tokenizer.bos_token_id
        if (
            bos_id is not None
            and proc_inputs["input_ids"][0, 0].item() != bos_id
        ):
            bos = torch.full(
                (proc_inputs["input_ids"].shape[0], 1),
                bos_id,
                dtype=proc_inputs["input_ids"].dtype,
            )
            proc_inputs["input_ids"] = torch.cat(
                [bos, proc_inputs["input_ids"]], dim=1
            )
            if "attention_mask" in proc_inputs:
                proc_inputs["attention_mask"] = torch.ones_like(
                    proc_inputs["input_ids"]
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


def _count_assistant_params(kh_assistant):
    """Count KH assistant params, excluding token_ordering buffer."""
    unique_weights = {
        id(w): w for w in kh_assistant.weights if "token_ordering" not in w.name
    }.values()
    return sum(w.numpy().size for w in unique_weights)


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
    kh_params = _count_assistant_params(kh_assistant)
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

        gen_ok = _test_generate(
            "assistant-speculative-text",
            kh_target,
            PROMPT_TEXT,
            hf_data.get("generated_text") or "(not available)",
            max_length=int(hf_data["input_ids"].shape[1]) + 64,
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
    kh_params = _count_keras_hub_params(backbone)
    hf_params = hf_data_image["param_count"]
    np.testing.assert_equal(kh_params, hf_params)
    print(f"\n✓ Parameter count: {kh_params:,}")

    # 2. Token ID verification.
    print("\n--- Token ID Verification ---")

    _test_token_ids(
        "text", preprocessor, PROMPT_TEXT, hf_data_text["input_ids"]
    )

    _test_token_ids(
        "image",
        preprocessor,
        PROMPT_IMAGE,
        hf_data_image["input_ids"],
        images=raw_image,
    )

    if is_audio_model and hf_data_audio is not None:
        _test_token_ids(
            "audio",
            preprocessor,
            PROMPT_AUDIO,
            hf_data_audio["input_ids"],
            audio=raw_audio,
        )

    if is_video_model and hf_data_video is not None:
        raw_video_sub = hf_data_video["raw_video_sub"]
        hf_video_seq_len = hf_data_video["input_ids"].shape[1]
        saved_num_frames = preprocessor.num_frames_per_video
        saved_packer_seq_len = preprocessor.packer.sequence_length
        preprocessor.num_frames_per_video = raw_video_sub.shape[0]
        preprocessor.packer.sequence_length = hf_video_seq_len + 1
        _test_token_ids(
            "video",
            preprocessor,
            PROMPT_VIDEO,
            hf_data_video["input_ids"],
            videos=raw_video_sub,
        )
        preprocessor.num_frames_per_video = saved_num_frames
        preprocessor.packer.sequence_length = saved_packer_seq_len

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
        saved_num_frames = preprocessor.num_frames_per_video
        preprocessor.num_frames_per_video = raw_video_sub.shape[0]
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
        preprocessor.num_frames_per_video = saved_num_frames

    # 4. Generation comparison (primary pass/fail gate matching convert_gemma4).
    gen_results = {}
    if not FLAGS.skip_generate:
        print("\n--- Generation Comparison ---")
        gen_results["text"] = _test_generate(
            "text",
            gemma4_lm,
            PROMPT_TEXT,
            hf_data_text["generated_text"],
            max_length=int(hf_data_text["input_ids"].shape[1]) + 64,
        )
        gen_results["image"] = _test_generate(
            "image",
            gemma4_lm,
            PROMPT_IMAGE,
            hf_data_image["generated_text"],
            max_length=int(hf_data_image["input_ids"].shape[1]) + 64,
            images=raw_image,
        )
        if is_audio_model and hf_data_audio is not None:
            gen_results["audio"] = _test_generate(
                "audio",
                gemma4_lm,
                PROMPT_AUDIO,
                hf_data_audio["generated_text"],
                max_length=int(hf_data_audio["input_ids"].shape[1]) + 64,
                audio=raw_audio,
            )
        if is_video_model and hf_data_video is not None:
            raw_video_sub = hf_data_video["raw_video_sub"]
            hf_video_seq_len = int(hf_data_video["input_ids"].shape[1])
            saved_num_frames = preprocessor.num_frames_per_video
            saved_packer_seq_len = preprocessor.packer.sequence_length
            preprocessor.num_frames_per_video = raw_video_sub.shape[0]
            preprocessor.packer.sequence_length = hf_video_seq_len
            gen_results["video"] = _test_generate(
                "video",
                gemma4_lm,
                PROMPT_VIDEO,
                hf_data_video["generated_text"],
                max_length=hf_video_seq_len + 64,
                videos=raw_video_sub,
            )
            preprocessor.num_frames_per_video = saved_num_frames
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
    """Save the model to a local preset directory."""
    os.makedirs(FLAGS.output_dir, exist_ok=True)
    preset_save_path = os.path.join(FLAGS.output_dir, preset)
    print(f"\n-> Saving model in {save_dtype} to {preset_save_path} ...")
    is_assistant = "assistant" in preset

    if save_dtype == "bfloat16":
        if is_assistant:
            del model
            gc.collect()
            kh_save = keras_hub.models.Gemma4AssistantCausalLM.from_preset(
                keras_hub_preset, dtype="bfloat16"
            )
            kh_save.save_to_preset(preset_save_path)
        else:
            preprocessor_ref = model.preprocessor
            del model
            gc.collect()
            backbone_bf16 = keras_hub.models.Gemma4UnifiedBackbone.from_preset(
                keras_hub_preset, dtype="bfloat16"
            )
            kh_save = keras_hub.models.Gemma4UnifiedCausalLM(
                backbone=backbone_bf16,
                preprocessor=preprocessor_ref,
                sampler="greedy",
            )
            kh_save.save_to_preset(preset_save_path)
    else:
        model.save_to_preset(preset_save_path)

    print(f"-> Saved {save_dtype} preset to {preset_save_path}")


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
        final_logit_cap,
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
        _precompute_all_hf_outputs(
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
