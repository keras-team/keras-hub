import hashlib
import os
import shutil
import tarfile
import zipfile

import numpy as np


def get_md5_checksum(file_path):
    md5_hash = hashlib.md5()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            md5_hash.update(byte_block)
    return md5_hash.hexdigest()


def _is_within_directory(directory, target):
    abs_directory = os.path.abspath(directory)
    abs_target = os.path.abspath(os.path.join(abs_directory, target))
    try:
        return os.path.commonpath([abs_directory, abs_target]) == abs_directory
    except ValueError:
        return False


def extract_files_from_archive(archive_file_path):
    if archive_file_path.endswith(".tar.gz"):
        with tarfile.open(archive_file_path, "r:gz") as tar:
            for member in tar.getmembers():
                if not _is_within_directory(".", member.name):
                    raise Exception(
                        f"Attempted Path Traversal in Tar File: {member.name}"
                    )
            return tar.extractall()
    elif archive_file_path.endswith(".zip"):
        with zipfile.ZipFile(archive_file_path, "r") as zip_ref:
            for member in zip_ref.infolist():
                if not _is_within_directory(".", member.filename):
                    raise Exception(
                        "Attempted Path Traversal in Zip File: "
                        f"{member.filename}"
                    )
            return zip_ref.extractall()


def download_gcs_file(gcs_uri, destination_file_name):
    """Downloads a file from Google Cloud Storage."""
    try:
        from google.cloud import storage
    except ImportError:
        print(
            "The `google-cloud-storage` package is not installed. "
            "Please install it with `pip install google-cloud-storage` "
            "to download files from Google Cloud Storage."
        )

    storage_client = storage.Client.create_anonymous_client()
    bucket_name = gcs_uri.split("/")[2]
    source_blob_name = "/".join(gcs_uri.split("/")[3:])

    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(source_blob_name)

    # Download the file
    blob.download_to_filename(destination_file_name)


def extract_response(text):
    """Strip the prompt/chat-template prefix from generated text."""
    if "assistant\n" in text:
        return text.split("assistant\n", 1)[1].strip()
    return text.strip()


def count_keras_params(backbone, exclude_name_substrings=()):
    """Count unique parameters (handles tied weights)."""
    from keras import ops

    unique = {
        id(w): w
        for w in backbone.weights
        if not any(sub in w.name for sub in exclude_name_substrings)
    }.values()
    return sum(ops.convert_to_numpy(w).size for w in unique)


def download_with_retry(
    url, cache_dir=None, cache_name=None, timeout=60, retries=3
):
    """Download `url` with retries, optionally caching under `cache_dir`.

    The cache file name defaults to the URL's basename.
    """
    import time
    from urllib.parse import urlparse

    import requests

    cache_path = None
    if cache_dir is not None:
        cache_name = cache_name or os.path.basename(urlparse(url).path)
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, cache_name)
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                return f.read()

    last_err = None
    for attempt in range(1, retries + 1):
        try:
            # Some asset hosts reject requests without a User-Agent.
            response = requests.get(
                url,
                timeout=timeout,
                headers={"User-Agent": "keras-hub-checkpoint-conversion"},
            )
            response.raise_for_status()
            data = response.content
            if cache_path is not None:
                with open(cache_path, "wb") as f:
                    f.write(data)
            return data
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(2 * attempt)
    raise last_err


def load_test_image(url, cache_dir=None, cache_name=None, timeout=30):
    """Download an image URL and return an RGB `PIL.Image`."""
    from io import BytesIO

    from PIL import Image

    data = download_with_retry(
        url, cache_dir=cache_dir, cache_name=cache_name, timeout=timeout
    )
    return Image.open(BytesIO(data)).convert("RGB")


def download_test_video(
    url, cache_dir=None, cache_name=None, timeout=60, raise_on_error=False
):
    """Download a video URL and decode it to `(T, H, W, C)` uint8 frames."""
    from io import BytesIO

    try:
        import av
    except ImportError:
        if raise_on_error:
            raise
        print(
            "Warning: PyAV not installed; skipping video download. "
            "Install with `pip install av`."
        )
        return None
    try:
        data = download_with_retry(
            url, cache_dir=cache_dir, cache_name=cache_name, timeout=timeout
        )
        container = av.open(BytesIO(data))
        frames = [
            f.to_ndarray(format="rgb24") for f in container.decode(video=0)
        ]
        return np.stack(frames)
    except Exception as exc:
        if raise_on_error:
            raise
        print(
            f"Warning: could not download test video ({exc}); "
            "skipping video verification."
        )
        return None


def load_audio_waveform(path, target_sr=16000, fallback_silence_seconds=None):
    """Load an audio file and resample to `target_sr` Hz."""
    import soundfile as sf

    try:
        raw_audio, sr = sf.read(path)
        if sr != target_sr:
            from scipy import signal

            raw_audio = signal.resample(
                raw_audio, int(len(raw_audio) * target_sr / sr)
            )
        return raw_audio
    except Exception as exc:
        if fallback_silence_seconds is None:
            raise
        print(f"Warning: could not read audio ({exc}), using silence.")
        return np.zeros(
            (target_sr * fallback_silence_seconds,), dtype=np.float32
        )


def ensure_bos_prefix(hf_inputs, bos_id, update_mm_token_type_ids=True):
    """Prepend `bos_id` to `hf_inputs['input_ids']` if not already present."""
    import torch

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
        if update_mm_token_type_ids and "mm_token_type_ids" in hf_inputs:
            mm_pad = torch.zeros(
                (hf_inputs["mm_token_type_ids"].shape[0], 1),
                dtype=hf_inputs["mm_token_type_ids"].dtype,
                device=hf_inputs["mm_token_type_ids"].device,
            )
            hf_inputs["mm_token_type_ids"] = torch.cat(
                [mm_pad, hf_inputs["mm_token_type_ids"]], dim=1
            )
    return hf_inputs


def verify_token_ids(label, preprocessor, prompt, hf_token_ids, **media_kwargs):
    """Assert KH-preprocessed token IDs match HF token IDs for any modality."""
    from keras import ops

    kh_inputs = preprocessor.generate_preprocess(
        {"prompts": [prompt], **{k: [v] for k, v in media_kwargs.items()}},
        sequence_length=hf_token_ids.shape[1],
    )
    kh_token_ids = ops.convert_to_numpy(kh_inputs["token_ids"])
    np.testing.assert_array_equal(kh_token_ids, hf_token_ids)
    print(f"✓ [{label}] Token IDs match.")


def verify_generate(
    label,
    kh_model,
    prompt,
    hf_generated_text,
    max_length=2048 + 64,
    strip_prompt=False,
    prompt_markers=("<start_of_turn>model\n", "<|turn>model\n"),
    assistant_model=None,
    reference_texts=None,
    **media_kwargs,
):
    """Run KH `.generate()` and compare output against HF-generated text.

    `reference_texts` optionally maps a label to another HF generation that
    is only logged against the KH output.
    """
    generate_kwargs = {"max_length": max_length}
    if strip_prompt:
        generate_kwargs["strip_prompt"] = True
    if assistant_model is not None:
        generate_kwargs["assistant_model"] = assistant_model
    kh_output = kh_model.generate(
        {"prompts": [prompt], **{k: [v] for k, v in media_kwargs.items()}},
        **generate_kwargs,
    )
    kh_text = kh_output[0] if isinstance(kh_output, list) else kh_output

    if not strip_prompt and isinstance(kh_text, str):
        if kh_text.startswith(prompt):
            kh_text = kh_text[len(prompt) :]
        else:
            for marker in prompt_markers:
                idx = kh_text.rfind(marker)
                if idx != -1:
                    kh_text = kh_text[idx + len(marker) :]
                    break

    matched = str(kh_text).strip() == (hf_generated_text or "").strip()
    if strip_prompt:
        print(f"\n[{label}]🔶 HF generate output: {hf_generated_text!r}")
        print(f"[{label}]🔶 KH generate output: {kh_text!r} (match={matched})")
    else:
        print(f"\n[{label}]🔶 HF generate output:\n  {hf_generated_text}")
        print(f"[{label}]🔶 KH generate output:\n  {kh_text}")
    if not matched:
        kh, hf = str(kh_text).strip(), (hf_generated_text or "").strip()
        index = next(
            (i for i, (a, b) in enumerate(zip(kh, hf)) if a != b),
            min(len(kh), len(hf)),
        )
        print(f"[{label}]   first divergence at character {index}")
    # Information only: other HF reference generations (not part of `matched`).
    for name, text in (reference_texts or {}).items():
        same = str(kh_text).strip() == (text or "").strip()
        print(f"[{label}]   info: KH vs HF {name}: match={same} ({text!r})")
    return matched


def precompute_all_hf_outputs(
    precompute_fn,
    prompts,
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
    """Run HF forward passes for all applicable modalities and return
    results.

    Args:
        precompute_fn: The script's per-prompt HF runner,
            `precompute_fn(hf_model, hf_tokenizer, processor, prompt,
            raw_image, raw_audio=None, raw_video=None, skip_generate=False)`.
        prompts: dict with the `"text"`, `"image"`, `"audio"` and `"video"`
            prompts.

    Returns:
        `(hf_data_text, hf_data_image, hf_data_audio, hf_data_video)`; the
        audio and video entries are `None` when the modality is skipped.
    """
    print("-> Precomputing HF outputs for text prompt...")
    hf_data_text = precompute_fn(
        hf_model,
        hf_tokenizer,
        processor,
        prompts["text"],
        raw_image=None,
        skip_generate=skip_generate,
    )

    print("-> Precomputing HF outputs for image prompt...")
    hf_data_image = precompute_fn(
        hf_model,
        hf_tokenizer,
        processor,
        prompts["image"],
        raw_image,
        skip_generate=skip_generate,
    )

    hf_data_audio = None
    if is_audio_model:
        print("-> Precomputing HF outputs for audio prompt...")
        hf_data_audio = precompute_fn(
            hf_model,
            hf_tokenizer,
            processor,
            prompts["audio"],
            raw_image=None,
            raw_audio=raw_audio,
            skip_generate=skip_generate,
        )

    hf_data_video = None
    if is_video_model and raw_video is not None:
        print("-> Precomputing HF outputs for video prompt...")
        # Pre-subsample to processor's expected frame count so that HF stores
        # frames_indices = [0, 1, ..., N-1].  When KH also receives these same
        # N frames it uses sequential indices for timestamps, so both pipelines
        # produce identical timestamp tokens (i / fps for i in 0..N-1).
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
        hf_data_video = precompute_fn(
            hf_model,
            hf_tokenizer,
            processor,
            prompts["video"],
            raw_image=None,
            raw_audio=None,
            raw_video=raw_video_hf,
            skip_generate=skip_generate,
        )
        # Store subsampled frames (channels-last) for KH verification.
        hf_data_video["raw_video_sub"] = raw_video_sub

    return hf_data_text, hf_data_image, hf_data_audio, hf_data_video


def test_parameter_count(keras_backbone, hf_param_count):
    print("\n" + "=" * 50)
    print("PARAMETER COUNT COMPARISON")
    print("=" * 50)
    keras_params = count_keras_params(keras_backbone)
    print(f"\n  KerasHub params: {keras_params:,}")
    print(f"  HF params:       {hf_param_count:,}")
    assert keras_params == hf_param_count, (
        f"Parameter count mismatch: keras={keras_params}, hf={hf_param_count}"
    )
    print("  Parameter counts match.")


def save_preset(keras_model, preset_name):
    """Save the model to ``./<preset_name>`` and return the path."""
    preset_path = f"./{preset_name}"
    if os.path.exists(preset_path):
        print(f"\n-> Removing existing preset at {preset_path}...")
        shutil.rmtree(preset_path)
    print(f"-> Saving KerasHub preset to {preset_path}...")
    keras_model.save_to_preset(preset_path)
    print(f"  Preset saved to {preset_path}")
    return preset_path


def validate_reloaded_preset(model_cls, preset_path):
    """Reload the saved artifact and run a forward sanity check."""
    from keras import ops

    print("\n" + "=" * 50)
    print("SAVE/RELOAD VALIDATION")
    print("=" * 50)
    reloaded = model_cls.from_preset(preset_path)
    preprocessed = reloaded.preprocessor.generate_preprocess(
        ["What is the capital of France?"], sequence_length=8
    )
    logits = ops.convert_to_numpy(reloaded(preprocessed))
    assert np.isfinite(logits).all(), (
        "reloaded model produced non-finite logits"
    )
    print("  Reloaded preset produces finite logits.")
