#!/usr/bin/env python3
"""Standalone SoulX-FlashHead comparison runner.

This script does not touch the main chatbot business flow. It directly invokes
the official SoulX-FlashHead inference API and compares:

1. lite + stream + use_face_crop=False
2. pro  + stream + use_face_crop=False
3. lite + stream + use_face_crop=True
4. pro  + stream + use_face_crop=True

One script run handles one image + one audio input. Run it multiple times for
different avatars.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any, Dict, List

import librosa
import numpy as np
import soundfile as sf
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare SoulX-FlashHead configs for one avatar + one audio.")
    parser.add_argument("--flashhead-root", required=True, help="Path to SoulX-FlashHead code repo.")
    parser.add_argument("--ckpt-dir", required=True, help="Path to SoulX-FlashHead checkpoint dir.")
    parser.add_argument("--wav2vec-dir", required=True, help="Path to wav2vec2 dir.")
    parser.add_argument("--image", required=True, help="Input avatar image path.")
    parser.add_argument("--audio", required=True, help="Input audio path.")
    parser.add_argument("--output-dir", required=True, help="Directory for generated mp4 files and summary.")
    parser.add_argument("--label", default="", help="Optional label prefix for output files.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed passed to official pipeline.")
    parser.add_argument("--audio-encode-mode", default="stream", choices=["stream"], help="Only stream mode is tested here.")
    parser.add_argument(
        "--trim-seconds",
        type=float,
        default=0.0,
        help="If > 0, only use the first N seconds of the input audio to keep compare runs short.",
    )
    return parser.parse_args()


def ensure_paths(args: argparse.Namespace) -> Dict[str, Path]:
    paths = {
        "flashhead_root": Path(args.flashhead_root).resolve(),
        "ckpt_dir": Path(args.ckpt_dir).resolve(),
        "wav2vec_dir": Path(args.wav2vec_dir).resolve(),
        "image": Path(args.image).resolve(),
        "audio": Path(args.audio).resolve(),
        "output_dir": Path(args.output_dir).resolve(),
    }
    for key in ("flashhead_root", "ckpt_dir", "wav2vec_dir", "image", "audio"):
        if not paths[key].exists():
            raise FileNotFoundError(f"{key} not found: {paths[key]}")
    paths["output_dir"].mkdir(parents=True, exist_ok=True)
    return paths


def load_flashhead_api(flashhead_root: Path) -> Dict[str, Any]:
    original_cwd = Path.cwd()
    if str(flashhead_root) not in sys.path:
        sys.path.insert(0, str(flashhead_root))
    try:
        os.chdir(str(flashhead_root))
        from flash_head.inference import (
            get_audio_embedding,
            get_base_data,
            get_infer_params,
            get_pipeline,
            run_pipeline,
        )
        from generate_video import save_video
    finally:
        os.chdir(str(original_cwd))

    return {
        "get_audio_embedding": get_audio_embedding,
        "get_base_data": get_base_data,
        "get_infer_params": get_infer_params,
        "get_pipeline": get_pipeline,
        "run_pipeline": run_pipeline,
        "save_video": save_video,
    }


def run_one_config(
    api: Dict[str, Any],
    *,
    flashhead_root: Path,
    ckpt_dir: Path,
    wav2vec_dir: Path,
    image_path: Path,
    audio_path: Path,
    output_path: Path,
    model_type: str,
    use_face_crop: bool,
    base_seed: int,
    audio_encode_mode: str,
    trim_seconds: float,
) -> Dict[str, Any]:
    original_cwd = Path.cwd()
    pipeline = None
    trimmed_audio_path: Path | None = None
    started_at = time.time()
    try:
        os.chdir(str(flashhead_root))
        pipeline_load_started = time.time()
        pipeline = api["get_pipeline"](
            world_size=1,
            ckpt_dir=str(ckpt_dir),
            wav2vec_dir=str(wav2vec_dir),
            model_type=model_type,
        )
        pipeline_load_elapsed = round(time.time() - pipeline_load_started, 3)

        api["get_base_data"](
            pipeline,
            cond_image_path_or_dir=str(image_path),
            base_seed=base_seed,
            use_face_crop=use_face_crop,
        )
        infer_params = api["get_infer_params"]()

        sample_rate = int(infer_params["sample_rate"])
        tgt_fps = int(infer_params["tgt_fps"])
        cached_audio_duration = int(infer_params["cached_audio_duration"])
        frame_num = int(infer_params["frame_num"])
        motion_frames_num = int(infer_params["motion_frames_num"])
        slice_len = frame_num - motion_frames_num

        speech, _ = librosa.load(str(audio_path), sr=sample_rate, mono=True)
        if trim_seconds and trim_seconds > 0:
            speech = speech[: int(sample_rate * trim_seconds)]
            fd, temp_name = tempfile.mkstemp(prefix="soulx_flashhead_compare_", suffix=".wav")
            os.close(fd)
            trimmed_audio_path = Path(temp_name)
            sf.write(str(trimmed_audio_path), speech, sample_rate)
        speech_slice_len = slice_len * sample_rate // tgt_fps
        generated_list = []
        chunk_timings: List[Dict[str, Any]] = []

        if audio_encode_mode != "stream":
            raise ValueError(f"Unsupported audio_encode_mode for this compare script: {audio_encode_mode}")

        cached_audio_length_sum = sample_rate * cached_audio_duration
        audio_end_idx = cached_audio_duration * tgt_fps
        audio_start_idx = audio_end_idx - frame_num
        audio_dq = deque([0.0] * cached_audio_length_sum, maxlen=cached_audio_length_sum)

        remainder = len(speech) % speech_slice_len
        if remainder > 0:
            speech = np.concatenate([speech, np.zeros(speech_slice_len - remainder, dtype=speech.dtype)])
        speech_chunks = speech.reshape(-1, speech_slice_len)

        for chunk_idx, speech_chunk in enumerate(speech_chunks):
            torch.cuda.synchronize()
            chunk_started_at = time.time()
            audio_dq.extend(speech_chunk.tolist())
            audio_array = np.array(audio_dq)
            audio_embedding = api["get_audio_embedding"](pipeline, audio_array, audio_start_idx, audio_end_idx)
            video = api["run_pipeline"](pipeline, audio_embedding)
            video = video[motion_frames_num:]
            torch.cuda.synchronize()
            generated_list.append(video.cpu())
            chunk_timings.append({"chunk": chunk_idx, "elapsed_sec": round(time.time() - chunk_started_at, 3)})

        if not generated_list:
            raise RuntimeError("FlashHead did not generate any video chunks.")

        api["save_video"](
            generated_list,
            str(output_path),
            str(trimmed_audio_path or audio_path),
            fps=tgt_fps,
        )
        return {
            "status": "success",
            "output_path": str(output_path),
            "model_type": model_type,
            "use_face_crop": use_face_crop,
            "audio_encode_mode": audio_encode_mode,
            "trim_seconds": trim_seconds,
            "audio_duration_sec": round(len(speech) / sample_rate, 3),
            "chunk_count": len(chunk_timings),
            "chunk_timings": chunk_timings,
            "pipeline_load_elapsed_sec": pipeline_load_elapsed,
            "total_elapsed_sec": round(time.time() - started_at, 3),
        }
    except Exception as exc:
        return {
            "status": "error",
            "output_path": str(output_path),
            "model_type": model_type,
            "use_face_crop": use_face_crop,
            "audio_encode_mode": audio_encode_mode,
            "trim_seconds": trim_seconds,
            "error": str(exc),
            "traceback_tail": traceback.format_exc()[-4000:],
            "total_elapsed_sec": round(time.time() - started_at, 3),
        }
    finally:
        os.chdir(str(original_cwd))
        if pipeline is not None:
            del pipeline
        if trimmed_audio_path is not None:
            try:
                trimmed_audio_path.unlink(missing_ok=True)
            except Exception:
                pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def main() -> int:
    args = parse_args()
    paths = ensure_paths(args)
    api = load_flashhead_api(paths["flashhead_root"])

    label = args.label.strip() or paths["image"].stem
    combos = [
        ("lite", False),
        ("pro", False),
        ("lite", True),
        ("pro", True),
    ]
    summary: Dict[str, Any] = {
        "label": label,
        "image_path": str(paths["image"]),
        "audio_path": str(paths["audio"]),
        "flashhead_root": str(paths["flashhead_root"]),
        "ckpt_dir": str(paths["ckpt_dir"]),
        "wav2vec_dir": str(paths["wav2vec_dir"]),
        "audio_encode_mode": args.audio_encode_mode,
        "trim_seconds": args.trim_seconds,
        "seed": args.seed,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": [],
    }

    for model_type, use_face_crop in combos:
        suffix = f"{model_type}_stream_facecrop-{int(use_face_crop)}"
        output_path = paths["output_dir"] / f"{label}_{suffix}.mp4"
        print(f"[compare] start {suffix} -> {output_path}", flush=True)
        result = run_one_config(
            api,
            flashhead_root=paths["flashhead_root"],
            ckpt_dir=paths["ckpt_dir"],
            wav2vec_dir=paths["wav2vec_dir"],
            image_path=paths["image"],
            audio_path=paths["audio"],
            output_path=output_path,
            model_type=model_type,
            use_face_crop=use_face_crop,
            base_seed=args.seed,
            audio_encode_mode=args.audio_encode_mode,
            trim_seconds=args.trim_seconds,
        )
        summary["results"].append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)

    summary["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary_path = paths["output_dir"] / f"{label}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[compare] summary -> {summary_path}", flush=True)

    failed = [item for item in summary["results"] if item.get("status") != "success"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
