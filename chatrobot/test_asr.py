#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Qwen3-ASR 单独时延测试脚本

适配模型：
    /mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/models/speech/Qwen3-ASR-0.6B

测试指标：
1. 模型加载耗时
2. warmup 识别耗时
3. 单条音频 ASR 识别耗时
4. 音频时长
5. RTF = 识别耗时 / 音频时长
6. 平均识别耗时、平均 RTF
7. 输出识别文本，方便检查 ASR 结果是否正确
8. 自动生成 Markdown 和 JSON 测试报告

运行方式：

    测试单个音频：
    python test_ASR.py --audio /path/to/test.wav

    测试一个目录下的所有音频：
    python test_ASR.py --audio_dir /path/to/audio_dir

    不指定音频时，脚本会自动生成一个 3 秒静音 wav 做流程测试：
    python test_ASR.py

安装依赖：
    pip install -U qwen-asr soundfile
"""

import argparse
import json
import platform
import sys
import time
import traceback
import wave
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch


# =========================
# 1. 路径配置
# =========================

PROJECT_ROOT = Path("/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot")
MODEL_ROOT = PROJECT_ROOT / "models" / "speech"

ASR_MODEL_PATH = MODEL_ROOT / "Qwen3-ASR-0.6B"

OUTPUT_DIR = PROJECT_ROOT / "asr_latency_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_MD_PATH = OUTPUT_DIR / "asr_latency_report.md"
REPORT_JSON_PATH = OUTPUT_DIR / "asr_latency_report.json"

DEFAULT_TEST_AUDIO = OUTPUT_DIR / "silent_3s.wav"


# =========================
# 2. 测试参数
# =========================

REPEAT_PER_AUDIO = 3

# language=None 表示自动识别语言；如果只测试中文，可以使用 "Chinese"
DEFAULT_LANGUAGE = "Chinese"

MAX_NEW_TOKENS = 256

USE_FLASH_ATTENTION = False

DEVICE_MAP = "cuda:0" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32


# =========================
# 3. 工具函数
# =========================

def now() -> float:
    return time.perf_counter()


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def print_env_info() -> None:
    print("=" * 100)
    print("环境信息")
    print("=" * 100)
    print(f"Python: {sys.version}")
    print(f"Platform: {platform.platform()}")
    print(f"torch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"CUDA device count: {torch.cuda.device_count()}")
        print(f"CUDA device name: {torch.cuda.get_device_name(0)}")
        print(f"CUDA memory allocated: {torch.cuda.memory_allocated() / 1024 ** 2:.2f} MB")
        print(f"CUDA memory reserved: {torch.cuda.memory_reserved() / 1024 ** 2:.2f} MB")

    print(f"PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"ASR_MODEL_PATH: {ASR_MODEL_PATH}")
    print(f"OUTPUT_DIR: {OUTPUT_DIR}")
    print(f"REPORT_MD_PATH: {REPORT_MD_PATH}")
    print(f"REPORT_JSON_PATH: {REPORT_JSON_PATH}")
    print(f"DEVICE_MAP: {DEVICE_MAP}")
    print(f"DTYPE: {DTYPE}")
    print(f"DEFAULT_LANGUAGE: {DEFAULT_LANGUAGE}")
    print(f"MAX_NEW_TOKENS: {MAX_NEW_TOKENS}")
    print("=" * 100)
    print()


def import_qwen_asr():
    """
    导入 qwen_asr。

    如果失败，请先安装：
        pip install -U qwen-asr
    """

    try:
        from qwen_asr import Qwen3ASRModel
        return Qwen3ASRModel
    except Exception as e:
        print("无法导入 qwen_asr。")
        print()
        print("请先尝试安装：")
        print("    pip install -U qwen-asr")
        print()
        print("原始错误：")
        traceback.print_exc()
        raise e


def get_wav_duration_seconds(audio_path: Path) -> float:
    """
    获取音频时长。
    wav 优先用 wave 读取，其它格式尝试用 soundfile。
    """

    suffix = audio_path.suffix.lower()

    if suffix == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                return frames / float(rate)
        except Exception:
            pass

    try:
        import soundfile as sf
        info = sf.info(str(audio_path))
        return info.frames / float(info.samplerate)
    except Exception:
        print(f"警告：无法读取音频时长: {audio_path}")
        return 0.0


def create_silent_wav(path: Path, duration_seconds: float = 3.0, sample_rate: int = 16000) -> None:
    """
    创建静音 wav，用于没有传入音频时测试流程。
    静音音频只能测试流程和耗时，不能测试识别准确性。
    """

    import numpy as np
    import soundfile as sf

    samples = int(duration_seconds * sample_rate)
    audio = np.zeros(samples, dtype="float32")
    sf.write(str(path), audio, sample_rate)


def collect_audio_files(audio: Optional[str], audio_dir: Optional[str]) -> List[Path]:
    """
    收集待测试音频。
    """

    audio_files: List[Path] = []

    if audio:
        p = Path(audio)
        if not p.exists():
            raise FileNotFoundError(f"音频文件不存在: {p}")
        audio_files.append(p)

    if audio_dir:
        d = Path(audio_dir)
        if not d.exists():
            raise FileNotFoundError(f"音频目录不存在: {d}")

        supported_suffixes = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"}

        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in supported_suffixes:
                audio_files.append(p)

    if not audio_files:
        print("未指定 --audio 或 --audio_dir，自动生成 3 秒静音 wav 用于流程测试。")
        create_silent_wav(DEFAULT_TEST_AUDIO)
        audio_files.append(DEFAULT_TEST_AUDIO)

    return audio_files


def parse_asr_result(result: Any) -> Dict[str, Any]:
    """
    解析 Qwen3-ASR 返回结果。

    兼容：
    - list / tuple
    - object.language / object.text
    - dict
    """

    if isinstance(result, (list, tuple)):
        if len(result) == 0:
            return {
                "language": "",
                "text": "",
                "raw": result,
            }
        item = result[0]
    else:
        item = result

    language = ""
    text = ""

    if hasattr(item, "language"):
        language = str(item.language)

    if hasattr(item, "text"):
        text = str(item.text)

    if isinstance(item, dict):
        language = str(item.get("language", language))
        text = str(item.get("text", text))

    return {
        "language": language,
        "text": text,
        "raw": item,
    }


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def get_cuda_name() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "N/A"


# =========================
# 4. 模型加载
# =========================

def load_model() -> Dict[str, Any]:
    if not ASR_MODEL_PATH.exists():
        raise FileNotFoundError(f"ASR 模型路径不存在: {ASR_MODEL_PATH}")

    Qwen3ASRModel = import_qwen_asr()

    print("=" * 100)
    print("开始加载 Qwen3-ASR 模型")
    print("=" * 100)

    kwargs = {
        "dtype": DTYPE,
        "device_map": DEVICE_MAP,
        "max_new_tokens": MAX_NEW_TOKENS,
    }

    if USE_FLASH_ATTENTION:
        kwargs["attn_implementation"] = "flash_attention_2"

    t0 = now()

    try:
        model = Qwen3ASRModel.from_pretrained(
            str(ASR_MODEL_PATH),
            **kwargs,
        )
    except Exception as e:
        if USE_FLASH_ATTENTION:
            print("FlashAttention 加载失败，尝试关闭 FlashAttention 后重新加载...")
            kwargs.pop("attn_implementation", None)
            model = Qwen3ASRModel.from_pretrained(
                str(ASR_MODEL_PATH),
                **kwargs,
            )
        else:
            raise e

    sync_cuda()
    load_time = now() - t0

    print(f"模型加载完成，耗时: {load_time:.3f} 秒")
    print("=" * 100)
    print()

    return {
        "model": model,
        "load_time": load_time,
    }


# =========================
# 5. 单次 ASR 推理
# =========================

@torch.inference_mode()
def run_asr_once(
    model_bundle: Dict[str, Any],
    audio_path: Path,
    language: Optional[str] = DEFAULT_LANGUAGE,
) -> Dict[str, Any]:

    model = model_bundle["model"]

    audio_duration = get_wav_duration_seconds(audio_path)

    sync_cuda()
    t0 = now()

    results = model.transcribe(
        audio=str(audio_path),
        language=language,
    )

    sync_cuda()
    infer_time = now() - t0

    parsed = parse_asr_result(results)

    rtf = infer_time / audio_duration if audio_duration > 0 else float("inf")

    return {
        "audio_path": str(audio_path),
        "audio_duration": audio_duration,
        "infer_time": infer_time,
        "rtf": rtf,
        "language": parsed["language"],
        "text": parsed["text"],
    }


# =========================
# 6. warmup
# =========================

def warmup(model_bundle: Dict[str, Any], audio_path: Path) -> Dict[str, Any]:
    print("=" * 100)
    print("开始 warmup")
    print("=" * 100)

    result = run_asr_once(
        model_bundle=model_bundle,
        audio_path=audio_path,
        language=DEFAULT_LANGUAGE,
    )

    print(
        f"warmup 完成 | "
        f"infer={result['infer_time']:.3f}s | "
        f"audio={result['audio_duration']:.3f}s | "
        f"RTF={result['rtf']:.3f} | "
        f"language={result['language']} | "
        f"text={result['text']}"
    )

    print()
    return result


# =========================
# 7. 正式测试
# =========================

def run_latency_test(
    model_bundle: Dict[str, Any],
    audio_files: List[Path],
    repeat_per_audio: int,
) -> List[Dict[str, Any]]:

    results: List[Dict[str, Any]] = []

    print("=" * 100)
    print("开始正式 ASR 时延测试")
    print("=" * 100)

    for audio_idx, audio_path in enumerate(audio_files, start=1):
        audio_duration = get_wav_duration_seconds(audio_path)

        print()
        print("-" * 100)
        print(f"音频 {audio_idx}/{len(audio_files)}")
        print(f"路径: {audio_path}")
        print(f"时长: {audio_duration:.3f} 秒")
        print("-" * 100)

        for repeat_idx in range(1, repeat_per_audio + 1):
            try:
                result = run_asr_once(
                    model_bundle=model_bundle,
                    audio_path=audio_path,
                    language=DEFAULT_LANGUAGE,
                )

                result["audio_idx"] = audio_idx
                result["repeat_idx"] = repeat_idx

                results.append(result)

                print(
                    f"[{repeat_idx}/{repeat_per_audio}] "
                    f"infer={result['infer_time']:.3f}s | "
                    f"audio={result['audio_duration']:.3f}s | "
                    f"RTF={result['rtf']:.3f} | "
                    f"language={result['language']} | "
                    f"text={result['text']}"
                )

            except Exception as e:
                print(f"[{repeat_idx}/{repeat_per_audio}] 识别失败: {repr(e)}")
                traceback.print_exc()

    print()
    return results


# =========================
# 8. 写入报告
# =========================

def write_asr_report(results: List[Dict[str, Any]], load_time: float, warmup_result: Optional[Dict[str, Any]]) -> None:
    """
    将 ASR 测试结果写入 Markdown 和 JSON 文档。
    """

    report_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if not results:
        md = f"""# Qwen3-ASR 时延测试报告

生成时间：{report_time}

## 测试结论

没有成功的测试结果，请检查模型路径、音频路径或运行日志。

## 环境信息

- Python：`{sys.version}`
- Platform：`{platform.platform()}`
- PyTorch：`{torch.__version__}`
- CUDA available：`{torch.cuda.is_available()}`
- CUDA device：`{get_cuda_name()}`
- ASR 模型路径：`{ASR_MODEL_PATH}`
- 输出目录：`{OUTPUT_DIR}`
"""
        REPORT_MD_PATH.write_text(md, encoding="utf-8")
        REPORT_JSON_PATH.write_text(json.dumps([], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Markdown 报告已保存: {REPORT_MD_PATH}")
        print(f"JSON 结果已保存: {REPORT_JSON_PATH}")
        return

    infer_times = [safe_float(r.get("infer_time")) for r in results]
    audio_durations = [safe_float(r.get("audio_duration")) for r in results]
    rtfs = [safe_float(r.get("rtf")) for r in results if r.get("rtf") != float("inf")]

    total_infer = sum(infer_times)
    total_audio = sum(audio_durations)

    avg_infer = sum(infer_times) / len(infer_times)
    min_infer = min(infer_times)
    max_infer = max(infer_times)

    avg_audio = sum(audio_durations) / len(audio_durations)

    avg_rtf = sum(rtfs) / len(rtfs) if rtfs else float("inf")
    min_rtf = min(rtfs) if rtfs else float("inf")
    max_rtf = max(rtfs) if rtfs else float("inf")
    overall_rtf = total_infer / total_audio if total_audio > 0 else float("inf")

    md_lines = []

    md_lines.append("# Qwen3-ASR 时延测试报告")
    md_lines.append("")
    md_lines.append(f"生成时间：{report_time}")
    md_lines.append("")
    md_lines.append("## 一、测试环境")
    md_lines.append("")
    md_lines.append(f"- Python：`{sys.version}`")
    md_lines.append(f"- Platform：`{platform.platform()}`")
    md_lines.append(f"- PyTorch：`{torch.__version__}`")
    md_lines.append(f"- CUDA available：`{torch.cuda.is_available()}`")
    md_lines.append(f"- CUDA device：`{get_cuda_name()}`")
    md_lines.append(f"- ASR 模型路径：`{ASR_MODEL_PATH}`")
    md_lines.append(f"- 输出目录：`{OUTPUT_DIR}`")
    md_lines.append(f"- 识别语言：`{DEFAULT_LANGUAGE}`")
    md_lines.append(f"- max_new_tokens：`{MAX_NEW_TOKENS}`")
    md_lines.append(f"- device_map：`{DEVICE_MAP}`")
    md_lines.append(f"- dtype：`{DTYPE}`")
    md_lines.append("")

    md_lines.append("## 二、总体结果")
    md_lines.append("")
    md_lines.append("| 指标 | 数值 |")
    md_lines.append("|---|---:|")
    md_lines.append(f"| 模型加载耗时 | {load_time:.3f} 秒 |")
    md_lines.append(f"| 成功测试次数 | {len(results)} |")

    if warmup_result:
        md_lines.append(f"| warmup 识别耗时 | {safe_float(warmup_result.get('infer_time')):.3f} 秒 |")
        md_lines.append(f"| warmup 音频时长 | {safe_float(warmup_result.get('audio_duration')):.3f} 秒 |")
        md_lines.append(f"| warmup RTF | {safe_float(warmup_result.get('rtf')):.3f} |")

    md_lines.append(f"| 首次正式识别耗时 | {infer_times[0]:.3f} 秒 |")
    md_lines.append(f"| 平均识别耗时 | {avg_infer:.3f} 秒 |")
    md_lines.append(f"| 最短识别耗时 | {min_infer:.3f} 秒 |")
    md_lines.append(f"| 最长识别耗时 | {max_infer:.3f} 秒 |")
    md_lines.append(f"| 平均音频时长 | {avg_audio:.3f} 秒 |")
    md_lines.append(f"| 平均 RTF | {avg_rtf:.3f} |")
    md_lines.append(f"| 最小 RTF | {min_rtf:.3f} |")
    md_lines.append(f"| 最大 RTF | {max_rtf:.3f} |")
    md_lines.append(f"| 总识别耗时 | {total_infer:.3f} 秒 |")
    md_lines.append(f"| 总音频时长 | {total_audio:.3f} 秒 |")
    md_lines.append(f"| 整体 RTF | {overall_rtf:.3f} |")
    md_lines.append("")

    md_lines.append("## 三、RTF 说明")
    md_lines.append("")
    md_lines.append("RTF = 识别耗时 / 音频时长。")
    md_lines.append("")
    md_lines.append("- RTF < 1：快于实时识别")
    md_lines.append("- RTF = 1：接近实时识别")
    md_lines.append("- RTF > 1：慢于实时识别")
    md_lines.append("")

    md_lines.append("## 四、逐条音频测试结果")
    md_lines.append("")
    md_lines.append("| 序号 | 音频编号 | 重复轮次 | 音频路径 | 音频时长/s | 识别耗时/s | RTF | 语言 | 识别文本 |")
    md_lines.append("|---:|---:|---:|---|---:|---:|---:|---|---|")

    for idx, r in enumerate(results, start=1):
        text = str(r.get("text", "")).replace("\n", " ").replace("|", "\\|")
        audio_path = str(r.get("audio_path", "")).replace("|", "\\|")
        language = str(r.get("language", "")).replace("|", "\\|")

        md_lines.append(
            f"| {idx} "
            f"| {r.get('audio_idx', '')} "
            f"| {r.get('repeat_idx', '')} "
            f"| `{audio_path}` "
            f"| {safe_float(r.get('audio_duration')):.3f} "
            f"| {safe_float(r.get('infer_time')):.3f} "
            f"| {safe_float(r.get('rtf')):.3f} "
            f"| {language} "
            f"| {text} |"
        )

    md_lines.append("")
    md_lines.append("## 五、简要结论")
    md_lines.append("")

    if overall_rtf < 1:
        md_lines.append(f"本次 ASR 整体 RTF 为 **{overall_rtf:.3f}**，说明识别速度快于实时语音输入。")
    elif overall_rtf < 1.5:
        md_lines.append(f"本次 ASR 整体 RTF 为 **{overall_rtf:.3f}**，整体接近实时，但仍有一定延迟。")
    else:
        md_lines.append(f"本次 ASR 整体 RTF 为 **{overall_rtf:.3f}**，说明识别速度慢于实时，后续需要重点优化。")

    md_lines.append("")
    md_lines.append("如果前端采用 VAD 后整段识别，则用户实际等待时间大致由：VAD 等待时间 + ASR 识别耗时 + 后续 LLM/TTS 耗时共同决定。")

    REPORT_MD_PATH.write_text("\n".join(md_lines), encoding="utf-8")

    json_data = {
        "report_time": report_time,
        "model_path": str(ASR_MODEL_PATH),
        "output_dir": str(OUTPUT_DIR),
        "report_md_path": str(REPORT_MD_PATH),
        "report_json_path": str(REPORT_JSON_PATH),
        "load_time": load_time,
        "warmup": warmup_result,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": get_cuda_name(),
            "device_map": DEVICE_MAP,
            "dtype": str(DTYPE),
            "language": DEFAULT_LANGUAGE,
            "max_new_tokens": MAX_NEW_TOKENS,
        },
        "summary": {
            "success_count": len(results),
            "first_infer_time": infer_times[0],
            "avg_infer_time": avg_infer,
            "min_infer_time": min_infer,
            "max_infer_time": max_infer,
            "avg_audio_duration": avg_audio,
            "avg_rtf": avg_rtf,
            "min_rtf": min_rtf,
            "max_rtf": max_rtf,
            "total_infer_time": total_infer,
            "total_audio_duration": total_audio,
            "overall_rtf": overall_rtf,
        },
        "results": results,
    }

    REPORT_JSON_PATH.write_text(
        json.dumps(json_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print()
    print(f"Markdown 报告已保存: {REPORT_MD_PATH}")
    print(f"JSON 结果已保存: {REPORT_JSON_PATH}")


# =========================
# 9. 总结
# =========================

def summarize(results: List[Dict[str, Any]], load_time: float, warmup_result: Optional[Dict[str, Any]]) -> None:
    print("=" * 100)
    print("测试总结")
    print("=" * 100)

    if not results:
        print("没有成功的测试结果。")
        write_asr_report(results, load_time, warmup_result)
        return

    infer_times = [r["infer_time"] for r in results]
    audio_durations = [r["audio_duration"] for r in results]
    rtfs = [r["rtf"] for r in results if r["rtf"] != float("inf")]

    total_infer = sum(infer_times)
    total_audio = sum(audio_durations)

    print(f"模型加载耗时: {load_time:.3f} 秒")
    print(f"成功测试次数: {len(results)}")
    print()
    print(f"首次正式识别耗时: {infer_times[0]:.3f} 秒")
    print(f"平均识别耗时: {sum(infer_times) / len(infer_times):.3f} 秒")
    print(f"最短识别耗时: {min(infer_times):.3f} 秒")
    print(f"最长识别耗时: {max(infer_times):.3f} 秒")
    print()
    print(f"平均音频时长: {sum(audio_durations) / len(audio_durations):.3f} 秒")

    if rtfs:
        print(f"平均 RTF: {sum(rtfs) / len(rtfs):.3f}")
        print(f"最小 RTF: {min(rtfs):.3f}")
        print(f"最大 RTF: {max(rtfs):.3f}")

    print()
    print(f"总识别耗时: {total_infer:.3f} 秒")
    print(f"总音频时长: {total_audio:.3f} 秒")

    if total_audio > 0:
        print(f"整体 RTF: {total_infer / total_audio:.3f}")

    print()
    print("RTF 说明：")
    print("  RTF = 识别耗时 / 音频时长")
    print("  RTF < 1：快于实时识别")
    print("  RTF = 1：接近实时识别")
    print("  RTF > 1：慢于实时识别")
    print("=" * 100)

    write_asr_report(results, load_time, warmup_result)


# =========================
# 10. 命令行参数
# =========================

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Qwen3-ASR-0.6B latency test")

    parser.add_argument(
        "--audio",
        type=str,
        default=None,
        help="单个音频文件路径，例如 /path/to/test.wav",
    )

    parser.add_argument(
        "--audio_dir",
        type=str,
        default=None,
        help="音频目录路径，会递归测试 wav/mp3/flac/m4a/ogg/aac",
    )

    parser.add_argument(
        "--repeat",
        type=int,
        default=REPEAT_PER_AUDIO,
        help="每条音频重复测试次数，默认 3",
    )

    parser.add_argument(
        "--language",
        type=str,
        default=DEFAULT_LANGUAGE,
        help='识别语言，默认 Chinese；如果想自动识别，可以传 "auto"',
    )

    return parser


# =========================
# 11. 主函数
# =========================

def main():
    global DEFAULT_LANGUAGE

    parser = build_arg_parser()
    args = parser.parse_args()

    if args.language.lower() == "auto":
        DEFAULT_LANGUAGE = None
    else:
        DEFAULT_LANGUAGE = args.language

    print_env_info()

    audio_files = collect_audio_files(
        audio=args.audio,
        audio_dir=args.audio_dir,
    )

    print("待测试音频：")
    for p in audio_files:
        print(f"  - {p}")
    print()

    model_bundle = load_model()

    warmup_audio = audio_files[0]
    warmup_result = None

    try:
        warmup_result = warmup(model_bundle, warmup_audio)
    except Exception:
        print("warmup 失败，但继续尝试正式测试。")
        traceback.print_exc()

    results = run_latency_test(
        model_bundle=model_bundle,
        audio_files=audio_files,
        repeat_per_audio=args.repeat,
    )

    summarize(
        results=results,
        load_time=model_bundle["load_time"],
        warmup_result=warmup_result,
    )


if __name__ == "__main__":
    main()