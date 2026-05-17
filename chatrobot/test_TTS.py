#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Qwen3-TTS 单独时延测试脚本

适配模型：
- Qwen3-TTS-12Hz-0.6B-CustomVoice

测试指标：
1. 模型加载耗时
2. warmup 推理耗时
3. 每句话推理耗时
4. 音频保存耗时
5. 音频时长
6. RTF = 推理耗时 / 音频时长
7. 平均推理耗时、平均 RTF
8. 自动生成 Markdown 和 JSON 测试报告

运行：
    python test_TTS.py

如果 import qwen_tts 失败，请先在 Qwen3-TTS-src 目录执行：
    pip install -e .
"""

import json
import platform
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch


# =========================
# 1. 路径配置
# =========================

PROJECT_ROOT = Path("/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot")
MODEL_ROOT = PROJECT_ROOT / "models" / "speech"

QWEN3_TTS_REPO_PATH = MODEL_ROOT / "Qwen3-TTS"
QWEN3_TTS_SRC_PATH = MODEL_ROOT / "Qwen3-TTS-src"

QWEN3_TTS_BASE_PATH = MODEL_ROOT / "Qwen3-TTS-12Hz-0.6B-Base"
QWEN3_TTS_CUSTOM_PATH = MODEL_ROOT / "Qwen3-TTS-12Hz-0.6B-CustomVoice"

MODEL_PATH = QWEN3_TTS_CUSTOM_PATH

OUTPUT_DIR = PROJECT_ROOT / "tts_latency_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_MD_PATH = OUTPUT_DIR / "tts_latency_report.md"
REPORT_JSON_PATH = OUTPUT_DIR / "tts_latency_report.json"


# =========================
# 2. 测试参数
# =========================

TEST_TEXTS = [
    "你好，我是你的陪伴机器人，今天感觉怎么样？",
    "今天天气不错，我们可以聊聊天，也可以听一段轻松的音乐。",
    "如果你感觉胸口闷、头晕或者呼吸不舒服，请及时告诉我，我会帮你联系家人或护理人员。",
    "我记得你之前说过喜欢听川剧和老歌，今天要不要听一段轻松一点的内容？",
]

REPEAT_PER_TEXT = 3

DEFAULT_LANGUAGE = "Chinese"
DEFAULT_SPEAKER = "Vivian"
DEFAULT_INSTRUCT = "用自然、亲切、适合陪伴老人的语气说"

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


def get_cuda_name() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "N/A"


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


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
    print(f"MODEL_PATH: {MODEL_PATH}")
    print(f"QWEN3_TTS_SRC_PATH: {QWEN3_TTS_SRC_PATH}")
    print(f"OUTPUT_DIR: {OUTPUT_DIR}")
    print(f"REPORT_MD_PATH: {REPORT_MD_PATH}")
    print(f"REPORT_JSON_PATH: {REPORT_JSON_PATH}")
    print(f"DEVICE_MAP: {DEVICE_MAP}")
    print(f"DTYPE: {DTYPE}")
    print("=" * 100)
    print()


def import_qwen_tts():
    """
    尝试导入 qwen_tts。

    优先使用当前环境已安装的 qwen_tts。
    如果没有安装，则尝试把 Qwen3-TTS-src 加入 sys.path。
    """

    try:
        from qwen_tts import Qwen3TTSModel
        return Qwen3TTSModel
    except Exception as e1:
        print("直接 import qwen_tts 失败，开始尝试加入本地 Qwen3-TTS-src 到 sys.path...")
        print(f"第一次失败原因: {repr(e1)}")

    if QWEN3_TTS_SRC_PATH.exists():
        sys.path.insert(0, str(QWEN3_TTS_SRC_PATH))

    try:
        from qwen_tts import Qwen3TTSModel
        return Qwen3TTSModel
    except Exception as e2:
        print()
        print("仍然无法导入 qwen_tts。")
        print("请先执行下面命令安装本地源码包：")
        print()
        print(f"cd {QWEN3_TTS_SRC_PATH}")
        print("pip install -e .")
        print()
        print("第二次失败原因：")
        traceback.print_exc()
        raise e2


def save_wav(wavs: Any, sr: int, output_path: Path) -> float:
    """
    保存 wav，并返回音频时长。

    Qwen3TTSModel.generate_custom_voice() 通常返回：
        wavs, sr

    wavs 一般是 list[np.ndarray] 或类似结构。
    """

    import numpy as np
    import soundfile as sf

    if isinstance(wavs, (list, tuple)):
        wav = wavs[0]
    else:
        wav = wavs

    if torch.is_tensor(wav):
        wav = wav.detach().cpu().float().numpy()

    wav = np.asarray(wav)
    wav = np.squeeze(wav)

    sf.write(str(output_path), wav, sr)

    audio_duration = len(wav) / float(sr)
    return audio_duration


# =========================
# 4. 模型加载
# =========================

def load_model() -> Dict[str, Any]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"模型路径不存在: {MODEL_PATH}")

    Qwen3TTSModel = import_qwen_tts()

    print("=" * 100)
    print("开始加载 Qwen3-TTS 模型")
    print("=" * 100)

    t0 = now()

    kwargs = {
        "device_map": DEVICE_MAP,
        "dtype": DTYPE,
    }

    if USE_FLASH_ATTENTION:
        kwargs["attn_implementation"] = "flash_attention_2"

    try:
        model = Qwen3TTSModel.from_pretrained(
            str(MODEL_PATH),
            **kwargs,
        )
    except Exception as e:
        if USE_FLASH_ATTENTION:
            print("FlashAttention 加载失败，尝试关闭 FlashAttention 后重新加载...")
            kwargs.pop("attn_implementation", None)
            model = Qwen3TTSModel.from_pretrained(
                str(MODEL_PATH),
                **kwargs,
            )
        else:
            raise e

    sync_cuda()
    load_time = now() - t0

    print(f"模型加载完成，耗时: {load_time:.3f} 秒")

    speaker = DEFAULT_SPEAKER
    supported_speakers = []
    supported_languages = []

    try:
        supported_speakers = model.get_supported_speakers()
        print(f"支持的 speakers: {supported_speakers}")

        if isinstance(supported_speakers, (list, tuple)) and supported_speakers:
            if DEFAULT_SPEAKER not in supported_speakers:
                speaker = supported_speakers[0]
                print(f"默认 speaker={DEFAULT_SPEAKER} 不在支持列表中，自动改为: {speaker}")
    except Exception:
        print("无法读取 supported speakers，继续使用默认 speaker。")

    try:
        supported_languages = model.get_supported_languages()
        print(f"支持的 languages: {supported_languages}")
    except Exception:
        print("无法读取 supported languages，继续使用默认 language。")

    print("=" * 100)
    print()

    return {
        "model": model,
        "load_time": load_time,
        "speaker": speaker,
        "supported_speakers": supported_speakers,
        "supported_languages": supported_languages,
    }


# =========================
# 5. 单次推理
# =========================

@torch.inference_mode()
def run_tts_once(
    model_bundle: Dict[str, Any],
    text: str,
    output_path: Path,
    language: str = DEFAULT_LANGUAGE,
    instruct: str = DEFAULT_INSTRUCT,
) -> Dict[str, Any]:

    model = model_bundle["model"]
    speaker = model_bundle["speaker"]

    sync_cuda()
    t0 = now()

    wavs, sr = model.generate_custom_voice(
        text=text,
        language=language,
        speaker=speaker,
        instruct=instruct,
    )

    sync_cuda()
    infer_time = now() - t0

    t1 = now()
    audio_duration = save_wav(wavs, sr, output_path)
    save_time = now() - t1

    rtf = infer_time / audio_duration if audio_duration > 0 else float("inf")

    return {
        "text": text,
        "text_len": len(text),
        "speaker": speaker,
        "language": language,
        "instruct": instruct,
        "output_path": str(output_path),
        "sample_rate": sr,
        "infer_time": infer_time,
        "save_time": save_time,
        "audio_duration": audio_duration,
        "rtf": rtf,
    }


# =========================
# 6. warmup
# =========================

def warmup(model_bundle: Dict[str, Any]) -> Dict[str, Any]:
    print("=" * 100)
    print("开始 warmup")
    print("=" * 100)

    warmup_text = "你好，这是一次语音合成预热测试。"
    warmup_output = OUTPUT_DIR / "warmup.wav"

    result = run_tts_once(
        model_bundle=model_bundle,
        text=warmup_text,
        output_path=warmup_output,
    )

    print(
        f"warmup 完成 | "
        f"infer={result['infer_time']:.3f}s | "
        f"save={result['save_time']:.3f}s | "
        f"audio={result['audio_duration']:.3f}s | "
        f"RTF={result['rtf']:.3f} | "
        f"file={result['output_path']}"
    )
    print()

    return result


# =========================
# 7. 正式测试
# =========================

def run_latency_test(model_bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
    results = []

    print("=" * 100)
    print("开始正式 TTS 时延测试")
    print("=" * 100)

    for text_idx, text in enumerate(TEST_TEXTS, start=1):
        print()
        print("-" * 100)
        print(f"文本 {text_idx}/{len(TEST_TEXTS)}")
        print(f"长度: {len(text)}")
        print(f"内容: {text}")
        print("-" * 100)

        for repeat_idx in range(1, REPEAT_PER_TEXT + 1):
            output_path = OUTPUT_DIR / f"text{text_idx}_repeat{repeat_idx}.wav"

            try:
                result = run_tts_once(
                    model_bundle=model_bundle,
                    text=text,
                    output_path=output_path,
                )

                result["text_idx"] = text_idx
                result["repeat_idx"] = repeat_idx

                results.append(result)

                print(
                    f"[{repeat_idx}/{REPEAT_PER_TEXT}] "
                    f"infer={result['infer_time']:.3f}s | "
                    f"save={result['save_time']:.3f}s | "
                    f"audio={result['audio_duration']:.3f}s | "
                    f"RTF={result['rtf']:.3f} | "
                    f"sr={result['sample_rate']} | "
                    f"file={result['output_path']}"
                )

            except Exception as e:
                print(f"[{repeat_idx}/{REPEAT_PER_TEXT}] 推理失败: {repr(e)}")
                traceback.print_exc()

    print()
    return results


# =========================
# 8. 写入报告
# =========================

def write_tts_report(
    results: List[Dict[str, Any]],
    load_time: float,
    warmup_result: Optional[Dict[str, Any]],
    model_bundle: Dict[str, Any],
) -> None:
    """
    将 TTS 测试结果写入 Markdown 和 JSON 文档。
    """

    report_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if not results:
        md = f"""# Qwen3-TTS 时延测试报告

生成时间：{report_time}

## 测试结论

没有成功的测试结果，请检查模型路径、推理接口或运行日志。

## 环境信息

- Python：`{sys.version}`
- Platform：`{platform.platform()}`
- PyTorch：`{torch.__version__}`
- CUDA available：`{torch.cuda.is_available()}`
- CUDA device：`{get_cuda_name()}`
- TTS 模型路径：`{MODEL_PATH}`
- 输出目录：`{OUTPUT_DIR}`
"""
        REPORT_MD_PATH.write_text(md, encoding="utf-8")
        REPORT_JSON_PATH.write_text(json.dumps([], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Markdown 报告已保存: {REPORT_MD_PATH}")
        print(f"JSON 结果已保存: {REPORT_JSON_PATH}")
        return

    infer_times = [safe_float(r.get("infer_time")) for r in results]
    save_times = [safe_float(r.get("save_time")) for r in results]
    audio_durations = [safe_float(r.get("audio_duration")) for r in results]
    rtfs = [safe_float(r.get("rtf")) for r in results if r.get("rtf") != float("inf")]

    total_infer = sum(infer_times)
    total_audio = sum(audio_durations)

    avg_infer = sum(infer_times) / len(infer_times)
    min_infer = min(infer_times)
    max_infer = max(infer_times)

    avg_save = sum(save_times) / len(save_times)
    avg_audio = sum(audio_durations) / len(audio_durations)

    avg_rtf = sum(rtfs) / len(rtfs) if rtfs else float("inf")
    min_rtf = min(rtfs) if rtfs else float("inf")
    max_rtf = max(rtfs) if rtfs else float("inf")
    overall_rtf = total_infer / total_audio if total_audio > 0 else float("inf")

    md_lines = []

    md_lines.append("# Qwen3-TTS 时延测试报告")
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
    md_lines.append(f"- TTS 模型路径：`{MODEL_PATH}`")
    md_lines.append(f"- 输出目录：`{OUTPUT_DIR}`")
    md_lines.append(f"- 默认语言：`{DEFAULT_LANGUAGE}`")
    md_lines.append(f"- 实际 speaker：`{model_bundle.get('speaker', '')}`")
    md_lines.append(f"- 默认 instruct：`{DEFAULT_INSTRUCT}`")
    md_lines.append(f"- device_map：`{DEVICE_MAP}`")
    md_lines.append(f"- dtype：`{DTYPE}`")
    md_lines.append(f"- 支持的 speakers：`{model_bundle.get('supported_speakers', [])}`")
    md_lines.append(f"- 支持的 languages：`{model_bundle.get('supported_languages', [])}`")
    md_lines.append("")

    md_lines.append("## 二、总体结果")
    md_lines.append("")
    md_lines.append("| 指标 | 数值 |")
    md_lines.append("|---|---:|")
    md_lines.append(f"| 模型加载耗时 | {load_time:.3f} 秒 |")
    md_lines.append(f"| 成功测试次数 | {len(results)} |")

    if warmup_result:
        md_lines.append(f"| warmup 推理耗时 | {safe_float(warmup_result.get('infer_time')):.3f} 秒 |")
        md_lines.append(f"| warmup 保存耗时 | {safe_float(warmup_result.get('save_time')):.3f} 秒 |")
        md_lines.append(f"| warmup 音频时长 | {safe_float(warmup_result.get('audio_duration')):.3f} 秒 |")
        md_lines.append(f"| warmup RTF | {safe_float(warmup_result.get('rtf')):.3f} |")

    md_lines.append(f"| 首次正式推理耗时 | {infer_times[0]:.3f} 秒 |")
    md_lines.append(f"| 平均推理耗时 | {avg_infer:.3f} 秒 |")
    md_lines.append(f"| 最短推理耗时 | {min_infer:.3f} 秒 |")
    md_lines.append(f"| 最长推理耗时 | {max_infer:.3f} 秒 |")
    md_lines.append(f"| 平均保存耗时 | {avg_save:.3f} 秒 |")
    md_lines.append(f"| 平均生成音频时长 | {avg_audio:.3f} 秒 |")
    md_lines.append(f"| 平均 RTF | {avg_rtf:.3f} |")
    md_lines.append(f"| 最小 RTF | {min_rtf:.3f} |")
    md_lines.append(f"| 最大 RTF | {max_rtf:.3f} |")
    md_lines.append(f"| 总推理耗时 | {total_infer:.3f} 秒 |")
    md_lines.append(f"| 总生成音频时长 | {total_audio:.3f} 秒 |")
    md_lines.append(f"| 整体 RTF | {overall_rtf:.3f} |")
    md_lines.append("")

    md_lines.append("## 三、RTF 说明")
    md_lines.append("")
    md_lines.append("RTF = 推理耗时 / 生成音频时长。")
    md_lines.append("")
    md_lines.append("- RTF < 1：生成速度快于实时播放")
    md_lines.append("- RTF = 1：接近实时播放")
    md_lines.append("- RTF > 1：生成速度慢于实时播放")
    md_lines.append("")

    md_lines.append("## 四、逐条文本测试结果")
    md_lines.append("")
    md_lines.append("| 序号 | 文本编号 | 重复轮次 | 文本长度 | 推理耗时/s | 保存耗时/s | 音频时长/s | RTF | 采样率 | 输出文件 | 文本内容 |")
    md_lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")

    for idx, r in enumerate(results, start=1):
        text = str(r.get("text", "")).replace("\n", " ").replace("|", "\\|")
        output_path = str(r.get("output_path", "")).replace("|", "\\|")

        md_lines.append(
            f"| {idx} "
            f"| {r.get('text_idx', '')} "
            f"| {r.get('repeat_idx', '')} "
            f"| {r.get('text_len', len(text))} "
            f"| {safe_float(r.get('infer_time')):.3f} "
            f"| {safe_float(r.get('save_time')):.3f} "
            f"| {safe_float(r.get('audio_duration')):.3f} "
            f"| {safe_float(r.get('rtf')):.3f} "
            f"| {r.get('sample_rate', '')} "
            f"| `{output_path}` "
            f"| {text} |"
        )

    md_lines.append("")
    md_lines.append("## 五、简要结论")
    md_lines.append("")

    if overall_rtf < 1:
        md_lines.append(f"本次 TTS 整体 RTF 为 **{overall_rtf:.3f}**，说明语音生成速度快于实时播放。")
    elif overall_rtf < 1.5:
        md_lines.append(f"本次 TTS 整体 RTF 为 **{overall_rtf:.3f}**，整体接近实时，但仍有一定延迟。")
    else:
        md_lines.append(f"本次 TTS 整体 RTF 为 **{overall_rtf:.3f}**，说明语音生成速度慢于实时播放，后续需要重点优化。")

    md_lines.append("")
    md_lines.append("对于聊天机器人实际体验，用户等待时间不仅取决于 TTS 推理耗时，还会受到 LLM 首 token 时间、分句策略、音频流式播放策略和前端缓冲策略影响。")

    REPORT_MD_PATH.write_text("\n".join(md_lines), encoding="utf-8")

    json_data = {
        "report_time": report_time,
        "model_path": str(MODEL_PATH),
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
            "speaker": model_bundle.get("speaker", ""),
            "instruct": DEFAULT_INSTRUCT,
            "supported_speakers": model_bundle.get("supported_speakers", []),
            "supported_languages": model_bundle.get("supported_languages", []),
        },
        "summary": {
            "success_count": len(results),
            "first_infer_time": infer_times[0],
            "avg_infer_time": avg_infer,
            "min_infer_time": min_infer,
            "max_infer_time": max_infer,
            "avg_save_time": avg_save,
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

def summarize(
    results: List[Dict[str, Any]],
    load_time: float,
    warmup_result: Optional[Dict[str, Any]],
    model_bundle: Dict[str, Any],
) -> None:
    print("=" * 100)
    print("测试总结")
    print("=" * 100)

    if not results:
        print("没有成功的测试结果。")
        write_tts_report(results, load_time, warmup_result, model_bundle)
        return

    infer_times = [r["infer_time"] for r in results]
    save_times = [r["save_time"] for r in results]
    audio_durations = [r["audio_duration"] for r in results]
    rtfs = [r["rtf"] for r in results if r["rtf"] != float("inf")]

    total_infer = sum(infer_times)
    total_audio = sum(audio_durations)

    print(f"模型加载耗时: {load_time:.3f} 秒")
    print(f"成功测试次数: {len(results)}")
    print()
    print(f"首次正式推理耗时: {infer_times[0]:.3f} 秒")
    print(f"平均推理耗时: {sum(infer_times) / len(infer_times):.3f} 秒")
    print(f"最短推理耗时: {min(infer_times):.3f} 秒")
    print(f"最长推理耗时: {max(infer_times):.3f} 秒")
    print()
    print(f"平均保存耗时: {sum(save_times) / len(save_times):.3f} 秒")
    print(f"平均生成音频时长: {sum(audio_durations) / len(audio_durations):.3f} 秒")
    print()

    if rtfs:
        print(f"平均 RTF: {sum(rtfs) / len(rtfs):.3f}")
        print(f"最小 RTF: {min(rtfs):.3f}")
        print(f"最大 RTF: {max(rtfs):.3f}")

    print()
    print(f"总推理耗时: {total_infer:.3f} 秒")
    print(f"总生成音频时长: {total_audio:.3f} 秒")

    if total_audio > 0:
        print(f"整体 RTF: {total_infer / total_audio:.3f}")

    print()
    print("RTF 说明：")
    print("  RTF = 推理耗时 / 生成音频时长")
    print("  RTF < 1：快于实时播放")
    print("  RTF = 1：接近实时")
    print("  RTF > 1：慢于实时")
    print("=" * 100)

    write_tts_report(results, load_time, warmup_result, model_bundle)


# =========================
# 10. 主函数
# =========================

def main():
    print_env_info()

    model_bundle = load_model()

    warmup_result = None

    try:
        warmup_result = warmup(model_bundle)
    except Exception:
        print("warmup 失败，但继续尝试正式测试。")
        traceback.print_exc()

    results = run_latency_test(model_bundle)

    summarize(
        results=results,
        load_time=model_bundle["load_time"],
        warmup_result=warmup_result,
        model_bundle=model_bundle,
    )


if __name__ == "__main__":
    main()