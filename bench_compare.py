"""Head-to-head subprocess benchmark for sherpa-onnx, faster-whisper, and OpenVINO GenAI."""

import argparse
import json
import os
import subprocess
import sys
import time
import numpy as np
import sherpa_onnx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wer_utils import compute_wer, detect_repetitions, get_peak_rss_mb
from bench_sherpa import (
    ENCODER, DECODER, TOKENS, SILERO_V4, SAMPLE_RATE, REF_SHORT, REF_LONG,
    extract_pipe_pcm, pack_segments,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CT2_DIR = os.path.join(BASE_DIR, "models", "fw-large-v3-turbo-ct2")
OV_DIR = os.path.join(BASE_DIR, "models", "ov-large-v3-turbo-int8")


def run_vad_v4_padded(
    samples: np.ndarray,
    threshold: float = 0.4,
    min_silence: float = 0.8,
    min_speech: float = 0.2,
    max_speech: float = 28.0,
    pad_sec: float = 0.2,
    merge_gap_sec: float = 0.35,
) -> tuple[list[np.ndarray], int, float]:
    t0 = time.perf_counter()
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = SILERO_V4
    cfg.silero_vad.threshold = threshold
    cfg.silero_vad.min_silence_duration = min_silence
    cfg.silero_vad.min_speech_duration = min_speech
    cfg.silero_vad.max_speech_duration = max_speech
    cfg.silero_vad.window_size = 512
    cfg.sample_rate = SAMPLE_RATE
    cfg.num_threads = 1
    cfg.provider = "cpu"

    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)
    win = cfg.silero_vad.window_size
    spans = []
    n = len(samples)
    off = 0
    while off + win <= n:
        vad.accept_waveform(samples[off : off + win])
        off += win
        while not vad.empty():
            s = vad.front
            spans.append((s.start, s.start + len(s.samples)))
            vad.pop()
    if off < n:
        pad = np.zeros(win - (n - off), dtype=np.float32)
        vad.accept_waveform(np.concatenate([samples[off:], pad]))
    vad.flush()
    while not vad.empty():
        s = vad.front
        spans.append((s.start, s.start + len(s.samples)))
        vad.pop()

    pad_n = int(pad_sec * SAMPLE_RATE)
    merge_n = int(merge_gap_sec * SAMPLE_RATE)
    merged = []
    for a, b in sorted(spans):
        a = max(0, a - pad_n)
        b = min(n, b + pad_n)
        if merged and a <= merged[-1][1] + merge_n:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    segs = [samples[a:b] for a, b in merged]
    return segs, len(spans), time.perf_counter() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", choices=["sherpa", "faster_whisper", "openvino"], required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--language", default="en")
    p.add_argument("--beam-size", type=int, default=1)
    p.add_argument("--compute-type", default="int8")
    p.add_argument("--use-vad", choices=["none", "builtin", "sherpa_pad_pack"], default="none")
    p.add_argument("--tail-paddings", type=int, default=-1)
    p.add_argument("--seg-timestamps", action="store_true")
    p.add_argument("--no-timestamps", action="store_true")
    args = p.parse_args()

    t_load0 = time.perf_counter()
    if args.engine == "sherpa":
        model = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=ENCODER,
            decoder=DECODER,
            tokens=TOKENS,
            language=args.language,
            task="transcribe",
            num_threads=args.num_threads,
            decoding_method="greedy_search",
            provider="cpu",
            tail_paddings=args.tail_paddings,
            enable_segment_timestamps=args.seg_timestamps,
        )
    elif args.engine == "faster_whisper":
        from faster_whisper import WhisperModel
        model = WhisperModel(
            CT2_DIR, device="cpu", compute_type=args.compute_type, cpu_threads=args.num_threads
        )
    else:
        import openvino_genai as ovg
        model = ovg.WhisperPipeline(OV_DIR, "CPU", INFERENCE_NUM_THREADS=args.num_threads)
    model_load_s = time.perf_counter() - t_load0

    samples, ffmpeg_s, _ = extract_pipe_pcm(args.input, "f32le")
    audio_dur = len(samples) / SAMPLE_RATE

    vad_s = 0.0
    if args.use_vad == "sherpa_pad_pack":
        segs, _, vad_s = run_vad_v4_padded(samples)
        chunks = pack_segments(segs, max_sec=29.0, gap_sec=0.3)
    else:
        chunks = [samples]
    speech_dur = sum(len(c) for c in chunks) / SAMPLE_RATE

    t_asr0 = time.perf_counter()
    texts = []
    if args.engine == "sherpa":
        for ch in chunks:
            st = model.create_stream()
            st.accept_waveform(SAMPLE_RATE, ch)
            model.decode_stream(st)
            t = st.result.text.strip()
            if t:
                texts.append(t)
    elif args.engine == "faster_whisper":
        lang = args.language if args.language else None
        for ch in chunks:
            segments, _info = model.transcribe(
                ch,
                language=lang,
                task="transcribe",
                beam_size=args.beam_size,
                vad_filter=(args.use_vad == "builtin"),
                without_timestamps=args.no_timestamps,
            )
            t = " ".join(s.text.strip() for s in segments if s.text.strip())
            if t:
                texts.append(t)
    else:
        lang = f"<|{args.language}|>" if args.language else None
        for ch in chunks:
            kwargs = {
                "task": "transcribe",
                "num_beams": args.beam_size,
                "return_timestamps": not args.no_timestamps,
            }
            if lang:
                kwargs["language"] = lang
            res = model.generate(ch.tolist(), **kwargs)
            t = str(res).strip()
            if t:
                texts.append(t)
    asr_s = time.perf_counter() - t_asr0

    transcript = " ".join(texts)
    e2e_s = ffmpeg_s + vad_s + asr_s
    ref = REF_SHORT if "short_speech" in args.input else REF_LONG
    wer, edits, ref_words = compute_wer(ref, transcript)
    reps = detect_repetitions(transcript)

    row = {
        "name": args.name,
        "engine": args.engine,
        "input": os.path.basename(args.input),
        "audio_dur_s": round(audio_dur, 2),
        "speech_dur_s": round(speech_dur, 2),
        "num_chunks": len(chunks),
        "model_load_s": round(model_load_s, 3),
        "ffmpeg_s": round(ffmpeg_s, 3),
        "vad_s": round(vad_s, 3),
        "asr_s": round(asr_s, 3),
        "e2e_s": round(e2e_s, 3),
        "cold_total_s": round(model_load_s + e2e_s, 3),
        "rtf_asr": round(asr_s / audio_dur, 4),
        "rtf_e2e": round(e2e_s / audio_dur, 4),
        "peak_rss_mb": round(get_peak_rss_mb(), 1),
        "wer": round(wer, 4),
        "edits": edits,
        "ref_words": ref_words,
        "reps": reps,
        "transcript": transcript,
    }
    print(json.dumps(row))


if __name__ == "__main__":
    main()
