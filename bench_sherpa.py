"""Subprocess benchmark runner for sherpa-onnx-whisper-turbo optimization experiments."""

import argparse
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import wave
import numpy as np
import sherpa_onnx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wer_utils import compute_wer, detect_repetitions, get_peak_rss_mb

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models", "sherpa-onnx-whisper-turbo")
ENCODER = os.path.join(MODEL_DIR, "turbo-encoder.int8.onnx")
DECODER = os.path.join(MODEL_DIR, "turbo-decoder.int8.onnx")
TOKENS = os.path.join(MODEL_DIR, "turbo-tokens.txt")
SILERO_V4 = os.path.join(BASE_DIR, "models", "silero_vad.onnx")
SILERO_V5 = os.path.join(BASE_DIR, "models", "silero_vad_v5.onnx")
SAMPLE_RATE = 16000

REF_SHORT = (
    "AFTER EARLY NIGHTFALL THE YELLOW LAMPS WOULD LIGHT UP HERE AND THERE "
    "THE SQUALID QUARTER OF THE BROTHELS "
    "GOD AS A DIRECT CONSEQUENCE OF THE SIN WHICH MAN THUS PUNISHED "
    "HAD GIVEN HER A LOVELY CHILD WHOSE PLACE WAS ON THAT SAME DISHONOURED BOSOM "
    "TO CONNECT HER PARENT FOR EVER WITH THE RACE AND DESCENT OF MORTALS "
    "AND TO BE FINALLY A BLESSED SOUL IN HEAVEN "
    "YET THESE THOUGHTS AFFECTED HESTER PRYNNE LESS WITH HOPE THAN APPREHENSION"
)

REF_LONG = (
    "AFTER EARLY NIGHTFALL THE YELLOW LAMPS WOULD LIGHT UP HERE AND THERE "
    "THE SQUALID QUARTER OF THE BROTHELS "
    "GOD AS A DIRECT CONSEQUENCE OF THE SIN WHICH MAN THUS PUNISHED "
    "HAD GIVEN HER A LOVELY CHILD WHOSE PLACE WAS ON THAT SAME DISHONOURED BOSOM "
    "TO CONNECT HER PARENT FOR EVER WITH THE RACE AND DESCENT OF MORTALS "
    "AND TO BE FINALLY A BLESSED SOUL IN HEAVEN "
    "AND SO MY FELLOW AMERICANS ASK NOT WHAT YOUR COUNTRY CAN DO FOR YOU "
    "ASK WHAT YOU CAN DO FOR YOUR COUNTRY "
    "THE BIRCH CANOE SLID ON THE SMOOTH PLANKS "
    "GLUE THE SHEET TO THE DARK BLUE BACKGROUND "
    "IT IS EASY TO TELL THE DEPTH OF A WELL "
    "THESE DAYS A CHICKEN LEG IS A RARE DISH "
    "RICE IS OFTEN SERVED IN ROUND BOWLS "
    "THE JUICE OF LEMONS MAKES FINE PUNCH "
    "THE BOX WAS THROWN BESIDE THE PARKED TRUCK "
    "THE HOGS WERE FED CHOPPED CORN AND GARBAGE "
    "FOUR HOURS OF STEADY WORK FACED US "
    "A LARGE SIZE IN STOCKINGS IS HARD TO SELL"
)


def extract_disk_wav(input_path: str) -> tuple[np.ndarray, float, float]:
    """Legacy baseline: extract to temp .wav on disk, then read back."""
    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", input_path, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
                "-c:a", "pcm_s16le", wav_path,
            ],
            check=True,
        )
        with wave.open(wav_path, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        disk_bytes = os.path.getsize(wav_path)
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)
    return samples, time.perf_counter() - t0, disk_bytes


def extract_pipe_pcm(input_path: str, fmt: str = "f32le") -> tuple[np.ndarray, float, float]:
    """Zero-disk-I/O: pipe 16kHz mono PCM directly from ffmpeg stdout into numpy."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", input_path, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-f", fmt, "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    if fmt == "f32le":
        samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    else:
        samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, time.perf_counter() - t0, 0


def run_vad(
    samples: np.ndarray,
    vad_model: str,
    threshold: float = 0.5,
    min_silence: float = 0.5,
    min_speech: float = 0.25,
    max_speech: float = 29.0,
    num_threads: int = 1,
) -> tuple[list[np.ndarray], float]:
    t0 = time.perf_counter()
    vad_cfg = sherpa_onnx.VadModelConfig()
    vad_cfg.silero_vad.model = vad_model
    vad_cfg.silero_vad.threshold = threshold
    vad_cfg.silero_vad.min_silence_duration = min_silence
    vad_cfg.silero_vad.min_speech_duration = min_speech
    vad_cfg.silero_vad.max_speech_duration = max_speech
    vad_cfg.silero_vad.window_size = 512
    vad_cfg.sample_rate = SAMPLE_RATE
    vad_cfg.num_threads = num_threads
    vad_cfg.provider = "cpu"

    vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=60)
    window_size = vad_cfg.silero_vad.window_size
    segments: list[np.ndarray] = []

    offset = 0
    n = len(samples)
    while offset + window_size <= n:
        vad.accept_waveform(samples[offset : offset + window_size])
        offset += window_size
        while not vad.empty():
            segments.append(np.array(vad.front.samples, dtype=np.float32))
            vad.pop()
    if offset < n:
        pad = np.zeros(window_size - (n - offset), dtype=np.float32)
        vad.accept_waveform(np.concatenate([samples[offset:], pad]))
    vad.flush()
    while not vad.empty():
        segments.append(np.array(vad.front.samples, dtype=np.float32))
        vad.pop()

    return segments, time.perf_counter() - t0


def pack_segments(
    segments: list[np.ndarray], max_sec: float = 29.0, gap_sec: float = 0.3
) -> list[np.ndarray]:
    """Bin-pack short adjacent VAD segments up to max_sec to minimize fixed-30s encoder passes."""
    if not segments:
        return []
    max_samples = int(max_sec * SAMPLE_RATE)
    gap = np.zeros(int(gap_sec * SAMPLE_RATE), dtype=np.float32)
    packed: list[np.ndarray] = []
    cur: list[np.ndarray] = []
    cur_len = 0
    for seg in segments:
        if len(seg) >= max_samples:
            if cur:
                packed.append(np.concatenate(cur))
                cur, cur_len = [], 0
            # Hard-split oversized segment cleanly
            for start in range(0, len(seg), max_samples):
                packed.append(seg[start : start + max_samples])
            continue
        add_len = len(seg) + (len(gap) if cur else 0)
        if cur and cur_len + add_len > max_samples:
            packed.append(np.concatenate(cur))
            cur = [seg]
            cur_len = len(seg)
        else:
            if cur:
                cur.append(gap)
                cur_len += len(gap)
            cur.append(seg)
            cur_len += len(seg)
    if cur:
        packed.append(np.concatenate(cur))
    return packed


def fixed_chunks(samples: np.ndarray, chunk_sec: float = 30.0) -> list[np.ndarray]:
    step = int(chunk_sec * SAMPLE_RATE)
    return [samples[i : i + step] for i in range(0, len(samples), step) if i < len(samples)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--audio-mode", choices=["disk", "pipe_s16", "pipe_f32"], default="disk")
    p.add_argument("--chunk-mode", choices=["none", "fixed30", "vad", "vad_pack"], default="none")
    p.add_argument("--vad-version", choices=["v4", "v5"], default="v4")
    p.add_argument("--vad-threshold", type=float, default=0.5)
    p.add_argument("--vad-min-silence", type=float, default=0.5)
    p.add_argument("--vad-min-speech", type=float, default=0.25)
    p.add_argument("--vad-max-speech", type=float, default=29.0)
    p.add_argument("--pack-gap", type=float, default=0.3)
    p.add_argument("--num-threads", type=int, default=1)
    p.add_argument("--provider", default="cpu")
    p.add_argument("--language", default="")
    p.add_argument("--task", default="transcribe")
    p.add_argument("--decoding-method", default="greedy_search")
    p.add_argument("--tail-paddings", type=int, default=-1)
    p.add_argument("--seg-timestamps", action="store_true")
    args = p.parse_args()

    t_load0 = time.perf_counter()
    rec = sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=ENCODER,
        decoder=DECODER,
        tokens=TOKENS,
        language=args.language,
        task=args.task,
        num_threads=args.num_threads,
        decoding_method=args.decoding_method,
        provider=args.provider,
        tail_paddings=args.tail_paddings,
        enable_segment_timestamps=args.seg_timestamps,
    )
    model_load_s = time.perf_counter() - t_load0

    # Audio extraction
    if args.audio_mode == "disk":
        samples, ffmpeg_s, disk_bytes = extract_disk_wav(args.input)
    elif args.audio_mode == "pipe_s16":
        samples, ffmpeg_s, disk_bytes = extract_pipe_pcm(args.input, "s16le")
    else:
        samples, ffmpeg_s, disk_bytes = extract_pipe_pcm(args.input, "f32le")

    audio_dur = len(samples) / SAMPLE_RATE

    # Chunking / VAD
    vad_s = 0.0
    raw_vad_segs = 0
    if args.chunk_mode == "none":
        chunks = [samples]
    elif args.chunk_mode == "fixed30":
        chunks = fixed_chunks(samples, 30.0)
    elif args.chunk_mode in ("vad", "vad_pack"):
        vad_model = SILERO_V4 if args.vad_version == "v4" else SILERO_V5
        segs, vad_s = run_vad(
            samples,
            vad_model=vad_model,
            threshold=args.vad_threshold,
            min_silence=args.vad_min_silence,
            min_speech=args.vad_min_speech,
            max_speech=args.vad_max_speech,
            num_threads=1,
        )
        raw_vad_segs = len(segs)
        if args.chunk_mode == "vad_pack":
            chunks = pack_segments(segs, max_sec=args.vad_max_speech, gap_sec=args.pack_gap)
        else:
            chunks = segs

    speech_dur = sum(len(c) for c in chunks) / SAMPLE_RATE

    # ASR inference
    t_asr0 = time.perf_counter()
    texts = []
    detected_langs = []
    for chunk in chunks:
        stream = rec.create_stream()
        stream.accept_waveform(SAMPLE_RATE, chunk)
        rec.decode_stream(stream)
        txt = stream.result.text.strip()
        if txt:
            texts.append(txt)
        if hasattr(stream.result, "lang") and stream.result.lang:
            detected_langs.append(stream.result.lang)
    asr_s = time.perf_counter() - t_asr0

    transcript = " ".join(texts)
    total_e2e_s = ffmpeg_s + vad_s + asr_s
    cold_total_s = model_load_s + total_e2e_s

    ref = REF_SHORT if "short_speech" in args.input else REF_LONG
    wer, edits, ref_words = compute_wer(ref, transcript)
    reps = detect_repetitions(transcript)

    result = {
        "name": args.name,
        "input": os.path.basename(args.input),
        "audio_dur_s": round(audio_dur, 2),
        "speech_dur_s": round(speech_dur, 2),
        "raw_vad_segs": raw_vad_segs,
        "num_chunks": len(chunks),
        "disk_bytes": disk_bytes,
        "model_load_s": round(model_load_s, 3),
        "ffmpeg_s": round(ffmpeg_s, 3),
        "vad_s": round(vad_s, 3),
        "asr_s": round(asr_s, 3),
        "e2e_s": round(total_e2e_s, 3),
        "cold_total_s": round(cold_total_s, 3),
        "rtf_asr": round(asr_s / audio_dur, 4),
        "rtf_e2e": round(total_e2e_s / audio_dur, 4),
        "peak_rss_mb": round(get_peak_rss_mb(), 1),
        "wer": round(wer, 4),
        "edits": edits,
        "ref_words": ref_words,
        "reps": reps,
        "langs": detected_langs,
        "transcript": transcript,
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
