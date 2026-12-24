#!/usr/bin/env python3
"""Production-ready, hardware-aware speech recognition pipeline for Whisper Turbo INT8.

Key optimizations verified via benchmarking:
  1. Hardware & affinity-safe thread auto-detection (CUDA / CoreML / CPU, cgroup-aware).
  2. Zero-disk-I/O streaming ffmpeg -> 16 kHz mono f32le PCM pipe (no temp .wav files).
  3. Bounded-memory streaming Silero VAD v4 with ±0.2s waveform onset/offset padding
     so soft consonants are never clipped and silence never triggers Whisper hallucinations.
  4. Chronological speech-segment bin-packing up to <=29.0s (strictly <30s) to minimize
     fixed-30s Whisper encoder passes while preserving original-timeline timestamps.
  5. Explicit language + task="transcribe" + greedy_search + n-gram loop/repetition check.
  6. Optional faster-whisper (CTranslate2 INT8) backend when available and preferred.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

SAMPLE_RATE = 16000
VAD_WINDOW = 512  # 32 ms @ 16 kHz (required by Silero VAD)
BYTES_PER_SAMPLE = 4  # float32 (f32le)


@dataclass
class HardwareInfo:
    os_name: str
    arch: str
    cpu_model: str
    logical_cpus: int
    available_cpus: int
    has_cuda: bool
    is_apple_silicon: bool
    recommended_provider: str
    recommended_threads: int


@dataclass
class SpeechSpan:
    start_sample: int
    end_sample: int
    samples: np.ndarray

    @property
    def start_s(self) -> float:
        return self.start_sample / SAMPLE_RATE

    @property
    def end_s(self) -> float:
        return self.end_sample / SAMPLE_RATE


@dataclass
class PackedChunk:
    start_s: float
    end_s: float
    samples: np.ndarray


@dataclass
class TranscriptSegment:
    index: int
    start_s: float
    end_s: float
    text: str


def _get_cpu_model() -> str:
    if platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    elif platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], stderr=subprocess.DEVNULL
            )
            return out.decode().strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or "unknown"


def _get_available_cpus() -> int:
    """Respect Linux CPU affinity / cgroup limits to avoid thread contention warnings."""
    if hasattr(os, "sched_getaffinity"):
        try:
            return max(1, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    return max(1, os.cpu_count() or 1)


def _has_nvidia_cuda() -> bool:
    if not shutil.which("nvidia-smi"):
        return False
    try:
        res = subprocess.run(
            ["nvidia-smi", "-L"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=3,
            check=False,
        )
        return res.returncode == 0 and b"GPU" in res.stdout
    except (OSError, subprocess.SubprocessError):
        return False


def _ort_supports_provider(provider: str) -> bool:
    """Check whether sherpa-onnx's bundled ONNX Runtime actually ships a given EP."""
    if provider == "cpu":
        return True
    try:
        import sherpa_onnx

        lib_dir = os.path.join(os.path.dirname(sherpa_onnx.__file__), "lib")
        if not os.path.isdir(lib_dir):
            return False
        files = os.listdir(lib_dir)
        if provider == "cuda":
            return any("providers_cuda" in f for f in files)
        if provider == "openvino":
            return any("providers_openvino" in f for f in files)
        if provider == "coreml":
            return platform.system() == "Darwin" and platform.machine() == "arm64"
    except Exception:
        return False
    return False


def detect_hardware() -> HardwareInfo:
    sys_name = platform.system()
    arch = platform.machine()
    logical = os.cpu_count() or 1
    avail = _get_available_cpus()
    has_cuda = _has_nvidia_cuda()
    is_apple_silicon = sys_name == "Darwin" and arch == "arm64"

    if has_cuda and _ort_supports_provider("cuda"):
        provider = "cuda"
        rec_threads = min(2, avail)
    elif is_apple_silicon and _ort_supports_provider("coreml"):
        provider = "coreml"
        rec_threads = min(4, avail)
    else:
        provider = "cpu"
        rec_threads = avail

    return HardwareInfo(
        os_name=sys_name,
        arch=arch,
        cpu_model=_get_cpu_model(),
        logical_cpus=logical,
        available_cpus=avail,
        has_cuda=has_cuda,
        is_apple_silicon=is_apple_silicon,
        recommended_provider=provider,
        recommended_threads=rec_threads,
    )


def get_peak_rss_mb() -> float:
    """Return process peak resident set size (VmHWM on Linux) in MiB."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if platform.system() == "Darwin" else rss / 1024.0


def detect_repetitions(text: str, ngram: int = 4, min_count: int = 3) -> list[tuple[str, int]]:
    """Flag repeated n-grams that indicate Whisper decoding loops or hallucinations."""
    import re

    clean = re.sub(r"[^a-z0-9'\s]", " ", text.lower())
    words = [w for w in clean.split() if w]
    if len(words) < ngram * min_count:
        return []
    counts = Counter(" ".join(words[i : i + ngram]) for i in range(len(words) - ngram + 1))
    return sorted(((k, v) for k, v in counts.items() if v >= min_count), key=lambda x: -x[1])


def format_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms_total, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def resolve_whisper_files(model_dir: str) -> tuple[str, str, str]:
    """Locate INT8 encoder, decoder, and tokens files inside model_dir."""
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    entries = os.listdir(model_dir)

    def pick(suffixes: tuple[str, ...], kind: str) -> str:
        for suf in suffixes:
            matches = sorted(f for f in entries if f.endswith(suf))
            if matches:
                return os.path.join(model_dir, matches[0])
        raise FileNotFoundError(f"Could not find {kind} in {model_dir}")

    enc = pick(("-encoder.int8.onnx", "-encoder.onnx"), "encoder ONNX model")
    dec = pick(("-decoder.int8.onnx", "-decoder.onnx"), "decoder ONNX model")
    tok = pick(("-tokens.txt", "tokens.txt"), "tokens.txt")
    return enc, dec, tok


class _SlidingAudioBuffer:
    """Keeps only unemitted recent PCM frames so streaming VAD uses bounded memory."""

    def __init__(self, keep_max_samples: int = 45 * SAMPLE_RATE) -> None:
        self._chunks: list[np.ndarray] = []
        self._total_written = 0
        self._base_sample = 0
        self._keep_max = keep_max_samples

    @property
    def total_samples(self) -> int:
        return self._total_written

    def append(self, arr: np.ndarray) -> None:
        self._chunks.append(arr)
        self._total_written += len(arr)
        # Compact periodically to avoid unbounded memory on multi-hour files
        if self._total_written - self._base_sample > self._keep_max * 2:
            self._drop_before(self._total_written - self._keep_max)

    def _drop_before(self, sample_idx: int) -> None:
        drop_n = sample_idx - self._base_sample
        if drop_n <= 0:
            return
        new_chunks: list[np.ndarray] = []
        dropped = 0
        for ch in self._chunks:
            if dropped + len(ch) <= drop_n:
                dropped += len(ch)
            elif dropped < drop_n:
                rem = drop_n - dropped
                new_chunks.append(ch[rem:])
                dropped = drop_n
            else:
                new_chunks.append(ch)
        self._chunks = new_chunks
        self._base_sample += dropped

    def slice(self, start: int, end: int) -> np.ndarray:
        start = max(self._base_sample, start)
        end = min(self._total_written, end)
        if end <= start:
            return np.empty(0, dtype=np.float32)
        out: list[np.ndarray] = []
        pos = self._base_sample
        for ch in self._chunks:
            ch_end = pos + len(ch)
            if ch_end <= start:
                pos = ch_end
                continue
            if pos >= end:
                break
            lo = max(0, start - pos)
            hi = min(len(ch), end - pos)
            out.append(ch[lo:hi])
            pos = ch_end
        return out[0].copy() if len(out) == 1 else np.concatenate(out)

    def release_before(self, sample_idx: int) -> None:
        self._drop_before(sample_idx)


def stream_vad_spans(
    input_path: str,
    vad_model_path: str,
    threshold: float = 0.4,
    min_silence_duration: float = 0.8,
    min_speech_duration: float = 0.2,
    max_speech_duration: float = 28.0,
    pad_sec: float = 0.2,
    merge_gap_sec: float = 0.35,
    timing: Optional[dict[str, float]] = None,
) -> Iterator[SpeechSpan]:
    """Stream 16 kHz mono float32 PCM from ffmpeg directly through Silero VAD (zero disk I/O).

    Applies ±pad_sec waveform padding around each speech island and merges nearby
    islands separated by <= merge_gap_sec so soft word onsets/tails are preserved.
    """
    import sherpa_onnx

    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found in PATH")
    if not os.path.isfile(vad_model_path):
        raise FileNotFoundError(f"Silero VAD model not found: {vad_model_path}")

    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = vad_model_path
    cfg.silero_vad.threshold = threshold
    cfg.silero_vad.min_silence_duration = min_silence_duration
    cfg.silero_vad.min_speech_duration = min_speech_duration
    cfg.silero_vad.max_speech_duration = max_speech_duration
    cfg.silero_vad.window_size = VAD_WINDOW
    cfg.sample_rate = SAMPLE_RATE
    cfg.num_threads = 1
    cfg.provider = "cpu"

    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)
    pad_n = int(pad_sec * SAMPLE_RATE)
    merge_n = int(merge_gap_sec * SAMPLE_RATE)
    buf = _SlidingAudioBuffer(keep_max_samples=int((max_speech_duration + 10.0) * SAMPLE_RATE))

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", input_path,
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-f", "f32le", "pipe:1",
    ]

    read_bytes = VAD_WINDOW * BYTES_PER_SAMPLE * 16  # 16 windows (0.512s) per pipe read
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None

    # Continuously drain stderr into a bounded in-memory ring buffer so noisy or
    # corrupted inputs can never fill the OS pipe and deadlock ffmpeg (zero disk I/O).
    stderr_tail: deque[bytes] = deque(maxlen=200)

    def _drain_stderr(pipe) -> None:
        try:
            for line in iter(pipe.readline, b""):
                stderr_tail.append(line)
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    stderr_thread = threading.Thread(target=_drain_stderr, args=(proc.stderr,), daemon=True)
    stderr_thread.start()

    pending_start: Optional[int] = None
    pending_end: Optional[int] = None
    total_samples = 0
    raw_span_count = 0
    pipe_read_time = 0.0
    vad_time = 0.0
    eof = False

    def flush_pending(final: bool = False) -> Iterator[SpeechSpan]:
        nonlocal pending_start, pending_end, raw_span_count
        if pending_start is None or pending_end is None:
            return
        # Wait until post-pad audio has been read from ffmpeg (unless EOF reached)
        if not final and total_samples < pending_end:
            return
        s_end = min(pending_end, total_samples)
        samples = buf.slice(pending_start, s_end)
        if len(samples) > 0:
            raw_span_count += 1
            yield SpeechSpan(pending_start, s_end, samples)
        buf.release_before(max(0, s_end - pad_n))
        pending_start = None
        pending_end = None

    def handle_raw_span(raw_start: int, raw_end: int) -> Iterator[SpeechSpan]:
        nonlocal pending_start, pending_end, raw_span_count
        a = max(0, raw_start - pad_n)
        b = raw_end + pad_n
        if pending_start is None:
            pending_start, pending_end = a, b
        elif a <= pending_end + merge_n and (b - pending_start) <= int(max_speech_duration * SAMPLE_RATE):
            pending_end = max(pending_end, b)
        else:
            # Emit previous merged span, start new one
            s_end = min(pending_end, total_samples)
            samples = buf.slice(pending_start, s_end)
            if len(samples) > 0:
                raw_span_count += 1
                yield SpeechSpan(pending_start, s_end, samples)
            buf.release_before(max(0, min(a, s_end) - pad_n))
            pending_start, pending_end = a, b

    raw_carry = b""
    vad_carry = np.empty(0, dtype=np.float32)
    try:
        while not eof:
            tr0 = time.perf_counter()
            raw = proc.stdout.read(read_bytes)
            pipe_read_time += time.perf_counter() - tr0
            if not raw:
                eof = True
                break
            raw = raw_carry + raw
            usable = (len(raw) // BYTES_PER_SAMPLE) * BYTES_PER_SAMPLE
            raw_carry = raw[usable:]
            if usable == 0:
                continue
            chunk = np.frombuffer(raw[:usable], dtype=np.float32).copy()
            buf.append(chunk)
            total_samples += len(chunk)

            tv0 = time.perf_counter()
            work = chunk if len(vad_carry) == 0 else np.concatenate([vad_carry, chunk])
            off = 0
            spans_ready: list[tuple[int, int]] = []
            while off + VAD_WINDOW <= len(work):
                vad.accept_waveform(work[off : off + VAD_WINDOW])
                off += VAD_WINDOW
                while not vad.empty():
                    seg = vad.front
                    rs = int(seg.start)
                    re_ = rs + len(seg.samples)
                    vad.pop()
                    spans_ready.append((rs, re_))
            vad_carry = work[off:].copy()
            vad_time += time.perf_counter() - tv0

            for rs, re_ in spans_ready:
                yield from handle_raw_span(rs, re_)

            # Avoid emitting pending until gap exceeds merge_n + pad_n
            if pending_end is not None and total_samples >= pending_end + merge_n + pad_n:
                yield from flush_pending(final=False)

        rc = proc.wait()
        stderr_thread.join(timeout=2.0)
        if rc != 0:
            err_msg = b"".join(stderr_tail).decode(errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed (exit {rc}): {err_msg}")

        tv0 = time.perf_counter()
        spans_ready = []
        if len(vad_carry) > 0:
            vad.accept_waveform(
                np.concatenate([vad_carry, np.zeros(VAD_WINDOW - len(vad_carry), dtype=np.float32)])
            )
            vad_carry = np.empty(0, dtype=np.float32)
        vad.flush()
        while not vad.empty():
            seg = vad.front
            rs = int(seg.start)
            re_ = rs + len(seg.samples)
            vad.pop()
            spans_ready.append((rs, re_))
        vad_time += time.perf_counter() - tv0

        for rs, re_ in spans_ready:
            yield from handle_raw_span(rs, re_)

        yield from flush_pending(final=True)
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        stderr_thread.join(timeout=2.0)
        if timing is not None:
            timing["audio_dur_s"] = total_samples / SAMPLE_RATE
            timing["raw_vad_spans"] = raw_span_count
            timing["vad_s"] = vad_time
            timing["ffmpeg_pipe_s"] = pipe_read_time
            timing["stream_total_s"] = pipe_read_time + vad_time


def iter_packed_chunks(
    spans: Iterator[SpeechSpan],
    max_chunk_sec: float = 29.0,
    gap_sec: float = 0.3,
    enable_packing: bool = True,
) -> Iterator[PackedChunk]:
    """Incrementally pack speech spans into chunks strictly <30s for Whisper.

    Yields each chunk as soon as it fills so callers can decode immediately
    with bounded memory instead of buffering the full recording in RAM.
    """
    # Never allow >= 30.0s so sherpa-onnx Whisper never discards tail samples
    max_samples = int(min(max_chunk_sec, 29.5) * SAMPLE_RATE)
    if not enable_packing:
        for sp in spans:
            if len(sp.samples) <= max_samples:
                yield PackedChunk(sp.start_s, sp.end_s, sp.samples)
            else:
                for start in range(0, len(sp.samples), max_samples):
                    sub = sp.samples[start : start + max_samples]
                    yield PackedChunk(
                        (sp.start_sample + start) / SAMPLE_RATE,
                        (sp.start_sample + start + len(sub)) / SAMPLE_RATE,
                        sub,
                    )
        return

    gap = np.zeros(int(gap_sec * SAMPLE_RATE), dtype=np.float32)
    cur_audio: list[np.ndarray] = []
    cur_len = 0
    cur_start_s = 0.0
    cur_end_s = 0.0

    def _emit() -> PackedChunk:
        nonlocal cur_audio, cur_len
        chunk = PackedChunk(cur_start_s, cur_end_s, np.concatenate(cur_audio))
        cur_audio = []
        cur_len = 0
        return chunk

    for sp in spans:
        if len(sp.samples) >= max_samples:
            if cur_audio:
                yield _emit()
            for start in range(0, len(sp.samples), max_samples):
                sub = sp.samples[start : start + max_samples]
                yield PackedChunk(
                    (sp.start_sample + start) / SAMPLE_RATE,
                    (sp.start_sample + start + len(sub)) / SAMPLE_RATE,
                    sub,
                )
            continue

        add_len = len(sp.samples) + (len(gap) if cur_audio else 0)
        if cur_audio and cur_len + add_len > max_samples:
            yield _emit()
        if not cur_audio:
            cur_start_s = sp.start_s
            cur_audio.append(sp.samples)
            cur_len = len(sp.samples)
        else:
            cur_audio.append(gap)
            cur_audio.append(sp.samples)
            cur_len += len(gap) + len(sp.samples)
        cur_end_s = sp.end_s

    if cur_audio:
        yield _emit()


def pack_spans(
    spans: list[SpeechSpan],
    max_chunk_sec: float = 29.0,
    gap_sec: float = 0.3,
    enable_packing: bool = True,
) -> list[PackedChunk]:
    """Eager wrapper around iter_packed_chunks for callers that already hold a list."""
    return list(
        iter_packed_chunks(
            iter(spans),
            max_chunk_sec=max_chunk_sec,
            gap_sec=gap_sec,
            enable_packing=enable_packing,
        )
    )


def transcribe_file(args: argparse.Namespace) -> dict:
    hw = detect_hardware()
    provider = hw.recommended_provider if args.provider == "auto" else args.provider
    num_threads = hw.recommended_threads if args.num_threads <= 0 else min(args.num_threads, hw.available_cpus)
    engine = args.engine
    if engine == "auto":
        engine = "sherpa"

    # Default packing OFF for SRT so subtitles match individual speech utterances
    # instead of ~29s packed blocks spanning silences.
    if args.pack is not None:
        enable_packing = args.pack
    else:
        enable_packing = args.format != "srt"

    if provider != "cpu" and engine == "sherpa" and not _ort_supports_provider(provider):
        print(
            f"[warn] Provider '{provider}' not compiled into sherpa-onnx ONNX Runtime; using 'cpu'.",
            file=sys.stderr,
        )
        provider = "cpu"

    t_load0 = time.perf_counter()
    if engine == "sherpa":
        import sherpa_onnx

        enc, dec, tok = resolve_whisper_files(args.model_dir)
        recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=enc,
            decoder=dec,
            tokens=tok,
            language=args.language,
            task=args.task,
            num_threads=num_threads,
            decoding_method="greedy_search",
            provider=provider,
            enable_segment_timestamps=False,  # Verified: True drops final sentences in 2.0.4
        )
    elif engine == "faster-whisper":
        from faster_whisper import WhisperModel

        device = "cuda" if hw.has_cuda and provider == "cuda" else "cpu"
        ctype = "float16" if device == "cuda" else "int8"
        recognizer = WhisperModel(args.ct2_model_dir, device=device, compute_type=ctype, cpu_threads=num_threads)
    else:
        raise ValueError(f"Unsupported engine: {engine}")
    model_load_s = time.perf_counter() - t_load0

    stream_stats: dict[str, float] = {}
    span_iter = stream_vad_spans(
        input_path=args.input,
        vad_model_path=args.vad_model,
        threshold=args.vad_threshold,
        min_silence_duration=args.vad_min_silence,
        min_speech_duration=0.2,
        max_speech_duration=min(args.max_chunk_sec - 1.0, 28.0),
        pad_sec=args.vad_pad,
        merge_gap_sec=args.merge_gap,
        timing=stream_stats,
    )
    chunk_iter = iter_packed_chunks(
        span_iter,
        max_chunk_sec=args.max_chunk_sec,
        gap_sec=args.pack_gap,
        enable_packing=enable_packing,
    )

    t_run0 = time.perf_counter()
    asr_s = 0.0
    ttft_s: Optional[float] = None
    speech_dur_s = 0.0
    packed_chunks = 0
    out_segments: list[TranscriptSegment] = []
    lang = args.language if args.language else None

    for ch in chunk_iter:
        packed_chunks += 1
        speech_dur_s += len(ch.samples) / SAMPLE_RATE
        ta0 = time.perf_counter()
        if engine == "sherpa":
            st = recognizer.create_stream()
            st.accept_waveform(SAMPLE_RATE, ch.samples)
            recognizer.decode_stream(st)
            txt = st.result.text.strip()
        else:
            segs, _ = recognizer.transcribe(
                ch.samples,
                language=lang,
                task=args.task,
                beam_size=1,
                vad_filter=False,
                without_timestamps=True,
            )
            txt = " ".join(s.text.strip() for s in segs if s.text.strip())
        asr_s += time.perf_counter() - ta0

        if txt:
            if ttft_s is None:
                ttft_s = time.perf_counter() - t_run0
            out_segments.append(
                TranscriptSegment(len(out_segments) + 1, round(ch.start_s, 2), round(ch.end_s, 2), txt)
            )

    e2e_s = time.perf_counter() - t_run0
    full_text = " ".join(s.text for s in out_segments)
    audio_dur_s = stream_stats.get("audio_dur_s", 0.0)
    raw_vad_spans = int(stream_stats.get("raw_vad_spans", 0))
    reps = detect_repetitions(full_text)

    return {
        "input": args.input,
        "engine": engine,
        "provider": provider,
        "num_threads": num_threads,
        "language": args.language or "auto",
        "task": args.task,
        "packing": enable_packing,
        "hardware": {
            "os": hw.os_name,
            "arch": hw.arch,
            "cpu": hw.cpu_model,
            "available_cpus": hw.available_cpus,
            "has_cuda": hw.has_cuda,
            "apple_silicon": hw.is_apple_silicon,
        },
        "metrics": {
            "audio_dur_s": round(audio_dur_s, 2),
            "speech_dur_s": round(speech_dur_s, 2),
            "raw_vad_spans": raw_vad_spans,
            "packed_chunks": packed_chunks,
            "model_load_s": round(model_load_s, 3),
            "ffmpeg_pipe_s": round(stream_stats.get("ffmpeg_pipe_s", 0.0), 3),
            "vad_s": round(stream_stats.get("vad_s", 0.0), 3),
            "asr_s": round(asr_s, 3),
            "ttft_s": round(ttft_s, 3) if ttft_s is not None else None,
            "e2e_s": round(e2e_s, 3),
            "cold_total_s": round(model_load_s + e2e_s, 3),
            "rtf_asr": round(asr_s / audio_dur_s, 4) if audio_dur_s > 0 else 0.0,
            "rtf_e2e": round(e2e_s / audio_dur_s, 4) if audio_dur_s > 0 else 0.0,
            "peak_rss_mb": round(get_peak_rss_mb(), 1),
            "disk_temp_bytes": 0,
        },
        "repetitions": reps,
        "text": full_text,
        "segments": [
            {"index": s.index, "start_s": s.start_s, "end_s": s.end_s, "text": s.text}
            for s in out_segments
        ],
    }


def parse_args() -> argparse.Namespace:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(
        description="Optimized zero-disk-I/O Whisper Turbo INT8 transcription pipeline."
    )
    p.add_argument("input", help="Input audio/video file (any ffmpeg-supported format).")
    p.add_argument(
        "--model-dir",
        default=os.path.join(base_dir, "models", "sherpa-onnx-whisper-turbo"),
        help="Path to sherpa-onnx-whisper-turbo directory.",
    )
    p.add_argument(
        "--vad-model",
        default=os.path.join(base_dir, "models", "silero_vad.onnx"),
        help="Path to Silero VAD v4 ONNX model (silero_vad.onnx).",
    )
    p.add_argument(
        "--ct2-model-dir",
        default=os.path.join(base_dir, "models", "fw-large-v3-turbo-ct2"),
        help="Path to faster-whisper CT2 model dir (only if --engine faster-whisper).",
    )
    p.add_argument("--engine", choices=["auto", "sherpa", "faster-whisper"], default="auto")
    p.add_argument("--provider", choices=["auto", "cpu", "cuda", "coreml", "openvino"], default="auto")
    p.add_argument("--num-threads", type=int, default=0, help="0 = auto (affinity/cgroup-safe).")
    p.add_argument("--language", default="en", help='Explicit language code (e.g. "en"), or "" for auto.')
    p.add_argument("--task", choices=["transcribe", "translate"], default="transcribe")
    p.add_argument("--max-chunk-sec", type=float, default=29.0, help="Max packed chunk size (<30.0s).")
    p.add_argument("--vad-threshold", type=float, default=0.4)
    p.add_argument("--vad-min-silence", type=float, default=0.8)
    p.add_argument("--vad-pad", type=float, default=0.2)
    p.add_argument("--merge-gap", type=float, default=0.35)
    p.add_argument("--pack-gap", type=float, default=0.3)
    pack_group = p.add_mutually_exclusive_group()
    pack_group.add_argument(
        "--pack",
        dest="pack",
        action="store_true",
        default=None,
        help="Force bin-packing even for --format srt.",
    )
    pack_group.add_argument(
        "--no-pack",
        dest="pack",
        action="store_false",
        help="Disable bin-packing (default automatically for --format srt).",
    )
    p.add_argument("--format", choices=["text", "json", "srt"], default="text")
    p.add_argument("--output", help="Optional path to write transcript output.")
    p.add_argument("--stats", action="store_true", help="Print latency/RTF/memory summary to stderr.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    result = transcribe_file(args)

    if args.format == "json":
        rendered = json.dumps(result, indent=2, ensure_ascii=False)
    elif args.format == "srt":
        lines = []
        for s in result["segments"]:
            lines.append(str(s["index"]))
            lines.append(f"{format_srt_ts(s['start_s'])} --> {format_srt_ts(s['end_s'])}")
            lines.append(s["text"])
            lines.append("")
        rendered = "\n".join(lines).rstrip()
    else:
        rendered = result["text"]

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(rendered + "\n")
    else:
        print(rendered)

    if result["repetitions"]:
        print(f"[warn] Potential decoding repetition detected: {result['repetitions']}", file=sys.stderr)

    if args.stats:
        m = result["metrics"]
        ttft = f"{m['ttft_s']:.2f}s" if m["ttft_s"] is not None else "n/a"
        print(
            f"[stats] engine={result['engine']} provider={result['provider']} "
            f"threads={result['num_threads']} lang={result['language']} pack={result['packing']} "
            f"audio={m['audio_dur_s']:.2f}s speech={m['speech_dur_s']:.2f}s "
            f"spans={m['raw_vad_spans']}->chunks={m['packed_chunks']} "
            f"load={m['model_load_s']:.2f}s pipe={m['ffmpeg_pipe_s']:.3f}s vad={m['vad_s']:.3f}s "
            f"asr={m['asr_s']:.2f}s ttft={ttft} e2e={m['e2e_s']:.2f}s "
            f"rtf_e2e={m['rtf_e2e']:.3f} peak_rss={m['peak_rss_mb']:.1f}MB disk=0B",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
