# sherpa-onnx-whisper-turbo (Optimised by ys06)

Fast, zero-disk-I/O speech-to-text pipeline for **Whisper Large v3 Turbo (INT8)** using `sherpa-onnx`, `ffmpeg` streaming PCM pipes, and padded **Silero VAD v4** with `<30s` chunk bin-packing.

On a 4-vCPU Intel Xeon Haswell VM (no GPU), this achieves **3.0×–4.4× faster** end-to-end transcription than the single-thread `.wav` baseline while eliminating temporary disk files and lowering Word Error Rate (WER) to **0.59%** on long recordings.

## TL;DR

- **Speedup (4-core CPU, no GPU):** `177.47s → 40.11s` on 2-min mixed audio (**4.42× faster**, RTF `1.40 → 0.32`), `121.05s → 38.08s` on dense speech (**3.18×**), `50.17s → 16.65s` on 30s clips (**3.01×**).
- **Accuracy:** **0.59% WER** on long recordings (down from `11.24%` with fixed 30s chunking).
- **Zero disk I/O:** Streams 16 kHz mono `f32le` PCM straight from `ffmpeg` into memory (`0 B` temp files).
- **Key surprise:** Naive Silero VAD (tiny clips) was **21% slower** than fixed 30s chunking—bin-packing padded speech back into `≤29s` batches fixed both speed and accuracy.

```bash
python3 transcribe_optimized.py input.mp4 --stats
```

---

## Repository Files

| File | Purpose |
| :--- | :--- |
| `transcribe_optimized.py` | **Main production script.** Streams audio from `ffmpeg` into memory, runs padded Silero VAD v4, bin-packs speech into `<30s` chunks, auto-detects hardware/threads, checks for decoding loops, and outputs `text`, `json`, or `srt`. |
| `bench_sherpa.py` | Benchmark harness for `sherpa-onnx` comparing disk `.wav` vs. PCM pipes, thread counts, and VAD strategies (raw vs. bin-packed). |
| `bench_compare.py` | Cross-engine benchmark comparing `sherpa-onnx`, `faster-whisper` (CTranslate2 INT8), and `openvino-genai` (INT8 IR). |
| `wer_utils.py` | Helpers for text normalization, Word Error Rate (WER), repeated n-gram loop detection, and Linux peak RSS (`VmHWM`). |
| `analyze_results.py` | Formats benchmark `.jsonl` files into Markdown summary tables. |
| `results.jsonl` | Raw results: baseline, `num_threads` sweep (`1–8`), `OMP_WAIT_POLICY`, and unpadded VAD v4/v5 tests. |
| `results_compare.jsonl` | Raw results: `language`, `tail_paddings`, `enable_segment_timestamps`, and padded VAD v4 + pack runs. |
| `results_engines.jsonl` | Raw results: `faster-whisper` vs. `openvino-genai` (greedy vs. beam search, timestamps on/off, VAD). |
| `LICENSE` | MIT License (`Copyright (c) 2026 Yatharth-2006 (ys06)`). |
| `requirements.txt` | Core Python dependencies (plus optional benchmark backends commented out). |
| `.gitignore` | Excludes downloaded models (`models/`), media files (`data/`), generated outputs, and Python caches. |

---

## Setup

### 1. System & Python Dependencies
```bash
sudo apt-get install -y ffmpeg lbzip2
pip install -r requirements.txt
```

### 2. Download Models (not included in Git)
Place the models in `models/` (or pass custom paths via `--model-dir` and `--vad-model`):

```bash
mkdir -p models

# Silero VAD v4 (~629 KB)
curl -sSL -o models/silero_vad.onnx \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

# sherpa-onnx-whisper-turbo INT8 (~538 MB archive, ~989 MB extracted)
curl -sSL -o models/sherpa-onnx-whisper-turbo.tar.bz2 \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-turbo.tar.bz2
tar --use-compress-program=lbzip2 -xf models/sherpa-onnx-whisper-turbo.tar.bz2 -C models/
rm models/sherpa-onnx-whisper-turbo.tar.bz2
```

*(Optional)* For `--engine faster-whisper` or `bench_compare.py`, download `deepdml/faster-whisper-large-v3-turbo-ct2` into `models/fw-large-v3-turbo-ct2` and/or `OpenVINO/whisper-large-v3-turbo-int8-ov` into `models/ov-large-v3-turbo-int8`.

---

## Usage

```bash
# Default (fastest sherpa-onnx setup, auto hardware & thread detection)
python3 transcribe_optimized.py input.mp4 --stats

# Structured JSON with chunk timestamps, metrics, and loop warnings
python3 transcribe_optimized.py input.mp4 --format json --output out.json --stats

# SRT subtitles (add --no-pack for tighter per-utterance timestamps)
python3 transcribe_optimized.py input.mp4 --format srt --output out.srt

# Explicit paths or alternate language (use "" for auto-detect)
python3 transcribe_optimized.py input.mp4 \
  --model-dir /path/to/sherpa-onnx-whisper-turbo \
  --vad-model /path/to/silero_vad.onnx \
  --language en --num-threads 4 --stats

# Optional faster-whisper (CTranslate2 INT8) backend
python3 transcribe_optimized.py input.mp4 --engine faster-whisper --stats
```

### Key CLI Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--engine` | `auto` | `auto` (uses `sherpa`), `sherpa`, or `faster-whisper`. |
| `--provider` | `auto` | Auto-selects `cuda`, `coreml`, or `cpu` based on hardware and bundled ORT support. |
| `--num-threads` | `0` | `0` = auto (respects Linux CPU affinity / cgroup quotas to avoid contention). |
| `--language` | `en` | Explicit language code skips detection overhead; pass `""` for auto-detect. |
| `--task` | `transcribe` | `transcribe` or `translate`. |
| `--max-chunk-sec` | `29.0` | Maximum packed chunk length (capped at `29.5s`, strictly `<30s`). |
| `--vad-threshold` | `0.4` | Silero VAD speech probability threshold. |
| `--vad-min-silence` | `0.8` | Minimum silence duration (s) to split speech islands. |
| `--vad-pad` | `0.2` | Safety padding (s) kept before/after each island to prevent clipped consonants. |
| `--merge-gap` | `0.35` | Merge nearby speech islands separated by `<= merge-gap` (s). |
| `--pack-gap` | `0.3` | Silence inserted between packed speech islands inside one `<30s` chunk. |
| `--no-pack` | off | Transcribe each VAD island separately (better SRT granularity, slower). |
| `--format` | `text` | Output format: `text`, `json`, or `srt`. |
| `--stats` | off | Print latency, RTF, chunk counts, peak RSS, and disk temp bytes to `stderr`. |

---

## How the Optimization Works

1. **Affinity-safe multi-threading & EP detection:** Automatically checks for CUDA / CoreML support in the installed ONNX Runtime library and caps CPU threads to `os.sched_getaffinity(0)`.
2. **Zero-disk-I/O audio streaming:** Pipes 16 kHz mono `f32le` PCM straight from `ffmpeg` `stdout` into a bounded sliding buffer in Python—no temporary `.wav` files written to disk.
3. **Padded Silero VAD v4:** Strips dead silence (pure silence exits in ~0.3s with 0 Whisper calls) while preserving `±0.2s` margins around speech so word onsets aren't clipped.
4. **Chronological `<30s` bin-packing:** Because Whisper's encoder always executes a fixed 30s pass per chunk, naive VAD splitting into 15 tiny clips is *slower* than fixed 30s chunking. Packing adjacent speech islands up to `29.0s` minimizes encoder passes while keeping original-timeline timestamps.
5. **Safe decoding defaults:** Uses `greedy_search` (the only decoding method supported for Whisper in `sherpa-onnx 2.0.4`), explicit `language`, `enable_segment_timestamps=False` (setting it `True` dropped the final sentence in 2.0.4), and flags repeated 4-grams indicating decoding loops.

---

## Benchmark Results

**Environment:** Intel(R) Xeon(R) CPU @ 2.30GHz (Haswell, 4 vCPUs, AVX2/FMA/F16C, no GPU), 15 GiB RAM, Python 3.12.16, `sherpa-onnx 2.0.4`, `faster-whisper 1.2.1` (`ctranslate2 4.9.4`), `openvino-genai 2026.5.1.0`.

### Baseline vs. Optimized (`sherpa-onnx`)

| Test Input | Configuration | Chunks | Disk Temp | E2E (s) | RTF (E2E) | Speedup | Peak RSS (MB) | WER |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `short_speech.mp4` (29.19s) | Baseline (`t=1`, disk `.wav`, `lang=""`) | 1 | 934 KB | 50.17 | 1.719 | 1.00× | 1,824.6 | 1.30% |
| `short_speech.mp4` (29.19s) | **Optimized** (`t=4`, pipe, VAD v4 pad+pack, `en`) | 1 | **0 B** | **16.65** | **0.571** | **3.01×** | 1,860.6 | 1.30% |
| `long_dense.mp4` (69.47s) | Baseline (`t=1`, disk `.wav`, `fixed30`, `en`) | 3 | 2.22 MB | 121.05 | 1.742 | 1.00× | 2,259.0 | 2.37% |
| `long_dense.mp4` (69.47s) | **Optimized** (`t=4`, pipe, VAD v4 pad+pack, `en`) | 3 | **0 B** | **38.08** | **0.548** | **3.18×** | 2,284.3 | **0.59%** |
| `long_mixed.mp4` (126.97s) | Baseline (`t=1`, disk `.wav`, no chunking) | 1 | 4.06 MB | 41.79 | 0.329 | — | 1,864.4 | 89.35%* |
| `long_mixed.mp4` (126.97s) | Baseline (`t=1`, disk `.wav`, `fixed30`, `en`) | 5 | 4.06 MB | 177.47 | 1.398 | 1.00× | 2,281.0 | 11.24% |
| `long_mixed.mp4` (126.97s) | Naive Silero VAD v4 (`t=4`, raw, 15 segs) | 15 | 0 B | 65.93 | 0.519 | 2.69× | 1,818.9 | 7.10% |
| `long_mixed.mp4` (126.97s) | **Optimized** (`t=4`, pipe, VAD v4 pad+pack, `en`) | 3 | **0 B** | **40.11** | **0.316** | **4.42×** | 2,264.9 | **0.59%** |
| `silence_15s.mp4` (15.00s) | **Optimized** (`t=4`, pipe, VAD v4 pad+pack, `en`) | 0 | **0 B** | **0.32** | **0.021** | — | 1,432.3 | — |

*\*Without chunking/VAD, `sherpa-onnx` discards all audio beyond 30s (`DecodeStream:131`).*

### Engine Comparison (`num_threads=4`, INT8)

| Engine | `short_speech.mp4` E2E / RTF | `long_dense.mp4` E2E / RTF / WER | `long_mixed.mp4` E2E / RTF / WER | Peak RSS (3 chunks) |
| :--- | ---: | ---: | ---: | ---: |
| **`sherpa-onnx`** (greedy, pad+pack) | 16.65s / 0.571 | **38.08s / 0.548 / 0.59%** | **40.11s / 0.316 / 0.59%** | 2,265 MB |
| `faster-whisper` CT2 (`beam=1`, no TS) | **14.14s / 0.484** | 41.69s / 0.600 / 2.37% | 40.61s / 0.320 / 1.78% | **2,048 MB** |
| `faster-whisper` CT2 (built-in VAD) | — | — | 41.25s / 0.325 / 15.38%† | 2,068 MB |
| `openvino-genai` INT8 (`num_beams=1`) | 33.62s / 1.152 | 99.28s / 1.429 / 2.37% | 100.06s / 0.788 / 1.78% | 2,071 MB |

*†Built-in VAD dropped an entire speech segment on `long_mixed.mp4`. On `short_speech.mp4`, `faster-whisper` with timestamps enabled was ~2× slower (27.97–28.75s), and `beam_size=5` without timestamps was 17.98s with identical text.*

### Reproduce Tables
```bash
python3 analyze_results.py results.jsonl
python3 analyze_results.py results_compare.jsonl
python3 analyze_results.py results_engines.jsonl
```

---

## License

Licensed under the [MIT License](LICENSE) — © 2026 Yatharth-2006 (ys06).
*(Downloaded models and third-party dependencies keep their own respective licenses.)*

