"""Summarize benchmark JSONL results into compact Markdown tables."""

import json
import os
import sys
from collections import defaultdict


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(base_dir, "results.jsonl")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    by_input = defaultdict(list)
    for r in rows:
        by_input[r["input"]].append(r)

    for inp, items in by_input.items():
        print(f"\n### Input: `{inp}` ({items[0]['audio_dur_s']:.2f}s)")
        print(
            "| Config | Engine/Detail | Chunks | Speech(s) | Load(s) | Audio(s) | VAD(s) | ASR(s) | E2E(s) | RTF(E2E) | Peak RSS(MB) | WER | Reps |"
        )
        print(
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for r in items:
            eng = r.get("engine", "sherpa-onnx")
            reps = len(r.get("reps", []))
            print(
                f"| {r['name']} | {eng} | {r['num_chunks']} | {r['speech_dur_s']:.1f} "
                f"| {r['model_load_s']:.2f} | {r.get('ffmpeg_s', 0):.3f} | {r.get('vad_s', 0):.3f} "
                f"| {r['asr_s']:.2f} | {r['e2e_s']:.2f} | {r['rtf_e2e']:.3f} "
                f"| {r['peak_rss_mb']:.1f} | {r['wer']*100:.2f}% | {reps} |"
            )


if __name__ == "__main__":
    main()
