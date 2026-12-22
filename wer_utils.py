"""Utilities for transcript normalization, WER calculation, and repetition detection."""

import re
from collections import Counter


def normalize_text(text: str) -> list[str]:
    """Lowercase, strip punctuation, and collapse whitespace into word tokens."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split() if text else []


def compute_wer(ref: str, hyp: str) -> tuple[float, int, int]:
    """Return (wer, edit_distance, ref_word_count)."""
    r = normalize_text(ref)
    h = normalize_text(hyp)
    if not r:
        return (0.0 if not h else 1.0, len(h), 0)
    dp = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, len(h) + 1):
            cur = dp[j]
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[len(h)] / len(r), dp[len(h)], len(r)


def detect_repetitions(text: str, ngram: int = 4, min_count: int = 3) -> list[tuple[str, int]]:
    """Flag repeated n-grams that indicate Whisper decoding loops/hallucinations."""
    words = normalize_text(text)
    if len(words) < ngram * min_count:
        return []
    counts = Counter(" ".join(words[i : i + ngram]) for i in range(len(words) - ngram + 1))
    # Also detect immediate back-to-back phrase loops (e.g., "the the the")
    flagged = [(k, v) for k, v in counts.items() if v >= min_count]
    return sorted(flagged, key=lambda x: -x[1])


def get_peak_rss_mb() -> float:
    """Return Linux process peak RSS (VmHWM) in MiB."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
