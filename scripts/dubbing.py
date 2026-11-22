"""SRT-driven dubbing with VoxCPM hi-fi cloning.

Inputs:
  * source audio (any format librosa can read)
  * source SRT  — transcript of the source audio, with timings
  * target SRT  — translated subtitles (timings usually identical to the source SRT)

Pipeline:
  1. Cut the source audio into per-line reference clips using the source SRT.
  2. For every line of the target SRT, pick the matching source clip (by time overlap)
     and synthesize the translated text in hi-fi mode:
         prompt_wav_path = clip, prompt_text = source text, reference_wav_path = clip
  3. Trim silence, fit each generated clip into its subtitle slot (speed up / pad),
     and place it on a timeline as long as the source audio.

Outputs (in --out-dir):
  refs/0001.wav ...      reference clips cut from the source audio
  segments/0001.wav ...  raw synthesized lines (reused on re-run unless --overwrite)
  dubbed.wav             the assembled dubbing track
  manifest.json          per-line details (reference used, durations, speed factor)

Example:
  python scripts/dubbing.py --audio input.wav --src-srt zh.srt --tgt-srt en.srt --out-dir dub_out
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, asdict

import librosa
import numpy as np
import soundfile as sf

# --------------------------------------------------------------------------- #
# SRT parsing
# --------------------------------------------------------------------------- #

_TIME_RE = re.compile(
    r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)"
)
_TAG_RE = re.compile(r"<[^>]+>|\{\\[^}]*\}")  # <i>..</i>, {\an8} etc.


@dataclass
class Cue:
    index: int
    start: float
    end: float
    text: str


def _to_sec(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")[:3]) / 1000.0


def parse_srt(path: str) -> list[Cue]:
    """Line-based SRT parser; tolerant of BOM, mixed line endings and missing blank lines."""
    with open(path, "r", encoding="utf-8-sig") as f:
        lines = re.split(r"\r\n|\r|\n", f.read())
    raw: list[tuple[float, float, list[str]]] = []
    for line in lines:
        m = _TIME_RE.search(line)
        if m:
            g = m.groups()
            raw.append((_to_sec(*g[:4]), _to_sec(*g[4:]), []))
        elif raw and line.strip():
            raw[-1][2].append(line.strip())
    cues: list[Cue] = []
    for start, end, text_lines in raw:
        # The last line before the next timing line may be the next cue's index number.
        if text_lines and text_lines[-1].isdigit():
            text_lines = text_lines[:-1]
        text = " ".join(_TAG_RE.sub("", l).strip() for l in text_lines).strip()
        if text:
            cues.append(Cue(0, start, end, text))
    cues.sort(key=lambda c: c.start)
    for i, c in enumerate(cues, 1):
        c.index = i
    return cues


# --------------------------------------------------------------------------- #
# Matching target cues to source cues
# --------------------------------------------------------------------------- #


def match_source(tgt: Cue, src_cues: list[Cue]) -> int:
    """Index into src_cues of the cue overlapping tgt most (nearest midpoint if none overlap)."""
    best, best_ov = -1, 0.0
    for i, s in enumerate(src_cues):
        ov = min(tgt.end, s.end) - max(tgt.start, s.start)
        if ov > best_ov:
            best, best_ov = i, ov
    if best >= 0:
        return best
    mid = (tgt.start + tgt.end) / 2
    return min(range(len(src_cues)), key=lambda i: abs((src_cues[i].start + src_cues[i].end) / 2 - mid))


def usable_ref(idx: int, src_cues: list[Cue], min_sec: float) -> int:
    """If the matched clip is too short for good cloning, fall back to the nearest long-enough one."""
    if src_cues[idx].end - src_cues[idx].start >= min_sec:
        return idx
    candidates = [i for i, c in enumerate(src_cues) if c.end - c.start >= min_sec]
    if not candidates:
        return idx
    return min(candidates, key=lambda i: abs(i - idx))


# --------------------------------------------------------------------------- #
# Audio helpers
# --------------------------------------------------------------------------- #


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def fit_to_slot(wav: np.ndarray, sr: int, slot: float, max_speed: float) -> tuple[np.ndarray, float]:
    """Speed up (pitch-preserving) up to max_speed so wav fits in `slot` seconds."""
    dur = len(wav) / sr
    if slot <= 0 or dur <= slot:
        return wav, 1.0
    rate = min(dur / slot, max_speed)
    if rate > 1.01:
        wav = librosa.effects.time_stretch(wav, rate=rate)
    return wav, rate


def fade_out(wav: np.ndarray, sr: int, ms: float = 30.0) -> np.ndarray:
    n = min(len(wav), int(sr * ms / 1000))
    if n > 0:
        wav = wav.copy()
        wav[-n:] *= np.linspace(1.0, 0.0, n, dtype=wav.dtype)
    return wav


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main():
    ap = argparse.ArgumentParser(description="SRT-based dubbing with VoxCPM hi-fi cloning")
    ap.add_argument("--audio", required=True, help="Source audio file")
    ap.add_argument("--src-srt", required=True, help="SRT transcript of the source audio")
    ap.add_argument("--tgt-srt", required=True, help="Translated SRT to be dubbed")
    ap.add_argument("--out-dir", default="dubbing_out")
    ap.add_argument("--model", default="openbmb/VoxCPM2", help="HF repo id or local model dir")
    ap.add_argument("--device", default=None, help="cuda / cuda:0 / cpu / mps (default: auto)")
    ap.add_argument("--no-optimize", action="store_true", help="Disable torch.compile (faster startup)")
    ap.add_argument("--denoise", action="store_true", help="Denoise reference clips before cloning")
    ap.add_argument("--no-reference", action="store_true",
                    help="Use only prompt_wav+prompt_text (skip reference_wav_path)")
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=10, help="Inference timesteps")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--pad", type=float, default=0.05, help="Seconds of context added around each reference cut")
    ap.add_argument("--min-ref-sec", type=float, default=1.5,
                    help="References shorter than this borrow the nearest longer source line")
    ap.add_argument("--max-speed", type=float, default=1.35,
                    help="Max speed-up to fit a line into its slot (1.0 disables stretching)")
    ap.add_argument("--allow-overflow", action="store_true",
                    help="Let lines run into the gap before the next subtitle instead of being cut")
    ap.add_argument("--no-loudness-match", action="store_true", help="Don't match each line's RMS to its reference")
    ap.add_argument("--mix-original", type=float, default=0.0,
                    help="Also write dubbed_mix.wav with the original audio mixed in at this gain (e.g. 0.15)")
    ap.add_argument("--overwrite", action="store_true", help="Re-synthesize lines that already exist")
    ap.add_argument("--only", type=str, default=None, help="Only (re)generate these target line numbers, e.g. 3,7,12")
    args = ap.parse_args()

    # Subtitle text is printed to the console; avoid UnicodeEncodeError on cp1252/gbk consoles.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass

    src_cues = parse_srt(args.src_srt)
    tgt_cues = parse_srt(args.tgt_srt)
    if not src_cues or not tgt_cues:
        sys.exit("Empty or unparsable SRT file.")
    print(f"Source cues: {len(src_cues)}  Target cues: {len(tgt_cues)}", file=sys.stderr)

    ref_dir = os.path.join(args.out_dir, "refs")
    seg_dir = os.path.join(args.out_dir, "segments")
    os.makedirs(ref_dir, exist_ok=True)
    os.makedirs(seg_dir, exist_ok=True)

    # 1. Cut reference clips --------------------------------------------------
    src_wav, src_sr = librosa.load(args.audio, sr=None, mono=True)
    total_sec = len(src_wav) / src_sr
    ref_paths, ref_rms = [], []
    for c in src_cues:
        a = max(0, int((c.start - args.pad) * src_sr))
        b = min(len(src_wav), int((c.end + args.pad) * src_sr))
        clip = src_wav[a:b]
        p = os.path.join(ref_dir, f"{c.index:04d}.wav")
        sf.write(p, clip, src_sr)
        ref_paths.append(p)
        ref_rms.append(rms(clip))
    print(f"Wrote {len(ref_paths)} reference clips to {ref_dir}", file=sys.stderr)

    # 2. Load model -------------------------------------------------------------
    from voxcpm import VoxCPM

    model = VoxCPM.from_pretrained(
        args.model,
        load_denoiser=args.denoise,
        optimize=not args.no_optimize,
        device=args.device,
    )
    sr = model.tts_model.sample_rate
    only = {int(x) for x in args.only.split(",")} if args.only else None

    timeline = np.zeros(int(np.ceil(max(total_sec, tgt_cues[-1].end + 1.0) * sr)), dtype=np.float32)
    manifest = []

    # 3. Synthesize + place ---------------------------------------------------
    for k, t in enumerate(tgt_cues):
        si = usable_ref(match_source(t, src_cues), src_cues, args.min_ref_sec)
        s = src_cues[si]
        seg_path = os.path.join(seg_dir, f"{t.index:04d}.wav")
        need_gen = args.overwrite or not os.path.exists(seg_path) or (only is not None and t.index in only)

        if need_gen:
            print(f"[{t.index}/{len(tgt_cues)}] ref#{s.index} | {t.text}", file=sys.stderr)
            wav = model.generate(
                text=t.text,
                prompt_wav_path=ref_paths[si],
                prompt_text=s.text,
                reference_wav_path=None if args.no_reference else ref_paths[si],
                cfg_value=args.cfg,
                inference_timesteps=args.steps,
                denoise=args.denoise,
                seed=args.seed,
            )
            sf.write(seg_path, wav, sr)
        else:
            wav, _ = librosa.load(seg_path, sr=sr, mono=True)

        wav = np.asarray(wav, dtype=np.float32)
        raw_dur = len(wav) / sr
        trimmed, _ = librosa.effects.trim(wav, top_db=40)
        if trimmed.size:
            wav = trimmed

        if not args.no_loudness_match and ref_rms[si] > 0 and rms(wav) > 0:
            wav = wav * (ref_rms[si] / rms(wav))

        slot = t.end - t.start
        next_start = tgt_cues[k + 1].start if k + 1 < len(tgt_cues) else timeline.size / sr
        hard_limit = (next_start - t.start) if args.allow_overflow else slot
        wav, speed = fit_to_slot(wav, sr, slot, args.max_speed)
        truncated = False
        max_n = int(max(hard_limit, slot) * sr)
        if len(wav) > max_n:
            wav = fade_out(wav[:max_n], sr)
            truncated = True

        a = int(t.start * sr)
        b = min(a + len(wav), timeline.size)
        timeline[a:b] += wav[: b - a]

        manifest.append({
            "target": asdict(t),
            "reference": {"index": s.index, "text": s.text, "path": ref_paths[si]},
            "generated_sec": round(raw_dur, 3),
            "placed_sec": round(len(wav) / sr, 3),
            "slot_sec": round(slot, 3),
            "speed": round(speed, 3),
            "truncated": truncated,
        })
        if truncated:
            print(f"  ! line {t.index} truncated (consider shortening the translation or --allow-overflow)",
                  file=sys.stderr)

    # 4. Write outputs ----------------------------------------------------------
    peak = float(np.max(np.abs(timeline))) if timeline.size else 0.0
    if peak > 0.99:
        timeline *= 0.99 / peak
    out_path = os.path.join(args.out_dir, "dubbed.wav")
    sf.write(out_path, timeline, sr)
    print(f"Dubbed track: {out_path}", file=sys.stderr)

    if args.mix_original > 0:
        orig = librosa.resample(src_wav, orig_sr=src_sr, target_sr=sr) if src_sr != sr else src_wav
        mix = timeline.copy()
        n = min(len(orig), len(mix))
        mix[:n] += args.mix_original * orig[:n]
        peak = float(np.max(np.abs(mix)))
        if peak > 0.99:
            mix *= 0.99 / peak
        mix_path = os.path.join(args.out_dir, "dubbed_mix.wav")
        sf.write(mix_path, mix, sr)
        print(f"Mixed track:  {mix_path}", file=sys.stderr)

    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    n_trunc = sum(m["truncated"] for m in manifest)
    n_fast = sum(m["speed"] > 1.01 for m in manifest)
    print(f"Done. {len(manifest)} lines, {n_fast} sped up, {n_trunc} truncated.", file=sys.stderr)


if __name__ == "__main__":
    main()
