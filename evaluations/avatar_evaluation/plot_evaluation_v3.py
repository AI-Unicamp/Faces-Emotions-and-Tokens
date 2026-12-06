#!/usr/bin/env python3
"""
plot_evaluation_v3.py

Quick diagnostic: is there a visible cue of emotional change on the audio axis?

No video, no py-feat, no emotion classifier. Prosody only.
The single question this script answers: when the audio changes emotional
state, does any slow prosodic descriptor show a step?

If the answer is no, no face-audio correlation analysis based on prosody
will work, and the audio axis must come from an emotion model.

Descriptors (all aggregated over a centered sliding window):
  1. F0 median         -> register / base pitch
  2. F0 IQR            -> pitch variability (usually discriminates better
                          than the median; anger and joy widen the range)
  3. RMS p90           -> energy peak, robust to silence
  4. HF ratio (>1 kHz) -> proxy for vocal effort / tension (arousal)

Usage:
  python plot_evaluation_v3.py --audio speech.wav --out cue_check.png

  # with the stimulus segment boundaries (recommended):
  python plot_evaluation_v3.py --audio speech.wav \
      --segments "0:4:neutral,4:11:happy,11:16:neutral" \
      --out cue_check.png

  # window-size sweep, to find the right time scale:
  python plot_evaluation_v3.py --audio speech.wav --sweep --out cue_sweep.png
"""

import argparse
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa

ANALYSIS_SR = 16000     # resample everything: 48 kHz adds nothing here and
                        # makes pyin needlessly slow
FRAME = 1024            # ~64 ms at 16 kHz
HOP = 256               # ~16 ms at 16 kHz
HF_CUTOFF = 1000.0      # Hz, boundary for the high-frequency energy ratio
SILENCE_REL = 0.10      # frames below 10% of the RMS p90 become NaN

# F0 ceiling. The old default (C7, 2093 Hz) is too high for speech and
# invites octave errors: the estimator prefers a spurious peak at twice the
# frequency. 400 Hz comfortably covers female speaking voice.
F0_MIN_DEFAULT = 65.0
F0_MAX_DEFAULT = 400.0


# ---------------------------------------------------------------------------
# Frame-level extraction
# ---------------------------------------------------------------------------
def median_filter_nan(x, k=5):
    """NaN-aware median filter; smooths isolated octave jumps."""
    n = len(x)
    out = np.full(n, np.nan)
    half = k // 2
    for i in range(n):
        w = x[max(0, i - half):min(n, i + half + 1)]
        w = w[~np.isnan(w)]
        if len(w):
            out[i] = np.median(w)
    return out


def frame_level_features(audio_path, f0_method="pyin",
                         fmin=F0_MIN_DEFAULT, fmax=F0_MAX_DEFAULT,
                         trim_start=5.0, trim_end=5.0):
    y_full, sr = librosa.load(audio_path, sr=ANALYSIS_SR, mono=True)
    dur_full = len(y_full) / sr

    # Trim the edges: articulation onset and the tail of the last syllable create
    # transients that dominate the envelope and inflate the deviation of the
    # outer segments. The time axis stays in the original file reference
    # (offset = trim_start), so segments and video remain aligned.
    i0 = int(round(trim_start * sr))
    i1 = len(y_full) - int(round(trim_end * sr))
    if i1 - i0 < sr:                        # less than 1 s left
        raise SystemExit(
            f"\nERROR: after trimming {trim_start:.2f}s from the start and "
            f"{trim_end:.2f}s from the end, less than 1 s of audio is left "
            f"(original duration {dur_full:.2f}s). Reduce --trim.\n")
    y = y_full[i0:i1]
    t_offset = i0 / sr

    rms = librosa.feature.rms(y=y, frame_length=FRAME, hop_length=HOP)[0]
    t = librosa.times_like(rms, sr=sr, hop_length=HOP) + t_offset

    # silence mask: keeps silence out of F0 and the HF ratio
    thr = SILENCE_REL * np.percentile(rms, 90)
    voiced_energy = rms > thr

    if f0_method == "pyin":
        f0, voiced_flag, _ = librosa.pyin(
            y, fmin=fmin, fmax=fmax,
            sr=sr, frame_length=FRAME, hop_length=HOP,
        )
    else:
        # yin has no voicing detection: it returns an estimate for every
        # frame, including fricatives, noise and residual silence. Without gating,
        # the median and IQR become artefacts. Gating here is (a) energy,
        # (b) plausible range, (c) a short median filter against isolated
        # octave jumps. Even so, prefer pyin for the final figure.
        f0 = librosa.yin(
            y, fmin=fmin, fmax=fmax,
            sr=sr, frame_length=FRAME, hop_length=HOP,
        )
        f0 = np.asarray(f0, dtype=float)
        f0[(f0 <= fmin * 1.02) | (f0 >= fmax * 0.98)] = np.nan
        f0 = median_filter_nan(f0, k=5)
        voiced_flag = ~np.isnan(f0)

    f0 = np.asarray(f0, dtype=float)
    f0[~voiced_flag] = np.nan
    f0[~voiced_energy[:len(f0)]] = np.nan

    # final outlier rejection: outside [p5/2, p95*2] of the distribution itself
    valid = f0[~np.isnan(f0)]
    if len(valid) > 20:
        lo, hi = np.percentile(valid, 5) * 0.5, np.percentile(valid, 95) * 2.0
        f0[(f0 < lo) | (f0 > hi)] = np.nan

    # energy ratio above HF_CUTOFF
    S = np.abs(librosa.stft(y, n_fft=FRAME, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=FRAME)
    total = S.sum(axis=0)
    hi = S[freqs > HF_CUTOFF].sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        hf_ratio = np.where(total > 0, hi / total, np.nan)
    hf_ratio[~voiced_energy[:len(hf_ratio)]] = np.nan

    n = min(len(t), len(rms), len(f0), len(hf_ratio))
    return {
        "t": t[:n], "rms": rms[:n], "f0": f0[:n], "hf": hf_ratio[:n],
        "sr": sr,
        "dur": dur_full,                    # duration of the original file
        "t0": t_offset,                     # start of the analysed region
        "t1": t_offset + len(y) / sr,       # end of the analysed region
        "trim": (trim_start, trim_end),
    }


# ---------------------------------------------------------------------------
# Aggregation over a centered sliding window
# ---------------------------------------------------------------------------
def rolling(t, values, win, hop, fn):
    """Apply fn to each centered window of width win, with step hop."""
    centers = np.arange(t[0] + win / 2, t[-1] - win / 2 + 1e-9, hop)
    if len(centers) == 0:
        centers = np.array([(t[0] + t[-1]) / 2])
    out = np.full(len(centers), np.nan)
    half = win / 2
    for i, c in enumerate(centers):
        m = (t >= c - half) & (t <= c + half)
        chunk = values[m]
        chunk = chunk[~np.isnan(chunk)]
        if len(chunk) >= 3:                 # avoid single-sample statistics
            out[i] = fn(chunk)
    return centers, out


def envelopes(feat, win, hop):
    t = feat["t"]
    c, f0_med = rolling(t, feat["f0"], win, hop, np.median)
    _, f0_iqr = rolling(t, feat["f0"], win, hop,
                        lambda x: np.percentile(x, 75) - np.percentile(x, 25))
    _, rms_p90 = rolling(t, feat["rms"], win, hop,
                         lambda x: np.percentile(x, 90))
    _, hf_med = rolling(t, feat["hf"], win, hop, np.median)
    return {
        "t": c,
        "F0 median (Hz)": f0_med,
        "F0 IQR (Hz)": f0_iqr,
        "RMS p90": rms_p90,
        "HF ratio (>1kHz)": hf_med,
    }


# ---------------------------------------------------------------------------
# Segments and effect size
# ---------------------------------------------------------------------------
def parse_segments(spec):
    """'0:4:neutral,4:11:happy' -> [(0.0, 4.0, 'neutral'), (4.0, 11.0, 'happy')]"""
    if not spec:
        return []
    segs = []
    for part in spec.split(","):
        bits = part.split(":")
        if len(bits) != 3:
            raise ValueError(f"malformed segment: {part}")
        segs.append((float(bits[0]), float(bits[1]), bits[2]))
    return segs


def validate_segments(segs, dur):
    """Abort if a segment falls outside the audio, instead of returning d = nan."""
    bad = [s for s in segs if s[0] >= dur]
    if bad:
        names = ", ".join(f"{s[2]} [{s[0]:.1f}-{s[1]:.1f}s]" for s in bad)
        raise SystemExit(
            f"\nERROR: the audio is {dur:.2f}s long, but these segments start after "
            f"the end of the file:\n  {names}\n"
            f"Check the duration of the wav (and of the matching mp4) before "
            f"interpreting anything.\n")
    clipped = []
    for s0, s1, lab in segs:
        if s1 > dur:
            warnings.warn(f"segment '{lab}' truncated from {s1:.1f}s to {dur:.2f}s")
            s1 = dur
        clipped.append((s0, s1, lab))
    return clipped


# ---------------------------------------------------------------------------
# Boundary search without labels
# ---------------------------------------------------------------------------
def scan_split(env, edge=1.5, step=0.25):
    """Scan candidate cuts and report the one that maximizes |d| between halves.

    Useful when the transition point is unknown. WARNING: the cut is chosen
    by looking at the data, so the resulting |d| is optimistic by
    construction. Use it to locate the boundary and compare it with the true
    one, never as a reportable number.
    """
    keys = [k for k in env if k != "t"]
    t = env["t"]
    cuts = np.arange(t[0] + edge, t[-1] - edge, step)
    if len(cuts) < 2:
        print("\nAudio too short for a boundary scan.\n")
        return {}

    print("\nBoundary scan (data-fitted cut, optimistic d)")
    print("-" * 62)
    best = {}
    for k in keys:
        ds = []
        for c in cuts:
            d = cohens_d(env[k][t < c], env[k][t >= c])
            ds.append(0.0 if np.isnan(d) else abs(d))
        ds = np.array(ds)
        i = int(np.argmax(ds))
        best[k] = (cuts[i], ds[i])
        print(f"  {k:<22} best cut = {cuts[i]:5.2f}s   |d| = {ds[i]:.2f}")
    print("-" * 62)
    cs = [v[0] for v in best.values()]
    print(f"  median cut: {np.median(cs):.2f}s   "
          f"(spread: {np.min(cs):.2f} to {np.max(cs):.2f}s)")
    print("  Cuts that agree across descriptors suggest a real boundary.")
    print("  Scattered cuts suggest there is no prosodic transition.\n")
    return best


def cohens_d(a, b):
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return np.nan
    return (a.mean() - b.mean()) / sp


def report_effect_sizes(env, segs):
    """d between each pair of segments, per descriptor.

    Note: envelope samples are strongly autocorrelated (overlapping windows),
    so d here is descriptive, used to rank descriptors by separability.
    It is not a hypothesis test.
    """
    if len(segs) < 2:
        return
    keys = [k for k in env if k != "t"]
    t = env["t"]
    print("\nEffect size (Cohen's d) between segments")
    print("-" * 62)
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            s1, s2 = segs[i], segs[j]
            m1 = (t >= s1[0]) & (t < s1[1])
            m2 = (t >= s2[0]) & (t < s2[1])
            print(f"\n  {s1[2]} [{s1[0]:.1f}-{s1[1]:.1f}s]  vs  "
                  f"{s2[2]} [{s2[0]:.1f}-{s2[1]:.1f}s]")
            for k in keys:
                d = cohens_d(env[k][m1], env[k][m2])
                mark = ""
                if not np.isnan(d):
                    a = abs(d)
                    mark = "  <-- large" if a >= 0.8 else ("  <-- medium" if a >= 0.5 else "")
                print(f"      {k:<22} d = {d:+.2f}{mark}")
    print("\n" + "-" * 62)
    print("Reference: |d| >= 0.8 large, 0.5 medium, 0.2 small.")
    print("If no descriptor exceeds ~0.5, raw prosody is not usable as the")
    print("audio axis and the next step is a model-based arousal curve.\n")


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def mark_trim(ax, feat):
    """Shade the discarded edges, so the trimming is explicit in the figure."""
    t0, t1, dur = feat["t0"], feat["t1"], feat["dur"]
    if t0 > 0:
        ax.axvspan(0, t0, color="0.6", alpha=0.35, zorder=4, lw=0, hatch="//")
    if t1 < dur:
        ax.axvspan(t1, dur, color="0.6", alpha=0.35, zorder=4, lw=0, hatch="//")


def shade_segments(ax, segs):
    palette = {"neutro": "0.85", "neutral": "0.85"}
    cycle = ["#ffd9b3", "#b3d9ff", "#c6f0c6", "#f0c6f0"]
    ci = 0
    for s0, s1, lab in segs:
        key = lab.lower()
        if key in palette:
            color = palette[key]
        else:
            color = cycle[ci % len(cycle)]
            ci += 1
        ax.axvspan(s0, s1, color=color, alpha=0.45, zorder=0, lw=0)
        ax.axvline(s0, color="0.4", lw=0.8, ls="--", zorder=1)
        ax.axvline(s1, color="0.4", lw=0.8, ls="--", zorder=1)


def plot_envelopes(feat, env, segs, win, out_path):
    keys = [k for k in env if k != "t"]
    fig, axes = plt.subplots(len(keys), 1, figsize=(11, 2.1 * len(keys)),
                             sharex=True)
    raw_for = {"F0 median (Hz)": ("f0", "tab:red"),
               "RMS p90": ("rms", "tab:blue")}

    for ax, k in zip(axes, keys):
        if segs:
            shade_segments(ax, segs)
        if k in raw_for:                    # raw signal in the background, for contrast
            src, col = raw_for[k]
            ax.plot(feat["t"], feat[src], color=col, lw=0.6, alpha=0.25, zorder=2)
        ax.plot(env["t"], env[k], color="k", lw=2.0, zorder=3)
        mark_trim(ax, feat)
        ax.set_xlim(0, feat["dur"])
        ax.set_ylabel(k, fontsize=9)
        ax.grid(alpha=0.25)

    axes[0].set_title(f"Slow prosodic cue  -  window = {win:.1f}s "
                      f"(black = envelope, light colour = raw)", pad=18)
    if segs:
        for s0, s1, lab in segs:
            axes[0].text((s0 + s1) / 2, 1.02, lab,
                         transform=axes[0].get_xaxis_transform(),
                         ha="center", va="bottom", fontsize=9, weight="bold",
                         clip_on=False)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Figure saved to: {out_path}")


def plot_sweep(feat, segs, wins, hop, out_path):
    """Same descriptor under several windows: finds the time scale of the cue."""
    keys = ["F0 median (Hz)", "F0 IQR (Hz)", "RMS p90", "HF ratio (>1kHz)"]
    fig, axes = plt.subplots(len(keys), 1, figsize=(11, 2.1 * len(keys)),
                             sharex=True)
    for w in wins:
        env = envelopes(feat, w, hop)
        for ax, k in zip(axes, keys):
            ax.plot(env["t"], env[k], lw=1.6, label=f"{w:.1f}s")
    for ax, k in zip(axes, keys):
        if segs:
            shade_segments(ax, segs)
        mark_trim(ax, feat)
        ax.set_xlim(0, feat["dur"])
        ax.set_ylabel(k, fontsize=9)
        ax.grid(alpha=0.25)
    axes[0].legend(title="window", fontsize=8, ncol=len(wins), loc="upper right")
    axes[0].set_title("Window-size sweep")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Figure saved to: {out_path}")


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(
        description="Check for a visible prosodic cue of emotional change")
    p.add_argument("--audio", required=True)
    p.add_argument("--win", type=float, default=1.5,
                   help="envelope window in seconds (default 1.5)")
    p.add_argument("--hop", type=float, default=0.1,
                   help="envelope step in seconds (default 0.1)")
    p.add_argument("--segments", default=None,
                   help="'start:end:label,...' in seconds")
    p.add_argument("--f0-method", choices=["pyin", "yin"], default="pyin",
                   help="pyin is the default: yin does not detect voicing and "
                        "distorts the F0 median and IQR")
    p.add_argument("--fmin", type=float, default=F0_MIN_DEFAULT)
    p.add_argument("--fmax", type=float, default=F0_MAX_DEFAULT,
                   help="F0 ceiling (default 400 Hz; above this, octave errors appear)")
    p.add_argument("--scan-split", action="store_true",
                   help="scan candidate cuts when the boundary is unknown")
    p.add_argument("--trim", type=float, default=0.5,
                   help="seconds discarded from EACH edge of the audio "
                        "(default 0.5; use 0 to disable)")
    p.add_argument("--trim-start", type=float, default=None,
                   help="overrides --trim at the start only")
    p.add_argument("--trim-end", type=float, default=None,
                   help="overrides --trim at the end only")
    p.add_argument("--sweep", action="store_true",
                   help="plot several overlaid windows instead of one")
    p.add_argument("--sweep-wins", type=float, nargs="+",
                   default=[0.5, 1.0, 2.0, 3.0])
    p.add_argument("--out", default="audio_cue_check.png")
    args = p.parse_args()

    segs = parse_segments(args.segments)

    ts = args.trim if args.trim_start is None else args.trim_start
    te = args.trim if args.trim_end is None else args.trim_end

    print(f"Extracting frame-level features ({args.f0_method})...")
    feat = frame_level_features(args.audio, args.f0_method,
                                fmin=args.fmin, fmax=args.fmax,
                                trim_start=ts, trim_end=te)
    print(f"  file duration: {feat['dur']:.2f}s, "
          f"analysis sr: {feat['sr']} Hz")
    if ts or te:
        print(f"  edge trimming: -{ts:.2f}s at the start, -{te:.2f}s at the end  "
              f"-> analysed region {feat['t0']:.2f}s to {feat['t1']:.2f}s")
    print(f"  frames: {len(feat['t'])}")
    voiced = np.mean(~np.isnan(feat["f0"])) * 100
    f0v = feat["f0"][~np.isnan(feat["f0"])]
    if len(f0v):
        print(f"  frames with valid F0: {voiced:.1f}%  |  "
              f"global F0 median: {np.median(f0v):.0f} Hz  "
              f"(p5 {np.percentile(f0v, 5):.0f}, p95 {np.percentile(f0v, 95):.0f})")
        if np.median(f0v) > 350:
            warnings.warn("Global F0 median above 350 Hz: suspect an "
                          "octave error and reduce --fmax.")
    if voiced < 20:
        warnings.warn("Very little valid F0; the pitch envelope will be unstable.")

    segs = validate_segments(segs, feat["dur"])

    if args.sweep:
        plot_sweep(feat, segs, args.sweep_wins, args.hop, args.out)
        env = envelopes(feat, args.win, args.hop)
    else:
        env = envelopes(feat, args.win, args.hop)
        plot_envelopes(feat, env, segs, args.win, args.out)

    report_effect_sizes(env, segs)

    if args.scan_split or not segs:
        scan_split(env)


if __name__ == "__main__":
    main()
