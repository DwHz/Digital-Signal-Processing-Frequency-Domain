"""
Module 1 & 2 Combined Benchmark:
  1. Spectral Leakage & Windowing Tradeoffs (Dynamic Range vs. Main-Lobe Width)
  2. Industrial Bearing Fault Diagnosis via Resonance Bandpass + Hilbert Envelope Spectrum
     (Revealing a weak 107 Hz BPFO impulse train buried in -6 dB broadband noise)

Generates: assets/frequency_diagnostics_showcase.png
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.signal import butter, sosfiltfilt, hilbert, welch, windows


BG_FIG    = "#0B1018"
BG_PANEL  = "#111824"
GRID_COL  = "#223044"
TEXT_MAIN = "#E6EDF3"
TEXT_DIM  = "#8B9BB4"
CYAN      = "#00E5FF"
MAGENTA   = "#FF3B8D"
AMBER     = "#FFB300"
GREEN     = "#00E676"
CORAL     = "#FF6E40"


def apply_dark_style(ax):
    ax.set_facecolor(BG_PANEL)
    ax.grid(True, color=GRID_COL, linewidth=0.65, alpha=0.85, linestyle="--")
    ax.tick_params(colors=TEXT_DIM, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#2A3A52")
        spine.set_linewidth(0.9)
    ax.xaxis.label.set_color(TEXT_MAIN)
    ax.yaxis.label.set_color(TEXT_MAIN)
    ax.title.set_color(TEXT_MAIN)


def run_benchmark(assets_dir: Path):
    rng = np.random.default_rng(2026)

    # ------------------------------------------------------------------
    # PART A: Spectral Leakage — Weak Tone (-42 dB) Next to Strong Tone
    # ------------------------------------------------------------------
    fs_a = 1000.0
    n_a = 1024
    t_a = np.arange(n_a) / fs_a
    # Non-integer bin frequency for strong tone -> maximizes spectral leakage
    f_strong = 120.37
    f_weak = 148.0
    x_a = 1.0 * np.sin(2.0 * np.pi * f_strong * t_a) + 0.008 * np.sin(2.0 * np.pi * f_weak * t_a)

    freqs_a = np.fft.rfftfreq(n_a, d=1.0 / fs_a)
    win_specs = [
        ("Rectangular (No Window)", np.ones(n_a), CORAL),
        ("Hann Window", windows.hann(n_a, sym=False), CYAN),
        ("Blackman-Harris (4-term)", windows.blackmanharris(n_a, sym=False), GREEN),
    ]

    # ------------------------------------------------------------------
    # PART B: Industrial Bearing Outer-Race Fault (BPFO = 107 Hz)
    #         Modulating a 3.2 kHz structural resonance, buried in noise
    # ------------------------------------------------------------------
    fs_b = 12000.0
    dur_b = 2.0
    n_b = int(fs_b * dur_b)
    t_b = np.arange(n_b) / fs_b

    bpfo_hz = 107.0       # Ball Pass Frequency Outer race
    f_res = 3200.0        # High-frequency structural resonance excited by impacts
    zeta_decay = 650.0    # Exponential damping rate (1/s)

    # Synthesize periodic bearing impulse train with realistic ~1.5% slip jitter
    fault_sig = np.zeros(n_b)
    impact_t = 0.01
    while impact_t < dur_b - 0.01:
        idx0 = int(impact_t * fs_b)
        seg_len = min(int(0.012 * fs_b), n_b - idx0)
        tau = np.arange(seg_len) / fs_b
        amp = 1.0 + 0.25 * np.sin(2.0 * np.pi * 29.0 * impact_t)  # shaft-speed load modulation
        fault_sig[idx0:idx0 + seg_len] += amp * np.exp(-zeta_decay * tau) * np.sin(2.0 * np.pi * f_res * tau)
        impact_t += (1.0 / bpfo_hz) * (1.0 + rng.normal(0.0, 0.012))

    # Add strong low-frequency shaft/gear harmonics + heavy broadband industrial noise (-6 dB SNR)
    shaft_interf = 1.2 * np.sin(2.0 * np.pi * 29.0 * t_b) + 0.8 * np.sin(2.0 * np.pi * 58.0 * t_b)
    sig_power = np.mean(fault_sig ** 2)
    noise_std = np.sqrt(sig_power * (10.0 ** (6.0 / 10.0)))  # -6 dB SNR relative to fault impulses
    vib_raw = fault_sig + shaft_interf + rng.normal(0.0, noise_std, size=n_b)

    # Raw FFT / Welch PSD (fault completely hidden!)
    f_psd, p_raw = welch(vib_raw, fs=fs_b, nperseg=2048, noverlap=1024)
    p_raw_db = 10.0 * np.log10(p_raw + 1e-12)

    # Resonance Bandpass [2200, 4200] Hz -> Hilbert Analytic Envelope -> Demodulated FFT
    sos_bp = butter(4, [2200.0, 4200.0], btype="bandpass", fs=fs_b, output="sos")
    vib_bp = sosfiltfilt(sos_bp, vib_raw)
    envelope = np.abs(hilbert(vib_bp))
    envelope -= np.mean(envelope)

    env_fft = np.abs(np.fft.rfft(envelope * windows.hann(n_b, sym=False))) * (2.0 / n_b)
    f_env = np.fft.rfftfreq(n_b, d=1.0 / fs_b)

    # Compute BPFO peak SNR in envelope spectrum (0..500 Hz)
    mask_env = (f_env >= 15.0) & (f_env <= 500.0)
    k_bpfo = np.argmin(np.abs(f_env - bpfo_hz))
    peak_val = np.max(env_fft[k_bpfo - 2:k_bpfo + 3])
    bg_med = np.median(env_fft[mask_env])
    env_snr_db = 20.0 * np.log10((peak_val + 1e-12) / (bg_med + 1e-12))

    print(f"[OK] Bearing Envelope Diagnosis: BPFO = {bpfo_hz:.1f} Hz recovered at +{env_snr_db:.1f} dB over median floor")

    # ------------------------------------------------------------------
    # Plot 2x2 Industrial Frequency-Domain Showcase
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(14.5, 8.6), dpi=160, facecolor=BG_FIG)
    gs = GridSpec(2, 2, figure=fig, wspace=0.22, hspace=0.34,
                  left=0.065, right=0.965, top=0.88, bottom=0.08)

    fig.suptitle(
        "Industrial Frequency-Domain DSP Diagnostics  |  Windowing, Welch PSD & Bearing Envelope Demodulation",
        color=TEXT_MAIN, fontsize=14.0, fontweight="bold", y=0.955
    )
    fig.text(
        0.5, 0.916,
        f"Recovering -42 dB Weak Tones via Blackman-Harris  &  Extracting 107 Hz Bearing Fault Buried in -6 dB Noise (+{env_snr_db:.1f} dB Envelope SNR)",
        color=CYAN, fontsize=9.8, ha="center"
    )

    # Panel 1: Spectral Leakage & Windowing
    ax1 = fig.add_subplot(gs[0, 0])
    apply_dark_style(ax1)
    for label, w, col in win_specs:
        cg = np.mean(w)
        spec = np.abs(np.fft.rfft(x_a * w)) / (0.5 * n_a * cg)
        spec_db = 20.0 * np.log10(spec + 1e-12)
        ax1.plot(freqs_a, spec_db, color=col, lw=1.5, alpha=0.9, label=label)
    ax1.axvline(f_weak, color=AMBER, ls=":", lw=1.2, alpha=0.85)
    ax1.annotate("Weak Tone (-42 dB)\nHidden by Rect Leakage", xy=(f_weak, -42), xytext=(178, -28),
                 color=AMBER, fontsize=8.5, arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.0))
    ax1.set_xlim(80, 260)
    ax1.set_ylim(-115, 8)
    ax1.set_title("1. Spectral Leakage vs. Window Dynamic Range", fontsize=11, pad=8)
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("Magnitude (dB)")
    ax1.legend(loc="lower left", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.3)

    # Panel 2: Raw Vibration Time Series vs. Bandpass Resonance Filtered
    ax2 = fig.add_subplot(gs[0, 1])
    apply_dark_style(ax2)
    m_t = t_b <= 0.12
    ax2.plot(t_b[m_t] * 1e3, vib_raw[m_t], color=TEXT_DIM, lw=0.85, alpha=0.75, label="Raw Vibration (-6 dB SNR)")
    ax2.plot(t_b[m_t] * 1e3, vib_bp[m_t] * 2.5 - 6.0, color=CYAN, lw=1.0, label="Resonance BP (2.2-4.2 kHz)")
    ax2.plot(t_b[m_t] * 1e3, envelope[m_t] * 2.5 - 6.0, color=MAGENTA, lw=1.6, label="Hilbert Analytic Envelope")
    ax2.set_title("2. Bearing Vibration: Raw Signal vs. Resonance Envelope", fontsize=11, pad=8)
    ax2.set_xlabel("Time (ms)")
    ax2.set_ylabel("Amplitude (a.u., offset)")
    ax2.legend(loc="upper right", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.2)

    # Panel 3: Raw Welch PSD (Bearing Fault Invisible in Low Freq)
    ax3 = fig.add_subplot(gs[1, 0])
    apply_dark_style(ax3)
    ax3.plot(f_psd, p_raw_db, color=CORAL, lw=1.3, label="Raw Welch PSD (All Frequencies)")
    ax3.axvspan(2200, 4200, color=CYAN, alpha=0.14, label="Excited Resonance Band (2.2-4.2 kHz)")
    ax3.set_xlim(0, 6000)
    ax3.set_title("3. Conventional Welch PSD (107 Hz BPFO Buried in Noise)", fontsize=11, pad=8)
    ax3.set_xlabel("Frequency (Hz)")
    ax3.set_ylabel("PSD (dB/Hz)")
    ax3.legend(loc="upper right", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.3)

    # Panel 4: Demodulated Hilbert Envelope Spectrum (Sharp BPFO + Harmonics!)
    ax4 = fig.add_subplot(gs[1, 1])
    apply_dark_style(ax4)
    ax4.plot(f_env[mask_env], env_fft[mask_env], color=GREEN, lw=1.5, label="Hilbert Envelope Spectrum")
    for h_idx in [1, 2, 3]:
        fh = h_idx * bpfo_hz
        ax4.axvline(fh, color=AMBER, ls="--", lw=1.0, alpha=0.75)
        ax4.text(fh + 6, np.max(env_fft[mask_env]) * (0.92 - 0.14 * (h_idx - 1)),
                 f"{h_idx}x BPFO\n({fh:.0f} Hz)", color=AMBER, fontsize=8.3, fontweight="bold")
    ax4.set_xlim(15, 450)
    ax4.set_title(f"4. Envelope Spectrum: Sharp BPFO Harmonics (+{env_snr_db:.1f} dB SNR)", fontsize=11, pad=8)
    ax4.set_xlabel("Modulation Frequency (Hz)")
    ax4.set_ylabel("Envelope Magnitude (a.u.)")
    ax4.legend(loc="upper right", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.3)

    out_path = assets_dir / "frequency_diagnostics_showcase.png"
    fig.savefig(out_path, dpi=160, facecolor=BG_FIG)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    assets = root / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    run_benchmark(assets)
