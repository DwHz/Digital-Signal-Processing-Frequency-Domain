"""
Module 3: Non-Stationary Time-Frequency Analysis Benchmark
  Compares Short-Time Fourier Transform (STFT) vs. Analytic Morlet Continuous
  Wavelet Scalogram on a multi-component signal:
    - Quadratic FM chirp (30 Hz -> 220 Hz)
    - Low-frequency steady tone (18 Hz)
    - High-frequency micro-transient burst (t = 1.15 s, 310 Hz)

Generates: assets/time_frequency_comparison.png
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.signal import stft


BG_FIG    = "#0B1018"
BG_PANEL  = "#111824"
GRID_COL  = "#223044"
TEXT_MAIN = "#E6EDF3"
TEXT_DIM  = "#8B9BB4"
CYAN      = "#00E5FF"
AMBER     = "#FFB300"


def apply_dark_style(ax):
    ax.set_facecolor(BG_PANEL)
    ax.grid(True, color=GRID_COL, linewidth=0.6, alpha=0.7, linestyle="--")
    ax.tick_params(colors=TEXT_DIM, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#2A3A52")
        spine.set_linewidth(0.9)
    ax.xaxis.label.set_color(TEXT_MAIN)
    ax.yaxis.label.set_color(TEXT_MAIN)
    ax.title.set_color(TEXT_MAIN)


def morlet_cwt_fft(x: np.ndarray, fs: float, freqs: np.ndarray, w0: float = 6.0) -> np.ndarray:
    """Fast FFT-domain analytic Morlet CWT (no deprecated scipy.signal.cwt needed)."""
    n = len(x)
    x_fft = np.fft.fft(x)
    omega = 2.0 * np.pi * np.fft.fftfreq(n, d=1.0 / fs)
    scalogram = np.zeros((len(freqs), n), dtype=np.float64)
    for idx, f_target in enumerate(freqs):
        s = w0 / (2.0 * np.pi * f_target)
        # Analytic Morlet wavelet in frequency domain
        psi_hat = (omega > 0.0) * np.exp(-0.5 * (s * omega - w0) ** 2)
        psi_hat *= np.sqrt(2.0 * np.pi * s * fs)
        coeff = np.fft.ifft(x_fft * psi_hat)
        scalogram[idx, :] = np.abs(coeff)
    return scalogram


def main():
    root = Path(__file__).resolve().parent.parent
    assets = root / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7)
    fs = 1000.0
    dur = 2.0
    t = np.arange(int(fs * dur)) / fs

    # Multi-component non-stationary test signal
    f_chirp_inst = 35.0 + 45.0 * (t ** 2)  # 35 Hz -> 215 Hz quadratic chirp
    phi_chirp = 2.0 * np.pi * np.cumsum(f_chirp_inst) / fs
    x_chirp = 1.0 * np.sin(phi_chirp)
    x_low   = 0.85 * np.sin(2.0 * np.pi * 18.0 * t)
    x_burst = 1.35 * np.exp(-0.5 * ((t - 1.15) / 0.018) ** 2) * np.sin(2.0 * np.pi * 310.0 * (t - 1.15))
    x = x_chirp + x_low + x_burst + rng.normal(0.0, 0.22, size=len(t))

    # 1. STFT (fixed window = 128 samples -> balanced, but fixed resolution everywhere)
    f_stft, t_stft, Zxx = stft(x, fs=fs, nperseg=128, noverlap=116, window="hann")
    stft_db = 20.0 * np.log10(np.abs(Zxx) + 1e-6)

    # 2. Analytic Morlet CWT (adaptive resolution: sharp freq at low f, sharp time at high f)
    freqs_cwt = np.linspace(8.0, 380.0, 140)
    cwt_mag = morlet_cwt_fft(x, fs, freqs_cwt, w0=6.5)
    cwt_db = 20.0 * np.log10(cwt_mag / (np.max(cwt_mag) + 1e-12) + 1e-4)

    fig = plt.figure(figsize=(14.0, 5.4), dpi=160, facecolor=BG_FIG)
    gs = GridSpec(1, 2, figure=fig, wspace=0.22, left=0.065, right=0.955, top=0.83, bottom=0.13)

    fig.suptitle(
        "Time-Frequency Resolution Tradeoff: Fixed-Window STFT vs. Adaptive Morlet Wavelet Scalogram",
        color=TEXT_MAIN, fontsize=13.5, fontweight="bold", y=0.94
    )

    ax1 = fig.add_subplot(gs[0, 0])
    apply_dark_style(ax1)
    m_f = f_stft <= 380.0
    vmax1 = np.percentile(stft_db[m_f, :], 99.5)
    p1 = ax1.pcolormesh(t_stft, f_stft[m_f], stft_db[m_f, :], shading="gouraud",
                        cmap="inferno", vmin=vmax1 - 36, vmax=vmax1)
    ax1.annotate("310 Hz Transient\n(Smeared in Time)", xy=(1.15, 310), xytext=(1.32, 330),
                 color=CYAN, fontsize=8.5, arrowprops=dict(arrowstyle="->", color=CYAN))
    ax1.set_title("1. STFT Spectrogram (Fixed 128 ms Resolution)", fontsize=11, pad=8)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Frequency (Hz)")
    c1 = fig.colorbar(p1, ax=ax1, pad=0.02)
    c1.set_label("Power (dB)", color=TEXT_DIM, fontsize=8.5)
    c1.ax.tick_params(colors=TEXT_DIM, labelsize=8)

    ax2 = fig.add_subplot(gs[0, 1])
    apply_dark_style(ax2)
    p2 = ax2.pcolormesh(t, freqs_cwt, cwt_db, shading="gouraud", cmap="inferno", vmin=-34, vmax=0)
    ax2.annotate("310 Hz Burst\n(Razor-Sharp Time Loc.)", xy=(1.15, 310), xytext=(1.30, 330),
                 color=AMBER, fontsize=8.5, arrowprops=dict(arrowstyle="->", color=AMBER))
    ax2.annotate("18 Hz Tone\n(Sharp Freq)", xy=(0.35, 18), xytext=(0.25, 118),
                 color=CYAN, fontsize=8.5, arrowprops=dict(arrowstyle="->", color=CYAN))
    ax2.set_title("2. Analytic Morlet CWT (Multi-Resolution Adaptive)", fontsize=11, pad=8)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Frequency (Hz)")
    c2 = fig.colorbar(p2, ax=ax2, pad=0.02)
    c2.set_label("Rel. Power (dB)", color=TEXT_DIM, fontsize=8.5)
    c2.ax.tick_params(colors=TEXT_DIM, labelsize=8)

    out_path = assets / "time_frequency_comparison.png"
    fig.savefig(out_path, dpi=160, facecolor=BG_FIG)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    main()
