# Industrial Frequency & Time-Frequency Signal Processing (`Digital-Signal-Processing-Frequency-Domain`)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](codes/)
[![SciPy](https://img.shields.io/badge/DSP-FFT%20%7C%20Welch%20%7C%20Hilbert%20%7C%20STFT%20%7C%20CWT-00E5FF?style=flat-square)](codes/)
[![License: MIT](https://img.shields.io/badge/License-MIT-FFB300?style=flat-square)](LICENSE)

A practical, engineering-focused **frequency-domain and time-frequency diagnostics toolkit** for noisy physical-world sensors (industrial vibration, rotating machinery / bearings, radar, acoustics, and bio-signals).

Instead of textbook sine-wave examples, every script targets a real failure mode that breaks naive FFT scripts in production:
1. **Spectral Leakage & Window Dynamic Range** — recovering a **-42 dB weak tone** buried next to an off-bin strong carrier using Rectangular vs. Hann vs. 4-term Blackman-Harris windows.
2. **Industrial Bearing Fault Envelope Demodulation (PHM)** — extracting a **107 Hz outer-race bearing fault (BPFO)** buried in **-6 dB broadband noise** where conventional Welch PSD shows nothing, achieving **+27.2 dB envelope SNR** via resonance bandpass filtering (`2.2–4.2 kHz`) + Hilbert analytic envelope demodulation.
3. **Non-Stationary Time-Frequency Analysis** — quantifying the Heisenberg resolution tradeoff between **fixed-window STFT** and **adaptive analytic Morlet Continuous Wavelet Transform (CWT)** on a simultaneous low-frequency tone (`18 Hz`), quadratic chirp (`35 → 215 Hz`), and high-frequency micro-transient (`310 Hz`).

---

## Visual Verification Results

### 1. Windowing Dynamic Range & Bearing Fault Envelope Diagnosis (+27.2 dB SNR)

![Industrial Frequency-Domain DSP Diagnostics](assets/frequency_diagnostics_showcase.png)

### 2. Fixed-Window STFT vs. Adaptive Analytic Morlet Wavelet Scalogram

![STFT vs Analytic Morlet CWT](assets/time_frequency_comparison.png)

---

## Repository Layout

```text
Digital-Signal-Processing-Frequency-Domain/
├── codes/
│   ├── 01_windowing_and_envelope_diagnosis.py  # Spectral leakage, Welch PSD & Hilbert envelope demodulation
│   └── 02_time_frequency_stft_wavelet.py       # STFT vs. FFT-accelerated Analytic Morlet CWT benchmark
├── assets/
│   ├── frequency_diagnostics_showcase.png      # 4-panel dark-mode frequency diagnostics showcase
│   └── time_frequency_comparison.png           # Side-by-side STFT vs. CWT resolution benchmark
├── requirements.txt
└── LICENSE (MIT)
```

---

## Quick Start

```bash
pip install -r requirements.txt
python codes/01_windowing_and_envelope_diagnosis.py
python codes/02_time_frequency_stft_wavelet.py
```

---

## Related Open-Source Repositories & Consulting

- **Bare-Metal C99 Radar Vital-Signs Engine (Zero `libm`, 22 KB RAM):** [DwHz/embedded-vital-signs-dsp-c](https://github.com/DwHz/embedded-vital-signs-dsp-c)
- **Time-Domain Signal Processing Companion Repo:** [DwHz/Digital-Signal-Processing-Time-Domain](https://github.com/DwHz/Digital-Signal-Processing-Time-Domain)

Built by **Hongzhou Du (`DwHz`)** — Ph.D. Candidate in Signal Processing & Embedded Sensing based in Shenzhen/Zhuhai, China. Available for industrial vibration/PHM diagnostics, radar/sensor DSP algorithm design, and MATLAB/Python-to-Embedded-C porting.

- **LinkedIn:** [linkedin.com/in/hongzhou-du](https://www.linkedin.com/in/hongzhou-du/)
- **Contact:** `duhz4106@tju.edu.cn`
