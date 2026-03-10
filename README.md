# PPG Real-Time Vital Signs Monitor
### Final Year Project — Photoplethysmography (PPG) Software

---

## What it measures
| Vital | Method | Normal Range |
|---|---|---|
| **Heart Rate** | FFT + peak detection on filtered PPG | 60–100 BPM |
| **SpO₂** | Ratio-of-ratios (red/green channels) | 95–100% |
| **HRV (RMSSD)** | RR-interval successive differences | 20–80 ms |
| **Respiratory Rate** | Amplitude modulation of PPG envelope | 12–20 br/min |

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run
python ppg_monitor.py
```

---

## How to use

1. Launch the program — the dashboard window will open
2. **Place your fingertip firmly over the webcam lens**
3. Cover it completely (the more light you block, the better the signal)
4. Keep your hand **still** — motion artefacts severely affect readings
5. Wait ~10 seconds for the signal buffer to fill and readings to appear
6. Press **Q** or close the window to quit

---

## How it works

### Signal Acquisition
Each webcam frame is captured and a central **80×80 pixel ROI** is extracted.
The mean **R, G, B** values of this ROI form the raw PPG signal over time.

When a finger is pressed over the lens, blood pulsing through the capillaries
modulates the light transmission — causing the pixel intensities to fluctuate
in sync with the heartbeat.

### Signal Processing Pipeline
```
Raw frame → ROI extraction → Mean RGB → Deque buffer (10s)
                                              ↓
                              Butterworth bandpass filter (0.7–4 Hz)
                                              ↓
                    ┌─────────────────────────┼──────────────────────┐
                    ↓                         ↓                      ↓
             FFT dominant freq          Peak detection          Resp. band filter
                    ↓                         ↓                      ↓
                BPM (FFT)              BPM (peaks), HRV        Respiratory Rate
                    └──────────── blend ──────┘
                                    ↓
                                 Final BPM
```

### Heart Rate (BPM)
- Bandpass filter: 0.7–4.0 Hz (42–240 BPM)
- **Welch power spectral density** → dominant frequency × 60
- Confirmed with **scipy `find_peaks`** count
- Final BPM = 60% FFT + 40% peak counting

### SpO₂
- Ratio-of-ratios: `R = (AC_red/DC_red) / (AC_green/DC_green)`
- Empirical formula: `SpO₂ ≈ 110 − 25 × R`
- ⚠ Approximation only — no calibrated IR sensor. For clinical accuracy, a
  dedicated pulse oximeter with 660 nm / 940 nm LEDs is required.

### HRV (RMSSD)
- RR intervals derived from peak positions
- `RMSSD = √( mean( ΔRR² ) )`
- Reported in milliseconds

### Respiratory Rate
- Low-frequency bandpass: 0.1–0.5 Hz (6–30 br/min)
- Dominant frequency of the breathing-modulated envelope × 60

---

## Limitations & Notes

- **SpO₂ is approximate** — consumer webcams are not calibrated for medical-grade
  pulse oximetry. Use for demonstration/educational purposes only.
- **Motion artefacts** are the biggest source of error. Keep still!
- Bright ambient light can reduce SNR — a dimmer room may improve results.
- For a better signal, gently press the finger pad (not tip) over the lens.
- If FPS drops below ~15, accuracy will degrade. Close other applications.

---

## Project Structure
```
ppg_vitals/
├── ppg_monitor.py     # Main application
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

---

## Author
Final Year Project — PPG Vital Signs Monitoring System
