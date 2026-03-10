"""
PPG Real-Time Vital Signs Monitor
===================================
Measures Heart Rate (BPM), SpO2, HRV, and Respiratory Rate
using a standard webcam (finger placed over camera lens).

Requirements:
    pip install opencv-python numpy matplotlib scipy

Usage:
    python ppg_monitor.py

Instructions:
    1. Place your fingertip firmly over the webcam lens
    2. Cover the lens completely — block out ambient light if possible
    3. Keep your finger still for best results
    4. Wait ~10 seconds for initial readings to stabilise
    5. Press 'Q' to quit
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Use TkAgg backend for interactive display
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
from scipy.signal import butter, filtfilt, find_peaks, welch
from collections import deque
import time
import threading
import warnings
import json
import os
from datetime import datetime
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
#  Configuration Constants
# ─────────────────────────────────────────────

CAMERA_INDEX       = 0          # Webcam index (0 = default)
FPS_TARGET         = 30         # Target capture FPS
BUFFER_SECONDS     = 10         # Seconds of signal to keep in buffer
BUFFER_SIZE        = FPS_TARGET * BUFFER_SECONDS

# Bandpass filter for PPG signal (heart rate range: 0.7–4 Hz = 42–240 BPM)
BP_LOW_HZ          = 0.7
BP_HIGH_HZ         = 4.0

# Respiratory filter (0.1–0.5 Hz = 6–30 breaths/min)
RESP_LOW_HZ        = 0.1
RESP_HIGH_HZ       = 0.5

# Minimum samples needed before computing vitals
MIN_SAMPLES        = FPS_TARGET * 5   # 5 seconds

# Colour for UI
COLOUR_BG          = '#0d1117'
COLOUR_PANEL       = '#161b22'
COLOUR_ACCENT      = '#58a6ff'
COLOUR_GREEN       = '#3fb950'
COLOUR_RED         = '#f85149'
COLOUR_ORANGE      = '#d29922'
COLOUR_TEXT        = '#e6edf3'
COLOUR_MUTED       = '#8b949e'


# ─────────────────────────────────────────────
#  Signal Processing Helpers
# ─────────────────────────────────────────────

def butter_bandpass(lowcut, highcut, fs, order=4):
    """Design a Butterworth bandpass filter."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    low  = max(low,  1e-4)
    high = min(high, 1 - 1e-4)
    b, a = butter(order, [low, high], btype='band')
    return b, a


def apply_bandpass(signal, lowcut, highcut, fs, order=4):
    """Apply zero-phase bandpass filter to signal."""
    if len(signal) < (order * 3 + 1):
        return signal
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    try:
        return filtfilt(b, a, signal)
    except Exception:
        return signal


def compute_fps(timestamps):
    """Estimate actual FPS from a list of timestamps."""
    if len(timestamps) < 2:
        return FPS_TARGET
    deltas = np.diff(list(timestamps)[-30:])
    if len(deltas) == 0 or np.mean(deltas) == 0:
        return FPS_TARGET
    return 1.0 / np.mean(deltas)


# ─────────────────────────────────────────────
#  Vital Sign Calculators
# ─────────────────────────────────────────────

def calc_heart_rate(filtered_signal, fs):
    """
    Calculate heart rate in BPM from filtered PPG signal.
    Uses FFT-based dominant frequency detection confirmed by peak counting.
    More robust detection for varying signal qualities.
    """
    if len(filtered_signal) < MIN_SAMPLES:
        return None, None

    signal = np.array(filtered_signal)

    # Normalize signal for consistent peak detection
    signal_std = np.std(signal)
    if signal_std < 1e-6:
        return None, None
    signal_normalized = (signal - np.mean(signal)) / signal_std

    # --- Method 1: FFT ---
    freqs, psd = welch(signal_normalized, fs=fs, nperseg=min(256, len(signal) // 2))
    hr_mask = (freqs >= BP_LOW_HZ) & (freqs <= BP_HIGH_HZ)
    if not np.any(hr_mask):
        return None, None
    dominant_freq = freqs[hr_mask][np.argmax(psd[hr_mask])]
    bpm_fft = dominant_freq * 60.0

    # --- Method 2: Peak counting (more robust) ---
    min_distance = max(1, int(fs * 0.4))   # minimum 400 ms between beats
    peaks, props = find_peaks(signal_normalized, distance=min_distance, prominence=0.05)

    if len(peaks) >= 2:
        duration = len(signal) / fs
        bpm_peaks = (len(peaks) / duration) * 60.0
        # Weight FFT more heavily for stability, but trust peaks for validation
        if 40 <= bpm_peaks <= 200:
            bpm = 0.65 * bpm_fft + 0.35 * bpm_peaks
        else:
            bpm = bpm_fft
    else:
        bpm = bpm_fft

    bpm = round(np.clip(bpm, 40, 200))
    # Confidence based on number of detected peaks
    confidence = min(100, 30 + int(len(peaks) * 8))
    return bpm, confidence


def calc_spo2(red_signal, green_signal):
    """
    Estimate SpO2 using ratio-of-ratios (R) from red and green channels.
    Note: This is an approximation without a calibrated IR sensor;
    green channel is used as a proxy for IR.

    SpO2 ≈ 110 − 25 × R   (empirical calibration curve)
    Enhanced for better stability across devices.
    """
    if len(red_signal) < MIN_SAMPLES or len(green_signal) < MIN_SAMPLES:
        return None

    red   = np.array(red_signal, dtype=float)
    green = np.array(green_signal, dtype=float)

    # Use recent data for more responsive readings (last 5 seconds)
    recent_samples = min(len(red), FPS_TARGET * 5)
    red = red[-recent_samples:]
    green = green[-recent_samples:]

    # AC component (std) and DC component (mean)
    ac_red   = np.std(red)
    dc_red   = np.mean(red)
    ac_green = np.std(green)
    dc_green = np.mean(green)

    if dc_red < 10 or dc_green < 10 or ac_green < 0.1:
        return None

    # Avoid division by zero and extreme ratios
    if ac_red / dc_red > 2.0 or ac_green / dc_green > 2.0:
        return None

    R = (ac_red / dc_red) / (ac_green / dc_green)
    # Adjusted calibration with bounds checking
    spo2 = 110.0 - 25.0 * R
    spo2 = round(np.clip(spo2, 85.0, 100.0), 1)
    return spo2


def calc_hrv(filtered_signal, fs):
    """
    Calculate RMSSD (Root Mean Square of Successive Differences) — the most
    common time-domain HRV metric, measured in milliseconds.
    """
    if len(filtered_signal) < MIN_SAMPLES:
        return None

    signal = np.array(filtered_signal)
    min_distance = int(fs * 0.4)
    peaks, _ = find_peaks(signal, distance=min_distance, prominence=0.01)

    if len(peaks) < 4:
        return None

    rr_intervals_ms = np.diff(peaks) / fs * 1000.0  # convert to ms
    successive_diff = np.diff(rr_intervals_ms)
    rmssd = round(np.sqrt(np.mean(successive_diff ** 2)), 1)
    rmssd = np.clip(rmssd, 5, 200)
    return rmssd


def calc_respiratory_rate(green_signal, fs):
    """
    Estimate respiratory rate from low-frequency amplitude modulation of the PPG.
    The envelope of the PPG signal carries respiratory information.
    """
    if len(green_signal) < MIN_SAMPLES * 2:
        return None

    signal = np.array(green_signal, dtype=float)

    # Extract envelope via absolute value of Hilbert transform (approximated)
    # Low-pass filter to get breathing modulation
    try:
        resp_filtered = apply_bandpass(signal, RESP_LOW_HZ, RESP_HIGH_HZ, fs, order=2)
    except Exception:
        return None

    freqs, psd = welch(resp_filtered, fs=fs, nperseg=min(128, len(resp_filtered) // 2))
    resp_mask = (freqs >= RESP_LOW_HZ) & (freqs <= RESP_HIGH_HZ)
    if not np.any(resp_mask):
        return None

    dominant_freq = freqs[resp_mask][np.argmax(psd[resp_mask])]
    rr = round(dominant_freq * 60.0)
    rr = np.clip(rr, 6, 30)
    return rr


# ─────────────────────────────────────────────
#  PPG Capture Thread
# ─────────────────────────────────────────────

class PPGCapture(threading.Thread):
    """
    Background thread: captures frames from webcam, extracts mean RGB
    channel values from the central ROI of each frame. Supports phone and laptop cameras.
    """

    def __init__(self):
        super().__init__(daemon=True)
        self.red_buffer   = deque(maxlen=BUFFER_SIZE)
        self.green_buffer = deque(maxlen=BUFFER_SIZE)
        self.blue_buffer  = deque(maxlen=BUFFER_SIZE)
        self.timestamps   = deque(maxlen=BUFFER_SIZE)
        self.running      = False
        self.cap          = None
        self.frame        = None
        self.finger_detected = False
        self._lock        = threading.Lock()
        self.frame_width  = 320
        self.frame_height = 240
        self.roi_size     = 80

    def start_capture(self):
        self.running = True
        self.start()

    def stop(self):
        self.running = False

    def _setup_camera(self):
        """Initialize camera with best settings for the device."""
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            return False

        # Try to set optimal frame size (adaptive for phone/laptop)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        self.cap.set(cv2.CAP_PROP_FPS, FPS_TARGET)

        # Improve exposure and brightness for low-light (phone cameras)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)

        # Get actual settings
        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[INFO] Camera resolution: {actual_width}x{actual_height}")

        # Adjust ROI size based on resolution
        self.roi_size = min(80, min(actual_width, actual_height) // 4)
        return True

    def run(self):
        if not self._setup_camera():
            print("[ERROR] Cannot open webcam. Check CAMERA_INDEX in config.")
            return

        print("[INFO] Webcam opened successfully.")
        frame_counter = 0

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            # Enhance image for better signal in low-light conditions
            frame = self._enhance_frame(frame)

            # Central ROI from centre of frame
            h, w = frame.shape[:2]
            cx, cy = w // 2, h // 2
            roi = frame[max(0, cy - self.roi_size//2) : min(h, cy + self.roi_size//2),
                        max(0, cx - self.roi_size//2) : min(w, cx + self.roi_size//2)]

            if roi.size == 0:
                continue

            # Mean channel values (OpenCV uses BGR)
            b_mean = float(np.mean(roi[:, :, 0]))
            g_mean = float(np.mean(roi[:, :, 1]))
            r_mean = float(np.mean(roi[:, :, 2]))

            # Improved finger detection: check for saturation in red + brightness
            avg_brightness = (r_mean + g_mean + b_mean) / 3
            red_dominant = (r_mean > g_mean * 1.15) and (r_mean > b_mean * 1.2)
            brightness_good = avg_brightness > 70
            self.finger_detected = red_dominant and brightness_good

            with self._lock:
                self.red_buffer.append(r_mean)
                self.green_buffer.append(g_mean)
                self.blue_buffer.append(b_mean)
                self.timestamps.append(time.time())
                self.frame = frame.copy()

            frame_counter += 1

        self.cap.release()
        print("[INFO] Webcam released.")

    def _enhance_frame(self, frame):
        """Apply adaptive histogram equalization for better signal in low light."""
        # Convert to LAB and enhance contrast (preserves color information)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)

        lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return enhanced

    def get_buffers(self):
        with self._lock:
            return (list(self.red_buffer),
                    list(self.green_buffer),
                    list(self.blue_buffer),
                    list(self.timestamps))

    def get_frame(self):
        with self._lock:
            return self.frame.copy() if self.frame is not None else None


# ─────────────────────────────────────────────
#  Main Dashboard Class
# ─────────────────────────────────────────────

class PPGDashboard:
    """
    Real-time matplotlib dashboard displaying:
      - Live PPG waveform (filtered)
      - Heart Rate, SpO2, HRV, Respiratory Rate readouts
      - Signal quality indicator
      - Webcam preview
    """

    def __init__(self):
        self.capture = PPGCapture()

        # Vital sign history (for trend display)
        self.hr_history   = deque(maxlen=60)
        self.spo2_history = deque(maxlen=60)

        # Last computed vitals
        self.bpm      = None
        self.spo2     = None
        self.hrv      = None
        self.rr       = None
        self.conf     = 0

        # Data logging
        self.vitals_log = []
        self.session_start = datetime.now()
        self.log_file = None
        self._setup_logging()

        self._build_ui()

    def _setup_logging(self):
        """Initialize data logging directory and file."""
        log_dir = 'vitals_data'
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)

        timestamp = self.session_start.strftime('%Y%m%d_%H%M%S')
        self.log_file = os.path.join(log_dir, f'vitals_{timestamp}.json')
        print(f"[INFO] Data will be saved to: {self.log_file}")

    # ── UI Layout ─────────────────────────────

    def _build_ui(self):
        plt.style.use('dark_background')
        self.fig = plt.figure(figsize=(16, 9), facecolor=COLOUR_BG)
        self.fig.canvas.manager.set_window_title('PPG Vital Signs Monitor')

        gs = gridspec.GridSpec(
            3, 5,
            figure=self.fig,
            hspace=0.4,
            wspace=0.3,
            left=0.05, right=0.98,
            top=0.92,  bottom=0.08
        )

        # ── Webcam Preview (top right) ──
        self.ax_camera = self.fig.add_subplot(gs[0, 3:5])
        self._style_ax(self.ax_camera, '📹 Webcam Feed')
        self.im_camera = self.ax_camera.imshow(np.zeros((240, 320, 3), dtype=np.uint8))
        self.ax_camera.set_xticks([])
        self.ax_camera.set_yticks([])

        # ── PPG Waveform (spans left 3 columns, top 2 rows) ──
        self.ax_ppg = self.fig.add_subplot(gs[0:2, 0:3])
        self._style_ax(self.ax_ppg, 'PPG Signal (Filtered Green Channel)')
        self.line_ppg, = self.ax_ppg.plot([], [], color=COLOUR_GREEN,
                                           lw=1.5, alpha=0.9)
        self.ax_ppg.set_xlim(0, BUFFER_SIZE)
        self.ax_ppg.set_ylim(-1, 1)
        self.ax_ppg.set_xlabel('Samples', color=COLOUR_MUTED, fontsize=8)
        self.ax_ppg.set_ylabel('Amplitude (normalised)', color=COLOUR_MUTED, fontsize=8)

        # ── HR Trend ──
        self.ax_hr_trend = self.fig.add_subplot(gs[2, 0:2])
        self._style_ax(self.ax_hr_trend, 'Heart Rate Trend')
        self.line_hr_trend, = self.ax_hr_trend.plot([], [], color=COLOUR_RED,
                                                     lw=1.5, marker='o',
                                                     markersize=2)
        self.ax_hr_trend.set_ylim(40, 120)
        self.ax_hr_trend.set_ylabel('BPM', color=COLOUR_MUTED, fontsize=8)

        # ── SpO2 Trend ──
        self.ax_spo2_trend = self.fig.add_subplot(gs[2, 2:4])
        self._style_ax(self.ax_spo2_trend, 'SpO₂ Trend')
        self.line_spo2_trend, = self.ax_spo2_trend.plot([], [], color=COLOUR_ACCENT,
                                                          lw=1.5, marker='o',
                                                          markersize=2)
        self.ax_spo2_trend.set_ylim(90, 101)
        self.ax_spo2_trend.set_ylabel('%', color=COLOUR_MUTED, fontsize=8)

        # ── Vital Cards (right column) ──
        self.ax_cards = []
        card_labels = ['❤  Heart Rate', '🩸 SpO₂', '📊 HRV (RMSSD)', '🌬 Resp. Rate']
        card_units  = ['BPM', '%', 'ms', 'br/min']
        card_colours= [COLOUR_RED, COLOUR_ACCENT, COLOUR_ORANGE, COLOUR_GREEN]

        self.card_meta = list(zip(card_labels, card_units, card_colours))
        self.card_value_texts = []
        self.card_unit_texts  = []

        for i, (label, unit, colour) in enumerate(self.card_meta):
            # Create card with precise positioning
            ax_pos = [0.81, 0.62 - i * 0.18, 0.16, 0.15]
            ax = self.fig.add_axes(ax_pos, facecolor=COLOUR_PANEL)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(colour)
                spine.set_linewidth(1.5)

            ax.text(0.5, 0.85, label, transform=ax.transAxes,
                    ha='center', va='top', fontsize=7,
                    color=COLOUR_MUTED, fontweight='bold')

            val_text = ax.text(0.5, 0.42, '--', transform=ax.transAxes,
                               ha='center', va='center', fontsize=22,
                               color=colour, fontweight='bold', fontfamily='monospace')

            unit_text = ax.text(0.5, 0.10, unit, transform=ax.transAxes,
                                ha='center', va='bottom', fontsize=7,
                                color=COLOUR_MUTED)

            self.card_value_texts.append(val_text)
            self.card_unit_texts.append(unit_text)
            self.ax_cards.append(ax)

        # ── Detection status indicator ──
        self.detection_box = self.fig.add_axes([0.81, 0.08, 0.16, 0.06],
                                               facecolor=COLOUR_PANEL)
        self.detection_box.set_xticks([]); self.detection_box.set_yticks([])
        self.detection_status = self.detection_box.text(0.5, 0.5, '🔴 No Finger',
                                                         transform=self.detection_box.transAxes,
                                                         ha='center', va='center', fontsize=11,
                                                         color=COLOUR_RED, fontweight='bold')
        for spine in self.detection_box.spines.values():
            spine.set_edgecolor(COLOUR_RED)
            spine.set_linewidth(2)

        # ── Status bar ──
        self.status_text = self.fig.text(
            0.5, 0.01,
            '⚡  Place fingertip firmly over webcam lens  •  Press Q to quit',
            ha='center', va='bottom', fontsize=8,
            color=COLOUR_MUTED,
            bbox=dict(boxstyle='round,pad=0.3', facecolor=COLOUR_PANEL,
                      edgecolor=COLOUR_MUTED, alpha=0.6)
        )

        # ── Title ──
        self.fig.text(0.5, 0.96, 'PPG REAL-TIME VITAL SIGNS MONITOR',
                      ha='center', va='top', fontsize=13,
                      color=COLOUR_TEXT, fontweight='bold', fontfamily='monospace')

        # ── Signal quality bar ──
        self.quality_ax = self.fig.add_axes([0.05, 0.94, 0.5, 0.012],
                                             facecolor=COLOUR_PANEL)
        self.quality_ax.set_xlim(0, 100)
        self.quality_ax.set_ylim(0, 1)
        self.quality_ax.set_xticks([]); self.quality_ax.set_yticks([])
        self.quality_bar = self.quality_ax.barh(0.5, 0, height=1,
                                                 color=COLOUR_GREEN, align='center')
        self.quality_ax.text(0, -0.8, 'Signal Quality', fontsize=6,
                             color=COLOUR_MUTED, transform=self.quality_ax.transAxes,
                             va='top')

        self.fig.canvas.mpl_connect('key_press_event', self._on_key)

    def _style_ax(self, ax, title):
        ax.set_facecolor(COLOUR_PANEL)
        ax.set_title(title, color=COLOUR_TEXT, fontsize=9,
                     fontweight='bold', pad=6)
        ax.tick_params(colors=COLOUR_MUTED, labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor('#30363d')

    # ── Key handler ──────────────────────────

    def _on_key(self, event):
        if event.key in ('q', 'Q'):
            self.stop()

    # ── Update loop ──────────────────────────

    def _update(self, frame_num):
        red_buf, green_buf, blue_buf, ts_buf = self.capture.get_buffers()

        n = len(green_buf)
        if n < 10:
            self._update_detection_status(False, False)
            return (self.line_ppg, self.line_hr_trend, self.line_spo2_trend, self.im_camera)

        fs = compute_fps(ts_buf)

        # Update webcam preview
        frame = self.capture.get_frame()
        if frame is not None:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.im_camera.set_data(frame_rgb)

        # Filter green channel for PPG
        green = np.array(green_buf, dtype=float)
        filtered = apply_bandpass(green, BP_LOW_HZ, BP_HIGH_HZ, fs)

        # Normalise for display
        if np.std(filtered) > 0:
            normalised = (filtered - np.mean(filtered)) / (np.std(filtered) + 1e-9)
        else:
            normalised = filtered

        # Update waveform
        x = np.arange(len(normalised))
        self.line_ppg.set_data(x, normalised)
        self.ax_ppg.set_xlim(max(0, len(normalised) - BUFFER_SIZE), len(normalised))
        y_max = max(3.0, np.max(np.abs(normalised)) * 1.1)
        self.ax_ppg.set_ylim(-y_max, y_max)

        # Only compute vitals if finger is detected
        finger_detected = self.capture.finger_detected
        vitals_ready = n >= MIN_SAMPLES and finger_detected

        if vitals_ready:
            self.bpm,  self.conf = calc_heart_rate(filtered, fs)
            self.spo2            = calc_spo2(red_buf, green_buf)
            self.hrv             = calc_hrv(filtered, fs)
            self.rr              = calc_respiratory_rate(green_buf, fs)

            if self.bpm:
                self.hr_history.append(self.bpm)
                self._log_vitals()
            if self.spo2:
                self.spo2_history.append(self.spo2)
        else:
            # Reset vitals if finger not detected
            self.bpm = self.spo2 = self.hrv = self.rr = None

        # Update vital cards - show only valid values
        values = [self.bpm, self.spo2, self.hrv, self.rr]
        for i, val in enumerate(values):
            if val is not None and vitals_ready:
                self.card_value_texts[i].set_text(str(val))
            else:
                self.card_value_texts[i].set_text('--')

        # Update trend lines only when vitals are ready
        if vitals_ready:
            if len(self.hr_history) > 1:
                hrs = list(self.hr_history)
                self.line_hr_trend.set_data(range(len(hrs)), hrs)
                self.ax_hr_trend.set_xlim(0, max(10, len(hrs)))
                self.ax_hr_trend.set_ylim(
                    max(40, min(hrs) - 10), min(200, max(hrs) + 10)
                )

            if len(self.spo2_history) > 1:
                spo2s = list(self.spo2_history)
                self.line_spo2_trend.set_data(range(len(spo2s)), spo2s)
                self.ax_spo2_trend.set_xlim(0, max(10, len(spo2s)))
                self.ax_spo2_trend.set_ylim(
                    max(85, min(spo2s) - 2), min(101, max(spo2s) + 2)
                )

        # Signal quality bar
        quality = min(100, int(n / BUFFER_SIZE * 100)) if finger_detected else 0
        self.quality_bar[0].set_width(quality)
        q_colour = COLOUR_GREEN if quality > 60 else (COLOUR_ORANGE if quality > 30 else COLOUR_RED)
        self.quality_bar[0].set_color(q_colour)

        # Update detection status indicator
        self._update_detection_status(finger_detected, vitals_ready)

        # Status message
        if not finger_detected:
            msg = '🔴 No finger detected — place fingertip firmly over lens'
            colour = COLOUR_RED
        elif n < MIN_SAMPLES:
            secs_left = round((MIN_SAMPLES - n) / max(fs, 1))
            msg = f'🟡 Collecting data… {secs_left}s until first reading'
            colour = COLOUR_ORANGE
        else:
            msg = f'🟢 Live  •  FPS: {fs:.1f}  •  Samples: {n}  •  Press Q to quit'
            colour = COLOUR_GREEN
        self.status_text.set_text(msg)
        self.status_text.set_color(colour)

        return (self.line_ppg, self.line_hr_trend, self.line_spo2_trend, self.im_camera)

    def _update_detection_status(self, detected, vitals_ready):
        """Update the detection status indicator."""
        if detected and vitals_ready:
            self.detection_status.set_text('🟢 Ready')
            self.detection_status.set_color(COLOUR_GREEN)
            for spine in self.detection_box.spines.values():
                spine.set_edgecolor(COLOUR_GREEN)
        elif detected:
            self.detection_status.set_text('🟡 Detecting')
            self.detection_status.set_color(COLOUR_ORANGE)
            for spine in self.detection_box.spines.values():
                spine.set_edgecolor(COLOUR_ORANGE)
        else:
            self.detection_status.set_text('🔴 No Finger')
            self.detection_status.set_color(COLOUR_RED)
            for spine in self.detection_box.spines.values():
                spine.set_edgecolor(COLOUR_RED)

    def _log_vitals(self):
        """Log current vitals to memory."""
        if self.bpm is not None:
            log_entry = {
                'timestamp': datetime.now().isoformat(),
                'bpm': self.bpm,
                'spo2': self.spo2,
                'hrv': self.hrv,
                'respiratory_rate': self.rr,
                'confidence': self.conf
            }
            self.vitals_log.append(log_entry)

    def _save_data(self):
        """Save logged vitals data to JSON file."""
        if not self.vitals_log:
            return

        try:
            data = {
                'session_start': self.session_start.isoformat(),
                'session_end': datetime.now().isoformat(),
                'total_readings': len(self.vitals_log),
                'vitals': self.vitals_log
            }

            if self.vitals_log:
                bpms = [v['bpm'] for v in self.vitals_log if v['bpm'] is not None]
                spo2s = [v['spo2'] for v in self.vitals_log if v['spo2'] is not None]
                data['statistics'] = {
                    'avg_heart_rate': round(np.mean(bpms), 1) if bpms else None,
                    'avg_spo2': round(np.mean(spo2s), 1) if spo2s else None,
                    'min_heart_rate': int(np.min(bpms)) if bpms else None,
                    'max_heart_rate': int(np.max(bpms)) if bpms else None,
                }

            with open(self.log_file, 'w') as f:
                json.dump(data, f, indent=2)
            print(f"[INFO] Data saved to {self.log_file}")
        except Exception as e:
            print(f"[ERROR] Failed to save data: {e}")

    # ── Start / Stop ─────────────────────────

    def run(self):
        print("=" * 55)
        print("  PPG Real-Time Vital Signs Monitor")
        print("=" * 55)
        print("  → Place fingertip over webcam lens")
        print("  → Keep still for accurate readings")
        print("  → Press Q or close window to quit")
        print("=" * 55)

        self.capture.start_capture()
        time.sleep(0.5)   # let camera warm up

        self.anim = FuncAnimation(
            self.fig,
            self._update,
            interval=100,       # update every 100 ms (10 fps UI refresh)
            blit=False,
            cache_frame_data=False
        )

        plt.show()
        self.stop()

    def stop(self):
        self.capture.stop()
        self._save_data()
        print("\n[INFO] Monitor stopped.")
        plt.close('all')


# ─────────────────────────────────────────────
#  Entry Point
# ─────────────────────────────────────────────

if __name__ == '__main__':
    dashboard = PPGDashboard()
    dashboard.run()