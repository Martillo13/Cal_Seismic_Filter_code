import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from scipy.fft import rfft, rfftfreq
from scipy.integrate import cumulative_trapezoid as cumtrapz
from matplotlib.ticker import MultipleLocator

# --- 1. SETTINGS & PATHS ---
# GM1: r"D:\260318141703.txt" | Tohoku: r"D:\260318142450.txt" | Tohoku 1.5: r"D:\260318143003.txt"
FILE_PATH = r"D:\260318141703.txt"
DT = 0.001                # 1ms sampling rate
CUTOFF_LOW = 10.0         # 10 Hz Low-pass for noise
CUTOFF_HIGH = 0.5         # 0.5 Hz High-pass for integration stability
TOWER_HEIGHT_IN = 60.0    # 5 feet tall

# --- 2. CORE PROCESSING FUNCTION ---
def run_full_seismic_analysis(path):
    # Load columns 2 and 3 (Indices 1 and 2)
    df = pd.read_csv(path, header=None, sep=r'\s+').iloc[:, :3]
    fs = 1.0 / DT
    nyq = 0.5 * fs

    # 1. Acceleration: Convert to Gs and Center
    raw_a = (df.iloc[:, 1].values / 2.5) - np.mean(df.iloc[:, 1].values / 2.5)
    raw_b = (df.iloc[:, 2].values / 2.5) - np.mean(df.iloc[:, 2].values / 2.5)

    # 2. Filtering
    b_low, a_low = butter(4, CUTOFF_LOW / nyq, btype='low')
    b_high, a_high = butter(2, CUTOFF_HIGH / nyq, btype='high')

    acc_a_filt = filtfilt(b_low, a_low, raw_a)
    acc_b_filt = filtfilt(b_low, a_low, raw_b)

    # 3. Identify Roof vs Ground (Higher peak = Roof)
    if np.max(np.abs(acc_a_filt)) > np.max(np.abs(acc_b_filt)):
        roof_acc, ground_acc = acc_a_filt, acc_b_filt
        raw_roof, raw_ground = raw_a, raw_b
    else:
        roof_acc, ground_acc = acc_b_filt, acc_a_filt
        raw_roof, raw_ground = raw_b, raw_a

    # 4. Drift Calculation (Double Integration)
    def get_disp_in(acc_g):
        acc_ms2 = acc_g * 9.81
        vel = cumtrapz(acc_ms2, dx=DT, initial=0)
        vel = filtfilt(b_high, a_high, vel)
        disp_m = cumtrapz(vel, dx=DT, initial=0)
        disp_m = filtfilt(b_high, a_high, disp_m)
        return disp_m * 39.3701

    r_disp = get_disp_in(roof_acc)
    g_disp = get_disp_in(ground_acc)
    drift = r_disp - g_disp

    # 5. FFT Calculation
    n = len(ground_acc)
    xf = rfftfreq(n, DT)
    fft_raw = (2.0 / n) * np.abs(rfft(raw_ground))
    fft_filt = (2.0 / n) * np.abs(rfft(ground_acc))

    time = np.arange(len(drift)) * DT
    return time, raw_ground, ground_acc, roof_acc, drift, xf, fft_raw, fft_filt

# --- 3. RUN ANALYSIS ---
time, raw_g, filt_g, filt_r, drift, xf, fft_raw, fft_filt = run_full_seismic_analysis(FILE_PATH)

# Summary Stats
pga = np.max(np.abs(filt_g))
max_drift = np.max(np.abs(drift))
drift_ratio = (max_drift / TOWER_HEIGHT_IN) * 100

print(f"--- {FILE_PATH.split('\\')[-1]} REPORT ---")
print(f"Peak Ground Accel: {pga:.3f} g")
print(f"Max Story Drift:   {max_drift:.4f} inches")
print(f"Drift Ratio:       {drift_ratio:.2f} %")

# --- 4. PLOTTING WINDOW 1: TIME HISTORY & DRIFT ---
fig1, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 12))

# Graph 1: Raw vs Filtered Ground
ax1.plot(time, raw_g, color='gray', alpha=0.4, label='Raw Ground')
ax1.plot(time, filt_g, color='red', label='Filtered Ground (10Hz)')
ax1.set_title('Acceleration: Raw vs Filtered')
ax1.set_ylabel('Acceleration (g)')
ax1.yaxis.set_major_locator(MultipleLocator(1.0))
ax1.legend(loc='upper right')
ax1.grid(True)

# Graph 2: Filtered Ground Only (High Detail)
ax2.plot(time, filt_g, color='red')
ax2.set_title('Cleaned Ground Acceleration (Detail)')
ax2.set_ylabel('Acceleration (g)')
ax2.yaxis.set_major_locator(MultipleLocator(0.1))
ax2.grid(True)

# Graph 3: Story Drift
ax3.plot(time, drift, color='purple', label='Relative Drift')
ax3.axhline(0.01 * TOWER_HEIGHT_IN, color='orange', linestyle='--', label='1% Limit')
ax3.axhline(0.015 * TOWER_HEIGHT_IN, color='darkred', linestyle='--', label='1.5% Limit')
ax3.set_title(f'Story Drift Performance (Ratio: {drift_ratio:.2f}%)')
ax3.set_ylabel('Drift (inches)')
ax3.set_xlabel('Time (s)')
ax3.legend(loc='upper right')
ax3.grid(True)

plt.tight_layout()

# --- 5. PLOTTING WINDOW 2: FFT FREQUENCY CONTENT ---
fig2, (f_ax1, f_ax2, f_ax3) = plt.subplots(3, 1, figsize=(12, 12))

# FFT 1: Overlay
f_ax1.plot(xf, fft_raw, color='gray', alpha=0.5, label='Raw FFT')
f_ax1.plot(xf, fft_filt, color='blue', label='Filtered FFT')
f_ax1.set_title('FFT Comparison: Noise Removal')
f_ax1.set_xlim(0, 60)
f_ax1.legend()
f_ax1.grid(True)

# FFT 2: Raw Only
f_ax2.plot(xf, fft_raw, color='gray')
f_ax2.set_title('Raw Frequency Spectrum (Unfiltered)')
f_ax2.set_xlim(0, 60)
f_ax2.grid(True)

# FFT 3: Filtered Only
f_ax3.plot(xf, fft_filt, color='blue')
f_ax3.set_title('Filtered Frequency Spectrum (Seismic Signal)')
f_ax3.set_xlabel('Frequency (Hz)')
f_ax3.set_xlim(0, 60)
f_ax3.grid(True)

plt.tight_layout()
plt.show()