import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from scipy.fft import rfft, rfftfreq
from scipy.integrate import cumulative_trapezoid as cumtrapz # PyCharm compatible

# --- 1. SETTINGS & CONSTANTS ---
FILE_PATH = r"D:\260318141703.txt"
DT = 0.001                # 1ms sampling (1000 Hz)
CUTOFF_LOW = 10.0         # 10Hz Low-pass for cleaning noise
CUTOFF_HIGH = 0.5         # 0.5Hz High-pass for integration stability
TOWER_HEIGHT_IN = 60.0    # 5 feet tall
G_TO_MS2 = 9.81           # Gravity conversion
M_TO_IN = 39.3701         # Meters to Inches conversion

# --- 2. DATA PROCESSING ---
def process_seismic_data(path):
    # Load Col 2 and Col 3 (Indices 1 and 2)
    df = pd.read_csv(path, header=None, sep=r'\s+').iloc[:, :3]
    fs = 1.0 / DT
    nyq = 0.5 * fs

    # Convert to Gs and Center
    raw_a = (df.iloc[:, 1].values / 2.5) - np.mean(df.iloc[:, 1].values / 2.5)
    raw_b = (df.iloc[:, 2].values / 2.5) - np.mean(df.iloc[:, 2].values / 2.5)

    # Butterworth Filters
    b_low, a_low = butter(4, CUTOFF_LOW / nyq, btype='low')
    b_high, a_high = butter(2, CUTOFF_HIGH / nyq, btype='high')

    # Clean Acceleration
    acc_a = filtfilt(b_low, a_low, raw_a)
    acc_b = filtfilt(b_low, a_low, raw_b)

    # Identify Roof vs Ground (Harder shaking = Roof)
    if np.max(np.abs(acc_a)) > np.max(np.abs(acc_b)):
        roof_acc, ground_acc = acc_a, acc_b
    else:
        roof_acc, ground_acc = acc_b, acc_a

    # --- Displacement Calculation (Double Integration) ---
    def get_disp(acc_g):
        acc_ms2 = acc_g * G_TO_MS2
        vel = cumtrapz(acc_ms2, dx=DT, initial=0)
        vel = filtfilt(b_high, a_high, vel) # High-pass to stop wandering
        disp_m = cumtrapz(vel, dx=DT, initial=0)
        disp_m = filtfilt(b_high, a_high, disp_m)
        return disp_m * M_TO_IN

    roof_disp = get_disp(roof_acc)
    ground_disp = get_disp(ground_acc)
    drift = roof_disp - ground_disp

    # --- FFT Calculation ---
    n = len(ground_acc)
    xf = rfftfreq(n, DT)
    fft_ground = (2.0 / n) * np.abs(rfft(ground_acc))
    fft_roof = (2.0 / n) * np.abs(rfft(roof_acc))

    time = np.arange(len(drift)) * DT
    return time, ground_acc, roof_acc, drift, xf, fft_ground, fft_roof

# --- 3. EXECUTION ---
time, g_acc, r_acc, drift, xf, f_ground, f_roof = process_seismic_data(FILE_PATH)

# Calculations
pga = np.max(np.abs(g_acc))
pra = np.max(np.abs(r_acc))
max_drift = np.max(np.abs(drift))
drift_ratio = (max_drift / TOWER_HEIGHT_IN) * 100

print(f"--- RESULTS FOR {FILE_PATH.split('\\')[-1]} ---")
print(f"Peak Ground Accel: {pga:.3f} g")
print(f"Peak Roof Accel:   {pra:.3f} g")
print(f"Peak Story Drift:  {max_drift:.4f} inches")
print(f"Drift Ratio:       {drift_ratio:.2f} %")

# --- 4. PLOTTING ---
fig = plt.figure(figsize=(14, 10))
gs = fig.add_gridspec(3, 1)

# Plot 1: Acceleration History
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(time, g_acc, color='black', alpha=0.7, label='Ground (Input)')
ax1.plot(time, r_acc, color='blue', alpha=0.8, label='Roof (Response)')
ax1.set_title('Acceleration Time History')
ax1.set_ylabel('Acceleration (g)')
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)

# Plot 2: Story Drift Performance
ax2 = fig.add_subplot(gs[1, 0])
ax2.plot(time, drift, color='purple', label='Relative Drift')
ax2.axhline(0.01 * TOWER_HEIGHT_IN, color='orange', linestyle='--', label='1% Drift Limit')
ax2.set_title(f'Story Drift Performance (Max: {drift_ratio:.2f}%)')
ax2.set_ylabel('Drift (inches)')
ax2.legend(loc='upper right')
ax2.grid(True, alpha=0.3)

# Plot 3: FFT Frequency Spectrum
ax3 = fig.add_subplot(gs[2, 0])
ax3.plot(xf, f_ground, color='black', alpha=0.5, label='Ground Spectrum')
ax3.plot(xf, f_roof, color='blue', label='Roof Spectrum')
ax3.set_title('Frequency Content (FFT)')
ax3.set_xlabel('Frequency (Hz)')
ax3.set_ylabel('Amplitude')
ax3.set_xlim(0, 20) # Zoom into structural range
ax3.legend()
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()