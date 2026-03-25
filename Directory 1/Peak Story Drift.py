import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from scipy.integrate import cumulative_trapezoid as cumtrapz


# 1. PROCESSING FUNCTION (INCHES)
def calculate_story_drift_inches(filepath, dt=0.001):
    df = pd.read_csv(filepath, header=None, sep=r'\s+').iloc[:, :3]
    fs = 1.0 / dt

    # Convert to Gs and Center (Columns 2 and 3)
    acc_a = (df.iloc[:, 1].values / 2.5) - np.mean(df.iloc[:, 1].values / 2.5)
    acc_b = (df.iloc[:, 2].values / 2.5) - np.mean(df.iloc[:, 2].values / 2.5)

    # Clean the acceleration (Low-pass 10Hz)
    b_low, a_low = butter(4, 10.0 / (0.5 * fs), btype='low')
    acc_a_filt = filtfilt(b_low, a_low, acc_a)
    acc_b_filt = filtfilt(b_low, a_low, acc_b)

    # Convert Gs to m/s^2 for integration
    acc_a_ms2 = acc_a_filt * 9.81
    acc_b_ms2 = acc_b_filt * 9.81

    # High-pass filter (0.5Hz) to prevent "Integration Drift"
    b_high, a_high = butter(2, 0.5 / (0.5 * fs), btype='high')

    def get_disp_inches(acc):
        # Integrate to Velocity
        vel = cumtrapz(acc, dx=dt, initial=0)
        vel = filtfilt(b_high, a_high, vel)
        # Integrate to Displacement (Meters)
        disp_m = cumtrapz(vel, dx=dt, initial=0)
        disp_m = filtfilt(b_high, a_high, disp_m)
        # Convert Meters to Inches (1m = 39.37in)
        return disp_m * 39.3701

    disp_a = get_disp_inches(acc_a_ms2)
    disp_b = get_disp_inches(acc_b_ms2)

    # Identify Roof vs Ground (Higher displacement = Roof)
    if np.max(np.abs(disp_a)) > np.max(np.abs(disp_b)):
        roof_disp, ground_disp = disp_a, disp_b
    else:
        roof_disp, ground_disp = disp_b, disp_a

    # RELATIVE DRIFT (Inches)
    relative_drift = roof_disp - ground_disp

    time = np.arange(len(relative_drift)) * dt
    return time, relative_drift


# 2. RUN SETTINGS
file_path = r"D:\Portland Oregon Seismic Files\Shake Table Earthquakes\GM1 OG.txt"
tower_height_inches = 60.0  # 5 feet tall

time, drift_in = calculate_story_drift_inches(file_path)

# Calculate Stats
peak_drift_in = np.max(np.abs(drift_in))
drift_ratio_pct = (peak_drift_in / tower_height_inches) * 100

# Limits (for visualization)
limit_1pct = 0.01 * tower_height_inches
limit_1_5pct = 0.015 * tower_height_inches

print(f"--- SEISMIC PERFORMANCE SUMMARY ---")
print(f"Peak Story Drift: {peak_drift_in:.4f} inches")
print(f"Drift Ratio:      {drift_ratio_pct:.2f}%")

# 3. PLOT
plt.figure(figsize=(12, 6))
plt.plot(time, drift_in, color='purple', linewidth=1, label='Relative Roof Drift')

# Peak Line
plt.axhline(peak_drift_in, color='red', linestyle='-', alpha=0.8, label=f'Recorded Peak: {peak_drift_in:.3f}"')
plt.axhline(-peak_drift_in, color='red', linestyle='-', alpha=0.8)

# Code Limit Lines (1.0% and 1.5%)
plt.axhline(limit_1pct, color='orange', linestyle='--', label='1.0% Drift Limit')
plt.axhline(-limit_1pct, color='orange', linestyle='--')
plt.axhline(limit_1_5pct, color='darkred', linestyle='--', label='1.5% Drift Limit')
plt.axhline(-limit_1_5pct, color='darkred', linestyle='--')

plt.title(f'Tower Drift Performance (Total Height: 5ft)\nMax Drift Ratio: {drift_ratio_pct:.2f}%')
plt.xlabel('Time (s)')
plt.ylabel('Relative Displacement (inches)')
plt.legend(loc='upper right', fontsize='small')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()