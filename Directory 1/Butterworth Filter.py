import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from matplotlib.ticker import MultipleLocator

## GM1 file_path = r"D:\260318141703.txt"
## Tohoku: file_path = r"D:\260318142450.txt"
## Tohoku 1.5 : file_path = r"D:\260318143003.txt"


# 1. DEFINE THE FUNCTION
def process_accelerometer_csv(filepath, dt=0.001, cutoff=10.0):
    # Load the file (handles space-separated data, grabs first 3 columns)
    df = pd.read_csv(filepath, header=None, sep=r'\s+').iloc[:, :3]

    # Extract the 3rd column (index 2)
    raw_v = df.iloc[:, 2].values

    # Convert Volts to Gs
    raw_g = raw_v / 2.5

    # Center the data
    centered_g = raw_g - np.mean(raw_g)

    # Apply Low-Pass Filter
    fs = 1.0 / dt
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(4, normal_cutoff, btype='low', analog=False)
    filtered_g = filtfilt(b, a, centered_g)

    time = np.arange(len(filtered_g)) * dt

    return time, centered_g, filtered_g


# 2. RUN THE FUNCTION
file_path = r"D:\Portland Oregon Seismic Files\Shake Table Earthquakes\GM1 OG.txt"
time, raw_g, filtered_g = process_accelerometer_csv(file_path)

# --- Find the exact peaks and their timestamps ---
raw_peak_idx = np.argmax(np.abs(raw_g))
raw_peak_time = time[raw_peak_idx]
raw_peak_val = raw_g[raw_peak_idx]

filt_peak_idx = np.argmax(np.abs(filtered_g))
filt_peak_time = time[filt_peak_idx]
filt_peak_val = filtered_g[filt_peak_idx]

print(f"Raw Peak:      {np.abs(raw_peak_val):.3f} g at {raw_peak_time:.2f}s")
print(f"Filtered Peak: {np.abs(filt_peak_val):.3f} g at {filt_peak_time:.2f}s")

# 3. PLOT THE GRAPHS
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

# --- Graph 1: Raw vs Filtered ---
ax1.plot(time, raw_g, color='gray', alpha=0.5, label='Raw Data (Unfiltered)')
ax1.plot(time, filtered_g, color='red', linewidth=1.5, label='Filtered Data (10 Hz)')

# Annotate Raw Peak
ax1.annotate(f'Raw Peak: {np.abs(raw_peak_val):.3f}g',
             xy=(raw_peak_time, raw_peak_val),
             xytext=(raw_peak_time, raw_peak_val + (1.0 if raw_peak_val > 0 else -1.0)),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=6),
             ha='center', bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

# Annotate Filtered Peak
ax1.annotate(f'Filtered Peak: {np.abs(filt_peak_val):.3f}g',
             xy=(filt_peak_time, filt_peak_val),
             xytext=(filt_peak_time, filt_peak_val + (1.0 if filt_peak_val > 0 else -1.0)),
             arrowprops=dict(facecolor='red', shrink=0.05, width=1.5, headwidth=6),
             ha='center', color='red', bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

ax1.set_title('Shake Table Acceleration: Raw vs Filtered')
ax1.set_ylabel('Acceleration (g)')
ax1.legend(loc='upper right')

# FORCE Y-AXIS GRID SPACING TO 1
ax1.yaxis.set_major_locator(MultipleLocator(1.0))
ax1.grid(True)

# --- Graph 2: Filtered Only ---
ax2.plot(time, filtered_g, color='red', linewidth=1.5, label='Filtered Data Only')

# Annotate Filtered Peak on second graph
ax2.annotate(f'Filtered Peak: {np.abs(filt_peak_val):.3f}g',
             xy=(filt_peak_time, filt_peak_val),
             xytext=(filt_peak_time, filt_peak_val + (0.3 if filt_peak_val > 0 else -0.3)),
             arrowprops=dict(facecolor='red', shrink=0.05, width=1.5, headwidth=6),
             ha='center', color='red', bbox=dict(facecolor='white', alpha=0.8, edgecolor='red'))

ax2.set_title('Shake Table Acceleration: Filtered Only')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Acceleration (g)')
ax2.legend(loc='upper right')

# FORCE Y-AXIS GRID SPACING TO 0.1
ax2.yaxis.set_major_locator(MultipleLocator(0.1))
ax2.grid(True)

# Adjust layout so labels don't overlap and show the plot
plt.tight_layout()
plt.show()