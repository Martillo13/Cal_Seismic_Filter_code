import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt


# 1. DEFINE THE FUNCTION
def process_accelerometer_csv(filepath, dt=0.001, cutoff=10.0):
    # ADDED sep=r'\s+' to handle space-separated .txt files correctly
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
# Replace this with your actual USB file path
## Original 3 tests. Firts one is GM1 , second one is Tohoku(GM2) raw( which has similar
##pga to GM1, and then the third one is Tohoku with a 1.5 times factor, bringing it to a 7.1pga)
## GM1 file_path = r"D:\260318141703.txt"
## Tohoku: file_path = r"D:\260318142450.txt"
## Tohoku 1.5 : file_path = r"D:\260318143003.txt"


file_path = r"D:\260318142450.txt"
time, raw_g, filtered_g = process_accelerometer_csv(file_path)

print(f"Raw Peak:      {np.max(np.abs(raw_g)):.3f} g")
print(f"Filtered Peak: {np.max(np.abs(filtered_g)):.3f} g")

# 3. PLOT THE GRAPHS
# Create a figure with 2 rows and 1 column of subplots
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

# --- Graph 1: Raw vs Filtered ---
ax1.plot(time, raw_g, color='gray', alpha=0.5, label='Raw Data (Unfiltered)')
ax1.plot(time, filtered_g, color='red', linewidth=1.5, label='Filtered Data (10 Hz)')
ax1.set_title('Shake Table Acceleration: Raw vs Filtered')
ax1.set_ylabel('Acceleration (g)')
ax1.legend()
ax1.grid(True)

# --- Graph 2: Filtered Only ---
ax2.plot(time, filtered_g, color='red', linewidth=1.5, label='Filtered Data Only')
ax2.set_title('Shake Table Acceleration: Filtered Only')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Acceleration (g)')
ax2.legend()
ax2.grid(True)

# Adjust layout so labels don't overlap and show the plot
plt.tight_layout()
plt.show()