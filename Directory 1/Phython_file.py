import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt


def process_accelerometer_csv(filepath, dt=0.001, cutoff=10.0):
    """
    Reads a CSV file, takes the first 3 columns, targets the 3rd column,
    converts V to g, centers the data, and applies a low-pass filter.
    """
    # 1. Load the CSV file. iloc[:, :3] grabs only the first 3 columns.
    # We use header=None assuming your CSV is just raw numbers without title rows.
    # If your CSV has headers (like "Time", "X", "Y"), delete `header=None`.
    df = pd.read_csv(r"D:\260318141703.txt", header=None).iloc[:, :3]

    # Extract the 3rd column (index 2 in Python)
    raw_v = df.iloc[:, 2].values

    # 2. Convert Volts to Gs (divide by 2.5)
    raw_g = raw_v / 2.5

    # 3. Center the data (remove static baseline/tilt)
    centered_g = raw_g - np.mean(raw_g)

    # 4. Apply 4th-order Butterworth Low-Pass Filter
    fs = 1.0 / dt
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(4, normal_cutoff, btype='low', analog=False)
    filtered_g = filtfilt(b, a, centered_g)

    # 5. Generate time array
    time = np.arange(len(filtered_g)) * dt

    return time, centered_g, filtered_g


time, raw_g, filtered_g = process_accelerometer_csv('your_data.csv')

print(f"Filtered Peak: {np.max(np.abs(filtered_g)):.3f} g")

plt.figure(figsize=(12, 4))
plt.plot(time, filtered_g, color='orange')
plt.title('Filtered Shake Table Acceleration')
plt.xlabel('Time (s)')
plt.ylabel('Acceleration (g)')
plt.grid(True)
plt.show()