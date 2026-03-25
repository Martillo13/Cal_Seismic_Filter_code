import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from scipy.fft import rfft, rfftfreq

# r"D:\Portland Oregon Seismic Files\Shake Table Earthquakes\GM1 OG.txt"

# r"D:\Portland Oregon Seismic Files\Shake Table Earthquakes\GM 2 Tohoku Raw.txt"

# r"D:\Portland Oregon Seismic Files\Shake Table Earthquakes\GM 2 Tohoku 1.5.txt"

# r"D:\Portland Oregon Seismic Files\Shake Table Earthquakes\GM1 1.5 S.txt"

# r"D:\Portland Oregon Seismic Files\Shake Table Earthquakes\GM1 1.5 B.txt"


# 1. SETTINGS
file_path = r"D:\Portland Oregon Seismic Files\Shake Table Earthquakes\GM1 OG.txt"
dt = 0.001       # 1ms sampling rate
cutoff = 10.0    # 10 Hz Filter

# 2. LOAD AND PROCESS
df = pd.read_csv(file_path, header=None, sep=r'\s+').iloc[:, :3]
raw_g = (df.iloc[:, 2].values / 2.5)
raw_g = raw_g - np.mean(raw_g)

# Apply Filter
fs = 1.0 / dt
nyq = 0.5 * fs
b, a = butter(4, cutoff / nyq, btype='low')
filt_g = filtfilt(b, a, raw_g)

# 3. CALCULATE FFT
n = len(raw_g)
xf = rfftfreq(n, dt)
amp_raw = (2.0 / n) * np.abs(rfft(raw_g))
amp_filt = (2.0 / n) * np.abs(rfft(filt_g))

# 4. PLOT THREE FFT GRAPHS
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 12))

# --- Graph 1: Overlay (The Comparison) ---
ax1.plot(xf, amp_raw, color='gray', alpha=0.5, label='Raw (Noise + Earthquake)')
ax1.plot(xf, amp_filt, color='blue', linewidth=1.5, label='Filtered (Earthquake Only)')
ax1.set_title('FFT Comparison: How much noise was removed')
ax1.set_ylabel('Amplitude')
ax1.set_xlim(0, 60) # Zoomed to 60Hz to see the main noise spikes
ax1.legend()
ax1.grid(True, linestyle='--', alpha=0.7)

# --- Graph 2: Raw FFT Only ---
ax2.plot(xf, amp_raw, color='gray')
ax2.set_title('Raw FFT: Full frequency content including mechanical rattle')
ax2.set_ylabel('Amplitude')
ax2.set_xlim(0, 60)
ax2.grid(True, linestyle='--', alpha=0.7)

# --- Graph 3: Filtered FFT Only ---
ax3.plot(xf, amp_filt, color='blue', linewidth=1.5)
ax3.set_title('Filtered FFT: The isolated seismic signal (Cleaned)')
ax3.set_xlabel('Frequency (Hz)')
ax3.set_ylabel('Amplitude')
ax3.set_xlim(0, 60)
ax3.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()