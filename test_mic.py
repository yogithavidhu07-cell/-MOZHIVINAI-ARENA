import sounddevice as sd
import numpy as np

print("Recording for 4 seconds. Speak now...")
audio = sd.rec(
    int(4 * 16000),
    samplerate=16000,
    channels=1,
    dtype="float32",
    device=1
)
sd.wait()

peak = np.max(np.abs(audio))
rms = np.sqrt(np.mean(audio ** 2))

print(f"Peak level: {peak:.6f}")
print(f"RMS level:  {rms:.6f}")