import queue
import numpy as np
import sounddevice as sd

DEVICE = 1
SAMPLE_RATE = 16000
BLOCK_SIZE = 4000
DURATION = 4

audio_queue = queue.Queue()

def audio_callback(indata, frames, time_info, status):
    if status:
        print("Audio warning:", status)
    audio_queue.put(bytes(indata))

levels = []

print("Speak loudly and clearly for 4 seconds...")

with sd.RawInputStream(
    device=DEVICE,
    samplerate=SAMPLE_RATE,
    blocksize=BLOCK_SIZE,
    dtype="int16",
    channels=1,
    callback=audio_callback,
):
    for _ in range(int(DURATION * SAMPLE_RATE / BLOCK_SIZE)):
        data = audio_queue.get()
        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)

        rms = float(np.sqrt(np.mean(samples ** 2)))
        peak = float(np.max(np.abs(samples)))

        levels.append((rms, peak))
        print(f"RMS: {rms:.0f} | Peak: {peak:.0f}")

print("Average RMS:", sum(x[0] for x in levels) / len(levels))
print("Maximum peak:", max(x[1] for x in levels))