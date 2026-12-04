import json
import queue
import numpy as np
import sounddevice as sd
from vosk import KaldiRecognizer, Model

DEVICE = 2
SAMPLE_RATE = 16000
BLOCK_SIZE = 4000
DURATION = 6
MODEL_PATH = "models/vosk-model-small-en-us-0.15"

audio_queue = queue.Queue()
model = Model(MODEL_PATH)
recognizer = KaldiRecognizer(model, SAMPLE_RATE)

def audio_callback(indata, frames, time_info, status):
    if status:
        print("Audio warning:", status)
    audio_queue.put(bytes(indata))

print("Speak clearly for 6 seconds. Try repeating: play knight at bridge")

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
        print(f"RMS: {rms:.0f} | Peak: {peak:.0f}")
        recognizer.AcceptWaveform(data)

print("Final result:", json.loads(recognizer.FinalResult()))