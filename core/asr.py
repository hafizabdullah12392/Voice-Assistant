import sounddevice as sd
import json
from vosk import Model, KaldiRecognizer

def listen_microphone(duration=5):
    model = Model(model_name="vosk-model-small-en-us-0.15")  # Download from Vosk site
    recognizer = KaldiRecognizer(model, 16000)
    print("🎧 Listening... Speak now!")

    audio = sd.rec(int(duration * 16000), samplerate=16000, channels=1, dtype='int16')
    sd.wait()

    recognizer.AcceptWaveform(audio.tobytes())
    result = json.loads(recognizer.Result())
    text = result.get("text", "")
    print(f"🗣 You said: {text}")
    return text
