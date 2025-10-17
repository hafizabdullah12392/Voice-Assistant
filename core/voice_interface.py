import speech_recognition as sr
import pyttsx3

def speak(text):
    """Convert text to speech offline."""
    engine = pyttsx3.init()
    engine.setProperty("rate", 170)  # speed
    engine.setProperty("volume", 0.9)
    engine.say(text)
    engine.runAndWait()

def listen():
    """Listen from the microphone and return recognized text."""
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("🎤 Listening... (say something)")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)

    try:
        text = recognizer.recognize_google(audio)
        print(f"🗣️ You said: {text}")
        return text
    except sr.UnknownValueError:
        print("❌ Could not understand audio.")
        return ""
    except sr.RequestError:
        print("⚠️ Speech recognition offline or unavailable.")
        return ""
