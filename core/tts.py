import pyttsx3

def speak(text):
    engine = pyttsx3.init()
    engine.setProperty('rate', 170)
    print(f"🤖 Assistant: {text}")
    engine.say(text)
    engine.runAndWait()
