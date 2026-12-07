from gtts import gTTS
import os

os.makedirs("audio", exist_ok=True)

messages = {
    "WATER": "أعطني ماء",
    "HELP": "أحتاج إلى المساعدة",
    "STOP": "توقفْ",
    "GOODBYE": "مع السلامة"
}

for label, message in messages.items():

    tts = gTTS(
        text=message,
        lang="ar",
        slow=False
    )

    filename = f"audio/{label}.mp3"

    tts.save(filename)

    print(f"Saved: {filename}")