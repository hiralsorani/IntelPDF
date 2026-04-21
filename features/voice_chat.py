"""
Bonus Feature — Voice Chat
============================
Server-side voice processing utilities.
Browser-side voice (Web Speech API) is handled in frontend/index.html.
This module provides text-to-speech output via gTTS for non-browser use.
"""

import os
import tempfile
from pathlib import Path
from typing import Optional


def text_to_speech_gtts(text: str, output_path: str = None,
                         lang: str = "en", slow: bool = False) -> str:
    """
    Convert text to speech using gTTS (Google TTS).
    Returns path to generated .mp3 file.

    Install: pip install gtts
    """
    try:
        from gtts import gTTS
    except ImportError:
        raise ImportError("gTTS not installed. Run: pip install gtts")

    # Clean text for TTS
    clean = text.replace("**", "").replace("`", "").replace("#", "")
    clean = " ".join(clean.split())[:2000]  # max 2000 chars

    tts = gTTS(text=clean, lang=lang, slow=slow)

    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
        output_path = tmp.name
        tmp.close()

    tts.save(output_path)
    print(f"TTS saved: {output_path}")
    return output_path


def transcribe_audio(audio_path: str, model: str = "base") -> str:
    """
    Transcribe audio to text using OpenAI Whisper.
    Used for server-side voice input processing.

    Install: pip install openai-whisper
    """
    try:
        import whisper
    except ImportError:
        raise ImportError("whisper not installed. Run: pip install openai-whisper")

    print(f"Loading Whisper model: {model}")
    wm = whisper.load_model(model)
    result = wm.transcribe(audio_path)
    return result["text"].strip()


class VoiceChatSession:
    """
    Manages a voice-enabled chat session.
    Wraps transcription (input) and TTS (output).
    """

    def __init__(self, pipeline, tts_enabled: bool = True):
        self.pipeline    = pipeline
        self.tts_enabled = tts_enabled
        self.history     = []

    def process_audio_input(self, audio_path: str) -> str:
        """Transcribe audio → get answer → optionally speak it."""
        question = transcribe_audio(audio_path)
        print(f"Heard: {question}")

        result = self.pipeline.answer(question, history=self.history)
        answer = result["answer"]
        self.history.append({"role": "user",      "content": question})
        self.history.append({"role": "assistant",  "content": answer})

        if self.tts_enabled:
            audio_out = text_to_speech_gtts(answer)
            return {"question": question, "answer": answer, "audio": audio_out}

        return {"question": question, "answer": answer}


if __name__ == "__main__":
    sample_text = "Chat with PDF uses retrieval augmented generation to answer questions from documents."
    try:
        path = text_to_speech_gtts(sample_text)
        print(f"Generated: {path}")
    except ImportError as e:
        print(e)
