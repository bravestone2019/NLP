import io
import json
import os
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from punctuation import PunctuationRestorer
from speech_recognition import SpeechRecognizer


HOST = "127.0.0.1"
PORT = 8000
MAX_AUDIO_BYTES = 16 * 1024 * 1024
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def save_transcription(filename, text):
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, "a", encoding="utf-8") as file:
        file.write(text + "\n")


class TranscriptionHandler(BaseHTTPRequestHandler):
    recognizer = None
    punctuation = None
    model_lock = threading.Lock()

    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/health":
            self._send_json(200, {"ready": True})
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if self.path == "/api/evaluate":
            self._evaluate_transcription()
            return
        if self.path != "/api/transcribe":
            self._send_json(404, {"error": "Not found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0 or content_length > MAX_AUDIO_BYTES:
                self._send_json(400, {"error": "Audio chunk is empty or too large."})
                return

            wav_bytes = self.rfile.read(content_length)
            with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
                if (wav_file.getnchannels() != 1 or
                        wav_file.getsampwidth() != 2 or
                        wav_file.getframerate() != 16000):
                    self._send_json(
                        400,
                        {"error": "Expected 16 kHz, mono, 16-bit PCM WAV audio."},
                    )
                    return
                audio = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype="<i2")
                audio = audio.astype(np.float32) / 32768.0

            if audio.size == 0:
                self._send_json(400, {"error": "No audio samples were received."})
                return

            # Model inference is serialized to avoid concurrent GPU/model calls.
            with self.model_lock:
                raw_text = self.recognizer.transcribe(audio)
                cleaned_text = self.punctuation.restore_punctuation(raw_text) if raw_text else ""

            if raw_text:
                save_transcription("raw_transcription.txt", raw_text)
                save_transcription("cleaned_transcription.txt", cleaned_text)

            self._send_json(200, {"raw_text": raw_text, "cleaned_text": cleaned_text})
        except (wave.Error, EOFError, ValueError) as exc:
            self._send_json(400, {"error": f"Invalid audio file: {exc}"})
        except Exception as exc:
            print(f"Transcription request failed: {exc}")
            self._send_json(500, {"error": str(exc)})

    def _evaluate_transcription(self):
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0 or content_length > 2 * 1024 * 1024:
                self._send_json(400, {"error": "Evaluation request is empty or too large."})
                return

            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
            reference = payload.get("reference", "").strip()
            hypothesis = payload.get("hypothesis", "").strip()
            if not reference:
                self._send_json(400, {"error": "Enter the correct reference transcript first."})
                return

            try:
                import jiwer
            except ImportError:
                self._send_json(503, {"error": "JiWER is not installed. Run: python -m pip install jiwer"})
                return

            result = jiwer.process_words(reference, hypothesis)
            char_error_rate = jiwer.cer(reference, hypothesis)
            self._send_json(200, {
                "wer": result.wer,
                "cer": char_error_rate,
                "hits": result.hits,
                "substitutions": result.substitutions,
                "deletions": result.deletions,
                "insertions": result.insertions,
                "reference_words": result.hits + result.substitutions + result.deletions,
            })
        except (json.JSONDecodeError, UnicodeDecodeError, AttributeError, TypeError) as exc:
            self._send_json(400, {"error": f"Invalid evaluation request: {exc}"})
        except Exception as exc:
            print(f"Evaluation request failed: {exc}")
            self._send_json(500, {"error": str(exc)})

    def log_message(self, format_string, *args):
        print("API:", format_string % args)


def run_cli():
    from audio_capture import record_audio_chunk

    recognizer = SpeechRecognizer()
    punctuation = PunctuationRestorer()
    print("Speak into your microphone. Press CTRL+C to stop.")
    try:
        while True:
            raw_text = recognizer.transcribe(record_audio_chunk())
            cleaned_text = punctuation.restore_punctuation(raw_text) if raw_text else ""
            print(f"\nRAW: {raw_text}\nCLEANED: {cleaned_text}")
            if raw_text:
                save_transcription("raw_transcription.txt", raw_text)
                save_transcription("cleaned_transcription.txt", cleaned_text)
    except KeyboardInterrupt:
        print("\nTranscripts saved in results/.")


def main():
    import sys

    if "--cli" in sys.argv:
        run_cli()
        return

    print("Loading speech and punctuation models...")
    TranscriptionHandler.recognizer = SpeechRecognizer()
    TranscriptionHandler.punctuation = PunctuationRestorer()
    server = ThreadingHTTPServer((HOST, PORT), TranscriptionHandler)
    print(f"Transcription API ready at http://{HOST}:{PORT}")
    print("Start the frontend in another terminal with: cd frontend; npm run dev")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
