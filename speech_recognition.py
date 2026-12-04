import os
import wave
import importlib
from audio_capture import CHANNELS, SAMPLE_RATE, record_audio_chunk

class SpeechRecognizer:

    def __init__(self):

        print("Loading NVIDIA Parakeet model...")

        try:
            nemo_asr = importlib.import_module("nemo.collections.asr")
        except ModuleNotFoundError as exc:
            if exc.name == "nemo" or (exc.name and exc.name.startswith("nemo.")):
                raise RuntimeError(
                    "NeMo ASR is not installed. Install it with "
                    "`pip install 'nemo_toolkit[asr]'`."
                ) from exc
            raise

        self.model = nemo_asr.models.ASRModel.from_pretrained(
            # model_name="nvidia/parakeet-tdt-0.6b-v2"
            model_name="nvidia/parakeet-rnnt-1.1b"
        )

        self.model.eval()

        print("Parakeet model loaded successfully!")

    def transcribe(self, audio):

        audio_path = "temp_audio.wav"

        # Save microphone audio temporarily as 16-bit PCM WAV.
        audio_data = audio.tolist() if hasattr(audio, "tolist") else audio
        channels = CHANNELS
        if len(audio_data) and isinstance(audio_data[0], (list, tuple)):
            channels = len(audio_data[0])
            audio_data = [sample for frame in audio_data for sample in frame]

        pcm_samples = bytearray()
        for sample in audio_data:
            sample = float(sample)
            if -1.0 <= sample <= 1.0:
                sample *= 32767
            sample = max(-32768, min(32767, int(sample)))
            pcm_samples.extend(sample.to_bytes(2, byteorder="little", signed=True))

        with wave.open(audio_path, "wb") as wav_file:
            wav_file.setnchannels(channels)
            wav_file.setsampwidth(2)
            wav_file.setframerate(SAMPLE_RATE)
            wav_file.writeframes(pcm_samples)

        try:

            result = self.model.transcribe(
                [audio_path],
                batch_size=1
            )

            if result:

                transcription = result[0].text

            else:

                transcription = ""

            return transcription.strip()

        finally:

            if os.path.exists(audio_path):
                os.remove(audio_path)


if __name__ == "__main__":

    recognizer = SpeechRecognizer()

    audio = record_audio_chunk()

    text = recognizer.transcribe(audio)

    print("\nTranscription:")
    print(text)
