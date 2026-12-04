from importlib import import_module

sd = import_module("sounddevice")
SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_DURATION = 10


def record_audio_chunk():

    print("\nListening... Speak now.")

    audio = sd.rec(
        int(SAMPLE_RATE * CHUNK_DURATION),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        # normalized audio samples range from -1.0 to 1.0
        dtype="float32"     
    )

    sd.wait()

    # converts the audio array into a one-dimensional NumPy array
    audio = audio.flatten()

    return audio


def check_microphone():

    print("Checking microphone...")

    devices = sd.query_devices()

    # print(devices)

    return True


if __name__ == "__main__":

    check_microphone()

    audio = record_audio_chunk()

    print("Audio captured successfully!")
    print("Samples:", len(audio))
    print("Duration:", len(audio) / SAMPLE_RATE, "seconds")
