# Project Report: Real-Time Speech-to-Text with Punctuation Restoration

## Abstract

This project is a local speech transcription application with a React and Vite interface. The browser captures microphone audio and sends short audio chunks to a Python service. The service transcribes each chunk with NVIDIA NeMo's Parakeet ASR model, restores punctuation, and returns both the raw and cleaned text. Users can compare the cleaned transcript with a manually entered reference and view word error rate (WER), character error rate (CER), and word-level error counts.

## 1. Objectives

- Capture speech from a user's real microphone in a browser.
- Convert audio to a format accepted by the ASR model.
- Display unpunctuated and punctuation-restored transcription side by side.
- Save recognized text locally for later review.
- Provide an objective comparison against a human reference transcript.

## 2. System Architecture

The application has three main parts:

1. **React/Vite frontend (`frontend/`)** — requests microphone access, records audio in eight-second chunks, encodes mono 16 kHz 16-bit PCM WAV, displays transcription results, and provides the reference-text evaluation form.
2. **Python HTTP API (`app.py`)** — accepts WAV chunks at `/api/transcribe`, validates the audio format, runs ASR and punctuation restoration, and provides `/api/evaluate` for transcript accuracy metrics. Vite proxies `/api` requests to this service during development.
3. **Model and audio modules** — `speech_recognition.py` wraps NVIDIA NeMo's `nvidia/parakeet-rnnt-1.1b` model. `punctuation.py` wraps the Hugging Face `Horizon-Labs/punctuation-restoration-base` token-classification model. `audio_capture.py` retains microphone capture for the optional command-line mode.

The API serializes inference requests with a lock, then appends successful raw and cleaned transcripts to `results/raw_transcription.txt` and `results/cleaned_transcription.txt`.

## 3. Methodology

### 3.1 Audio capture and preparation

The browser requests permission through the Web Audio API. Captured samples are combined into eight-second chunks and resampled to 16 kHz if necessary. Each chunk is encoded as mono, signed 16-bit PCM WAV and posted to the local Python API. The API checks that the uploaded WAV is mono, 16 kHz, and 16-bit before passing it to the recognizer. Empty or invalid chunks are rejected.

### 3.2 Automatic speech recognition

The Python service loads the Parakeet RNNT 1.1B pretrained ASR model when it starts. For each valid chunk, the recognizer writes a temporary WAV file, asks NeMo to transcribe it, returns the text, and removes the temporary file. The browser presents the returned transcript as **raw text**.

### 3.3 Punctuation restoration

The raw transcript is passed to a Hugging Face token-classification pipeline. Predicted labels are mapped to punctuation symbols and inserted at the predicted character offsets. The text is then whitespace-normalized and sentence starts are capitalized. The result is returned as **cleaned text**.

The code includes mappings for common named labels and literal punctuation symbols. The selected model's published label set is narrower: it predicts `.`, `,`, `?`, `:`, `-`, or no punctuation. Mapping additional labels does not make that model predict those marks; broader punctuation restoration requires a model trained for the additional labels. See the [model configuration](https://huggingface.co/Horizon-Labs/punctuation-restoration-base/blob/main/config.json).

### 3.4 Transcript accuracy evaluation

The user supplies a human-corrected reference transcript in the frontend. The frontend joins the cleaned chunk outputs into one hypothesis and sends the pair to `/api/evaluate`. The endpoint reports:

- **WER** — `(substitutions + deletions + insertions) / number of words in the reference`.
- **CER** — character-level edit rate between the reference and hypothesis.
- **Word counts** — hits, substitutions, deletions, and insertions from the word alignment.

WER and CER are error rates, so lower values indicate fewer differences. They can exceed 100% when insertions are numerous.

### 3.5 Recommended evaluation protocol

For a meaningful assessment, prepare a small set of recordings with verified reference transcripts. Use the same microphone, language, speaking style, and recording conditions for each run. Record the raw audio, reference, raw ASR text, and cleaned text. Evaluate each sample with the same text-normalization policy, then report average WER and CER across all samples. Keep punctuation-restoration quality separate from ASR quality when needed: compare raw output for recognition accuracy and cleaned output for end-to-end accuracy. The current UI evaluates the cleaned output.

No benchmark corpus or reference transcripts are included in this project, so this report does not claim measured model accuracy.

## 4. Running the Application

Use two terminals from the project directory.

**Terminal 1 — Python API and model loading:**

```powershell
python app.py
```

**Terminal 2 — React/Vite frontend:**

```powershell
cd frontend
npm install
npm run dev
```

Open the localhost URL printed by Vite and allow microphone access. To use the original command-line microphone loop instead of the web API, run `python app.py --cli`.

Python dependencies are listed in `requirements.txt`. Frontend dependencies are declared in `frontend/package.json` and locked in `frontend/package-lock.json`.

## 5. Validation Performed

- Python source files were checked with `python -m py_compile`.
- The frontend production bundle completed with `npm run build`.
- The metric calculation was exercised with a known two-word example, confirming its WER, CER, and substitution outputs.

These checks validate syntax, bundling, and metric calculation. They do not constitute an end-to-end microphone or model-accuracy benchmark.

## 6. Limitations and Risks

- The full audio-to-text runtime depends on compatible PyTorch, Torchvision, NeMo, and Transformers installations. In the previously inspected Python environment, Torch and Torchvision raised an operator compatibility error and NeMo was missing; resolve those environment issues before expecting `python app.py` to load both models.
- The pretrained punctuation model supports only a subset of punctuation classes. Extra entries in the mapping are compatibility aliases, not additional model capability.
- Each chunk is transcribed independently, so context across chunk boundaries may be lost and a sentence may be split between results.
- WER and CER depend on transcript normalization choices, such as casing, punctuation, and number formatting. Comparisons are meaningful only when the same policy is applied consistently.
- The accuracy metrics measure text differences; they do not determine whether the punctuation-restoration result is grammatically or stylistically preferable.
- The API binds to `127.0.0.1`, which keeps the development service on the local machine. The browser microphone feature requires user permission.

## 7. Main Project Files

- `app.py` — local API, evaluation endpoint, and CLI entry point.
- `speech_recognition.py` — NeMo Parakeet ASR wrapper.
- `punctuation.py` — punctuation restoration pipeline and output formatting.
- `audio_capture.py` — direct microphone capture for CLI mode.
- `frontend/src/App.jsx` — microphone interface, transcript display, and accuracy-evaluation UI.
- `frontend/src/style.css` — responsive frontend styles.
- `requirements.txt` and `frontend/package.json` — Python and JavaScript dependencies.
