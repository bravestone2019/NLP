import { useEffect, useRef, useState } from 'react'

const CHUNK_SECONDS = 10
const TARGET_RATE = 16000

function resample(input, sourceRate, targetRate) {
  if (sourceRate === targetRate) return input
  const outputLength = Math.round(input.length * targetRate / sourceRate)
  const output = new Float32Array(outputLength)
  const ratio = sourceRate / targetRate
  for (let i = 0; i < outputLength; i += 1) {
    const position = i * ratio
    const left = Math.floor(position)
    const right = Math.min(left + 1, input.length - 1)
    const fraction = position - left
    output[i] = input[left] * (1 - fraction) + input[right] * fraction
  }
  return output
}

function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2)
  const view = new DataView(buffer)
  const writeText = (offset, value) => {
    for (let i = 0; i < value.length; i += 1) view.setUint8(offset + i, value.charCodeAt(i))
  }
  writeText(0, 'RIFF')
  view.setUint32(4, 36 + samples.length * 2, true)
  writeText(8, 'WAVE')
  writeText(12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  writeText(36, 'data')
  view.setUint32(40, samples.length * 2, true)
  for (let i = 0; i < samples.length; i += 1) {
    const sample = Math.max(-1, Math.min(1, samples[i]))
    view.setInt16(44 + i * 2, sample < 0 ? sample * 32768 : sample * 32767, true)
  }
  return new Blob([buffer], { type: 'audio/wav' })
}

export default function App() {
  const [recording, setRecording] = useState(false)
  const [busy, setBusy] = useState(false)
  const [status, setStatus] = useState('Ready when you are')
  const [error, setError] = useState('')
  const [transcripts, setTranscripts] = useState([])
  const [reference, setReference] = useState('')
  const [evaluation, setEvaluation] = useState(null)
  const [evaluating, setEvaluating] = useState(false)
  const [evaluationError, setEvaluationError] = useState('')
  const streamRef = useRef(null)
  const contextRef = useRef(null)
  const processorRef = useRef(null)
  const sourceRef = useRef(null)
  const samplesRef = useRef([])
  const timerRef = useRef(null)
  const sendingRef = useRef(false)
  const recordingRef = useRef(false)

  const sendChunk = async () => {
    if (!samplesRef.current.length || sendingRef.current) return
    const captured = samplesRef.current
    samplesRef.current = []
    const length = captured.reduce((total, part) => total + part.length, 0)
    if (!length) return
    const merged = new Float32Array(length)
    let offset = 0
    for (const part of captured) {
      merged.set(part, offset)
      offset += part.length
    }
    const context = contextRef.current
    const pcm = resample(merged, context?.sampleRate || TARGET_RATE, TARGET_RATE)
    sendingRef.current = true
    setBusy(true)
    try {
      const response = await fetch('/api/transcribe', {
        method: 'POST',
        headers: { 'Content-Type': 'audio/wav' },
        body: encodeWav(pcm, TARGET_RATE),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.error || 'Transcription failed.')
      if (data.raw_text) {
        setEvaluation(null)
        setTranscripts((items) => [...items, {
          id: `${Date.now()}-${Math.random()}`,
          raw: data.raw_text,
          cleaned: data.cleaned_text,
        }])
        setStatus(recordingRef.current ? 'Listening to your microphone' : 'Chunk transcribed')
      } else {
        setStatus('No speech detected in that chunk')
      }
      setError('')
    } catch (err) {
      setError(err.message || 'Could not reach the transcription server.')
      setStatus('Transcription failed')
    } finally {
      sendingRef.current = false
      setBusy(false)
    }
  }

  const stopRecording = async () => {
    recordingRef.current = false
    setRecording(false)
    clearInterval(timerRef.current)
    processorRef.current?.disconnect()
    sourceRef.current?.disconnect()
    streamRef.current?.getTracks().forEach((track) => track.stop())
    if (contextRef.current && contextRef.current.state !== 'closed') await contextRef.current.close()
    processorRef.current = null
    sourceRef.current = null
    streamRef.current = null
    contextRef.current = null
    setStatus('Finishing the last audio chunk')
    await sendChunk()
    setStatus('Microphone stopped')
  }

  const startRecording = async () => {
    setError('')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
      })
      const context = new AudioContext({ sampleRate: TARGET_RATE })
      const source = context.createMediaStreamSource(stream)
      const processor = context.createScriptProcessor(4096, 1, 1)
      processor.onaudioprocess = (event) => {
        if (!recordingRef.current) return
        samplesRef.current.push(new Float32Array(event.inputBuffer.getChannelData(0)))
      }
      source.connect(processor)
      processor.connect(context.destination)
      streamRef.current = stream
      contextRef.current = context
      sourceRef.current = source
      processorRef.current = processor
      samplesRef.current = []
      recordingRef.current = true
      setRecording(true)
      setStatus('Listening to your microphone')
      timerRef.current = setInterval(sendChunk, CHUNK_SECONDS * 1000)
    } catch (err) {
      setError(err.name === 'NotAllowedError'
        ? 'Microphone access was blocked. Allow microphone access in your browser and try again.'
        : err.message || 'Could not start the microphone.')
      setStatus('Microphone unavailable')
    }
  }

  useEffect(() => () => {
    clearInterval(timerRef.current)
    streamRef.current?.getTracks().forEach((track) => track.stop())
    if (contextRef.current?.state !== 'closed') contextRef.current?.close()
  }, [])

  const evaluateTranscript = async () => {
    const hypothesis = transcripts.map((item) => item.cleaned).join(' ').trim()
    setEvaluating(true)
    setEvaluationError('')
    try {
      const response = await fetch('/api/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reference, hypothesis }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.error || 'Could not evaluate transcript.')
      setEvaluation(data)
    } catch (err) {
      setEvaluationError(err instanceof TypeError
        ? 'The Python service is not reachable. Start it with “python app.py” and try again.'
        : err.message || 'Could not evaluate the transcript.')
    } finally {
      setEvaluating(false)
    }
  }

  const clearTranscripts = () => {
    setTranscripts([])
    setEvaluation(null)
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="ClearVoice home">
          <span className="brand-mark"><span /><span /><span /><span /></span>
          <span>clearvoice</span>
        </a>
        <span className="top-label">LIVE TRANSCRIPTION</span>
      </header>

      <section className="hero" id="top">
        <div className="eyebrow"><span className="eyebrow-dot" /> SPEECH, MADE CLEAR</div>
        <h1>Your words,<br /><em>in the moment.</em></h1>
        <p className="hero-copy">A quiet space for your thoughts to land.<br />Speak naturally. We’ll take care of the rest.</p>

        <button
          className={`mic-button${recording ? ' is-recording' : ''}`}
          onClick={recording ? stopRecording : startRecording}
          aria-label={recording ? 'Stop microphone' : 'Start microphone'}
        >
          <span className="mic-inner">
            {recording ? <span className="stop-icon" /> : <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="3" width="6" height="12" rx="3" /><path d="M5.5 11.5a6.5 6.5 0 0 0 13 0M12 18v3m-4 0h8" /></svg>}
          </span>
        </button>
        <p className="mic-hint">{recording ? 'Tap to finish' : 'Tap to begin speaking'}</p>
        <div className={`status-line${recording ? ' active' : ''}`} aria-live="polite">
          <span className="status-light" />{busy ? 'Transcribing your last few seconds…' : status}
        </div>
        {error && <div className="error-message" role="alert">{error}</div>}
      </section>

      <section className="transcript-section" aria-label="Transcription results">
        <div className="section-heading">
          <div>
            <div className="section-kicker">YOUR TRANSCRIPT</div>
            <h2>What you said</h2>
          </div>
          {transcripts.length > 0 && <button className="clear-button" onClick={clearTranscripts}>Clear all</button>}
        </div>

        {transcripts.length === 0 ? (
          <div className="empty-state">
            <div className="empty-wave"><i /><i /><i /><i /><i /><i /><i /></div>
            <p>Your words will appear here as you speak.</p>
          </div>
        ) : (
          <div className="transcript-list">
            {transcripts.map((item, index) => (
              <article className="transcript-card" key={item.id}>
                <div className="card-index">{String(index + 1).padStart(2, '0')}</div>
                <div className="transcript-columns">
                  <div className="transcript-column raw-column">
                    <div className="column-label"><span className="label-dash" /> RAW</div>
                    <p>{item.raw}</p>
                  </div>
                  <div className="transcript-column clean-column">
                    <div className="column-label"><span className="label-dash" /> CLEANED</div>
                    <p>{item.cleaned}</p>
                  </div>
                </div>
              </article>
            ))}
            <div className="saving-note"><span className="save-check">✓</span> Transcript is saved automatically</div>
          </div>
        )}

        <section className="evaluation-panel" aria-label="Evaluate transcription accuracy">
          <div className="evaluation-copy">
            <div className="section-kicker">ACCURACY CHECK</div>
            <h3>Measure transcription accuracy</h3>
            <p>Record one clip, then enter the exact words that were spoken. This compares the cleaned transcript with your reference; it does not correct or rewrite the transcript.</p>
          </div>
          <label className="reference-label" htmlFor="reference-text">CORRECT REFERENCE TEXT</label>
          <textarea
            id="reference-text"
            className="reference-input"
            value={reference}
            onChange={(event) => { setReference(event.target.value); setEvaluation(null) }}
            placeholder="Type or paste the correct words here…"
            rows={3}
          />
          <div className="evaluation-actions">
            <button
              className="evaluate-button"
              onClick={evaluateTranscript}
              disabled={!transcripts.length || !reference.trim() || evaluating}
            >
              {evaluating ? 'Calculating…' : 'Compare transcripts'}
            </button>
            <span className="metric-explainer">
              {!transcripts.length
                ? 'Record speech and wait for a transcript first.'
                : !reference.trim()
                  ? 'Enter the correct reference text to enable comparison.'
                : 'Ready to compare. Lower error rates mean closer text.'}
            </span>
          </div>
          {evaluationError && <div className="error-message evaluation-error" role="alert">{evaluationError}</div>}
          {evaluation && (
            <div className="current-clip-results" aria-live="polite">
              <div className="metric-section-label">LATEST CLIP</div>
              <div className="metric-results">
                <div className="metric-card">
                  <span className="metric-name">WORD ERROR RATE</span>
                  <strong>{(evaluation.wer * 100).toFixed(1)}<small>%</small></strong>
                  <span className="metric-detail">{evaluation.substitutions} substitutions · {evaluation.deletions} deletions · {evaluation.insertions} insertions</span>
                </div>
                <div className="metric-card">
                  <span className="metric-name">CHARACTER ERROR RATE</span>
                  <strong>{(evaluation.cer * 100).toFixed(1)}<small>%</small></strong>
                  <span className="metric-detail">{evaluation.hits} matching words out of {evaluation.reference_words}</span>
                </div>
              </div>
            </div>
          )}
        </section>
      </section>

      <footer><span>MADE FOR THE WAY YOU SPEAK</span><span>LOCAL · PRIVATE · YOURS</span></footer>
    </main>
  )
}
