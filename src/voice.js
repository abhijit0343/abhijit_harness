import path from 'node:path';

export const DEFAULT_WHISPER_MODEL = 'Xenova/whisper-base.en';
export const MAX_VOICE_SECONDS = 180;
export const MAX_VOICE_UPLOAD_BYTES = 16 * 1024 * 1024;
const TARGET_SAMPLE_RATE = 16000;

export class VoiceError extends Error {
  constructor(message, { status = 400, code = 'VOICE_ERROR' } = {}) {
    super(message);
    this.name = 'VoiceError';
    this.status = status;
    this.code = code;
  }
}

/** Parse a PCM WAV recording into mono 16 kHz float samples for Whisper. */
export function parseWav(input) {
  const buffer = Buffer.isBuffer(input) ? input : Buffer.from(input);
  if (buffer.length < 44 || buffer.toString('ascii', 0, 4) !== 'RIFF' || buffer.toString('ascii', 8, 12) !== 'WAVE') {
    throw new VoiceError('That recording is not a valid WAV file.');
  }

  let format = null;
  let data = null;
  let offset = 12;
  while (offset + 8 <= buffer.length) {
    const id = buffer.toString('ascii', offset, offset + 4);
    const declaredSize = buffer.readUInt32LE(offset + 4);
    const start = offset + 8;
    let end = start + declaredSize;
    if (id === 'data' && (declaredSize === 0 || end > buffer.length)) end = buffer.length;
    if (end > buffer.length) break;
    if (id === 'fmt ' && end - start >= 16) {
      format = {
        audioFormat: buffer.readUInt16LE(start),
        channels: buffer.readUInt16LE(start + 2),
        sampleRate: buffer.readUInt32LE(start + 4),
        bitsPerSample: buffer.readUInt16LE(start + 14),
      };
    } else if (id === 'data') {
      data = buffer.subarray(start, end);
    }
    const next = start + declaredSize + (declaredSize % 2);
    if (next <= offset) break;
    offset = next;
    if (format && data) break;
  }

  if (!format || !data) {
    throw new VoiceError('That recording is missing audio data.');
  }
  const { audioFormat, channels, sampleRate, bitsPerSample } = format;
  const supportedBits = (audioFormat === 1 && (bitsPerSample === 8 || bitsPerSample === 16)) ||
    (audioFormat === 3 && bitsPerSample === 32);
  if (!supportedBits) {
    throw new VoiceError('Unsupported WAV encoding. Recordings must be 8/16-bit PCM or 32-bit float.');
  }
  if (channels < 1 || channels > 2) {
    throw new VoiceError('Unsupported channel count. Recordings must be mono or stereo.');
  }
  if (!Number.isFinite(sampleRate) || sampleRate < 8000 || sampleRate > 192000) {
    throw new VoiceError('Unsupported sample rate in the recording.');
  }

  const bytesPerSample = bitsPerSample / 8;
  const frameCount = Math.floor(data.length / (channels * bytesPerSample));
  if (frameCount <= 0) throw new VoiceError('The recording is empty.');

  const seconds = frameCount / sampleRate;
  if (seconds > MAX_VOICE_SECONDS) {
    throw new VoiceError(
      `That recording is too long (${Math.round(seconds)}s). Keep voice prompts under ${MAX_VOICE_SECONDS / 60} minutes.`,
      { status: 413, code: 'VOICE_TOO_LONG' },
    );
  }

  const mono = new Float32Array(frameCount);
  if (audioFormat === 1 && bitsPerSample === 16) {
    const stride = channels * 2;
    for (let i = 0; i < frameCount; i += 1) {
      if (channels === 1) {
        mono[i] = data.readInt16LE(i * 2) / 32768;
      } else {
        const base = i * stride;
        mono[i] = (data.readInt16LE(base) + data.readInt16LE(base + 2)) / 65536;
      }
    }
  } else if (audioFormat === 1 && bitsPerSample === 8) {
    const stride = channels;
    for (let i = 0; i < frameCount; i += 1) {
      if (channels === 1) {
        mono[i] = (data[i] - 128) / 128;
      } else {
        const base = i * stride;
        mono[i] = ((data[base] - 128) + (data[base + 1] - 128)) / 256;
      }
    }
  } else {
    const stride = channels * 4;
    for (let i = 0; i < frameCount; i += 1) {
      if (channels === 1) {
        mono[i] = data.readFloatLE(i * 4);
      } else {
        const base = i * stride;
        mono[i] = (data.readFloatLE(base) + data.readFloatLE(base + 4)) / 2;
      }
    }
  }

  if (sampleRate === TARGET_SAMPLE_RATE) return mono;
  return resampleLinear(mono, sampleRate, TARGET_SAMPLE_RATE);
}

function resampleLinear(input, fromRate, toRate) {
  const ratio = fromRate / toRate;
  const length = Math.max(1, Math.round(input.length / ratio));
  const output = new Float32Array(length);
  for (let i = 0; i < length; i += 1) {
    const position = i * ratio;
    const lower = Math.min(Math.floor(position), input.length - 1);
    const upper = Math.min(lower + 1, input.length - 1);
    const fraction = position - Math.floor(position);
    output[i] = input[lower] + (input[upper] - input[lower]) * fraction;
  }
  return output;
}

/** Reject silent/empty captures so the model does not hallucinate stray words. */
export function hasSpeechEnergy(samples) {
  if (!samples?.length) return false;
  let peak = 0;
  let sumSquares = 0;
  for (let i = 0; i < samples.length; i += 1) {
    const value = samples[i];
    const magnitude = Math.abs(value);
    if (magnitude > peak) peak = magnitude;
    sumSquares += value * value;
  }
  const rms = Math.sqrt(sumSquares / samples.length);
  return peak >= 0.004 && rms >= 0.0008;
}

export function cleanTranscript(text) {
  return String(text || '')
    .replace(/\[(?:blank_audio|music|silence|no_speech|inaudible)\]/gi, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .replace(/^[,.;:!?-]+\s*/, '');
}

export function createVoiceService({ appHome, env = process.env, loadPipeline } = {}) {
  const model = String(env.YANTRA_WHISPER_MODEL || env.ABHI_WHISPER_MODEL || DEFAULT_WHISPER_MODEL).trim();
  const dtype = String(env.YANTRA_WHISPER_DTYPE || 'q8').trim();
  const language = String(env.YANTRA_WHISPER_LANGUAGE || 'en').trim();
  const cacheDir = path.resolve(env.YANTRA_WHISPER_CACHE || path.join(appHome || process.cwd(), 'whisper'));

  let modulePromise = null;
  let pipelinePromise = null;
  let transcriber = null;
  let loading = false;
  let lastError = null;
  let queue = Promise.resolve();

  function getTransformers() {
    if (!modulePromise) modulePromise = import('@huggingface/transformers');
    return modulePromise;
  }

  function ensureTranscriber() {
    if (transcriber) return Promise.resolve(transcriber);
    if (!pipelinePromise) {
      loading = true;
      lastError = null;
      pipelinePromise = (async () => {
        try {
          let instance;
          if (loadPipeline) {
            instance = await loadPipeline();
          } else {
            let mod;
            try {
              mod = await getTransformers();
            } catch {
              throw new VoiceError(
                'Speech recognition is not installed. Run "npm install" in the Yantra folder and restart.',
                { status: 503, code: 'VOICE_UNAVAILABLE' },
              );
            }
            if (mod.env) {
              mod.env.cacheDir = cacheDir;
              mod.env.allowRemoteModels = true;
            }
            instance = await mod.pipeline('automatic-speech-recognition', model, { dtype });
          }
          if (typeof instance !== 'function') throw new Error('The speech model did not load correctly.');
          transcriber = instance;
          return instance;
        } catch (error) {
          if (error instanceof VoiceError) {
            lastError = error;
            throw error;
          }
          lastError = new VoiceError(
            `Could not load the speech model (${model}). The first use downloads it, so check your internet connection and try again.`,
            { status: 503, code: 'VOICE_MODEL_FAILED' },
          );
          console.error('[yantra] voice model failed:', error?.message || error);
          throw lastError;
        } finally {
          loading = false;
          if (!transcriber) pipelinePromise = null;
        }
      })();
    }
    return pipelinePromise;
  }

  async function status() {
    let available = Boolean(loadPipeline);
    let moduleError = null;
    if (!loadPipeline) {
      try {
        await getTransformers();
        available = true;
      } catch {
        available = false;
        moduleError = 'Speech recognition is not installed. Run "npm install" in the Yantra folder and restart.';
      }
    }
    return {
      engine: 'whisper',
      model,
      available,
      ready: Boolean(transcriber),
      loading,
      error: lastError?.message || moduleError || null,
      maxSeconds: MAX_VOICE_SECONDS,
    };
  }

  async function warmup() {
    if (!transcriber && !loading) ensureTranscriber().catch(() => {});
    return status();
  }

  async function transcribe(buffer) {
    const samples = parseWav(buffer);
    const durationMs = Math.round((samples.length / TARGET_SAMPLE_RATE) * 1000);
    if (!hasSpeechEnergy(samples)) {
      return { text: '', durationMs, silent: true };
    }

    const task = queue.then(async () => {
      const fn = await ensureTranscriber();
      const options = { chunk_length_s: 30, stride_length_s: 5 };
      if (!/\.en$/i.test(model)) {
        options.language = language;
        options.task = 'transcribe';
      }
      let result;
      try {
        result = await fn(samples, options);
      } catch (error) {
        console.error('[yantra] transcription failed:', error?.message || error);
        throw new VoiceError('Could not transcribe that recording. Try again.', {
          status: 500,
          code: 'VOICE_TRANSCRIBE_FAILED',
        });
      }
      let text = typeof result === 'string' ? result : result?.text ?? '';
      if (!text && Array.isArray(result)) text = result.map((item) => item?.text || '').join(' ');
      return { text: cleanTranscript(text), durationMs };
    });
    queue = task.catch(() => {});
    return task;
  }

  return { status, warmup, transcribe };
}
