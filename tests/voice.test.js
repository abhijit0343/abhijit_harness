import test from 'node:test';
import assert from 'node:assert/strict';
import {
  MAX_VOICE_SECONDS,
  cleanTranscript,
  createVoiceService,
  hasSpeechEnergy,
  parseWav,
} from '../src/voice.js';

function makeWav(frames, { sampleRate = 16000, channels = 1, float = false, headerOnly = false } = {}) {
  const framesData = channels === 1 ? frames.map((value) => [value]) : frames;
  const frameCount = framesData.length;
  const bytesPerSample = float ? 4 : 2;
  const dataSize = frameCount * channels * bytesPerSample;
  const buffer = Buffer.alloc(44 + (headerOnly ? 0 : dataSize));
  buffer.write('RIFF', 0, 'ascii');
  buffer.writeUInt32LE(36 + (headerOnly ? 0 : dataSize), 4);
  buffer.write('WAVE', 8, 'ascii');
  buffer.write('fmt ', 12, 'ascii');
  buffer.writeUInt32LE(16, 16);
  buffer.writeUInt16LE(float ? 3 : 1, 20);
  buffer.writeUInt16LE(channels, 22);
  buffer.writeUInt32LE(sampleRate, 24);
  buffer.writeUInt32LE(sampleRate * channels * bytesPerSample, 28);
  buffer.writeUInt16LE(channels * bytesPerSample, 32);
  buffer.writeUInt16LE(bytesPerSample * 8, 34);
  buffer.write('data', 36, 'ascii');
  buffer.writeUInt32LE(headerOnly ? 0 : dataSize, 40);
  if (!headerOnly) {
    let offset = 44;
    for (let frame = 0; frame < frameCount; frame += 1) {
      for (let channel = 0; channel < channels; channel += 1) {
        const value = Math.max(-1, Math.min(1, framesData[frame][channel]));
        if (float) {
          buffer.writeFloatLE(value, offset);
        } else {
          buffer.writeInt16LE(Math.round(value * 32767), offset);
        }
        offset += bytesPerSample;
      }
    }
  }
  return buffer;
}

function tone(seconds = 0.2, sampleRate = 16000) {
  const count = Math.round(seconds * sampleRate);
  return Array.from({ length: count }, (_, i) => Math.sin((2 * Math.PI * 440 * i) / sampleRate) * 0.5);
}

test('parseWav decodes mono/stereo PCM and float recordings to 16 kHz mono', () => {
  const mono = parseWav(makeWav([0, 0.5, -0.5, 1]));
  assert.equal(mono.length, 4);
  assert.ok(Math.abs(mono[1] - 0.5) < 0.001);
  assert.ok(Math.abs(mono[2] + 0.5) < 0.001);
  assert.ok(Math.abs(mono[3] - 1) < 0.001);

  const stereo = parseWav(makeWav([[0.5, -0.5], [1, 0]], { channels: 2 }));
  assert.equal(stereo.length, 2);
  assert.ok(Math.abs(stereo[0]) < 0.001);
  assert.ok(Math.abs(stereo[1] - 0.5) < 0.001);

  const float = parseWav(makeWav([0.25, -0.25], { float: true }));
  assert.deepEqual(Array.from(float), [0.25, -0.25]);

  const hiRate = parseWav(makeWav(tone(0.1, 32000), { sampleRate: 32000 }));
  assert.equal(hiRate.length, 1600);
  assert.ok(hasSpeechEnergy(hiRate));
});

test('parseWav rejects invalid, empty and overly long recordings', () => {
  assert.throws(() => parseWav(Buffer.from('not a wav file')), /not a valid WAV/);
  assert.throws(() => parseWav(makeWav([], { headerOnly: true })), /empty/);
  const tooLong = makeWav(new Array((MAX_VOICE_SECONDS + 5) * 8000).fill(0), { sampleRate: 8000 });
  assert.throws(() => parseWav(tooLong), /too long/);
});

test('silence detection and transcript cleanup', () => {
  assert.equal(hasSpeechEnergy(parseWav(makeWav(new Array(1600).fill(0)))), false);
  assert.equal(hasSpeechEnergy(parseWav(makeWav(tone(0.1)))), true);
  assert.equal(cleanTranscript('  [Music] hello   world.  '), 'hello world.');
  assert.equal(cleanTranscript('... hi there'), 'hi there');
});

test('voice service skips silence, runs Whisper with the right options, and reports readiness', async () => {
  const calls = [];
  let loads = 0;
  const service = createVoiceService({
    appHome: '/tmp/yantra-voice-test',
    env: { YANTRA_WHISPER_MODEL: 'Xenova/whisper-tiny.en' },
    loadPipeline: async () => {
      loads += 1;
      return async (samples, options) => {
        calls.push({ samples, options });
        return { text: '  make a PDF about strings in java  ' };
      };
    },
  });

  const before = await service.status();
  assert.equal(before.available, true);
  assert.equal(before.ready, false);
  assert.equal(before.model, 'Xenova/whisper-tiny.en');

  const silent = await service.transcribe(makeWav(new Array(1600).fill(0)));
  assert.deepEqual({ text: silent.text, silent: silent.silent }, { text: '', silent: true });
  assert.equal(loads, 0);
  assert.equal(calls.length, 0);

  const result = await service.transcribe(makeWav(tone(0.2)));
  assert.equal(result.text, 'make a PDF about strings in java');
  assert.equal(loads, 1);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].samples.length, 3200);
  assert.equal(calls[0].options.language, undefined);
  assert.equal(calls[0].options.task, undefined);
  assert.equal((await service.status()).ready, true);

  await service.transcribe(makeWav(tone(0.1)));
  assert.equal(loads, 1, 'the model is loaded only once');
  assert.equal(calls.length, 2);
});

test('multilingual models get language/task options and load failures surface cleanly', async () => {
  const calls = [];
  const multilingual = createVoiceService({
    appHome: '/tmp/yantra-voice-test',
    env: { YANTRA_WHISPER_MODEL: 'Xenova/whisper-base', YANTRA_WHISPER_LANGUAGE: 'hi' },
    loadPipeline: async () => async (_samples, options) => {
      calls.push(options);
      return { text: 'नमस्ते' };
    },
  });
  const hindi = await multilingual.transcribe(makeWav(tone(0.1)));
  assert.equal(hindi.text, 'नमस्ते');
  assert.equal(calls[0].language, 'hi');
  assert.equal(calls[0].task, 'transcribe');

  let attempts = 0;
  const failing = createVoiceService({
    appHome: '/tmp/yantra-voice-test',
    loadPipeline: async () => {
      attempts += 1;
      if (attempts === 1) throw new Error('network down');
      return async () => ({ text: 'recovered' });
    },
  });
  const failedStatus = await failing.status();
  assert.equal(failedStatus.available, true);
  await assert.rejects(failing.transcribe(makeWav(tone(0.1))), /Could not load the speech model/);
  assert.match((await failing.status()).error, /check your internet connection/i);
  const recovered = await failing.transcribe(makeWav(tone(0.1)));
  assert.equal(recovered.text, 'recovered');
  assert.equal((await failing.status()).ready, true);
});

test('warmup starts loading once and shares the in-flight model promise', async () => {
  let release;
  const gate = new Promise((resolve) => {
    release = resolve;
  });
  let loads = 0;
  const service = createVoiceService({
    appHome: '/tmp/yantra-voice-test',
    loadPipeline: async () => {
      loads += 1;
      await gate;
      return async () => ({ text: 'warmed up' });
    },
  });

  const first = await service.warmup();
  assert.equal(first.loading, true);
  assert.equal(first.ready, false);
  const second = await service.warmup();
  assert.equal(second.loading, true);
  assert.equal(loads, 1);
  release();
  const result = await service.transcribe(makeWav(tone(0.1)));
  assert.equal(result.text, 'warmed up');
  assert.equal(loads, 1);
  const status = await service.status();
  assert.equal(status.ready, true);
  assert.equal(status.loading, false);
});
