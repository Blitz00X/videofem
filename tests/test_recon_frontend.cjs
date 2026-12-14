// Tests for the A5 browser modules: site/recon/frame-extractor.js,
// site/recon/chunk-upload.js and site/recon/recon-upload-ui.js.
//
// DOM-free: the extractor is driven through injected `hooks` built from
// synthetic pixel buffers, and the uploader through a fake fetch server.
// Run with: node tests/test_recon_frontend.cjs
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');

const RECON_DIR = path.resolve(__dirname, '../site/recon');

/**
 * Dynamically import an ESM .js file. Falls back to a data: URL if Node runs
 * without "type": "module" in package.json (resolving local relative imports).
 */
async function importEsm(filePath, cache = new Map()) {
  const abs = path.resolve(filePath);
  if (cache.has(abs)) return cache.get(abs);
  try {
    const mod = await import(pathToFileURL(abs).href);
    cache.set(abs, mod);
    return mod;
  } catch (err) {
    if (!(err instanceof SyntaxError)) throw err;
    const src = await inlineRelativeImports(abs, cache);
    const dataUrl = `data:text/javascript;base64,${Buffer.from(src, 'utf8').toString('base64')}`;
    const mod = await import(dataUrl);
    cache.set(abs, mod);
    return mod;
  }
}

async function inlineRelativeImports(filePath, cache) {
  const dir = path.dirname(filePath);
  const code = fs.readFileSync(filePath, 'utf8');
  const importRe = /(from\s+['"])(\.\.?\/[^'"]+)(['"])/g;
  let result = '';
  let lastIndex = 0;
  for (const match of code.matchAll(importRe)) {
    const [full, prefix, rel, suffix] = match;
    result += code.slice(lastIndex, match.index);
    const target = path.resolve(dir, rel);
    const nested = await inlineRelativeImports(target, cache);
    const nestedUrl = `data:text/javascript;base64,${Buffer.from(nested, 'utf8').toString('base64')}`;
    result += `${prefix}${nestedUrl}${suffix}`;
    lastIndex = match.index + full.length;
  }
  result += code.slice(lastIndex);
  return result;
}

function approxEqual(actual, expected, tol, msg) {
  assert.ok(
    Number.isFinite(actual) && Math.abs(actual - expected) <= tol,
    `${msg || 'approxEqual'}: expected ${expected} ± ${tol}, got ${actual}`
  );
}

/* -------------------------------------------------------------------------- */
/* synthetic imagery                                                          */
/* -------------------------------------------------------------------------- */

function lcg(seed) {
  let state = seed >>> 0 || 1;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

const FRAME_W = 320;
const FRAME_H = 240;

/**
 * Build an RGBA frame.
 *  kind: 'flat' | 'checker' | 'block' | 'scene'
 *  shift: horizontal/vertical integer translation in source pixels
 */
function makeFrame(kind, { shift = 0, seed = 7, highFreq = 90 } = {}) {
  const data = new Uint8ClampedArray(FRAME_W * FRAME_H * 4);
  const rand = lcg(seed);
  const blobs = [];
  for (let i = 0; i < 6; i += 1) {
    blobs.push({ x: Math.floor(rand() * FRAME_W), y: Math.floor(rand() * FRAME_H), r: 20 + rand() * 40, v: 40 + rand() * 180 });
  }
  for (let y = 0; y < FRAME_H; y += 1) {
    for (let x = 0; x < FRAME_W; x += 1) {
      const sx = x - shift;
      const sy = y - shift;
      let value = 0;
      if (kind === 'flat') {
        value = 128;
      } else {
        value = 60 + (sx / FRAME_W) * 60 + (sy / FRAME_H) * 40;
        for (const blob of blobs) {
          const dx = sx - blob.x;
          const dy = sy - blob.y;
          if (dx * dx + dy * dy < blob.r * blob.r) value += blob.v * 0.3;
        }
        if (kind === 'checker') {
          value += (Math.floor(sx / 4) + Math.floor(sy / 4)) % 2 === 0 ? highFreq : -highFreq;
        }
        if (kind === 'block') {
          value += (Math.floor(sx / 4) + Math.floor(sy / 4)) % 2 === 0 ? highFreq : -highFreq;
          // A large structure that did not exist before: same position, new
          // content, so this must read as "turning on the spot", not "moved".
          if (sx < FRAME_W * 0.4 && sy > FRAME_H * 0.6) value = 15;
        }
        value = Math.max(0, Math.min(255, value));
      }
      const p = (y * FRAME_W + x) * 4;
      data[p] = value;
      data[p + 1] = value;
      data[p + 2] = value;
      data[p + 3] = 255;
    }
  }
  return { data, width: FRAME_W, height: FRAME_H };
}

/** Box-filter RGBA downscale, standing in for canvas drawImage scaling. */
function scaleFrame(frame, dstWidth, dstHeight) {
  const w = Math.max(1, Math.round(dstWidth));
  const h = Math.max(1, Math.round(dstHeight));
  const out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y += 1) {
    const y0 = Math.floor((y * frame.height) / h);
    const y1 = Math.max(y0 + 1, Math.floor(((y + 1) * frame.height) / h));
    for (let x = 0; x < w; x += 1) {
      const x0 = Math.floor((x * frame.width) / w);
      const x1 = Math.max(x0 + 1, Math.floor(((x + 1) * frame.width) / w));
      let r = 0;
      let g = 0;
      let b = 0;
      let a = 0;
      let n = 0;
      for (let sy = y0; sy < y1; sy += 1) {
        for (let sx = x0; sx < x1; sx += 1) {
          const p = (sy * frame.width + sx) * 4;
          r += frame.data[p];
          g += frame.data[p + 1];
          b += frame.data[p + 2];
          a += frame.data[p + 3];
          n += 1;
        }
      }
      const q = (y * w + x) * 4;
      out[q] = r / n;
      out[q + 1] = g / n;
      out[q + 2] = b / n;
      out[q + 3] = a / n;
    }
  }
  return { data: out, width: w, height: h };
}

/** A fake session producing the given frame specs on seek(t). */
function makeHooks(specs, { duration = specs.length / 2, encodeSize = 4000 } = {}) {
  const stats = { seeks: [], encodes: 0, closed: false, pending: [], maxPending: 0 };
  let current = null;
  return {
    stats,
    async openVideo(file) {
      assert.ok(file, 'openVideo must receive the file');
      return {
        duration,
        width: FRAME_W,
        height: FRAME_H,
        async seek(t) {
          const index = Math.round(t * 2 - 0.5);
          stats.seeks.push(t);
          current = specs[Math.max(0, Math.min(specs.length - 1, index))] ?? specs[0];
        },
        grabNative() {
          return current;
        },
        grabScaled(w, h) {
          return scaleFrame(current, w, h);
        },
        async encodeJpeg(quality) {
          stats.encodes += 1;
          stats.pending.push(1);
          stats.maxPending = Math.max(stats.maxPending, current ? stats.pending.length : 0);
          assert.ok(quality > 0 && quality <= 1, 'JPEG quality must be in (0, 1]');
          return new Blob([new Uint8Array(encodeSize)], { type: 'image/jpeg' });
        },
        close() {
          stats.closed = true;
        },
      };
    },
  };
}

async function collect(iterable) {
  const items = [];
  for await (const item of iterable) items.push(item);
  return items;
}

/* -------------------------------------------------------------------------- */
/* fake HTTP server                                                           */
/* -------------------------------------------------------------------------- */

function jsonResponse(body, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async text() {
      return JSON.stringify(body);
    },
  };
}

function makeServer(options = {}) {
  const jobs = new Map();
  const calls = [];
  let jobCounter = 0;
  const state = {
    jobs,
    calls,
    concurrency: 0,
    maxConcurrency: 0,
    delayMs: options.delayMs ?? 1,
    failNext: options.failNext ?? 0,
    failStatus: options.failStatus ?? 500,
    failFrames: options.failFrames ?? new Set(),
    rejectStatus: options.rejectStatus ?? 0,
  };
  async function fetchImpl(url, init = {}) {
    calls.push({ url, method: init.method ?? 'GET' });
    state.concurrency += 1;
    state.maxConcurrency = Math.max(state.maxConcurrency, state.concurrency);
    try {
      if (state.delayMs > 0) await new Promise((resolve) => setTimeout(resolve, state.delayMs));
      const method = init.method ?? 'GET';

      if (method === 'POST' && url.endsWith('/api/recon/jobs')) {
        jobCounter += 1;
        const jobId = jobCounter.toString(16).padStart(16, '0');
        jobs.set(jobId, { frames: new Map(), finalized: false, meta: null });
        return jsonResponse({ job_id: jobId });
      }
      const frameMatch = url.match(/\/api\/recon\/jobs\/([0-9a-f]{16})\/frames\/([^/]+)$/);
      if (method === 'PUT' && frameMatch) {
        const job = jobs.get(frameMatch[1]);
        if (!job) return jsonResponse({ error: 'job_not_found' }, 404);
        if (state.rejectStatus) return jsonResponse({ error: 'frame_too_large' }, state.rejectStatus);
        if (state.failNext > 0) {
          state.failNext -= 1;
          return jsonResponse({ error: 'transient' }, state.failStatus);
        }
        if (state.failFrames.has(frameMatch[2])) {
          return jsonResponse({ error: 'transient' }, state.failStatus);
        }
        const bytes = init.body?.size ?? 0;
        job.frames.set(decodeURIComponent(frameMatch[2]), bytes);
        return jsonResponse({ name: decodeURIComponent(frameMatch[2]), bytes });
      }
      const metaMatch = url.match(/\/api\/recon\/jobs\/([0-9a-f]{16})\/meta$/);
      if (method === 'POST' && metaMatch) {
        const job = jobs.get(metaMatch[1]);
        if (!job) return jsonResponse({ error: 'job_not_found' }, 404);
        job.meta = JSON.parse(init.body ?? '{}');
        return jsonResponse({ job_id: metaMatch[1], meta_keys: Object.keys(job.meta) });
      }
      const finalizeMatch = url.match(/\/api\/recon\/jobs\/([0-9a-f]{16})\/finalize$/);
      if (method === 'POST' && finalizeMatch) {
        const job = jobs.get(finalizeMatch[1]);
        if (!job) return jsonResponse({ error: 'job_not_found' }, 404);
        job.finalized = true;
        const names = [...job.frames.keys()].sort();
        return jsonResponse({
          job_id: finalizeMatch[1],
          frame_count: names.length,
          bytes_total: [...job.frames.values()].reduce((a, b) => a + b, 0),
        });
      }
      const statusMatch = url.match(/\/api\/recon\/jobs\/([0-9a-f]{16})$/);
      if (method === 'GET' && statusMatch) {
        const job = jobs.get(statusMatch[1]);
        if (!job) return jsonResponse({ error: 'job_not_found' }, 404);
        return jsonResponse({
          job_id: statusMatch[1],
          finalized: job.finalized,
          frame_count: job.frames.size,
          frames: [...job.frames.entries()].map(([name, bytes]) => ({ name, bytes })),
        });
      }
      return jsonResponse({ error: 'not_found', url }, 404);
    } finally {
      state.concurrency -= 1;
    }
  }
  state.fetchImpl = fetchImpl;
  return state;
}

function fakeStorage() {
  const map = new Map();
  return {
    getItem: (key) => (map.has(key) ? map.get(key) : null),
    setItem: (key, value) => map.set(key, String(value)),
    removeItem: (key) => map.delete(key),
    _map: map,
  };
}

function jpegBlob(size = 1024) {
  return new Blob([new Uint8Array(size)], { type: 'image/jpeg' });
}

/* -------------------------------------------------------------------------- */
/* tests                                                                      */
/* -------------------------------------------------------------------------- */

async function run() {
  const fx = await importEsm(path.join(RECON_DIR, 'frame-extractor.js'));
  const up = await importEsm(path.join(RECON_DIR, 'chunk-upload.js'));
  const ui = await importEsm(path.join(RECON_DIR, 'recon-upload-ui.js'));

  // -------------------------------------------------------------------------
  // 1. frame-extractor.js - pixel helpers
  // -------------------------------------------------------------------------
  assert.deepEqual(
    Array.from(fx.rgbaToGray(new Uint8Array([0, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255]), 5, 1)),
    [0, 76, 149, 28, 255],
    'rgbaToGray must use Rec.601 integer weights'
  );

  const down = fx.downscaleGray(new Uint8Array([0, 0, 255, 255]), 2, 2, 1, 1);
  assert.equal(down.width, 1);
  assert.equal(down.height, 1);
  assert.equal(down.data[0], 128, '2x2 box filter of {0,0,255,255} is 128');

  const unchanged = fx.downscaleGray(new Uint8Array([1, 2, 3, 4]), 2, 2, 2, 2);
  assert.deepEqual(Array.from(unchanged.data), [1, 2, 3, 4], 'no upscale must copy');

  const flat = new Uint8Array(64 * 48).fill(120);
  assert.equal(fx.laplacianVariance(flat, 64, 48), 0, 'a flat image has zero Laplacian variance');

  const checker = new Uint8Array(64 * 48);
  const soft = new Uint8Array(64 * 48);
  for (let y = 0; y < 48; y += 1) {
    for (let x = 0; x < 64; x += 1) {
      const on = (Math.floor(x / 2) + Math.floor(y / 2)) % 2 === 0;
      checker[y * 64 + x] = on ? 230 : 25;
      soft[y * 64 + x] = on ? 132 : 124;
    }
  }
  const sharpScore = fx.laplacianVariance(checker, 64, 48);
  const softScore = fx.laplacianVariance(soft, 64, 48);
  assert.ok(sharpScore > softScore * 10, `sharp ${sharpScore} must dwarf soft ${softScore}`);
  assert.ok(softScore > 0, 'a low-contrast pattern still has some variance');

  assert.equal(fx.meanAbsoluteDifference(new Uint8Array([0, 10]), new Uint8Array([0, 10])), 0);
  assert.equal(fx.meanAbsoluteDifference(new Uint8Array([0, 0]), new Uint8Array([255, 255])), 255);

  assert.equal(fx.median([3, 1, 2]), 2);
  assert.equal(fx.median([4, 1, 3, 2]), 2.5);
  assert.equal(fx.median([]), 0);

  // -------------------------------------------------------------------------
  // 2. sampling plan
  // -------------------------------------------------------------------------
  assert.deepEqual(fx.planSampleTimes(2, 2), [0.25, 0.75, 1.25, 1.75]);
  assert.deepEqual(fx.planSampleTimes(0, 2), []);
  assert.deepEqual(fx.planSampleTimes(10, 0), []);
  assert.deepEqual(fx.planSampleTimes(4, 1), [0.5, 1.5, 2.5, 3.5]);
  const windowed = fx.planSampleTimes(10, 2, { startSec: 1, endSec: 3 });
  assert.deepEqual(windowed, [1.25, 1.75, 2.25, 2.75], 'startSec/endSec must bound the samples');
  const long = fx.planSampleTimes(132, 2);
  assert.equal(long.length, 264, '3 minutes at 2 fps is 264 candidates');
  assert.ok(long.every((t) => t > 0 && t < 132), 'all samples must be inside the clip');

  // -------------------------------------------------------------------------
  // 3. shift estimation
  // -------------------------------------------------------------------------
  const base = new Uint8Array(80 * 60);
  const rand = lcg(99);
  for (let y = 0; y < 60; y += 1) {
    for (let x = 0; x < 80; x += 1) {
      base[y * 80 + x] = Math.floor(rand() * 200 + 20);
    }
  }
  const shifted = new Uint8Array(80 * 60);
  for (let y = 0; y < 60; y += 1) {
    for (let x = 0; x < 80; x += 1) {
      const sx = x - 3;
      const sy = y + 2;
      shifted[y * 80 + x] =
        sx >= 0 && sx < 80 && sy >= 0 && sy < 60 ? base[sy * 80 + sx] : 0;
    }
  }
  const shift = fx.estimateShift(base, shifted, 80, 60, 6, 1);
  assert.equal(shift.dx, 3, `shift dx should be 3, got ${shift.dx}`);
  assert.equal(shift.dy, -2, `shift dy should be -2, got ${shift.dy}`);
  approxEqual(shift.shiftPx, Math.hypot(3, 2), 1e-9, 'shiftPx magnitude');
  assert.ok(shift.meanAbsDiff < 1, 'a pure translation should match almost exactly');

  // -------------------------------------------------------------------------
  // 4. window selection and duplicate rules
  // -------------------------------------------------------------------------
  const picked = fx.selectInWindow([
    { index: 0, t: 0.25, sharpness: 3 },
    { index: 1, t: 0.75, sharpness: 120 },
    { index: 2, t: 1.25, sharpness: 40 },
  ]);
  assert.equal(picked.winner, 1, 'the sharpest candidate wins the window');
  assert.deepEqual(
    picked.decisions.map((d) => [d.index, d.kept, d.reason]),
    [
      [0, false, 'blurry'],
      [1, true, 'best_in_window'],
      [2, false, 'lower_sharpness'],
    ],
    'window decisions must name why each candidate was dropped'
  );
  const allBlurry = fx.selectInWindow([{ index: 0, sharpness: 1 }, { index: 1, sharpness: 2 }]);
  assert.ok(allBlurry.decisions.every((d) => !d.kept), 'below the absolute floor nothing is kept');
  assert.equal(fx.selectInWindow([]).winner, -1);

  const grayA = { data: base, width: 80, height: 60 };
  const grayShifted = { data: shifted, width: 80, height: 60 };
  assert.equal(fx.classifyDuplicate(null, grayA, {}).duplicate, false, 'the first frame is never a duplicate');
  assert.equal(fx.classifyDuplicate(grayA, grayA, {}).duplicate, true, 'an identical frame is a duplicate');
  assert.equal(
    fx.classifyDuplicate(grayA, grayShifted, { dupShiftPx: 1.2 }).duplicate,
    false,
    'a translated frame is new information'
  );
  // Same position, new content: a large bright area appears on the left.
  const turned = new Uint8Array(base);
  for (let y = 0; y < 60; y += 1) {
    for (let x = 0; x < 32; x += 1) turned[y * 80 + x] = 240;
  }
  const rotation = fx.classifyDuplicate(grayA, { data: turned, width: 80, height: 60 }, { dupShiftPx: 1.2, rotationDiff: 12 });
  assert.equal(rotation.duplicate, false, 'turning on the spot must not be dropped');
  assert.equal(rotation.rotation, true, 'turning on the spot is flagged as rotation');

  assert.equal(fx.frameName(1), '000001.jpg');
  assert.equal(fx.frameName(123456), '123456.jpg');

  // -------------------------------------------------------------------------
  // 5. extractFrames end to end over synthetic frames
  // -------------------------------------------------------------------------
  const specs = [
    { kind: 'flat' },
    { kind: 'checker' },
    { kind: 'checker' },
    { kind: 'checker', shift: 14 },
    // same camera position as the previous kept frame, new content in view
    { kind: 'block', shift: 14 },
  ].map((spec) => makeFrame(spec.kind, { shift: spec.shift ?? 0 }));
  const hooks = makeHooks(specs);
  const samples = [];
  const frames = await collect(
    fx.extractFrames({ name: 'sentetik.mp4' }, {
      hooks,
      sampleFps: 2,
      windowSec: 0.5,
      grayWidth: 160,
      dupWidth: 80,
      minSharpness: 5,
      dupShiftPx: 1.2,
      onSample: (sample) => samples.push(sample),
    })
  );
  assert.deepEqual(
    frames.map((frame) => frame.name),
    ['000001.jpg', '000002.jpg', '000003.jpg'],
    'kept frames must be numbered sequentially'
  );
  assert.equal(frames[0].kept, true);
  assert.equal(frames[0].reason, 'best_in_window');
  assert.ok(frames[0].blob instanceof Blob, 'kept frames must carry the JPEG blob');
  assert.equal(frames[0].src, 'browser');
  assert.equal(frames[0].width, FRAME_W);
  assert.equal(frames[1].reason, 'best_in_window');
  assert.equal(frames[2].reason, 'rotation', 'same position, new content = turning on the spot');

  const reasons = samples.map((sample) => sample.reason);
  assert.deepEqual(
    reasons,
    ['blurry', 'best_in_window', 'near_duplicate', 'best_in_window', 'rotation'],
    `unexpected per-sample reasons: ${JSON.stringify(reasons)}`
  );
  assert.equal(samples[0].kept, false);
  assert.equal(samples[0].name, null, 'dropped samples have no file name');
  assert.ok(hooks.stats.closed, 'the video element must be released');
  assert.equal(hooks.stats.encodes, 5, 'every candidate is encoded once');

  // Streaming: frames are yielded while extraction is still running, and no
  // more than the current window of candidates is held in memory.
  const streamHooks = makeHooks(specs);
  const baseOpen = streamHooks.openVideo;
  let created = 0;
  streamHooks.openVideo = async (file) => {
    const session = await baseOpen(file);
    const encode = session.encodeJpeg.bind(session);
    session.encodeJpeg = async (quality) => {
      created += 1;
      return encode(quality);
    };
    return session;
  };
  let yielded = 0;
  let dropped = 0;
  let maxOutstanding = 0;
  let firstYieldSeeks = null;
  const streamIter = fx.extractFrames({ name: 'akis.mp4' }, {
    hooks: streamHooks,
    sampleFps: 2,
    windowSec: 0.5,
    grayWidth: 160,
    dupWidth: 80,
    onSample: (sample) => {
      if (!sample.kept) dropped += 1;
    },
    onProgress: () => {
      maxOutstanding = Math.max(maxOutstanding, created - dropped - yielded);
    },
  });
  for await (const frame of streamIter) {
    void frame;
    if (firstYieldSeeks === null) firstYieldSeeks = streamHooks.stats.seeks.length;
    yielded += 1;
  }
  assert.equal(yielded, 3);
  assert.ok(
    firstYieldSeeks !== null && firstYieldSeeks < specs.length,
    'kept frames must be yielded before the whole clip has been sampled'
  );
  assert.ok(
    maxOutstanding <= 1,
    `at most one window of candidates may be buffered in memory, peaked at ${maxOutstanding}`
  );

  // summary callback
  let summary = null;
  await collect(
    fx.extractFrames({ name: 'ozet.mp4' }, { hooks: makeHooks(specs), sampleFps: 2, windowSec: 0.5, grayWidth: 160, dupWidth: 80, onComplete: (s) => { summary = s; } })
  );
  assert.ok(summary, 'onComplete must fire');
  assert.equal(summary.planned, 5);
  assert.equal(summary.sampled, 5);
  assert.equal(summary.kept, 3);
  assert.equal(summary.dropped, 2);
  assert.equal(summary.width, FRAME_W);
  assert.equal(summary.height, FRAME_H);
  assert.equal(summary.reasons.near_duplicate, 1);
  assert.equal(summary.reasons.blurry, 1);
  assert.ok(summary.bytes > 0, 'summary must report the produced JPEG bytes');
  assert.ok(Number.isFinite(summary.elapsedMs) && summary.elapsedMs >= 0);

  // maxFrames stops early instead of exhausting the phone
  const capped = [];
  let cappedSummary = null;
  const manySpecs = Array.from({ length: 8 }, (_, i) => makeFrame('checker', { shift: i * 9 }));
  await collect(
    fx.extractFrames({ name: 'cok.mp4' }, {
      hooks: makeHooks(manySpecs),
      sampleFps: 2,
      windowSec: 0.5,
      grayWidth: 160,
      dupWidth: 80,
      maxFrames: 2,
      onComplete: (s) => { cappedSummary = s; },
    })
  ).then((items) => capped.push(...items));
  assert.equal(capped.length, 2, 'maxFrames must cap the kept count');
  assert.equal(cappedSummary.stoppedEarly, true);
  assert.equal(cappedSummary.sampled, 2, 'sampling stops as soon as maxFrames is reached');

  // abort leaves nothing dangling
  const controller = new AbortController();
  let abortSummary = null;
  const abortIter = fx.extractFrames({ name: 'iptal.mp4' }, {
    hooks: makeHooks(specs),
    sampleFps: 2,
    windowSec: 0.5,
    signal: controller.signal,
    onComplete: (s) => { abortSummary = s; },
  });
  await abortIter.next();
  controller.abort();
  await assert.rejects(async () => {
    for await (const frame of abortIter) void frame;
  }, /aborted/);
  assert.ok(abortSummary, 'onComplete must still report the partial run');

  // extractFramesToSink hands each frame to the sink immediately
  const sunk = [];
  const sinkSummary = await fx.extractFramesToSink(
    { name: 'sink.mp4' },
    async (frame) => {
      sunk.push(frame.name);
    },
    { hooks: makeHooks(specs), sampleFps: 2, windowSec: 0.5, grayWidth: 160, dupWidth: 80 }
  );
  assert.deepEqual(sunk, ['000001.jpg', '000002.jpg', '000003.jpg']);
  assert.equal(sinkSummary.kept, 3);

  const uploadMeta = fx.buildUploadMeta(summary, { name: 'trafo.mp4', size: 123, type: 'video/mp4', fps: 30 });
  assert.equal(uploadMeta.source, 'frames');
  assert.equal(uploadMeta.fps, 2, 'fps is the sampling rate, like recon/frames.py writes it');
  assert.equal(uploadMeta.native_fps, 30, 'the clip rate lives in native_fps');
  assert.equal(uploadMeta.sample_fps, 2);
  assert.equal(uploadMeta.video.width, FRAME_W);
  assert.equal(uploadMeta.extraction.kept, 3);
  assert.equal(uploadMeta.webxr, false);
  assert.equal(uploadMeta.gps, null);

  // -------------------------------------------------------------------------
  // 6. chunk-upload.js - pure helpers
  // -------------------------------------------------------------------------
  assert.equal(up.isValidFrameName('000001.jpg'), true);
  assert.equal(up.isValidFrameName('1.jpg'), false);
  assert.equal(up.isValidFrameName('000001.png'), false);
  assert.equal(up.isValidFrameName('../000001.jpg'), false);
  assert.equal(up.isValidFrameName(null), false);

  assert.deepEqual(up.serverFrameNames({ frames: [{ name: '000001.jpg' }, '000002.jpg', { name: 'bad' }] }), [
    '000001.jpg',
    '000002.jpg',
  ]);
  assert.deepEqual(up.serverFrameNames({ names: ['000003.jpg'] }), ['000003.jpg']);
  assert.deepEqual(up.serverFrameNames(null), []);

  assert.deepEqual(
    up.missingFrames({ frames: [{ name: '000001.jpg' }, { name: '000003.jpg' }] }, [
      '000001.jpg',
      '000002.jpg',
      '000003.jpg',
    ]),
    ['000002.jpg'],
    'only genuinely missing frames are re-sent'
  );
  assert.deepEqual(up.missingFrames(['000001.jpg'], ['000001.jpg', '000002.jpg']), ['000002.jpg']);

  assert.equal(up.backoffDelay(0, { baseDelayMs: 500, jitter: 0, random: () => 0.5 }), 500);
  assert.equal(up.backoffDelay(1, { baseDelayMs: 500, jitter: 0, random: () => 0.5 }), 1000);
  assert.equal(up.backoffDelay(3, { baseDelayMs: 500, jitter: 0, random: () => 0.5 }), 4000);
  assert.equal(up.backoffDelay(99, { baseDelayMs: 500, maxDelayMs: 30000, jitter: 0, random: () => 0.5 }), 30000);
  const jittered = [0, 1].map((attempt) =>
    up.backoffDelay(attempt, { baseDelayMs: 1000, jitter: 0.25, random: () => 0 })
  );
  assert.deepEqual(jittered, [750, 1500], 'jitter must stay inside the configured band');
  assert.equal(up.backoffDelay(0, { baseDelayMs: 1000, jitter: 0.25, random: () => 1 }), 1250);

  let inFlight = 0;
  let peak = 0;
  const order = [];
  const results = await up.runWithConcurrency([1, 2, 3, 4, 5, 6], 3, async (item) => {
    inFlight += 1;
    peak = Math.max(peak, inFlight);
    await new Promise((resolve) => setTimeout(resolve, 5));
    inFlight -= 1;
    order.push(item);
    if (item === 4) throw new Error('boom');
    return item * 10;
  });
  assert.equal(peak, 3, 'runWithConcurrency must respect the limit');
  assert.deepEqual(results.map((r) => r.ok), [true, true, true, false, true, true]);
  assert.deepEqual(results.map((r) => r.value), [10, 20, 30, null, 50, 60]);
  assert.equal(results[3].error.message, 'boom');
  assert.deepEqual(await up.runWithConcurrency([], 3, async () => 1), []);

  let queuePeak = 0;
  let queueActive = 0;
  const queue = up.createUploadQueue({
    concurrency: 2,
    worker: async (item) => {
      queueActive += 1;
      queuePeak = Math.max(queuePeak, queueActive);
      await new Promise((resolve) => setTimeout(resolve, 3));
      queueActive -= 1;
      if (item === 'bad') throw new Error('nope');
      return item;
    },
  });
  queue.push('a').catch(() => {});
  queue.push('b');
  queue.push('bad').catch(() => {});
  const last = queue.push('d');
  await queue.drain();
  assert.equal(await last, 'd');
  assert.ok(queuePeak <= 2, `queue concurrency must stay at 2, peaked at ${queuePeak}`);
  assert.equal(queue.failures, 1);

  assert.equal(up.totalBytes([{ bytes: 10 }, { blob: { size: 5 } }, 7, { size: 3 }]), 25);
  assert.equal(up.videoFingerprint({ name: 'klip bir.mp4', size: 10, lastModified: 20 }), 'klip_bir.mp4|10|20');

  // -------------------------------------------------------------------------
  // 7. chunk-upload.js - uploader against a fake server
  // -------------------------------------------------------------------------
  const server = makeServer();
  const sleeps = [];
  const uploader = up.createChunkUploader({
    apiBase: 'http://test.local',
    fetchImpl: server.fetchImpl,
    concurrency: 3,
    retries: 3,
    baseDelayMs: 10,
    random: () => 0.5,
    jitter: 0,
    sleep: async (ms) => {
      sleeps.push(ms);
    },
    storage: fakeStorage(),
  });
  const jobId = await uploader.startJob({ video: { name: 'trafo.mp4' } });
  assert.match(jobId, /^[0-9a-f]{16}$/);
  assert.equal(uploader.jobId, jobId);

  const batch = Array.from({ length: 8 }, (_, i) => ({
    name: `${String(i + 1).padStart(6, '0')}.jpg`,
    blob: jpegBlob(1000 + i),
  }));
  const firstPass = await uploader.uploadFrames(batch);
  assert.equal(firstPass.uploaded, 8);
  assert.equal(firstPass.remaining.length, 0);
  assert.ok(server.maxConcurrency <= 3, `uploader concurrency must stay at 3, peaked at ${server.maxConcurrency}`);
  assert.equal(server.jobs.get(jobId).frames.size, 8);

  const secondPass = await uploader.uploadFrames(batch);
  assert.equal(secondPass.uploaded, 0, 'a resume must not re-send frames the server already has');
  assert.equal(secondPass.requested, 0);
  assert.equal(uploader.stats.skipped, 8);

  const finalized = await uploader.finalize();
  assert.equal(finalized.frame_count, 8);
  assert.equal(server.jobs.get(jobId).finalized, true);

  // retry on a transient 500, then succeed
  const flaky = makeServer({ failNext: 2, failStatus: 500 });
  const retrySleeps = [];
  const retryUploader = up.createChunkUploader({
    apiBase: 'http://test.local',
    fetchImpl: flaky.fetchImpl,
    retries: 3,
    baseDelayMs: 100,
    jitter: 0,
    random: () => 0.5,
    sleep: async (ms) => {
      retrySleeps.push(ms);
    },
    storage: fakeStorage(),
  });
  const retryJob = await retryUploader.startJob({});
  const retried = await retryUploader.uploadFrames([{ name: '000001.jpg', blob: jpegBlob(500) }]);
  assert.equal(retried.uploaded, 1, 'a transient 500 must be retried, not lost');
  assert.deepEqual(retrySleeps, [100, 200], 'backoff must double between attempts');

  // a 413 is not retryable
  const rejecting = makeServer({ rejectStatus: 413 });
  const rejectCalls = [];
  const rejectUploader = up.createChunkUploader({
    apiBase: 'http://test.local',
    fetchImpl: (url, init) => {
      rejectCalls.push(url);
      return rejecting.fetchImpl(url, init);
    },
    retries: 5,
    baseDelayMs: 1,
    sleep: async () => {},
    storage: fakeStorage(),
  });
  const rejectJob = await rejectUploader.startJob({});
  assert.ok(rejectJob);
  const rejected = await rejectUploader.uploadFrames([{ name: '000002.jpg', blob: jpegBlob(900) }]);
  assert.equal(rejected.uploaded, 0);
  assert.equal(rejected.remaining.length, 1);
  const putCalls = rejectCalls.filter((url) => url.includes('/frames/'));
  assert.equal(putCalls.length, 1, '413 must not be retried');

  // startOrResume reuses the job for the same file, and starts a new one after finalize
  const resumeServer = makeServer();
  const storage = fakeStorage();
  const file = { name: 'cephe.mp4', size: 42, lastModified: 7 };
  const first = up.createChunkUploader({
    apiBase: 'http://test.local',
    fetchImpl: resumeServer.fetchImpl,
    storage,
    sleep: async () => {},
  });
  const started = await first.startOrResume(file, { video: { name: file.name } });
  assert.equal(started.resumed, false);
  await first.uploadFrames([{ name: '000001.jpg', blob: jpegBlob(100) }]);

  const second = up.createChunkUploader({
    apiBase: 'http://test.local',
    fetchImpl: resumeServer.fetchImpl,
    storage,
    sleep: async () => {},
  });
  const resumed = await second.startOrResume(file, { video: { name: file.name } });
  assert.equal(resumed.resumed, true, 'the same file must resume its unfinished job');
  assert.equal(resumed.jobId, started.jobId);
  const resumedPass = await second.uploadFrames([
    { name: '000001.jpg', blob: jpegBlob(100) },
    { name: '000002.jpg', blob: jpegBlob(100) },
  ]);
  assert.equal(resumedPass.requested, 1, 'only the missing frame is uploaded after a resume');

  await second.finalize();
  const third = up.createChunkUploader({
    apiBase: 'http://test.local',
    fetchImpl: resumeServer.fetchImpl,
    storage,
    sleep: async () => {},
  });
  const fresh = await third.startOrResume(file, {});
  assert.equal(fresh.resumed, false, 'a finalised job is never resumed');
  assert.notEqual(fresh.jobId, started.jobId);

  // -------------------------------------------------------------------------
  // 8. recon-upload-ui.js - formatting helpers
  // -------------------------------------------------------------------------
  assert.equal(ui.formatBytes(512), '512 B');
  assert.equal(ui.formatBytes(1500), '1.5 kB');
  assert.equal(ui.formatBytes(198000000), '198.0 MB');
  assert.equal(ui.formatBytes(1100000000), '1.1 GB');
  assert.equal(ui.formatBytes(-1), '—');
  assert.equal(ui.formatDuration(132), '2 dk 12 sn');
  assert.equal(ui.formatDuration(9), '9 sn');
  assert.equal(ui.formatDuration(0), '—');
  assert.equal(ui.progressFraction(3, 6), 0.5);
  assert.equal(ui.progressFraction(9, 6), 1);
  assert.equal(ui.progressFraction(1, 0), 0);
  assert.equal(ui.progressFraction('x', 3), 0);
  assert.equal(ui.estimateCandidates(132, 2), 264);
  assert.equal(ui.estimateCandidates(0, 2), 0);
  assert.equal(ui.estimateUploadBytes(200), 200000000);
  assert.equal(ui.estimateUploadBytes(0), 0);
  const saving = ui.describeSaving(1100000000, 198000000);
  assert.ok(saving && saving.ratio > 5.5 && saving.ratio < 5.6, 'saving ratio for 1.1 GB -> 198 MB');
  assert.match(saving.text, /1\.1 GB → 198\.0 MB/);
  assert.equal(ui.describeSaving(0, 10), null);
  assert.equal(ui.stageLabel('extracting'), 'Kareler çıkarılıyor…');
  assert.equal(ui.stageLabel('done'), 'Yüklendi. Sunucu işliyor; sonuç aşağıda görünecek (birkaç dakika).');
  assert.throws(() => ui.mountReconUpload(null), /container/);

  console.log('PASS: frame-extractor.js (Laplace/pencere/kopya/akis)');
  console.log('PASS: chunk-upload.js (eksik tespiti, eszamanlilik 3, ustel bekleme, devam)');
  console.log('PASS: recon-upload-ui.js (bicimlendirme, kazanc hesabi)');
}

run().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
