/**
 * frame-extractor.js - extract metric-useful frames from a video inside the
 * browser, so a 4K phone clip can be uploaded as a handful of JPEGs instead of
 * a ~1 GB file (recon/PLAN.md §3 and §5/A5).
 *
 * Pipeline
 * ---------
 * 1. Seek the `<video>` element to evenly spaced timestamps (default 2 frames
 *    per second of video).
 * 2. Draw the presented frame at full resolution into a canvas and encode it as
 *    JPEG (quality 0.92) straight away, then measure sharpness on a downscaled
 *    grayscale copy.
 * 3. Per selection window (default 1 s) keep the sharpest candidate and drop
 *    the rest: candidates below `blurFactor * median` are `blurry`, the others
 *    are `lower_sharpness`.
 * 4. Compare each window winner with the last kept frame using integer
 *    translation search on a 160 px grayscale copy. A winner that barely moved
 *    is a `near_duplicate` and is dropped, unless the content changed a lot at
 *    the same time (turning on the spot): that is a `rotation` and is kept,
 *    because it keeps the SfM chain connected (PLAN.md §2).
 *
 * Everything is streamed: only one selection window is buffered at a time and
 * kept frames are handed to the caller as soon as they are decided. Nothing
 * here holds the whole video or all frames in memory.
 *
 * The module is dependency-free and works in a browser and in Node.js. The
 * DOM-touching parts live in `createBrowserHooks()`; tests inject an equivalent
 * `hooks` object built from pre-decoded frames.
 */

export const DEFAULT_OPTIONS = Object.freeze({
  sampleFps: 2,
  windowSec: 1,
  grayWidth: 640,
  dupWidth: 160,
  dupShiftPx: 1.2,
  rotationDiff: 12,
  blurFactor: 0.6,
  minSharpness: 5,
  jpegQuality: 0.92,
  maxFrames: 400,
  // Uzun kenar sınırı: sunucu CPU'da SIFT yapıyor ve ön vekil 5 MB/istek sınırı var.
  // 1920 px'te 4K karesi ~0,5-1 MB; 0 = sınırsız (yerel GPU işleme için).
  maxSide: 1920,
});

export const FRAME_SOURCE = 'browser';

/**
 * Süreye uyarlanan örnekleme: hedef ~100 tutulan kare. Pencerede en keskin kare
 * tutulduğu için tutulan kare hızı = 1 / windowSec; pencerede 2 aday bakılır.
 * Kısa videoda (17 sn) saniyede 4 kare tutulur (~68), uzun videoda (3 dk) saniyede 1.
 * Gerekçe (2026-12-13): 17 sn'lik trafo klibi sabit 1 kare/sn ile 17 kare verdi,
 * 12'si kaydoldu, zemin düzlemi bulunamadı ve ölçek kurulamadı.
 */
export function adaptiveSampling(duration, target = 100) {
  const d = Number(duration);
  if (!(d > 0)) return { sampleFps: DEFAULT_OPTIONS.sampleFps, windowSec: DEFAULT_OPTIONS.windowSec };
  const keepRate = Math.min(4, Math.max(1, target / d));
  return { sampleFps: 2 * keepRate, windowSec: 1 / keepRate };
}

/* -------------------------------------------------------------------------- */
/* pixel helpers (pure)                                                       */
/* -------------------------------------------------------------------------- */

/**
 * Rec.601 luma with integer weights (77 + 150 + 29 = 256).
 * @param {Uint8ClampedArray|Uint8Array} rgba
 * @param {number} width
 * @param {number} height
 * @returns {Uint8Array}
 */
export function rgbaToGray(rgba, width, height) {
  const pixels = width * height;
  const gray = new Uint8Array(pixels);
  for (let i = 0, p = 0; i < pixels; i += 1, p += 4) {
    gray[i] = (rgba[p] * 77 + rgba[p + 1] * 150 + rgba[p + 2] * 29) >> 8;
  }
  return gray;
}

/**
 * Box-filter downscale of an 8-bit grayscale image.
 * @returns {{data: Uint8Array, width: number, height: number}}
 */
export function downscaleGray(gray, width, height, dstWidth, dstHeight) {
  const targetW = Math.max(1, Math.round(dstWidth));
  const targetH = Math.max(1, Math.round(dstHeight));
  if (targetW >= width && targetH >= height) {
    return { data: Uint8Array.from(gray), width, height };
  }
  const out = new Uint8Array(targetW * targetH);
  for (let y = 0; y < targetH; y += 1) {
    const y0 = Math.floor((y * height) / targetH);
    const y1 = Math.max(y0 + 1, Math.floor(((y + 1) * height) / targetH));
    for (let x = 0; x < targetW; x += 1) {
      const x0 = Math.floor((x * width) / targetW);
      const x1 = Math.max(x0 + 1, Math.floor(((x + 1) * width) / targetW));
      let sum = 0;
      let count = 0;
      for (let sy = y0; sy < y1; sy += 1) {
        const row = sy * width;
        for (let sx = x0; sx < x1; sx += 1) {
          sum += gray[row + sx];
          count += 1;
        }
      }
      out[y * targetW + x] = count > 0 ? Math.round(sum / count) : 0;
    }
  }
  return { data: out, width: targetW, height: targetH };
}

/**
 * Variance of the 4-neighbour Laplacian. Larger means more high-frequency
 * detail, so a blurred frame scores lower than a sharp one of the same scene.
 */
export function laplacianVariance(gray, width, height) {
  if (width < 3 || height < 3) return 0;
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let y = 1; y < height - 1; y += 1) {
    const row = y * width;
    const up = row - width;
    const down = row + width;
    for (let x = 1; x < width - 1; x += 1) {
      const lap =
        4 * gray[row + x] -
        gray[row + x - 1] -
        gray[row + x + 1] -
        gray[up + x] -
        gray[down + x];
      sum += lap;
      sumSq += lap * lap;
      count += 1;
    }
  }
  if (count === 0) return 0;
  const mean = sum / count;
  return Math.max(0, sumSq / count - mean * mean);
}

/** Mean absolute difference of two equally sized 8-bit buffers (0..255). */
export function meanAbsoluteDifference(a, b) {
  const length = Math.min(a.length, b.length);
  if (length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < length; i += 1) sum += Math.abs(a[i] - b[i]);
  return sum / length;
}

export function median(values) {
  const finite = values.filter((value) => Number.isFinite(value));
  if (finite.length === 0) return 0;
  const sorted = [...finite].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * Integer translation search (mean absolute difference) between two grayscale
 * frames of the same size.
 *
 * The result is expressed in pixels of the *given* (usually downscaled) image,
 * so callers must compare it against thresholds in the same unit.
 *
 * @returns {{dx: number, dy: number, shiftPx: number, meanAbsDiff: number}}
 */
export function estimateShift(prevGray, curGray, width, height, maxShift = 6, step = 2) {
  if (!prevGray || !curGray) {
    return { dx: 0, dy: 0, shiftPx: 0, meanAbsDiff: Number.POSITIVE_INFINITY };
  }
  const limit = Math.max(0, Math.floor(maxShift));
  let best = { dx: 0, dy: 0, cost: Number.POSITIVE_INFINITY };
  for (let dy = -limit; dy <= limit; dy += 1) {
    for (let dx = -limit; dx <= limit; dx += 1) {
      const x0 = Math.max(0, -dx);
      const x1 = Math.min(width, width - dx);
      const y0 = Math.max(0, -dy);
      const y1 = Math.min(height, height - dy);
      if (x1 - x0 < width / 2 || y1 - y0 < height / 2) continue;
      let sum = 0;
      let count = 0;
      for (let y = y0; y < y1; y += step) {
        const curRow = (y + dy) * width;
        const prevRow = y * width;
        for (let x = x0; x < x1; x += step) {
          sum += Math.abs(curGray[curRow + x + dx] - prevGray[prevRow + x]);
          count += 1;
        }
      }
      const cost = count > 0 ? sum / count : Number.POSITIVE_INFINITY;
      const tieBreak = Math.abs(dx) + Math.abs(dy);
      const bestTie = Math.abs(best.dx) + Math.abs(best.dy);
      if (cost < best.cost - 1e-9 || (Math.abs(cost - best.cost) <= 1e-9 && tieBreak < bestTie)) {
        best = { dx, dy, cost };
      }
    }
  }
  return {
    dx: best.dx,
    dy: best.dy,
    shiftPx: Math.hypot(best.dx, best.dy),
    meanAbsDiff: best.cost,
  };
}

/**
 * Sample timestamps for a clip, offset by half a sampling period so the first
 * sample is not the often-black first frame.
 *
 * @returns {number[]} ascending seconds, all strictly inside the clip
 */
export function planSampleTimes(duration, sampleFps, options = {}) {
  const durationSec = Number(duration);
  const fps = Number(sampleFps);
  if (!(durationSec > 0) || !(fps > 0)) return [];
  const startSec = Math.max(0, Number(options.startSec) || 0);
  const endSec = Number.isFinite(options.endSec) ? Math.min(durationSec, options.endSec) : durationSec;
  const times = [];
  const step = 1 / fps;
  for (let i = 0; ; i += 1) {
    const t = startSec + (i + 0.5) * step;
    if (t >= endSec - 1e-6) break;
    if (t > durationSec - 1e-6) break;
    times.push(Math.round(t * 1000) / 1000);
  }
  return times;
}

/* -------------------------------------------------------------------------- */
/* selection (pure)                                                           */
/* -------------------------------------------------------------------------- */

/**
 * Decide which candidate of one window survives.
 *
 * @param {Array<{index: number, t: number, sharpness: number}>} samples
 * @param {{blurFactor?: number, minSharpness?: number}} options
 * @returns {{winner: number, floor: number, decisions: Array<{index: number, kept: boolean, reason: string}>}}
 */
export function selectInWindow(samples, options = {}) {
  const blurFactor = options.blurFactor ?? DEFAULT_OPTIONS.blurFactor;
  const minSharpness = options.minSharpness ?? DEFAULT_OPTIONS.minSharpness;
  if (!Array.isArray(samples) || samples.length === 0) {
    return { winner: -1, floor: minSharpness, decisions: [] };
  }
  const mid = median(samples.map((sample) => sample.sharpness));
  const floor = Math.max(minSharpness, blurFactor * mid);
  let winner = 0;
  for (let i = 1; i < samples.length; i += 1) {
    if (samples[i].sharpness > samples[winner].sharpness) winner = i;
  }
  const decisions = samples.map((sample, i) => {
    if (sample.sharpness < minSharpness) {
      return { index: sample.index, kept: false, reason: 'blurry' };
    }
    if (i === winner) return { index: sample.index, kept: true, reason: 'best_in_window' };
    if (sample.sharpness < floor) {
      return { index: sample.index, kept: false, reason: 'blurry' };
    }
    return { index: sample.index, kept: false, reason: 'lower_sharpness' };
  });
  return { winner, floor, decisions };
}

/**
 * Compare a window winner with the last kept frame.
 *
 * * barely moved and nearly identical  -> `near_duplicate` (drop: no information)
 * * barely moved but content changed    -> `rotation` (keep: turning on the spot)
 * * moved                                -> `best_in_window` (keep)
 *
 * @param {{data: Uint8Array, width: number, height: number}|null} previous
 * @param {{data: Uint8Array, width: number, height: number}|null} current
 * @param {{dupShiftPx?: number, rotationDiff?: number, maxShiftPx?: number}} options
 */
export function classifyDuplicate(previous, current, options = {}) {
  const dupShiftPx = options.dupShiftPx ?? DEFAULT_OPTIONS.dupShiftPx;
  const rotationDiff = options.rotationDiff ?? DEFAULT_OPTIONS.rotationDiff;
  if (!previous || !current) {
    return { duplicate: false, rotation: false, shiftPx: 0, meanAbsDiff: 0, reason: 'first' };
  }
  const maxShiftPx = options.maxShiftPx ?? Math.max(2, Math.round(current.width * 0.04));
  const shift = estimateShift(
    previous.data,
    current.data,
    current.width,
    current.height,
    maxShiftPx
  );
  if (shift.shiftPx >= dupShiftPx) {
    return { duplicate: false, rotation: false, ...shift, reason: 'moved' };
  }
  if (shift.meanAbsDiff >= rotationDiff) {
    return { duplicate: false, rotation: true, ...shift, reason: 'rotation' };
  }
  return { duplicate: true, rotation: false, ...shift, reason: 'near_duplicate' };
}

/** Frame file name for a 1-based index: 1 -> "000001.jpg". */
export function frameName(index) {
  return `${String(index).padStart(6, '0')}.jpg`;
}

function round2(value) {
  return Math.round(value * 100) / 100;
}

function assertNotAborted(signal) {
  if (signal && signal.aborted) {
    const error = new Error('frame extraction aborted');
    error.name = 'AbortError';
    throw error;
  }
}

/* -------------------------------------------------------------------------- */
/* browser hooks                                                              */
/* -------------------------------------------------------------------------- */

/**
 * Real DOM implementation of the `hooks` interface.
 *
 * hooks.openVideo(file) resolves to a session:
 *   { duration, width, height, seek(t), grabNative(), grabScaled(w, h),
 *     encodeJpeg(quality), close() }
 *
 * `encodeJpeg` always encodes the frame written by the most recent
 * `grabNative()`; `grabScaled` uses a second canvas and never disturbs it.
 */
export function createBrowserHooks(env = {}) {
  const doc = env.document ?? (typeof document !== 'undefined' ? document : null);
  return {
    async openVideo(file) {
      if (!doc) throw new Error('createBrowserHooks needs a DOM document');
      if (!file) throw new Error('no video file given');
      const url = URL.createObjectURL(file);
      const video = doc.createElement('video');
      video.preload = 'auto';
      video.muted = true;
      video.playsInline = true;
      video.src = url;

      await new Promise((resolve, reject) => {
        const done = () => {
          video.removeEventListener('loadedmetadata', done);
          video.removeEventListener('error', fail);
          resolve();
        };
        const fail = () => {
          video.removeEventListener('loadedmetadata', done);
          video.removeEventListener('error', fail);
          reject(new Error('video could not be decoded by this browser'));
        };
        video.addEventListener('loadedmetadata', done, { once: true });
        video.addEventListener('error', fail, { once: true });
      });

      const nativeW = video.videoWidth;
      const nativeH = video.videoHeight;
      const maxSide = Number(env.maxSide ?? DEFAULT_OPTIONS.maxSide) || 0;
      const k = maxSide > 0 && Math.max(nativeW, nativeH) > maxSide ? maxSide / Math.max(nativeW, nativeH) : 1;
      const width = Math.round(nativeW * k);
      const height = Math.round(nativeH * k);
      if (!(width > 0 && height > 0)) {
        URL.revokeObjectURL(url);
        throw new Error('video reports no frame size');
      }

      const fullCanvas = doc.createElement('canvas');
      fullCanvas.width = width;
      fullCanvas.height = height;
      const fullCtx = fullCanvas.getContext('2d', { willReadFrequently: true });
      const smallCanvas = doc.createElement('canvas');
      const smallCtx = smallCanvas.getContext('2d', { willReadFrequently: true });

      return {
        duration: Number(video.duration) || 0,
        width,
        height,
        async seek(t) {
          const target = Math.min(Math.max(t, 0), Math.max(video.duration - 0.02, 0));
          await new Promise((resolve, reject) => {
            const done = () => {
              video.removeEventListener('seeked', done);
              video.removeEventListener('error', fail);
              resolve();
            };
            const fail = () => {
              video.removeEventListener('seeked', done);
              video.removeEventListener('error', fail);
              reject(new Error('seek failed'));
            };
            video.addEventListener('seeked', done, { once: true });
            video.addEventListener('error', fail, { once: true });
            video.currentTime = target;
          });
          // Guarantees the decoded frame is presented before we read pixels.
          // rVFC only fires when the page renders; a hidden tab or a detached
          // <video> may never call it, so race it with a short timeout. After
          // 'seeked' the frame is already decodable (readyState >= 2).
          if (typeof video.requestVideoFrameCallback === 'function') {
            await new Promise((resolve) => {
              const timer = setTimeout(resolve, 150);
              video.requestVideoFrameCallback(() => {
                clearTimeout(timer);
                resolve();
              });
            });
          }
        },
        grabNative() {
          fullCtx.drawImage(video, 0, 0, width, height);
          return fullCtx.getImageData(0, 0, width, height);
        },
        grabScaled(targetWidth, targetHeight) {
          smallCanvas.width = Math.max(1, Math.round(targetWidth));
          smallCanvas.height = Math.max(1, Math.round(targetHeight));
          smallCtx.drawImage(video, 0, 0, smallCanvas.width, smallCanvas.height);
          return smallCtx.getImageData(0, 0, smallCanvas.width, smallCanvas.height);
        },
        async encodeJpeg(quality) {
          const blob = await new Promise((resolve, reject) => {
            fullCanvas.toBlob(
              (result) => {
                if (result) resolve(result);
                else reject(new Error('JPEG encoding failed'));
              },
              'image/jpeg',
              quality
            );
          });
          return blob;
        },
        close() {
          URL.revokeObjectURL(url);
          video.removeAttribute('src');
          try {
            video.load();
          } catch (error) {
            /* nothing to clean up */
          }
        },
      };
    },
  };
}

/* -------------------------------------------------------------------------- */
/* extraction                                                                 */
/* -------------------------------------------------------------------------- */

/**
 * Extract frames from a video file.
 *
 * Yields kept frames as they are decided, so the caller can upload them
 * immediately:
 *
 *     for await (const frame of extractFrames(file, { onProgress })) {
 *       await uploader.enqueue(frame.name, frame.blob);
 *     }
 *
 * Frame record: `{name, index, t, src, sharpness, kept, reason, width, height,
 * bytes, blob}`. Every candidate (kept or not) is reported through
 * `options.onSample` with the same fields minus `blob`; `options.onComplete`
 * receives the run summary.
 */
export async function* extractFrames(file, options = {}) {
  const opts = { ...DEFAULT_OPTIONS, ...options };
  const hooks = { ...createBrowserHooks({ maxSide: options.maxSide }), ...(options.hooks || {}) };
  const signal = options.signal;
  const startedAt = Date.now();
  const session = await hooks.openVideo(file);
  if (options.adaptive === true) Object.assign(opts, adaptiveSampling(session.duration));
  const { width, height } = session;
  const grayW = Math.min(opts.grayWidth, width);
  const grayH = Math.max(1, Math.round((grayW * height) / width));
  const dupW = Math.min(opts.dupWidth, width);
  const dupH = Math.max(1, Math.round((dupW * height) / width));
  const times = planSampleTimes(session.duration, opts.sampleFps, {
    startSec: opts.startSec,
    endSec: opts.endSec,
  });
  const windowSize = Math.max(1, Math.round(opts.windowSec * opts.sampleFps));
  const summary = {
    duration: Number(session.duration) || 0,
    width,
    height,
    sampleFps: opts.sampleFps,
    windowSec: opts.windowSec,
    planned: times.length,
    sampled: 0,
    kept: 0,
    dropped: 0,
    bytes: 0,
    reasons: {},
    stoppedEarly: false,
    elapsedMs: 0,
  };
  let keptIndex = 0;
  let lastKept = null;
  let buffer = [];

  async function* emitWindow() {
    if (buffer.length === 0) return;
    const selection = selectInWindow(buffer, opts);
    const decisionByIndex = new Map(selection.decisions.map((d) => [d.index, d]));
    for (const candidate of buffer) {
      const decision = decisionByIndex.get(candidate.index) || {
        kept: false,
        reason: 'not_selected',
      };
      const base = {
        index: candidate.index,
        t: candidate.t,
        src: FRAME_SOURCE,
        sharpness: round2(candidate.sharpness),
        width,
        height,
        bytes: candidate.bytes,
      };
      if (!decision.kept) {
        summary.reasons[decision.reason] = (summary.reasons[decision.reason] || 0) + 1;
        summary.dropped += 1;
        options.onSample?.({ ...base, name: null, kept: false, reason: decision.reason });
        continue;
      }
      const pair = classifyDuplicate(lastKept, { data: candidate.dupGray, width: dupW, height: dupH }, opts);
      if (pair.duplicate) {
        summary.reasons.near_duplicate = (summary.reasons.near_duplicate || 0) + 1;
        summary.dropped += 1;
        options.onSample?.({
          ...base,
          name: null,
          kept: false,
          reason: 'near_duplicate',
          shiftPx: round2(pair.shiftPx),
          meanAbsDiff: round2(pair.meanAbsDiff),
        });
        continue;
      }
      const reason = pair.rotation ? 'rotation' : 'best_in_window';
      keptIndex += 1;
      const name = frameName(keptIndex);
      summary.kept += 1;
      summary.bytes += candidate.bytes;
      summary.reasons[reason] = (summary.reasons[reason] || 0) + 1;
      lastKept = { data: candidate.dupGray, width: dupW, height: dupH };
      const record = {
        ...base,
        name,
        kept: true,
        reason,
        shiftPx: round2(pair.shiftPx),
        meanAbsDiff: round2(pair.meanAbsDiff),
        blob: candidate.blob,
      };
      options.onSample?.({ ...record, blob: undefined });
      yield record;
    }
    buffer = [];
  }

  try {
    for (let i = 0; i < times.length; i += 1) {
      assertNotAborted(signal);
      if (summary.kept >= opts.maxFrames) {
        summary.stoppedEarly = true;
        break;
      }
      const t = times[i];
      await session.seek(t);
      // Draws the presented frame into the full-resolution canvas that
      // encodeJpeg() reads; the pixel copy itself is not needed here.
      session.grabNative();
      const blob = await session.encodeJpeg(opts.jpegQuality);
      const small = session.grabScaled(grayW, grayH);
      const gray = rgbaToGray(small.data, small.width, small.height);
      const sharpness = laplacianVariance(gray, small.width, small.height);
      const dupScaled = session.grabScaled(dupW, dupH);
      const dupGray = rgbaToGray(dupScaled.data, dupScaled.width, dupScaled.height);

      summary.sampled += 1;
      buffer.push({
        index: i,
        t,
        sharpness,
        dupGray,
        blob,
        bytes: typeof blob?.size === 'number' ? blob.size : 0,
      });
      if (buffer.length >= windowSize) {
        yield* emitWindow();
      }
      options.onProgress?.({
        stage: 'sampling',
        index: i,
        total: times.length,
        sampled: summary.sampled,
        kept: summary.kept,
        dropped: summary.dropped,
        bytes: summary.bytes,
        t,
      });
    }
    yield* emitWindow();
  } finally {
    summary.elapsedMs = Date.now() - startedAt;
    session.close?.();
    options.onComplete?.({ ...summary, reasons: { ...summary.reasons } });
  }
}

/**
 * Convenience wrapper: drive `extractFrames` and hand every kept frame to an
 * async sink right away (used by the upload UI).
 *
 * @returns {Promise<object>} the extraction summary
 */
export async function extractFramesToSink(file, sink, options = {}) {
  let summary = null;
  const wrapped = {
    ...options,
    onComplete: (value) => {
      summary = value;
      options.onComplete?.(value);
    },
  };
  for await (const frame of extractFrames(file, wrapped)) {
    await sink(frame);
  }
  return summary;
}

/**
 * Build the `meta.json` payload for the upload store (PLAN.md §4) from a
 * completed extraction summary plus the video's file properties.
 */
export function buildUploadMeta(summary, video = {}, extra = {}) {
  return {
    source: 'frames',
    // ``fps`` is the candidate sampling rate, the same meaning recon/frames.py
    // (A1) writes; the clip's own frame rate goes to ``native_fps``.
    fps: summary?.sampleFps ?? null,
    native_fps: video.fps ?? null,
    duration: summary?.duration ?? video.duration ?? null,
    webxr: Boolean(extra.webxr),
    gps: extra.gps ?? null,
    sample_fps: summary?.sampleFps ?? null,
    window_sec: summary?.windowSec ?? null,
    video: {
      name: video.name ?? null,
      size: video.size ?? null,
      type: video.type ?? null,
      width: summary?.width ?? null,
      height: summary?.height ?? null,
      duration: summary?.duration ?? null,
    },
    extraction: {
      planned: summary?.planned ?? null,
      sampled: summary?.sampled ?? null,
      kept: summary?.kept ?? null,
      dropped: summary?.dropped ?? null,
      bytes: summary?.bytes ?? null,
      reasons: summary?.reasons ?? {},
      elapsed_ms: summary?.elapsedMs ?? null,
    },
    device: extra.device ?? null,
  };
}
