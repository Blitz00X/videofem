/**
 * chunk-upload.js - resumable, per-frame upload of browser-extracted frames
 * (recon/PLAN.md §3.2 and §5/A5).
 *
 * Protocol (the server side is `recon/upload_store.py`)
 * ----------------------------------------------------
 *   POST /api/recon/jobs                            -> {job_id}
 *   PUT  /api/recon/jobs/<id>/frames/<name>         -> {name, bytes, ...}
 *   GET  /api/recon/jobs/<id>                       -> {frames: [{name, bytes}], ...}
 *   POST /api/recon/jobs/<id>/meta                  -> accept the client metadata
 *   POST /api/recon/jobs/<id>/finalize              -> frames.json + meta.json
 *
 * Behaviour the plan asks for
 * ---------------------------
 * * one HTTP request per frame, so a dropped connection loses one frame;
 * * `GET` before every upload pass: only frames the server does not have are
 *   sent again (works across reloads through the job fingerprint registry);
 * * three uploads in flight by default;
 * * exponential backoff with jitter on network errors, 429 and 5xx, never on
 *   other 4xx (a 413 will not fix itself by waiting).
 *
 * The module is dependency-free; `fetch`, `sleep`, `random` and `storage` are
 * injectable so the whole thing runs in Node.js tests without a network.
 */

export const FRAME_NAME_RE = /^[0-9]{6}\.jpg$/;
export const DEFAULT_API_BASE = '';

export const DEFAULT_RETRY = Object.freeze({
  retries: 4,
  baseDelayMs: 500,
  maxDelayMs: 30000,
  jitter: 0.25,
});

export class UploadError extends Error {
  constructor(message, { status = 0, retryable = false, response = null } = {}) {
    super(message);
    this.name = 'UploadError';
    this.status = status;
    this.retryable = retryable;
    this.response = response;
  }
}

/* -------------------------------------------------------------------------- */
/* pure helpers                                                               */
/* -------------------------------------------------------------------------- */

export function isValidFrameName(name) {
  return typeof name === 'string' && FRAME_NAME_RE.test(name);
}

/** Frame names the server reports, from either `{frames:[{name}]}` or `{names:[]}`. */
export function serverFrameNames(status) {
  if (!status || typeof status !== 'object') return [];
  const list = Array.isArray(status.frames)
    ? status.frames.map((item) => (typeof item === 'string' ? item : item?.name))
    : Array.isArray(status.names)
      ? status.names
      : [];
  return list.filter((name) => isValidFrameName(name));
}

/** Local frames the server is missing, in local order. */
export function missingFrames(statusOrNames, localNames) {
  const have = new Set(
    (Array.isArray(statusOrNames) ? statusOrNames : serverFrameNames(statusOrNames)).filter((name) =>
      isValidFrameName(name)
    )
  );
  return (localNames || []).filter((name) => !have.has(name));
}

/**
 * Exponential backoff with symmetric jitter.
 *
 * @param {number} attempt 0 for the first retry
 * @param {{baseDelayMs?: number, maxDelayMs?: number, jitter?: number, random?: () => number}} options
 * @returns {number} milliseconds to wait
 */
export function backoffDelay(attempt, options = {}) {
  const baseDelayMs = options.baseDelayMs ?? DEFAULT_RETRY.baseDelayMs;
  const maxDelayMs = options.maxDelayMs ?? DEFAULT_RETRY.maxDelayMs;
  const jitter = options.jitter ?? DEFAULT_RETRY.jitter;
  const random = options.random ?? Math.random;
  const safeAttempt = Math.max(0, Math.floor(Number(attempt) || 0));
  const raw = Math.min(maxDelayMs, baseDelayMs * 2 ** safeAttempt);
  const factor = 1 - jitter + 2 * jitter * random();
  return Math.max(0, Math.round(raw * factor));
}

/**
 * Run `worker` over `items` with at most `limit` in flight.
 *
 * Resolves with one `{ok, value, error}` entry per item, in input order, so a
 * caller can retry only the failures without losing track of positions.
 */
export async function runWithConcurrency(items, limit, worker, options = {}) {
  const list = Array.isArray(items) ? items : [];
  const width = Math.max(1, Math.floor(limit) || 1);
  const results = new Array(list.length);
  let next = 0;
  let active = 0;
  return new Promise((resolve, reject) => {
    const finishIfIdle = () => {
      if (next >= list.length && active === 0) resolve(results);
    };
    const launch = () => {
      while (active < width && next < list.length) {
        if (options.signal?.aborted) {
          reject(new UploadError('aborted', { retryable: false }));
          return;
        }
        const index = next;
        next += 1;
        active += 1;
        Promise.resolve()
          .then(() => worker(list[index], index))
          .then(
            (value) => {
              results[index] = { ok: true, value, error: null };
            },
            (error) => {
              results[index] = { ok: false, value: null, error };
            }
          )
          .then(() => {
            active -= 1;
            launch();
            finishIfIdle();
          });
      }
      finishIfIdle();
    };
    if (list.length === 0) {
      resolve(results);
      return;
    }
    launch();
  });
}

/**
 * A tiny bounded work queue: `push(item)` schedules immediately, `drain()`
 * settles when everything scheduled so far is finished. Used to accept frames
 * from the extractor while uploads are still running, without ever holding more
 * than `concurrency` frames in memory.
 */
export function createUploadQueue({ concurrency = 3, worker } = {}) {
  const width = Math.max(1, Math.floor(concurrency) || 1);
  const pending = [];
  const idleWaiters = [];
  let active = 0;
  let failures = 0;
  let closed = false;

  const settleIdle = () => {
    if (active === 0 && pending.length === 0) {
      while (idleWaiters.length) idleWaiters.shift()();
    }
  };

  const pump = () => {
    while (!closed && active < width && pending.length) {
      const job = pending.shift();
      active += 1;
      Promise.resolve()
        .then(() => worker(job.item))
        .then(
          (value) => job.resolve(value),
          (error) => {
            failures += 1;
            job.reject(error);
          }
        )
        .then(() => {
          active -= 1;
          pump();
          settleIdle();
        });
    }
    settleIdle();
  };

  return {
    push(item) {
      if (closed) return Promise.reject(new UploadError('queue closed'));
      return new Promise((resolve, reject) => {
        pending.push({ item, resolve, reject });
        pump();
      });
    },
    drain() {
      if (active === 0 && pending.length === 0) return Promise.resolve();
      return new Promise((resolve) => idleWaiters.push(resolve));
    },
    close() {
      closed = true;
      while (pending.length) {
        const job = pending.shift();
        job.reject(new UploadError('queue closed'));
      }
      settleIdle();
    },
    get size() {
      return pending.length + active;
    },
    get active() {
      return active;
    },
    get failures() {
      return failures;
    },
  };
}

/* -------------------------------------------------------------------------- */
/* job fingerprint registry (resume across reloads)                          */
/* -------------------------------------------------------------------------- */

/**
 * Remembers which job id belongs to which video file, so reopening the page and
 * picking the same video resumes instead of uploading a second copy.
 *
 * @param {{storage?: Storage|null, prefix?: string}} options
 */
export function createJobRegistry({ storage = null, prefix = 'videofem.recon.job.' } = {}) {
  const fallback = new Map();
  const get = (key) => {
    if (storage) {
      try {
        return storage.getItem(prefix + key);
      } catch (error) {
        return fallback.get(key) ?? null;
      }
    }
    return fallback.get(key) ?? null;
  };
  const set = (key, value) => {
    if (storage) {
      try {
        storage.setItem(prefix + key, value);
        return;
      } catch (error) {
        /* quota or privacy mode: fall through to the in-memory map */
      }
    }
    fallback.set(key, value);
  };
  const remove = (key) => {
    if (storage) {
      try {
        storage.removeItem(prefix + key);
      } catch (error) {
        /* ignore */
      }
    }
    fallback.delete(key);
  };
  return { get, set, remove, prefix };
}

/** Stable, storage-safe key for a video file. */
export function videoFingerprint(file) {
  if (!file) return 'unknown';
  const name = String(file.name ?? 'video');
  const size = Number(file.size) || 0;
  const modified = Number(file.lastModified) || 0;
  return `${name}|${size}|${modified}`.replace(/[^A-Za-z0-9._|:-]/g, '_').slice(0, 180);
}

/* -------------------------------------------------------------------------- */
/* uploader                                                                  */
/* -------------------------------------------------------------------------- */

function defaultSleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function isRetryableStatus(status) {
  return status === 0 || status === 408 || status === 425 || status === 429 || status >= 500;
}

function normalizeBase(apiBase) {
  return String(apiBase ?? DEFAULT_API_BASE).replace(/\/+$/, '');
}

/**
 * @param {{
 *   apiBase?: string,
 *   fetchImpl?: typeof fetch,
 *   concurrency?: number,
 *   retries?: number,
 *   baseDelayMs?: number,
 *   maxDelayMs?: number,
 *   jitter?: number,
 *   random?: () => number,
 *   sleep?: (ms: number) => Promise<void>,
 *   storage?: Storage|null,
 *   timeoutMs?: number,
 *   signal?: AbortSignal,
 *   onProgress?: (progress: object) => void,
 *   onLog?: (message: string, detail?: object) => void,
 * }} options
 */
export function createChunkUploader(options = {}) {
  const apiBase = normalizeBase(options.apiBase);
  const fetchImpl = options.fetchImpl ?? (typeof fetch === 'function' ? fetch : null);
  const concurrency = Math.max(1, Math.floor(options.concurrency ?? 3));
  const retry = {
    retries: options.retries ?? DEFAULT_RETRY.retries,
    baseDelayMs: options.baseDelayMs ?? DEFAULT_RETRY.baseDelayMs,
    maxDelayMs: options.maxDelayMs ?? DEFAULT_RETRY.maxDelayMs,
    jitter: options.jitter ?? DEFAULT_RETRY.jitter,
  };
  const random = options.random ?? Math.random;
  const sleep = options.sleep ?? defaultSleep;
  const timeoutMs = Number(options.timeoutMs ?? 120000);
  const signal = options.signal ?? null;
  const onProgress = options.onProgress ?? null;
  const onLog = options.onLog ?? null;
  const registry = createJobRegistry({
    storage: options.storage ?? (typeof localStorage !== 'undefined' ? localStorage : null),
    prefix: options.registryPrefix,
  });

  const state = {
    jobId: null,
    uploaded: 0,
    skipped: 0,
    failed: 0,
    bytes: 0,
    startedAt: 0,
  };

  if (!fetchImpl) throw new UploadError('fetch is not available in this environment');

  const log = (message, detail) => onLog?.(message, detail);
  const progress = (phase, extra = {}) => {
    onProgress?.({
      phase,
      jobId: state.jobId,
      uploaded: state.uploaded,
      skipped: state.skipped,
      failed: state.failed,
      bytes: state.bytes,
      elapsedMs: state.startedAt ? Date.now() - state.startedAt : 0,
      ...extra,
    });
  };

  const url = (path) => `${apiBase}${path}`;

  async function request(path, init = {}) {
    const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
    const timeout = controller && timeoutMs > 0 ? setTimeout(() => controller.abort(), timeoutMs) : null;
    const onOuterAbort = () => controller?.abort();
    signal?.addEventListener?.('abort', onOuterAbort, { once: true });
    try {
      const response = await fetchImpl(url(path), {
        ...init,
        signal: controller?.signal ?? init.signal,
      });
      return response;
    } finally {
      if (timeout) clearTimeout(timeout);
      signal?.removeEventListener?.('abort', onOuterAbort);
    }
  }

  async function readJson(response) {
    try {
      const text = await response.text();
      if (!text) return null;
      return JSON.parse(text);
    } catch (error) {
      return null;
    }
  }

  async function expectOk(response, what) {
    if (response.ok) return readJson(response);
    const body = await readJson(response);
    const message =
      (body && (body.message || body.error)) ||
      `${what} failed with HTTP ${response.status}`;
    throw new UploadError(String(message), {
      status: response.status,
      retryable: isRetryableStatus(response.status),
      response: body,
    });
  }

  async function withRetry(work, what) {
    let attempt = 0;
    for (;;) {
      if (signal?.aborted) throw new UploadError('aborted', { retryable: false });
      try {
        return await work();
      } catch (error) {
        const retryable = error instanceof UploadError ? error.retryable : true;
        if (!retryable || attempt >= retry.retries) {
          if (error instanceof UploadError) throw error;
          throw new UploadError(`${what} failed: ${error?.message ?? error}`, { retryable: false });
        }
        const delay = backoffDelay(attempt, { ...retry, random });
        log(`${what} retrying in ${delay} ms`, { attempt, error: error?.message });
        await sleep(delay);
        attempt += 1;
      }
    }
  }

  async function createJob(meta) {
    const body = await withRetry(async () => {
      const response = await request('/api/recon/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ meta: meta ?? null }),
      });
      return expectOk(response, 'create job');
    }, 'create job');
    const jobId = body?.job_id ?? body?.jobId ?? body?.id;
    if (!jobId || typeof jobId !== 'string') {
      throw new UploadError('server did not return a job id', { retryable: false, response: body });
    }
    state.jobId = jobId;
    state.startedAt = state.startedAt || Date.now();
    return jobId;
  }

  async function status(jobId = state.jobId) {
    if (!jobId) throw new UploadError('no job id yet');
    const body = await withRetry(async () => {
      const response = await request(`/api/recon/jobs/${encodeURIComponent(jobId)}`, { method: 'GET' });
      return expectOk(response, 'job status');
    }, 'job status');
    return body ?? {};
  }

  async function putFrame(jobId, name, blob) {
    if (!isValidFrameName(name)) {
      throw new UploadError(`invalid frame name: ${name}`, { retryable: false });
    }
    if (!blob || (typeof blob.size === 'number' && blob.size <= 0)) {
      throw new UploadError(`empty frame body: ${name}`, { retryable: false });
    }
    const body = await withRetry(async () => {
      const response = await request(
        `/api/recon/jobs/${encodeURIComponent(jobId)}/frames/${encodeURIComponent(name)}`,
        {
          method: 'PUT',
          headers: { 'Content-Type': blob?.type || 'image/jpeg' },
          body: blob,
        }
      );
      return expectOk(response, `upload ${name}`);
    }, `upload ${name}`);
    return body ?? {};
  }

  const queue = createUploadQueue({
    concurrency,
    worker: async (item) => {
      const result = await putFrame(item.jobId, item.name, item.blob);
      if (result?.duplicate) state.skipped += 1;
      else state.uploaded += 1;
      state.bytes += Number(result?.bytes ?? item.blob?.size ?? 0);
      progress('frame', { name: item.name, result });
      return result;
    },
  });

  /** Schedule one frame; resolves when the server has it. */
  function enqueue(name, blob, jobId = state.jobId) {
    if (!jobId) return Promise.reject(new UploadError('no job id yet'));
    return queue.push({ jobId, name, blob }).catch((error) => {
      state.failed += 1;
      progress('frame-failed', { name, error: error?.message });
      throw error;
    });
  }

  /**
   * Upload only what the server is missing. `frames` may be `{name, blob}`
   * objects (extractor output) or `{name}` entries already known on the server.
   */
  async function uploadFrames(frames, { jobId = state.jobId } = {}) {
    const list = Array.isArray(frames) ? frames : [];
    const current = await status(jobId);
    const localNames = list.map((frame) => frame.name).filter(isValidFrameName);
    const missing = new Set(missingFrames(current, localNames));
    const byName = new Map(list.filter((frame) => frame?.blob).map((frame) => [frame.name, frame]));
    const todo = [...missing].filter((name) => byName.has(name));
    state.skipped += localNames.filter((name) => !missing.has(name)).length;
    progress('resume', { total: localNames.length, missing: todo.length });

    const results = await runWithConcurrency(todo, concurrency, (name) =>
      enqueue(name, byName.get(name).blob, jobId)
    );
    const failures = results.filter((item) => !item.ok);
    for (const failure of failures) log('frame upload failed', { error: failure.error?.message });
    const after = await status(jobId);
    const stillMissing = missingFrames(after, localNames);
    return {
      jobId,
      requested: todo.length,
      uploaded: results.filter((item) => item.ok).length,
      failed: failures.map((item) => item.error),
      remaining: stillMissing,
      status: after,
    };
  }

  async function finalize(jobId = state.jobId) {
    if (!jobId) throw new UploadError('no job id yet');
    await queue.drain();
    const body = await withRetry(async () => {
      const response = await request(`/api/recon/jobs/${encodeURIComponent(jobId)}/finalize`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      return expectOk(response, 'finalize');
    }, 'finalize');
    progress('done', { result: body });
    return body ?? {};
  }

  async function sendMeta(meta, jobId = state.jobId) {
    if (!jobId) throw new UploadError('no job id yet');
    const body = await withRetry(async () => {
      const response = await request(`/api/recon/jobs/${encodeURIComponent(jobId)}/meta`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(meta ?? {}),
      });
      return expectOk(response, 'meta');
    }, 'meta');
    return body ?? {};
  }

  /**
   * Start a job for `file`, or continue the unfinished one recorded for that
   * exact file (same name, size and modification time).
   */
  async function startOrResume(file, meta, { forceNew = false } = {}) {
    const fingerprint = videoFingerprint(file);
    if (!forceNew) {
      const known = registry.get(fingerprint);
      if (known) {
        try {
          const existing = await status(known);
          if (!existing.finalized) {
            state.jobId = known;
            state.startedAt = Date.now();
            log('resuming existing job', { jobId: known, frames: existing.frame_count ?? null });
            if (meta) await sendMeta(meta, known);
            return { jobId: known, resumed: true, status: existing };
          }
          registry.remove(fingerprint);
        } catch (error) {
          registry.remove(fingerprint);
        }
      }
    }
    const jobId = await createJob(meta ?? null);
    registry.set(fingerprint, jobId);
    return { jobId, resumed: false, status: null };
  }

  return {
    startJob: createJob,
    startOrResume,
    status,
    enqueue,
    uploadFrames,
    sendMeta,
    finalize,
    async drain() {
      await queue.drain();
    },
    close() {
      queue.close();
    },
    get jobId() {
      return state.jobId;
    },
    set jobId(value) {
      state.jobId = value;
      state.startedAt = state.startedAt || Date.now();
    },
    get stats() {
      return { ...state, queued: queue.size, active: queue.active, concurrency };
    },
    registry,
    _internal: { request, expectOk, readJson, url },
  };
}

/** Sum of frame sizes in bytes (accepts extractor records, blobs or plain numbers). */
export function totalBytes(frames) {
  return (frames || []).reduce((sum, frame) => {
    if (typeof frame === 'number') return sum + frame;
    const size = frame?.size ?? frame?.bytes ?? frame?.blob?.size ?? 0;
    return sum + (Number(size) || 0);
  }, 0);
}
