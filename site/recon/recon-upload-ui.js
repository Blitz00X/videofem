/**
 * recon-upload-ui.js - self-contained "Video Yükle" component for the recon
 * frame pipeline (recon/PLAN.md §5/A5).
 *
 *     import { mountReconUpload } from './recon-upload-ui.js';
 *     const ui = mountReconUpload(document.querySelector('#slot'), { apiBase: '' });
 *     // later: ui.unmount();
 *
 * The component owns its own markup, styles and state: it extracts frames in the
 * browser (`frame-extractor.js`), uploads them one by one (`chunk-upload.js`)
 * and reports the result.
 *
 * Faz 2 / C3 ekleri (recon/PLAN2.md):
 *   - isteğe bağlı "Konumu ekle" → `navigator.geolocation` → `meta.gps`
 *   - isteğe bağlı "Bildiğin bir ölçü" (uzun/kısa/yükseklik + metre) → `meta.known`
 *   İkisi de finalize'dan **önce** `POST /api/recon/jobs/<id>/meta` ile gider.
 *   İş bitince kimlik `localStorage`'a yazılır (sonuç görüntüleyici geri döner).
 *
 * Pure helpers at the bottom of this file are exported for the Node tests.
 */

import { buildUploadMeta, extractFrames, planSampleTimes } from './frame-extractor.js';
import { createChunkUploader } from './chunk-upload.js';
import { rememberJob, trNumber } from './recon-result-ui.js';

const CSS_HREF = new URL('./recon-upload-ui.css', import.meta.url).href;
/** C3: konum/ölçü alanlarının stilleri recon-result-ui.css içinde duruyor. */
const EXTRA_CSS_HREF = new URL('./recon-result-ui.css', import.meta.url).href;
const CSS_FLAG = 'data-vfrecon-css';
const AVG_FRAME_BYTES = 1_000_000;

/* -------------------------------------------------------------------------- */
/* pure helpers                                                               */
/* -------------------------------------------------------------------------- */

export function formatBytes(bytes, decimals = 1) {
  const value = Number(bytes);
  if (!Number.isFinite(value) || value < 0) return '—';
  if (value < 1000) return `${Math.round(value)} B`;
  const units = ['kB', 'MB', 'GB', 'TB'];
  let scaled = value / 1000;
  let unit = 0;
  while (scaled >= 1000 && unit < units.length - 1) {
    scaled /= 1000;
    unit += 1;
  }
  return `${scaled.toFixed(decimals)} ${units[unit]}`;
}

export function formatDuration(seconds) {
  const value = Number(seconds);
  if (!Number.isFinite(value) || value <= 0) return '—';
  const total = Math.round(value);
  const minutes = Math.floor(total / 60);
  const rest = total % 60;
  return minutes > 0 ? `${minutes} dk ${String(rest).padStart(2, '0')} sn` : `${rest} sn`;
}

export function progressFraction(done, total) {
  const d = Number(done);
  const t = Number(total);
  if (!Number.isFinite(d) || !Number.isFinite(t) || t <= 0) return 0;
  return Math.min(1, Math.max(0, d / t));
}

export function stageLabel(stage) {
  switch (stage) {
    case 'idle':
      return 'Hazır.';
    case 'opening':
      return 'Video açılıyor…';
    case 'extracting':
      return 'Kareler çıkarılıyor…';
    case 'uploading':
      return 'Kareler yükleniyor…';
    case 'finalizing':
      return 'Sunucuda iş kapatılıyor…';
    case 'done':
      return 'Yüklendi. Sunucu işliyor; sonuç aşağıda görünecek (birkaç dakika).';
    case 'error':
      return 'Hata.';
    case 'cancelled':
      return 'İptal edildi.';
    default:
      return String(stage ?? '');
  }
}

/** Candidate frame count before extraction (upper bound, not the kept count). */
export function estimateCandidates(duration, sampleFps = 2) {
  return planSampleTimes(duration, sampleFps).length;
}

/**
 * Rough upload size. The kept ratio cannot be known before extraction, so the
 * caller passes what is known: a measured average frame size, or the default.
 */
export function estimateUploadBytes(keptFrames, avgFrameBytes = AVG_FRAME_BYTES) {
  const count = Number(keptFrames);
  const avg = Number(avgFrameBytes);
  if (!Number.isFinite(count) || count <= 0 || !Number.isFinite(avg) || avg <= 0) return 0;
  return Math.round(count * avg);
}

/** "1,1 GB → 198 MB (5,5× küçük)" style summary, or null when not computable. */
export function describeSaving(videoBytes, uploadBytes) {
  const before = Number(videoBytes);
  const after = Number(uploadBytes);
  if (!Number.isFinite(before) || before <= 0 || !Number.isFinite(after) || after <= 0) return null;
  const ratio = before / after;
  const pct = (after / before) * 100;
  return {
    ratio,
    percent: pct,
    text: `${formatBytes(before)} → ${formatBytes(after)} (${ratio.toFixed(1)}× küçük, %${pct.toFixed(0)})`,
  };
}

/* -------------------------------------------------------------------------- */
/* C3: isteğe bağlı konum (meta.gps) ve bilinen ölçü (meta.known) — saf       */
/* -------------------------------------------------------------------------- */

export const KNOWN_NAMES = Object.freeze(['uzun', 'kisa', 'yukseklik']);

export const KNOWN_LABELS = Object.freeze({
  uzun: 'Uzun kenar',
  kisa: 'Kısa kenar',
  yukseklik: 'Yükseklik',
});

/** Bina ölçüsü için kabul edilen aralık (metre). Uydurma değer engellenir. */
export const KNOWN_RANGE_M = Object.freeze({ min: 0.05, max: 1000 });

/** `'4,49'` / `'4.49'` → 4.49; boş, aralık dışı veya sayı değilse `null`. */
export function parseMetersInput(text) {
  if (typeof text === 'number') {
    return Number.isFinite(text) && text >= KNOWN_RANGE_M.min && text <= KNOWN_RANGE_M.max
      ? text
      : null;
  }
  const raw = String(text ?? '').trim().replace(/\s+/g, '').replace(',', '.');
  if (!raw) return null;
  if (!/^\d+(\.\d+)?$/.test(raw)) return null;
  const value = Number(raw);
  if (!Number.isFinite(value)) return null;
  if (value < KNOWN_RANGE_M.min || value > KNOWN_RANGE_M.max) return null;
  return value;
}

/** `('uzun', '4,49')` → `{name: 'uzun', m: 4.49}`; geçersizse `null`. */
export function buildKnownMeasure(name, value) {
  if (!KNOWN_NAMES.includes(name)) return null;
  const m = parseMetersInput(value);
  return m === null ? null : { name, m };
}

/**
 * `navigator.geolocation` konumundan `meta.gps` sözleşmesi (PLAN2).
 * @returns {{lat: number, lon: number, accuracy_m: number|null}|null}
 */
export function geolocationMeta(position) {
  const coords = position?.coords ?? position ?? null;
  if (!coords) return null;
  const lat = Number(coords.latitude);
  const lon = Number(coords.longitude);
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
  if (lat < -90 || lat > 90 || lon < -180 || lon > 180) return null;
  const accuracy = Number(coords.accuracy);
  return { lat, lon, accuracy_m: Number.isFinite(accuracy) && accuracy >= 0 ? accuracy : null };
}

export function geolocationErrorMessage(error) {
  const code = Number(error?.code);
  if (code === 1) return 'Konum izni verilmedi.';
  if (code === 2) return 'Konum alınamadı (sinyal yok).';
  if (code === 3) return 'Konum isteği zaman aşımına uğradı.';
  if (error?.message) return `Konum alınamadı: ${error.message}`;
  return 'Konum alınamadı.';
}

/** Konumun kullanıcıya gösterilecek hâli: `'38,40000, 27,10000 · ±12 m'`. */
export function describeGps(gps) {
  if (!gps || !Number.isFinite(Number(gps.lat)) || !Number.isFinite(Number(gps.lon))) return null;
  const base = `${trNumber(gps.lat, 5)}, ${trNumber(gps.lon, 5)}`;
  return Number.isFinite(Number(gps.accuracy_m))
    ? `${base} · ±${trNumber(gps.accuracy_m, 0)} m`
    : `${base} · hassasiyet bilinmiyor`;
}

/** `null`/`undefined`/`''` ölçülmedi demektir; `Number(null) === 0` tuzağını kapatır. */
function finiteOrNull(value) {
  if (value === null || value === undefined || value === '' || typeof value === 'boolean') return null;
  const v = Number(value);
  return Number.isFinite(v) ? v : null;
}

/**
 * Yükleme meta'sına C3 alanlarını ekler (PLAN2 sözleşmesi: `gps` nesne,
 * `known` nesne). Alan yoksa dokunmaz.
 */
export function buildMetaExtras(base, { gps = null, known = null } = {}) {
  const out = { ...(base ?? {}) };
  if (gps && typeof gps === 'object') {
    const lat = finiteOrNull(gps.lat);
    const lon = finiteOrNull(gps.lon);
    if (lat !== null && lon !== null && lat >= -90 && lat <= 90 && lon >= -180 && lon <= 180) {
      const accuracy = finiteOrNull(gps.accuracy_m);
      out.gps = { lat, lon, accuracy_m: accuracy !== null && accuracy >= 0 ? accuracy : null };
    }
  }
  if (known && KNOWN_NAMES.includes(known.name)) {
    const m = parseMetersInput(known.m);
    if (m !== null) out.known = { name: known.name, m };
  }
  return out;
}

/**
 * `meta.gps` nesnesini `recon/upload_store.py`'nin bugün kabul ettiği
 * `[lat, lon]` biçimine çevirir (ayrıntı `gps_detail` + `gps_accuracy_m`).
 * Sunucu nesne biçimini reddederse (HTTP 400) bu biçim gönderilir.
 */
export function toArrayGpsMeta(meta) {
  const gps = meta?.gps;
  if (!gps || Array.isArray(gps) || typeof gps !== 'object') return meta;
  const lat = finiteOrNull(gps.lat);
  const lon = finiteOrNull(gps.lon);
  if (lat === null || lon === null) return meta;
  const accuracy = finiteOrNull(gps.accuracy_m);
  const out = { ...meta, gps: [lat, lon] };
  out.gps_detail = { lat, lon, accuracy_m: accuracy };
  if (accuracy !== null) out.gps_accuracy_m = accuracy;
  return out;
}

/* -------------------------------------------------------------------------- */
/* styles                                                                    */
/* -------------------------------------------------------------------------- */

function ensureStyles(doc) {
  if (!doc || typeof doc.querySelector !== 'function') return;
  for (const [href, flag] of [
    [CSS_HREF, CSS_FLAG],
    [EXTRA_CSS_HREF, 'data-vfrecon-extra-css'],
  ]) {
    if (doc.querySelector(`link[${flag}]`)) continue;
    const link = doc.createElement('link');
    link.rel = 'stylesheet';
    link.href = href;
    link.setAttribute(flag, '');
    doc.head?.appendChild(link);
  }
}

/* -------------------------------------------------------------------------- */
/* markup                                                                    */
/* -------------------------------------------------------------------------- */

const TEMPLATE = `
  <header class="vfrecon-head">
    <h2 class="vfrecon-title">Video Yükle</h2>
    <p class="vfrecon-sub">Video cihazdan çıkmadan karelere ayrılır; sunucuya yalnız seçilen kareler gider.</p>
  </header>
  <div class="vfrecon-actions">
    <input class="vfrecon-file" type="file" accept="video/*" hidden>
    <button class="vfrecon-btn vfrecon-btn-primary" type="button" data-role="pick">Video Yükle</button>
    <button class="vfrecon-btn vfrecon-btn-ghost" type="button" data-role="cancel" hidden>İptal</button>
    <span class="vfrecon-hint" data-role="hint">MP4 / MOV · telefon galerisinden seç</span>
  </div>
  <dl class="vfrecon-facts">
    <div><dt>Video</dt><dd data-role="video">seçilmedi</dd></div>
    <div><dt>Boyut</dt><dd data-role="size">—</dd></div>
    <div><dt>Süre</dt><dd data-role="duration">—</dd></div>
    <div><dt>Çözünürlük</dt><dd data-role="resolution">—</dd></div>
    <div><dt>Aday kare</dt><dd data-role="candidates">—</dd></div>
    <div><dt>Seçilen kare</dt><dd data-role="kept">—</dd></div>
    <div><dt>Yüklenecek</dt><dd data-role="upload">—</dd></div>
    <div><dt>Kazanç</dt><dd data-role="saving">—</dd></div>
  </dl>
  <div class="vfrecon-bars">
    <div class="vfrecon-bar" data-role="extract-bar"><span></span></div>
    <div class="vfrecon-bar" data-role="upload-bar"><span></span></div>
  </div>
  <p class="vfrecon-status" data-role="status">Hazır.</p>
  <p class="vfrecon-error" data-role="error" hidden></p>
  <p class="vfrecon-job" data-role="job" hidden></p>
`;

/** C3: isteğe bağlı konum ve bilinen ölçü paneli (finalize'dan önce gönderilir). */
const EXTRAS_TEMPLATE = `
  <p class="vfrecon-extra-title">İsteğe bağlı · ölçek için</p>
  <div class="vfrecon-extra-row" data-role="geo-row">
    <button class="vfrecon-extra-btn" type="button" data-role="geo-add">Konumu ekle</button>
    <button class="vfrecon-extra-btn" type="button" data-role="geo-clear" hidden>Kaldır</button>
    <span class="vfrecon-extra-state" data-role="geo-state">konum yok</span>
  </div>
  <div class="vfrecon-extra-row" data-role="known-row">
    <select class="vfrecon-extra-select" data-role="known-name" aria-label="Ölçülecek kenar">
      <option value="uzun">Uzun kenar</option>
      <option value="kisa">Kısa kenar</option>
      <option value="yukseklik">Yükseklik</option>
    </select>
    <input class="vfrecon-extra-input" data-role="known-m" type="text" inputmode="decimal"
           autocomplete="off" placeholder="metre · örn. 4,49" aria-label="Ölçü (metre)">
    <button class="vfrecon-extra-btn" type="button" data-role="known-add">Ölçüyü ekle</button>
    <button class="vfrecon-extra-btn" type="button" data-role="known-clear" hidden>Kaldır</button>
    <span class="vfrecon-extra-state" data-role="known-state">ölçü yok</span>
  </div>
  <p class="vfrecon-extra-note">Konum OSM ayak izi ölçeği, ölçü ise cephe ölçeği için kullanılır. İkisi de isteğe bağlı.</p>
`;

/* -------------------------------------------------------------------------- */
/* component                                                                 */
/* -------------------------------------------------------------------------- */

/**
 * @param {HTMLElement} container
 * @param {{apiBase?: string, sampleFps?: number, maxFrames?: number,
 *          hooks?: object, fetchImpl?: typeof fetch,
 *          onDone?: (result: object) => void, onError?: (error: Error) => void}} options
 * @returns {{unmount: () => void, get state(): object, element: HTMLElement}}
 */
export function mountReconUpload(container, options = {}) {
  if (!container || typeof container.appendChild !== 'function') {
    throw new Error('mountReconUpload needs a container element');
  }
  const doc = container.ownerDocument ?? (typeof document !== 'undefined' ? document : null);
  ensureStyles(doc);

  const root = doc.createElement('section');
  root.className = 'vfrecon';
  root.setAttribute('data-state', 'idle');
  root.innerHTML = TEMPLATE;
  container.appendChild(root);

  const extras = doc.createElement('section');
  extras.className = 'vfrecon-extra';
  extras.innerHTML = EXTRAS_TEMPLATE;
  root.querySelector('.vfrecon-actions')?.after(extras);

  const $ = (role) => root.querySelector(`[data-role="${role}"]`);
  const pickBtn = $('pick');
  const cancelBtn = $('cancel');
  const fileInput = root.querySelector('.vfrecon-file');
  const errorEl = $('error');
  const jobEl = $('job');
  const extractBar = $('extract-bar').firstElementChild;
  const uploadBar = $('upload-bar').firstElementChild;
  let storage = options.storage ?? null;
  if (!storage) {
    try {
      storage = doc.defaultView?.localStorage ?? null;
    } catch (error) {
      storage = null;
    }
  }

  const state = {
    phase: 'idle',
    file: null,
    jobId: null,
    summary: null,
    keptManifest: [],
    uploadedBytes: 0,
    extractionProgress: 0,
    uploadProgress: 0,
    producedBytes: 0,
    controller: null,
    uploader: null,
    error: null,
    gps: null,
    known: null,
    geoBusy: false,
    gpsLegacy: false,
  };

  const setText = (role, text) => {
    const el = $(role);
    if (el) el.textContent = text;
  };
  const setPhase = (phase) => {
    state.phase = phase;
    root.setAttribute('data-state', phase);
    setText('status', stageLabel(phase));
    pickBtn.disabled = phase === 'extracting' || phase === 'uploading' || phase === 'finalizing';
    cancelBtn.hidden = !(phase === 'extracting' || phase === 'uploading' || phase === 'finalizing');
  };
  const setBar = (bar, fraction) => {
    bar.style.width = `${Math.round(Math.min(1, Math.max(0, fraction)) * 100)}%`;
  };
  const showError = (message) => {
    errorEl.hidden = false;
    errorEl.textContent = message;
  };
  const clearError = () => {
    errorEl.hidden = true;
    errorEl.textContent = '';
  };

  function displayVideoInfo(file) {
    setText('video', file.name || 'video');
    setText('size', formatBytes(file.size));
    setText('candidates', '—');
    setText('kept', '—');
    setText('upload', '—');
    setText('saving', '—');
    setText('duration', '—');
    setText('resolution', '—');
  }

  /* ---- C3: isteğe bağlı konum ve bilinen ölçü ---- */

  function setExtraState(role, text, kind = '') {
    const node = $(role);
    if (!node) return;
    node.textContent = text;
    node.setAttribute('data-kind', kind);
  }

  function renderExtras() {
    const gpsText = describeGps(state.gps);
    const geoAdd = $('geo-add');
    const geoClear = $('geo-clear');
    if (geoAdd) {
      geoAdd.disabled = state.geoBusy;
      geoAdd.textContent = state.geoBusy
        ? 'Konum alınıyor…'
        : gpsText
          ? 'Konumu yenile'
          : 'Konumu ekle';
    }
    if (geoClear) geoClear.hidden = !gpsText;
    setExtraState('geo-state', gpsText ? `konum: ${gpsText}` : 'konum yok', gpsText ? 'ok' : '');

    const knownText = state.known
      ? `${KNOWN_LABELS[state.known.name] ?? state.known.name} ${trNumber(state.known.m, 2)} m`
      : null;
    const knownClear = $('known-clear');
    if (knownClear) knownClear.hidden = !knownText;
    setExtraState('known-state', knownText ? `ölçü: ${knownText}` : 'ölçü yok', knownText ? 'ok' : '');
  }

  function requestGeolocation() {
    let geo = null;
    try {
      geo = doc.defaultView?.navigator?.geolocation ?? null;
    } catch (error) {
      geo = null;
    }
    if (!geo || typeof geo.getCurrentPosition !== 'function') {
      setExtraState('geo-state', 'Bu tarayıcı konum vermiyor (HTTPS gerekir).', 'warn');
      return;
    }
    state.geoBusy = true;
    renderExtras();
    const win = doc.defaultView ?? (typeof window !== 'undefined' ? window : null);
    // Tarayıcı hiç geri çağrı yapmazsa düğme "Konum alınıyor…" durumunda kalmasın.
    let watchdog = win?.setTimeout
      ? win.setTimeout(() => {
          if (state.geoBusy) fail('Konum alınamadı (tarayıcı yanıt vermedi).');
        }, 15000)
      : null;
    const clearWatchdog = () => {
      if (watchdog !== null) win?.clearTimeout?.(watchdog);
      watchdog = null;
    };
    function fail(message) {
      clearWatchdog();
      state.geoBusy = false;
      state.gps = null;
      renderExtras();
      setExtraState('geo-state', message, 'warn');
    }
    try {
      geo.getCurrentPosition(
        (position) => {
          clearWatchdog();
          state.geoBusy = false;
          const meta = geolocationMeta(position);
          if (!meta) {
            state.gps = null;
            renderExtras();
            setExtraState('geo-state', 'Konum okunamadı.', 'warn');
            return;
          }
          state.gps = meta;
          renderExtras();
        },
        (error) => fail(geolocationErrorMessage(error)),
        { enableHighAccuracy: true, timeout: 12000, maximumAge: 60000 }
      );
    } catch (error) {
      fail(geolocationErrorMessage(error));
    }
  }

  function addKnownMeasure() {
    const nameInput = $('known-name');
    const valueInput = $('known-m');
    const measure = buildKnownMeasure(nameInput?.value, valueInput?.value);
    if (!measure) {
      setExtraState(
        'known-state',
        `Geçerli bir metre değeri girin (${trNumber(KNOWN_RANGE_M.min, 2)}–${trNumber(KNOWN_RANGE_M.max, 0)} m).`,
        'err'
      );
      return;
    }
    state.known = measure;
    if (valueInput) valueInput.value = '';
    renderExtras();
  }

  const onGeoAdd = () => requestGeolocation();
  const onGeoClear = () => {
    state.gps = null;
    renderExtras();
  };
  const onKnownAdd = () => addKnownMeasure();
  const onKnownClear = () => {
    state.known = null;
    renderExtras();
  };
  const onKnownKeyDown = (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      addKnownMeasure();
    }
  };

  async function handleFile(file) {
    if (!file) return;
    if (state.phase === 'extracting' || state.phase === 'uploading') return;
    clearError();
    state.file = file;
    state.summary = null;
    state.keptManifest = [];
    state.uploadedBytes = 0;
    state.extractionProgress = 0;
    state.uploadProgress = 0;
    state.producedBytes = 0;
    setBar(extractBar, 0);
    setBar(uploadBar, 0);
    displayVideoInfo(file);
    jobEl.hidden = true;
    state.controller = new AbortController();

    const uploader = createChunkUploader({
      apiBase: options.apiBase ?? '',
      fetchImpl: options.fetchImpl,
      concurrency: 3,
      signal: state.controller.signal,
      onProgress: (progress) => {
        if (progress.phase === 'frame') {
          state.uploadedBytes = progress.bytes;
          setBar(uploadBar, progressFraction(progress.uploaded + progress.skipped, Math.max(1, state.summary?.kept ?? state.keptManifest.length)));
          setText('upload', `${progress.uploaded + progress.skipped} kare · ${formatBytes(progress.bytes)}`);
        }
      },
      onLog: (message, detail) => {
        if (root.getAttribute('data-verbose') === '1') console.debug('[recon-upload]', message, detail ?? '');
      },
    });
    state.uploader = uploader;

    try {
      setPhase('opening');
      const initialMeta = { video: { name: file.name, size: file.size, type: file.type ?? null } };
      const started = await uploader.startOrResume(file, initialMeta);
      state.jobId = started.jobId;

      setPhase('extracting');
      const sampleFps = options.sampleFps ?? 2;
      const extractor = extractFrames(file, {
        ...(options.hooks ? { hooks: options.hooks } : {}),
        sampleFps,
        // Süreye göre kare hızı (kısa videoda daha çok kare); sampleFps verildiyse sabit kalır.
        adaptive: options.sampleFps == null,
        maxFrames: options.maxFrames ?? 400,
        signal: state.controller.signal,
        onProgress: (progress) => {
          state.extractionProgress = progressFraction(progress.sampled, progress.total);
          setBar(extractBar, state.extractionProgress);
          setText('kept', `${progress.kept} kare`);
          if (progress.total) {
            setText('candidates', `${progress.total} aday · ${progress.sampled} bakıldı`);
          }
        },
        onSample: (sample) => {
          if (sample.kept && sample.name) state.keptManifest.push(sample);
        },
        onComplete: (summary) => {
          state.summary = summary;
          setText('duration', summary.duration ? formatDuration(summary.duration) : '—');
          setText('resolution', summary.width ? `${summary.width}×${summary.height}` : '—');
          setText('kept', `${summary.kept} kare`);
          setText(
            'upload',
            summary.kept ? `~${formatBytes(estimateUploadBytes(summary.kept))}` : '—'
          );
          const saving = describeSaving(file.size, summary.bytes);
          if (saving) setText('saving', saving.text);
          setBar(extractBar, 1);
        },
      });

      for await (const frame of extractor) {
        if (state.controller.signal.aborted) break;
        // Hand the frame to the queue immediately and forget it: at most
        // `concurrency` frames are held in memory, never the whole clip.
        uploader.enqueue(frame.name, frame.blob).catch((error) => {
          showError(error?.message ?? 'kare yüklenemedi');
        });
        state.producedBytes += frame.bytes ?? frame.blob?.size ?? 0;
        setText('upload', `${state.keptManifest.length} kare · ${formatBytes(state.producedBytes)}`);
      }

      setPhase('uploading');
      await uploader.drain();
      if (state.controller.signal.aborted) throw Object.assign(new Error('iptal edildi'), { name: 'AbortError' });
      if (uploader.stats.failed > 0) {
        // The blobs are gone, so this session cannot resend them. The job stays
        // open: picking the same video again resumes and sends only what is
        // still missing from the server.
        throw new Error(
          `${uploader.stats.failed} kare yüklenemedi. İş kapatılmadı: aynı videoyu yeniden seçerseniz ` +
            'yalnız eksik kareler gönderilir.'
        );
      }
      setBar(uploadBar, 1);

      const meta = buildUploadMeta(state.summary, { name: file.name, size: file.size, type: file.type }, {
        device: typeof navigator !== 'undefined' ? navigator.userAgent : null,
      });
      meta.frames = state.keptManifest.map((frame) => ({
        name: frame.name,
        t: frame.t,
        src: frame.src,
        sharpness: frame.sharpness,
        kept: true,
        reason: frame.reason,
        width: frame.width,
        height: frame.height,
      }));
      const payload = buildMetaExtras(meta, { gps: state.gps, known: state.known });
      try {
        await uploader.sendMeta(payload);
      } catch (metaError) {
        // PLAN2 `meta.gps` nesnesini söylüyor; `recon/upload_store.py` bugün
        // yalnız [lat, lon] kabul ediyor (400 invalid_meta). O hâlde liste
        // biçimi + `gps_detail` gönderilir, iş kapanmaz.
        if (metaError?.status === 400 && payload.gps && !Array.isArray(payload.gps)) {
          await uploader.sendMeta(toArrayGpsMeta(payload));
          state.gpsLegacy = true;
        } else {
          throw metaError;
        }
      }

      setPhase('finalizing');
      const result = await uploader.finalize();
      jobEl.hidden = false;
      jobEl.textContent = `İş: ${result.job_id ?? state.jobId} · ${result.frame_count ?? state.keptManifest.length} kare · ${formatBytes(result.bytes_total ?? state.producedBytes)}`;
      rememberJob(storage, result.job_id ?? state.jobId);
      setPhase('done');
      options.onDone?.(result);
    } catch (error) {
      const aborted = error?.name === 'AbortError';
      showError(aborted ? 'Yükleme iptal edildi.' : error?.message ?? String(error));
      setPhase(aborted ? 'cancelled' : 'error');
      options.onError?.(error);
    }
  }

  const onPick = () => fileInput.click();
  const onFileChange = () => {
    const file = fileInput.files?.[0];
    fileInput.value = '';
    handleFile(file);
  };
  const onCancel = () => {
    state.controller?.abort();
    state.uploader?.close();
  };
  const onDrop = (event) => {
    event.preventDefault();
    const file = event.dataTransfer?.files?.[0];
    handleFile(file);
  };
  const onDragOver = (event) => event.preventDefault();

  pickBtn.addEventListener('click', onPick);
  fileInput.addEventListener('change', onFileChange);
  cancelBtn.addEventListener('click', onCancel);
  root.addEventListener('dragover', onDragOver);
  root.addEventListener('drop', onDrop);
  $('geo-add')?.addEventListener('click', onGeoAdd);
  $('geo-clear')?.addEventListener('click', onGeoClear);
  $('known-add')?.addEventListener('click', onKnownAdd);
  $('known-clear')?.addEventListener('click', onKnownClear);
  $('known-m')?.addEventListener('keydown', onKnownKeyDown);
  renderExtras();

  return {
    element: root,
    get state() {
      return { ...state };
    },
    unmount() {
      state.controller?.abort();
      state.uploader?.close();
      pickBtn.removeEventListener('click', onPick);
      fileInput.removeEventListener('change', onFileChange);
      cancelBtn.removeEventListener('click', onCancel);
      root.removeEventListener('dragover', onDragOver);
      root.removeEventListener('drop', onDrop);
      $('geo-add')?.removeEventListener('click', onGeoAdd);
      $('geo-clear')?.removeEventListener('click', onGeoClear);
      $('known-add')?.removeEventListener('click', onKnownAdd);
      $('known-clear')?.removeEventListener('click', onKnownClear);
      $('known-m')?.removeEventListener('keydown', onKnownKeyDown);
      root.remove();
    },
  };
}

export default mountReconUpload;
