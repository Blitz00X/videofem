/* =========================================================================
   VideoFEM · mobil kamera tarama arayüzü
   -------------------------------------------------------------------------
   Tek giriş noktası:  initMobileScanner({ onPreviewBox, onComplete, ... })

   - site/index.html başlığına "Kamera ile Tara" düğmesi enjekte eder
     (mobilde vurgulu, masaüstünde de çalışır).
   - Tam ekran (veya verilen kapsayıcıda) tarama katmanını yönetir.
   - WebXR, GPS + OSM ve IMU durumlarını tek bir ölçek sonucunda birleştirir.
   - Sonuç paketini (metadata + pozlar + OSM + ölçek + kareler) JSON indirir.

   Hiçbir dosya sunucuya yüklenmez; görüntü ve videolar tarayıcıda kalır.
   ========================================================================= */

import { detectCapabilities, CameraScanner } from './camera.js';
import { checkWebXRSupport, WebXRTracker } from './webxr-scale.js';
import { getCurrentLocation, fetchNearbyOsmBuildings, ImuTracker } from './sensors-gps.js';
import {
  scaleFromOsmFootprint,
  scaleFromWebXR,
  scaleFromImuFallback,
  fuseScaleEstimates,
  estimateBuildingDimensions
} from './scale-engine.js';

const STYLE_ID = 'vfscan-style';
const CSS_URL = new URL('./scan-ui.css', import.meta.url).href;
const OSM_RADIUS_M = 120;
const MAX_FRAMES = 36;
const SAMPLE_MS = 320;
const MIN_SHARPNESS = 0.0008;
const FEM_UNCERTAINTY_LIMIT = 0.05; // scale-engine FEM eşiği (%5)

const SVG = {
  camera:
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 8.5h3.2l1.5-2.2h6.6l1.5 2.2H20v9.2H4z"/><circle cx="12" cy="13" r="3.2"/></svg>',
  close:
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>',
  upload:
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 15V4m0 0 4 4m-4-4-4 4"/><path d="M4 16.5v3.5h16v-3.5"/></svg>',
  download:
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v11m0 0 4-4m-4 4-4-4"/><path d="M4 16.5v3.5h16v-3.5"/></svg>',
  video:
    '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3.5" y="6" width="12" height="12" rx="2.4"/><path d="m15.5 10 5-2.6v9.2l-5-2.6"/></svg>',
  cube:
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3 20 7.4v9.2L12 21l-8-4.4v-9.2z"/><path d="M12 3v18M4 7.4l8 4.4 8-4.4"/></svg>',
  refresh:
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 12a8 8 0 1 1-2.4-5.7"/><path d="M20 4v5h-5"/></svg>'
};

const state = {
  open: false,
  built: false,
  source: 'none', // none | kamera | dosya
  mediaKind: null, // video | fotograf
  file: null,
  fileUrl: null,
  stream: null,
  scanner: null,
  recorder: null,
  recorderChunks: null,
  recorderMime: null,
  videoBlob: null,
  cameraError: null,
  recording: false,
  busyStop: false,
  startedAt: 0,
  elapsedMs: 0,
  tickTimer: 0,
  sampleTimer: 0,
  arTimer: 0,
  frames: [],
  candidateCount: 0,
  maxSharpness: 0,
  lastKeepAt: -1,
  xr: { supported: false, running: false, path: 0, poses: 0, error: null },
  gps: { status: 'idle', location: null, error: null, promise: null },
  gpsPath: 0,
  gpsPoints: [],
  lastGPSPoint: null,
  gpsWatch: 0,
  poses: [],
  pathPoints: [],
  lastPose: null,
  currentPose: null,
  imu: { supported: false, active: false, steps: 0, walk: 0, startWalk: 0, pitch: null, heading: null, error: null },
  imuTracker: null,
  osm: { status: 'idle', nearest: null, list: [], error: null, promise: null },
  tracker: null,
  result: null,
  pkg: null,
  downloadUrls: [],
  sessionAt: null,
  caps: null
};

const callbacks = { onPreviewBox: null, onComplete: null, onOpen: null, onClose: null, onLaunch: null, container: null };
let ui = null;
let launchObserver = null;
let lastFocus = null;
let toastTimer = 0;

/* ------------------------------------------------------------------ yardımcı */

function esc(value) {
  return String(value == null ? '' : value).replace(/[&<>"']/g, (c) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;'
  }[c]));
}

function clamp(value, lo, hi) {
  return Math.min(hi, Math.max(lo, value));
}

function fmt(value, min = 1, max = 2) {
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  return n.toLocaleString('tr-TR', { minimumFractionDigits: min, maximumFractionDigits: max });
}


function fmtPercent(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  const p = n * 100;
  return `%${p.toLocaleString('tr-TR', { maximumFractionDigits: p >= 10 ? 0 : 1 })}`;
}

function timerText(ms) {
  const total = Math.max(0, Math.floor(ms / 1000));
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
}

function durationText(ms) {
  const total = Math.max(0, Math.round(ms / 1000));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return m > 0 ? `${m} dk ${String(s).padStart(2, '0')} sn` : `${s} sn`;
}

function stampText(date = new Date()) {
  return date.toLocaleString('tr-TR', {
    day: '2-digit', month: '2-digit', year: 'numeric', hour: '2-digit', minute: '2-digit'
  });
}

function fileStamp(date = new Date()) {
  const p = (n) => String(n).padStart(2, '0');
  return `${date.getFullYear()}${p(date.getMonth() + 1)}${p(date.getDate())}-${p(date.getHours())}${p(date.getMinutes())}`;
}

function num(...values) {
  for (const value of values) {
    if (typeof value === 'number' && Number.isFinite(value)) return value;
    if (typeof value === 'string' && value.trim()) {
      const n = Number(value.replace(',', '.').replace(/[^\d.+-]/g, ''));
      if (Number.isFinite(n)) return n;
    }
  }
  return null;
}

function pick(object, keys) {
  if (!object || typeof object !== 'object') return undefined;
  for (const key of keys) {
    if (object[key] !== undefined && object[key] !== null) return object[key];
  }
  return undefined;
}

async function attempt(variants) {
  let lastError = null;
  for (const variant of variants) {
    try {
      const value = await variant();
      if (value !== undefined && value !== null) return value;
    } catch (error) {
      lastError = error;
    }
  }
  if (lastError) console.info('[VideoFEM tarama] çağrı atlandı:', lastError.message || lastError);
  return null;
}

function withTimeout(promise, ms, label = 'işlem') {
  return Promise.race([
    Promise.resolve(promise),
    new Promise((_, reject) => setTimeout(() => reject(new Error(`${label} zaman aşımına uğradı.`)), ms))
  ]);
}

function safeCall(fn) {
  try {
    return fn();
  } catch (error) {
    console.info('[VideoFEM tarama]', error.message || error);
    return null;
  }
}

function vibrate(pattern) {
  try {
    if (navigator.vibrate) navigator.vibrate(pattern);
  } catch (error) {
    /* yoksay */
  }
}

/* -------------------------------------------------------------- stil enjekte */

function injectStyles() {
  if (document.getElementById(STYLE_ID)) return;
  const existing = document.querySelector('link[href*="scan-ui.css"]');
  if (existing) {
    existing.id = STYLE_ID;
    return;
  }
  const link = document.createElement('link');
  link.id = STYLE_ID;
  link.rel = 'stylesheet';
  link.href = CSS_URL;
  document.head.appendChild(link);
}

/* --------------------------------------------------------- başlatıcı düğme */

function launchButton() {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'vfscan-launch';
  button.setAttribute('aria-haspopup', 'dialog');
  button.setAttribute('aria-pressed', 'false');
  button.title = 'Bina videosu yükle veya çek';
  button.innerHTML = `${SVG.upload}<span>Video Yükle</span>`;
  button.addEventListener('click', () => {
    if (typeof callbacks.onLaunch === 'function') {
      callbacks.onLaunch();
      return;
    }
    openScanner().catch((error) => {
      console.error(error);
      toast('Tarama açılamadı. Sayfayı yenileyip yeniden deneyin.');
    });
  });
  return button;
}

function ensureLaunchButton() {
  if (document.querySelector('.vfscan-launch')) return;
  const host = document.querySelector('.bldgs') || document.querySelector('.top') || document.querySelector('header');
  if (!host) return;
  host.appendChild(launchButton());
}

function observeHeader() {
  if (launchObserver) return;
  const header = document.querySelector('.top') || document.querySelector('header');
  if (!header || typeof MutationObserver === 'undefined') return;
  launchObserver = new MutationObserver(() => {
    if (!document.querySelector('.vfscan-launch')) {
      ensureLaunchButton();
      const btn = document.querySelector('.vfscan-launch');
      if (btn) btn.setAttribute('aria-pressed', state.open ? 'true' : 'false');
    }
  });
  launchObserver.observe(header, { childList: true, subtree: true });
}

/* --------------------------------------------------------------------- DOM */

function buildDom() {
  if (state.built) return;
  state.built = true;

  const embedded = Boolean(callbacks.container);
  const modal = document.createElement('div');
  modal.className = embedded ? 'vfscan-modal vfscan-embedded' : 'vfscan-modal';
  modal.hidden = true;
  modal.setAttribute('aria-label', 'Kamera ile bina taraması');
  if (embedded) {
    modal.setAttribute('role', 'region');
  } else {
    modal.setAttribute('role', 'dialog');
    modal.setAttribute('aria-modal', 'true');
  }

  modal.innerHTML = `
    <div class="vfscan-shell">
      <header class="vfscan-head">
        <div class="vfscan-brand">
          <span class="vfscan-mark" aria-hidden="true">V</span>
          <div><b>Kamera ile Tara</b><small>Bina çevresinde 15-30 sn yürüyüş</small></div>
        </div>
        <div class="vfscan-pills" role="list">
          <span class="vfscan-pill" id="vf-pill-xr" role="listitem" data-state="busy">
            <span class="vfscan-dot" aria-hidden="true"></span>
            <span class="vfscan-pill__label">WebXR</span>
            <span class="vfscan-pill__val" id="vf-xr-val">Kontrol ediliyor…</span>
          </span>
          <span class="vfscan-pill vfscan-pill--osm" id="vf-pill-osm" role="listitem" data-state="busy">
            <span class="vfscan-dot" aria-hidden="true"></span>
            <span class="vfscan-pill__label">GPS + OSM Bina İzi</span>
            <span class="vfscan-pill__val" id="vf-osm-val">Konum bekleniyor…</span>
            <button type="button" class="vfscan-mini" id="vf-osm-btn">Otomatik bulma</button>
          </span>
          <span class="vfscan-pill" id="vf-pill-imu" role="listitem" data-state="busy">
            <span class="vfscan-dot" aria-hidden="true"></span>
            <span class="vfscan-pill__label">IMU</span>
            <span class="vfscan-pill__val" id="vf-imu-val">Kontrol ediliyor…</span>
          </span>
        </div>
        <button type="button" class="vfscan-close" id="vf-close" aria-label="Kamerayı kapat" title="Kapat">${SVG.close}</button>
      </header>

      <section class="vfscan-stage" id="vf-stage">
        <video class="vfscan-video" id="vf-video" autoplay muted playsinline></video>
        <img class="vfscan-still" id="vf-still" alt="Yüklenen fotoğraf" hidden>
        <canvas class="vfscan-ar" id="vf-ar" aria-hidden="true"></canvas>
        <div class="vfscan-reticle" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
        <div class="vfscan-scanline" aria-hidden="true"></div>
        <div class="vfscan-live" id="vf-live"><span class="vfscan-live__dot" aria-hidden="true"></span><span id="vf-live-text">Kamera açılıyor…</span></div>
        <div class="vfscan-rec-badge" aria-hidden="true">Kayıt</div>
        <div class="vfscan-guide" id="vf-guide">
          <span class="vfscan-guide__icon" aria-hidden="true"></span>
          <span class="vfscan-guide__text">
            <b id="vf-guide-title">Binanın etrafında yavaşça yürüyün (15-30 sn)</b>
            <small id="vf-guide-sub">Köşeleri kadrajda tutun; hızlı dönmeyin.</small>
          </span>
        </div>

        <div class="vfscan-fallback" id="vf-fallback" hidden>
          <div class="vfscan-fallback__card">
            <span class="vfscan-camicon" aria-hidden="true">${SVG.camera}</span>
            <h2 id="vf-fallback-title">Kamera açılamadı</h2>
            <p id="vf-fallback-msg">Kamera izni verilmedi veya cihazda kamera yok. Taramayı dosyadan sürdürebilirsiniz.</p>
            <div class="vfscan-fallback__actions">
              <label class="vfscan-upload">
                <input type="file" id="vf-file" class="vfscan-file" accept="video/*,image/*">
                <span>Video veya fotoğraf yükle</span>
              </label>
              <button type="button" class="vfscan-btn" id="vf-retry-cam">${SVG.refresh} Kamerayı yeniden dene</button>
            </div>
            <small class="vfscan-privacy">Dosyalar sunucuya yüklenmez; tarayıcıda kalır.</small>
            <small class="vfscan-fileinfo" id="vf-fileinfo"></small>
          </div>
        </div>
      </section>

      <footer class="vfscan-controls" id="vf-controls">
        <div class="vfscan-stats">
          <div class="vfscan-stat vfscan-stat--timer">
            <span class="vfscan-stat__v" id="vf-timer">0:00</span>
            <span class="vfscan-stat__k">Süre</span>
          </div>
          <div class="vfscan-stat">
            <span class="vfscan-stat__v" id="vf-keys">0</span>
            <span class="vfscan-stat__k">Keskin kare</span>
          </div>
          <div class="vfscan-stat">
            <span class="vfscan-stat__v" id="vf-path">0,0 m</span>
            <span class="vfscan-stat__k" id="vf-path-label">WebXR yolu</span>
          </div>
        </div>
        <button type="button" class="vfscan-rec" id="vf-rec" disabled>
          <span class="vfscan-rec__ring" aria-hidden="true"><span class="vfscan-rec__dot"></span></span>
          <span class="vfscan-rec__text">
            <b id="vf-rec-title">Kaydı Başlat</b>
            <small id="vf-rec-sub">Kamera hazır değil</small>
          </span>
        </button>
        <p class="vfscan-hint" id="vf-hint">Kamera izni verin veya bir dosya yükleyin.</p>
      </footer>

      <div class="vfscan-result" id="vf-result" hidden>
        <div class="vfscan-result__inner" id="vf-result-inner"></div>
      </div>
    </div>`;

  (callbacks.container || document.body).appendChild(modal);

  ui = {
    modal,
    stage: modal.querySelector('#vf-stage'),
    video: modal.querySelector('#vf-video'),
    still: modal.querySelector('#vf-still'),
    ar: modal.querySelector('#vf-ar'),
    close: modal.querySelector('#vf-close'),
    liveText: modal.querySelector('#vf-live-text'),
    guide: modal.querySelector('#vf-guide'),
    guideTitle: modal.querySelector('#vf-guide-title'),
    guideSub: modal.querySelector('#vf-guide-sub'),
    fallback: modal.querySelector('#vf-fallback'),
    fallbackTitle: modal.querySelector('#vf-fallback-title'),
    fallbackMsg: modal.querySelector('#vf-fallback-msg'),
    file: modal.querySelector('#vf-file'),
    fileInfo: modal.querySelector('#vf-fileinfo'),
    retryCam: modal.querySelector('#vf-retry-cam'),
    timer: modal.querySelector('#vf-timer'),
    keys: modal.querySelector('#vf-keys'),
    path: modal.querySelector('#vf-path'),
    pathLabel: modal.querySelector('#vf-path-label'),
    rec: modal.querySelector('#vf-rec'),
    recTitle: modal.querySelector('#vf-rec-title'),
    recSub: modal.querySelector('#vf-rec-sub'),
    hint: modal.querySelector('#vf-hint'),
    xrPill: modal.querySelector('#vf-pill-xr'),
    xrVal: modal.querySelector('#vf-xr-val'),
    osmPill: modal.querySelector('#vf-pill-osm'),
    osmVal: modal.querySelector('#vf-osm-val'),
    osmBtn: modal.querySelector('#vf-osm-btn'),
    imuPill: modal.querySelector('#vf-pill-imu'),
    imuVal: modal.querySelector('#vf-imu-val'),
    result: modal.querySelector('#vf-result'),
    resultInner: modal.querySelector('#vf-result-inner')
  };

  ui.close.addEventListener('click', () => closeScanner());
  ui.retryCam.addEventListener('click', () => retryCamera());
  ui.rec.addEventListener('click', () => toggleRecording());
  ui.osmBtn.addEventListener('click', () => findOsmBuilding(true));
  ui.file.addEventListener('change', (event) => {
    handleFile(event).catch((error) => {
      console.error(error);
      toast(error.message || 'Dosya açılamadı.');
    });
  });
  ui.video.addEventListener('playing', () => ui.stage.classList.add('is-live'));
  ui.video.addEventListener('error', () => {
    if (state.source === 'kamera') showFallback('Kamera akışı kesildi. Kamerayı yeniden deneyin veya dosya yükleyin.');
  });
  ui.resultInner.addEventListener('click', (event) => {
    const target = event.target.closest('[data-act]');
    if (!target) return;
    const action = target.getAttribute('data-act');
    if (action === 'close') closeScanner();
    if (action === 'retake') retake();
    if (action === 'download-package') downloadPackage();
    if (action === 'download-video') downloadVideo();
    if (action === 'preview') previewInScene();
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && state.open) closeScanner();
  });

  window.addEventListener('resize', () => {
    if (state.open && callbacks.container) fitEmbedded();
    if (state.open) drawAr();
  });

  refreshRecordButton();
}

/* ------------------------------------------------------------------ durum */

function toast(message) {
  if (!ui) return;
  let node = document.querySelector('.vfscan-toast');
  if (!node) {
    node = document.createElement('div');
    node.className = 'vfscan-toast';
    node.setAttribute('role', 'status');
    node.setAttribute('aria-live', 'polite');
    document.body.appendChild(node);
  }
  node.textContent = message;
  node.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { node.hidden = true; }, 4200);
}

function setPill(pill, valueNode, stateName, text, title) {
  if (!pill) return;
  pill.dataset.state = stateName;
  if (valueNode) valueNode.textContent = text;
  if (title !== undefined) pill.title = title;
}

function showFallback(message, title = 'Kamera açılamadı') {
  if (!ui) return;
  ui.fallback.hidden = false;
  ui.fallbackTitle.textContent = title;
  if (message) ui.fallbackMsg.textContent = message;
  ui.stage.classList.remove('is-live');
  ui.liveText.textContent = 'Kamera kapalı';
}

function hideFallback() {
  if (ui) ui.fallback.hidden = true;
}

function setHint(text, warn = false) {
  if (!ui) return;
  ui.hint.textContent = text;
  ui.hint.classList.toggle('vfscan-hint--warn', Boolean(warn));
}

function refreshRecordButton() {
  if (!ui) return;
  const ready =
    (state.source === 'kamera' && Boolean(state.stream)) ||
    (state.source === 'dosya' && Boolean(state.fileUrl));
  if (state.recording) {
    ui.rec.disabled = state.busyStop;
    ui.recTitle.textContent = 'Kaydı Bitir';
    ui.recSub.textContent = state.busyStop ? 'Ölçek hesaplanıyor…' : 'Bitir ve ölçeği hesapla';
    return;
  }
  ui.rec.disabled = !ready;
  ui.recTitle.textContent = 'Kaydı Başlat';
  ui.recSub.textContent = ready ? 'Bina çevresinde 15-30 sn' : 'Kamera veya dosya gerekli';
}

/* Gömülü bölüm (site içi #scan-section): tarayıcıyı, üstündeki mod çubuğu
   görünür kalacak şekilde görünür alana oturt. Body mobilde block olduğu
   için kapsayıcı kendiliğinden dolmaz; yüksekliği burada veriyoruz. */
function fitEmbedded() {
  const container = callbacks.container;
  if (!container) return;
  // Gömülü modda sayfa sahibi üstteki mod çubuğunu görünür tutar; yalnız
  // kalan görünür alanı tarayıcıya ver, sayfayı kendi kendine kaydırma.
  container.style.height = '0px';
  container.style.minHeight = '0px';
  const rect = container.getBoundingClientRect();
  const available = Math.round(window.innerHeight - Math.max(0, rect.top));
  const height = Math.max(360, Math.min(available, Math.round(window.innerHeight * 0.92)));
  container.style.height = `${height}px`;
  container.style.minHeight = `${height}px`;
  container.style.overflow = 'hidden';
}

function clearEmbeddedFit() {
  const container = callbacks.container;
  if (!container) return;
  container.style.height = '';
  container.style.minHeight = '';
  container.style.overflow = '';
}

/* ------------------------------------------------------------- oturum açma */

async function openScanner() {
  injectStyles();
  buildDom();
  if (state.open) return;

  state.open = true;
  state.sessionAt = new Date();
  lastFocus = document.activeElement;

  if (!callbacks.container) {
    document.documentElement.classList.add('vfscan-lock');
  }
  if (typeof callbacks.onOpen === 'function') callbacks.onOpen();
  // Kapsayıcı görünür olduktan sonra boyutlandır/kaydır.
  fitEmbedded();
  const launchBtn = document.querySelector('.vfscan-launch');
  if (launchBtn) launchBtn.setAttribute('aria-pressed', 'true');

  ui.modal.hidden = false;
  ui.close.focus({ preventScroll: true });
  // Gömülü modda gerçek yükseklik ancak katman göründükten sonra ölçülebilir
  // (üstteki mod çubuğu sarınca kapsayıcının tepesi değişir).
  if (callbacks.container) {
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(() => fitEmbedded());
    setTimeout(() => fitEmbedded(), 140);
  }

  resetSession(false);
  ui.result.hidden = true;
  ui.resultInner.replaceChildren();
  ui.stage.classList.remove('is-live', 'is-still');
  ui.liveText.textContent = 'Kamera açılıyor…';
  setHint('Kamera izni verin veya bir dosya yükleyin.');
  setPill(ui.xrPill, ui.xrVal, 'busy', 'Kontrol ediliyor…');
  setPill(ui.osmPill, ui.osmVal, 'busy', 'Konum bekleniyor…');
  setPill(ui.imuPill, ui.imuVal, 'Kontrol ediliyor…');
  ui.osmBtn.disabled = false;
  ui.osmBtn.textContent = 'Otomatik bulma';
  refreshRecordButton();

  // iOS 13+: sensör izni kullanıcı hareketiyle istenmeli. İlk await'ten önce başlat.
  startImu();
  checkXrSupport();

  startCamera();
  locate().then(() => findOsmBuilding(false));

  detectCapabilities()
    .then((caps) => { state.caps = caps || null; })
    .catch(() => {});
}

function closeScanner() {
  if (!state.open) return;
  if (state.recording) abortRecording();
  state.open = false;

  releaseCamera();
  stopTracker();
  stopImu();
  stopGpsWatch();
  stopSampleLoop();
  stopTickLoop();
  stopArLoop();

  if (ui) {
    ui.modal.hidden = true;
    ui.result.hidden = true;
    ui.resultInner.replaceChildren();
    ui.stage.classList.remove('is-live', 'is-recording', 'is-still');
    try { ui.video.pause(); } catch (error) { /* yoksay */ }
  }

  document.documentElement.classList.remove('vfscan-lock');
  clearEmbeddedFit();
  const launchBtn = document.querySelector('.vfscan-launch');
  if (launchBtn) launchBtn.setAttribute('aria-pressed', 'false');
  if (typeof callbacks.onClose === 'function') callbacks.onClose();

  resetSession(true);
  if (lastFocus && lastFocus.focus) {
    try { lastFocus.focus({ preventScroll: true }); } catch (error) { /* yoksay */ }
  }
}

function resetSession(revoke) {
  stopSampleLoop();
  stopTickLoop();
  stopArLoop();
  stopGpsWatch();
  if (revoke) {
    if (state.fileUrl) URL.revokeObjectURL(state.fileUrl);
    state.downloadUrls.forEach((url) => URL.revokeObjectURL(url));
  }
  state.downloadUrls = [];
  state.file = null;
  state.fileUrl = null;
  state.mediaKind = null;
  state.videoBlob = null;
  state.frames = [];
  state.candidateCount = 0;
  state.maxSharpness = 0;
  state.lastKeepAt = -1;
  state.elapsedMs = 0;
  state.xr.path = 0;
  state.xr.running = false;
  state.xr.poses = 0;
  state.gpsPath = 0;
  state.gpsPoints = [];
  state.lastGPSPoint = null;
  state.poses = [];
  state.pathPoints = [];
  state.lastPose = null;
  state.currentPose = null;
  state.osm = { status: 'idle', nearest: null, list: [], error: null, promise: null };
  state.gps = { status: 'idle', location: null, error: null, promise: null };
  state.imu.walk = 0;
  state.imu.startWalk = 0;
  state.result = null;
  state.pkg = null;
  state.caps = null;
  if (revoke) {
    state.source = 'none';
    state.stream = null;
    state.cameraError = null;
  }
  if (ui) {
    try {
      ui.video.srcObject = null;
      ui.video.removeAttribute('src');
      ui.video.load();
    } catch (error) { /* yoksay */ }
    ui.still.hidden = true;
    ui.still.removeAttribute('src');
    ui.timer.textContent = '0:00';
    ui.keys.textContent = '0';
    ui.path.textContent = '0,0 m';
    ui.pathLabel.textContent = 'WebXR yolu';
    ui.fallback.hidden = true;
    ui.fileInfo.textContent = '';
    ui.file.value = '';
    ui.guide.classList.remove('is-recording');
    ui.guideTitle.textContent = 'Binanın etrafında yavaşça yürüyün (15-30 sn)';
    ui.guideSub.textContent = 'Köşeleri kadrajda tutun; hızlı dönmeyin.';
    ui.rec.classList.remove('is-recording');
  }
  clearArCanvas();
  refreshRecordButton();
}

function retake() {
  if (!state.open) return;
  if (state.recording) abortRecording();
  stopTracker();
  const hadFile = Boolean(state.file);

  state.frames = [];
  state.candidateCount = 0;
  state.maxSharpness = 0;
  state.lastKeepAt = -1;
  state.elapsedMs = 0;
  state.xr.path = 0;
  state.gpsPath = 0;
  state.gpsPoints = [];
  state.lastGPSPoint = null;
  state.poses = [];
  state.pathPoints = [];
  state.lastPose = null;
  state.imu.walk = 0;
  state.result = null;
  state.pkg = null;
  state.videoBlob = null;
  state.downloadUrls.forEach((url) => URL.revokeObjectURL(url));
  state.downloadUrls = [];
  if (ui) {
    ui.result.hidden = true;
    ui.resultInner.replaceChildren();
    ui.timer.textContent = '0:00';
    ui.keys.textContent = '0';
    ui.path.textContent = '0,0 m';
    ui.stage.classList.remove('is-recording');
    ui.rec.classList.remove('is-recording');
  }
  clearArCanvas();
  if (!hadFile) {
    state.source = 'kamera';
    startCamera();
  } else {
    hideFallback();
  }
  setHint('Yeni tarama hazır. Kaydı başlatın.');
  refreshRecordButton();
}

/* ---------------------------------------------------------------- kamera */

async function startCamera() {
  if (!ui || !state.open) return;
  if (state.source === 'dosya' && state.fileUrl) return;
  if (state.source === 'kamera' && state.stream) {
    attachStream(state.stream);
    return;
  }

  state.source = 'kamera';
  state.mediaKind = 'video';
  ui.video.hidden = false;
  ui.stage.classList.remove('is-still');
  ui.still.hidden = true;
  ui.fallback.hidden = true;
  ui.liveText.textContent = 'Kamera açılıyor…';
  refreshRecordButton();

  let scanner = null;
  let stream = null;

  // Önce kamera modülü: izin mesajları ve arka kamera geri dönüşü orada.
  try {
    scanner = new CameraScanner({ video: ui.video });
    const info = await withTimeout(scanner.start(ui.video), 12000, 'Kamera izni');
    stream = scanner.stream || (info && info.track && info.track.stream) || ui.video.srcObject;
  } catch (error) {
    state.cameraError = (error && (error.code || error.name)) || 'error';
    if (scanner) safeCall(() => scanner.stop());
    scanner = null;
    stream = null;
  }

  if (!stream) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      state.cameraError = 'unsupported';
      showFallback('Bu tarayıcı kamera erişimini desteklemiyor. Dosya yükleyerek devam edebilirsiniz.', 'Kamera desteklenmiyor');
      refreshRecordButton();
      return;
    }
    try {
      stream = await withTimeout(
        navigator.mediaDevices.getUserMedia({
          audio: false,
          video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 } }
        }),
        12000,
        'Kamera izni'
      );
    } catch (error) {
      state.cameraError = (error && error.name) || 'error';
      showFallback(cameraErrorMessage(error));
      setHint('Kamera açılamadı · dosya yükleyin veya yeniden deneyin.', true);
      refreshRecordButton();
      return;
    }
  }

  state.scanner = scanner;
  state.stream = stream;
  state.cameraError = null;
  attachStream(stream);
  hideFallback();
  setHint('Kamera hazır. Kaydı başlatın; binanın etrafında yavaşça yürüyün.');
  refreshRecordButton();
}

function attachStream(stream) {
  if (!ui) return;
  try {
    ui.video.hidden = false;
    if (ui.video.srcObject !== stream) ui.video.srcObject = stream;
    ui.video.muted = true;
    ui.video.playsInline = true;
    const play = ui.video.play();
    if (play && play.catch) play.catch(() => {});
    ui.stage.classList.add('is-live');
    ui.stage.classList.remove('is-still');
    const track = stream && stream.getVideoTracks ? stream.getVideoTracks()[0] : null;
    ui.liveText.textContent = track && track.label ? `Canlı kamera · ${track.label}` : 'Canlı kamera · arka kamera';
  } catch (error) {
    showFallback('Kamera görüntüsü başlatılamadı. Dosya yükleyerek devam edebilirsiniz.');
  }
}

function releaseCamera() {
  if (state.scanner && typeof state.scanner.stop === 'function') {
    const scanner = state.scanner;
    state.scanner = null;
    Promise.resolve(safeCall(() => scanner.stop())).catch(() => {});
  }
  if (state.stream) {
    try { state.stream.getTracks().forEach((track) => track.stop()); } catch (error) { /* yoksay */ }
  }
  state.stream = null;
  if (ui) {
    try {
      ui.video.pause();
      ui.video.srcObject = null;
    } catch (error) { /* yoksay */ }
    ui.stage.classList.remove('is-live');
  }
}

function cameraErrorMessage(error) {
  const name = (error && error.name) || '';
  const code = (error && error.code) || '';
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError' || name === 'SecurityError' || code === 'permission-denied') {
    return 'Kamera izni verilmedi. Taramayı dosyadan sürdürebilirsiniz.';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError' || name === 'OverconstrainedError' || code === 'unsupported') {
    return 'Kamera bulunamadı. Dosya yükleyerek devam edebilirsiniz.';
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return 'Kamera başka bir uygulama tarafından kullanılıyor. Dosya yükleyerek devam edebilirsiniz.';
  }
  if (error && error.message) return `${error.message} Dosya yükleyerek devam edebilirsiniz.`;
  return 'Kamera açılamadı. Dosya yükleyerek devam edebilirsiniz.';
}

async function retryCamera() {
  if (state.fileUrl) {
    URL.revokeObjectURL(state.fileUrl);
    state.file = null;
    state.fileUrl = null;
    state.mediaKind = null;
    ui.still.hidden = true;
    ui.still.removeAttribute('src');
    ui.stage.classList.remove('is-still');
    ui.video.removeAttribute('src');
    ui.video.load();
    ui.file.value = '';
    ui.fileInfo.textContent = '';
  }
  releaseCamera();
  state.source = 'kamera';
  await startCamera();
}

/* ------------------------------------------------------------ dosya yedeği */

async function handleFile(event) {
  const file = event.target.files && event.target.files[0];
  if (!file) return;
  if (file.size > 500 * 1024 * 1024) throw new Error('Dosya 500 MB sınırını aşıyor.');
  const isVideo = file.type.startsWith('video/');
  const isImage = file.type.startsWith('image/');
  if (!isVideo && !isImage) throw new Error('Video veya fotoğraf seçin.');

  releaseCamera();
  stopTracker();
  if (state.fileUrl) URL.revokeObjectURL(state.fileUrl);
  state.file = file;
  state.fileUrl = URL.createObjectURL(file);
  state.mediaKind = isVideo ? 'video' : 'fotograf';
  state.source = 'dosya';
  ui.fileInfo.textContent = `${file.name} · ${(file.size / (1024 * 1024)).toLocaleString('tr-TR', { maximumFractionDigits: 1 })} MB`;

  if (isVideo) {
    hideFallback();
    ui.still.hidden = true;
    ui.stage.classList.remove('is-still');
    ui.video.hidden = false;
    ui.video.loop = true;
    ui.video.muted = true;
    ui.video.playsInline = true;
    ui.video.src = state.fileUrl;
    ui.video.load();
    try {
      await withTimeout(new Promise((resolve, reject) => {
        const ok = () => { cleanup(); resolve(); };
        const fail = () => { cleanup(); reject(new Error('Video açılamadı; MP4 (H.264) veya WebM deneyin.')); };
        const cleanup = () => {
          ui.video.removeEventListener('loadeddata', ok);
          ui.video.removeEventListener('error', fail);
        };
        ui.video.addEventListener('loadeddata', ok);
        ui.video.addEventListener('error', fail);
      }), 15000, 'Video');
      ui.stage.classList.add('is-live');
      ui.liveText.textContent = `Yüklenen video · ${file.name}`;
      const play = ui.video.play();
      if (play && play.catch) play.catch(() => {});
      setHint('Yüklenen video hazır. Kaydı başlatın; kareler bu videodan seçilir.');
    } catch (error) {
      toast(error.message);
      showFallback(error.message);
      state.source = 'none';
    }
  } else {
    hideFallback();
    ui.video.pause();
    ui.video.removeAttribute('src');
    ui.video.load();
    ui.video.hidden = true;
    ui.stage.classList.remove('is-live');
    ui.stage.classList.add('is-still');
    ui.still.src = state.fileUrl;
    ui.still.hidden = false;
    ui.liveText.textContent = `Yüklenen fotoğraf · ${file.name}`;
    setHint('Fotoğraf hazır. Kaydı başlatın; ölçek tek kareyle çıkarılır.');
  }
  refreshRecordButton();
}

/* ------------------------------------------------------------------ kayıt */

async function toggleRecording() {
  if (!state.open || state.busyStop) return;
  if (state.recording) await finishRecording();
  else await beginRecording();
}

async function beginRecording() {
  if (!ui) return;
  if (!((state.source === 'kamera' && state.stream) || (state.source === 'dosya' && state.fileUrl))) {
    toast('Önce kamera izni verin veya bir dosya yükleyin.');
    return;
  }

  state.recording = true;
  state.busyStop = false;
  state.startedAt = performance.now();
  state.elapsedMs = 0;
  state.frames = [];
  state.candidateCount = 0;
  state.maxSharpness = 0;
  state.lastKeepAt = -1;
  state.xr.path = 0;
  state.xr.poses = 0;
  state.gpsPath = 0;
  state.gpsPoints = [];
  state.pathPoints = [];
  state.lastPose = null;
  state.currentPose = null;
  state.lastGPSPoint = null;
  state.poses = [];
  state.videoBlob = null;
  state.imu.startWalk = state.imu.walk;
  state.downloadUrls.forEach((url) => URL.revokeObjectURL(url));
  state.downloadUrls = [];

  ui.result.hidden = true;
  ui.resultInner.replaceChildren();
  ui.guide.classList.add('is-recording');
  ui.rec.classList.add('is-recording');
  ui.stage.classList.add('is-recording');
  ui.guideTitle.textContent = 'Binanın etrafında yavaşça yürüyün (15-30 sn)';
  ui.guideSub.textContent = 'Kayıt sürüyor · köşeleri kadrajda tutun.';
  ui.timer.textContent = '0:00';
  ui.keys.textContent = '0';
  ui.path.textContent = '0,0 m';
  ui.pathLabel.textContent = currentPathLabel();
  setHint('Kayıt sürüyor. Binanın etrafında yavaş ve sabit adımlarla yürüyün.', false);
  refreshRecordButton();
  vibrate(35);

  if (state.mediaKind === 'video' && state.source === 'kamera' && state.stream) {
    startRecorder(state.stream);
  } else if (state.mediaKind === 'video' && state.source === 'dosya') {
    try {
      ui.video.currentTime = 0;
      const play = ui.video.play();
      if (play && play.catch) play.catch(() => {});
    } catch (error) { /* yoksay */ }
  }

  if (state.mediaKind === 'fotograf' && state.source === 'dosya') captureStillFrame();

  await startTracker();
  startGpsWatch();
  startTickLoop();
  startSampleLoop();
  startArLoop();
}

function abortRecording() {
  state.recording = false;
  state.busyStop = true;
  stopSampleLoop();
  stopTickLoop();
  stopArLoop();
  stopGpsWatch();
  stopTracker();
  stopRecorder(false);
  if (ui) {
    ui.stage.classList.remove('is-recording');
    ui.rec.classList.remove('is-recording');
    ui.guide.classList.remove('is-recording');
    ui.guideSub.textContent = 'Köşeleri kadrajda tutun; hızlı dönmeyin.';
    refreshRecordButton();
  }
  state.busyStop = false;
}

async function finishRecording() {
  if (!state.recording || state.busyStop) return;
  state.recording = false;
  state.busyStop = true;
  state.elapsedMs = Math.max(0, performance.now() - state.startedAt);
  stopSampleLoop();
  stopTickLoop();
  stopArLoop();
  stopGpsWatch();
  await stopTracker();
  const recorded = await stopRecorder();
  state.videoBlob = recorded;
  state.imu.walk = Math.max(0, state.imu.walk - state.imu.startWalk);

  if (ui) {
    ui.stage.classList.remove('is-recording');
    ui.rec.classList.remove('is-recording');
    ui.guide.classList.remove('is-recording');
    ui.guideSub.textContent = 'Köşeleri kadrajda tutun; hızlı dönmeyin.';
    ui.recTitle.textContent = 'Kaydı Bitir';
    ui.recSub.textContent = 'Ölçek hesaplanıyor…';
    ui.rec.disabled = true;
    ui.timer.textContent = timerText(state.elapsedMs);
  }
  vibrate([35, 40, 35]);
  if (state.elapsedMs < 2500) toast('Kayıt kısa sürdü; ölçek güvenilirliği düşük olabilir.');

  if (state.source === 'dosya' && state.mediaKind === 'video') {
    try { ui.video.pause(); } catch (error) { /* yoksay */ }
  }
  // Sonuç ekranı açıkken kamera akışını bırak (pil); "Yeniden tara" yeniden açar.
  if (state.source === 'kamera') releaseCamera();

  ui.result.hidden = false;
  ui.resultInner.innerHTML = `
    <div class="vfscan-result__inner">
      <div class="vfscan-processing">
        <span class="vfscan-spinner" aria-hidden="true"></span>
        <span>Kareler seçiliyor ve ölçek hesaplanıyor…</span>
      </div>
    </div>`;

  if (state.osm.status === 'loading' && state.osm.promise) {
    try { await withTimeout(state.osm.promise, 9000, 'OSM araması'); } catch (error) { /* yoksay */ }
  }

  pruneFrames();
  const pkg = await buildPackage();
  state.pkg = pkg;
  state.result = packageToResult(pkg);
  renderResult(state.result);
  state.busyStop = false;

  if (typeof callbacks.onComplete === 'function') {
    try {
      callbacks.onComplete(pkg);
    } catch (error) {
      console.error('[VideoFEM tarama] onComplete hatası:', error);
    }
  }
}

/* -------------------------------------------------------------- kayıt döngü */

function startTickLoop() {
  stopTickLoop();
  state.tickTimer = setInterval(() => {
    if (!state.recording) return;
    state.elapsedMs = Math.max(0, performance.now() - state.startedAt);
    ui.timer.textContent = timerText(state.elapsedMs);
    ui.path.textContent = `${fmt(displayPath(), 1, 1)} m`;
    ui.keys.textContent = String(state.frames.length);
  }, 120);
}

function stopTickLoop() {
  if (state.tickTimer) {
    clearInterval(state.tickTimer);
    state.tickTimer = 0;
  }
}

function displayPath() {
  return Math.max(state.xr.path, state.gpsPath, state.imu.walk || 0);
}

function currentPathLabel() {
  if (state.xr.running) return 'WebXR yolu';
  if (state.gpsPath > 0) return 'GPS yolu';
  if (state.imu.walk > 0) return 'IMU yürüyüşü';
  return 'WebXR yolu';
}

function startSampleLoop() {
  stopSampleLoop();
  if (state.mediaKind === 'fotograf') return;
  state.sampleTimer = setInterval(() => sampleVideoFrame(), SAMPLE_MS);
  sampleVideoFrame();
}

function stopSampleLoop() {
  if (state.sampleTimer) {
    clearInterval(state.sampleTimer);
    state.sampleTimer = 0;
  }
}

function startArLoop() {
  stopArLoop();
  state.arTimer = setInterval(() => {
    if (!state.recording) return;
    samplePose();
    drawAr();
  }, 250);
  drawAr();
}

function stopArLoop() {
  if (state.arTimer) {
    clearInterval(state.arTimer);
    state.arTimer = 0;
  }
}

/* --------------------------------------------------------------- kare seçimi */

const grayCanvas = document.createElement('canvas');
const grayCtx = grayCanvas.getContext('2d', { willReadFrequently: true });
const thumbCanvas = document.createElement('canvas');
const thumbCtx = thumbCanvas.getContext('2d');

function videoReady() {
  const video = ui && ui.video;
  return Boolean(video && video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0);
}

function laplacianVariance(source, sw, sh) {
  const w = 96;
  const h = Math.max(32, Math.round((w * sh) / sw));
  grayCanvas.width = w;
  grayCanvas.height = h;
  try {
    grayCtx.drawImage(source, 0, 0, w, h);
    const data = grayCtx.getImageData(0, 0, w, h).data;
    const gray = new Float32Array(w * h);
    for (let i = 0; i < gray.length; i++) {
      const o = i * 4;
      gray[i] = 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2];
    }
    let sum = 0;
    let sumSq = 0;
    let n = 0;
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const idx = y * w + x;
        const lap = 4 * gray[idx] - gray[idx - 1] - gray[idx + 1] - gray[idx - w] - gray[idx + w];
        sum += lap;
        sumSq += lap * lap;
        n++;
      }
    }
    if (!n) return 0;
    const mean = sum / n;
    return Math.max(0, sumSq / n - mean * mean) / (255 * 255);
  } catch (error) {
    return 0;
  }
}

function thumbnail(source, sw, sh) {
  const w = Math.min(360, sw);
  const h = Math.max(1, Math.round((w * sh) / sw));
  thumbCanvas.width = w;
  thumbCanvas.height = h;
  try {
    thumbCtx.drawImage(source, 0, 0, w, h);
    return thumbCanvas.toDataURL('image/jpeg', 0.55);
  } catch (error) {
    return null;
  }
}

function sampleVideoFrame() {
  if (!state.recording || !videoReady()) return;
  const sharp = laplacianVariance(ui.video, ui.video.videoWidth, ui.video.videoHeight);
  state.candidateCount += 1;
  state.maxSharpness = Math.max(state.maxSharpness, sharp);
  const threshold = Math.max(MIN_SHARPNESS, state.maxSharpness * 0.42);
  const t = Math.max(0, performance.now() - state.startedAt) / 1000;
  const gap = t - state.lastKeepAt;
  if (state.frames.length < MAX_FRAMES && sharp >= threshold && (gap >= 0.28 || state.lastKeepAt < 0)) {
    const image = thumbnail(ui.video, ui.video.videoWidth, ui.video.videoHeight);
    if (image) {
      state.frames.push({
        t,
        sharpness: sharp,
        width: ui.video.videoWidth,
        height: ui.video.videoHeight,
        thumb: image,
        pose: clonePose(state.currentPose)
      });
      state.lastKeepAt = t;
      ui.keys.textContent = String(state.frames.length);
    }
  }
}

function captureStillFrame() {
  if (!ui || !ui.still || !ui.still.complete) return;
  const width = ui.still.naturalWidth || ui.still.width;
  const height = ui.still.naturalHeight || ui.still.height;
  if (!width || !height) return;
  const sharp = laplacianVariance(ui.still, width, height);
  state.maxSharpness = Math.max(state.maxSharpness, sharp);
  const image = thumbnail(ui.still, width, height);
  if (image) {
    state.frames.push({ t: 0, sharpness: sharp, width, height, thumb: image, pose: null });
    ui.keys.textContent = '1';
  }
}

function pruneFrames() {
  if (state.frames.length <= MAX_FRAMES) {
    state.frames.sort((a, b) => a.t - b.t);
    return;
  }
  const ranked = state.frames.slice().sort((a, b) => b.sharpness - a.sharpness);
  const accepted = [];
  for (const frame of ranked) {
    if (accepted.length >= MAX_FRAMES) break;
    if (accepted.every((other) => Math.abs(other.t - frame.t) >= 0.3)) accepted.push(frame);
  }
  accepted.sort((a, b) => a.t - b.t);
  state.frames = accepted;
}

/* ------------------------------------------------------------ MediaRecorder */

function startRecorder(stream) {
  stopRecorder(false);
  if (typeof window.MediaRecorder === 'undefined') {
    console.info('[VideoFEM tarama] MediaRecorder desteklenmiyor; video indirme kapalı.');
    return;
  }
  const types = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm', 'video/mp4'];
  const mimeType = types.find((type) => {
    try { return window.MediaRecorder.isTypeSupported && window.MediaRecorder.isTypeSupported(type); }
    catch (error) { return false; }
  });
  try {
    const recorder = mimeType
      ? new window.MediaRecorder(stream, { mimeType, videoBitsPerSecond: 4000000 })
      : new window.MediaRecorder(stream);
    const chunks = [];
    state.recorderChunks = chunks;
    state.recorderMime = recorder.mimeType || mimeType || 'video/webm';
    recorder.addEventListener('dataavailable', (event) => {
      if (event.data && event.data.size) chunks.push(event.data);
    });
    recorder.addEventListener('error', (event) => {
      console.info('[VideoFEM tarama] Kayıt hatası:', (event && event.error) || event);
    });
    state.recorder = recorder;
    recorder.start(1000);
  } catch (error) {
    console.info('[VideoFEM tarama] Video kaydı başlatılamadı:', error.message || error);
    state.recorder = null;
  }
}

function stopRecorder(wait = true) {
  const recorder = state.recorder;
  if (!recorder) return Promise.resolve(null);
  state.recorder = null;
  const build = () => {
    const chunks = state.recorderChunks || [];
    return chunks.length ? new Blob(chunks, { type: state.recorderMime || 'video/webm' }) : null;
  };
  if (recorder.state === 'inactive') return Promise.resolve(build());
  const done = new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      resolve(build());
    };
    recorder.addEventListener('stop', finish, { once: true });
    setTimeout(finish, 2500);
  });
  try { recorder.stop(); } catch (error) { console.info('[VideoFEM tarama] Kayıt durdurulamadı:', error.message || error); }
  return wait ? done : Promise.resolve(null);
}

/* ------------------------------------------------------------------- WebXR */

async function checkXrSupport() {
  if (!state.open) return;
  let supported = false;
  try {
    supported = Boolean(await withTimeout(checkWebXRSupport(), 4000, 'WebXR kontrolü'));
  } catch (error) {
    supported = false;
  }
  state.xr.supported = supported;
  if (supported) {
    setPill(ui.xrPill, ui.xrVal, 'warn', 'Aktif', 'WebXR destekleniyor; AR oturumu kayıtla başlatılır.');
  } else {
    setPill(ui.xrPill, ui.xrVal, 'off', 'Desteklenmiyor', 'Bu tarayıcı/cihaz WebXR AR oturumunu desteklemiyor; GPS yolu kullanılır.');
  }
  ui.pathLabel.textContent = currentPathLabel();
}

async function startTracker() {
  if (!state.xr.supported || state.tracker) return;
  try {
    const tracker = new WebXRTracker({
      onPose: () => {
        state.xr.poses += 1;
        state.xr.path = Math.max(state.xr.path, tracker.getStats().pathLengthM || 0);
      }
    });
    state.tracker = tracker;
    await withTimeout(tracker.start(ui && ui.modal), 10000, 'WebXR oturumu');
    state.xr.running = true;
    state.xr.error = null;
    setPill(ui.xrPill, ui.xrVal, 'ok', 'Aktif', 'WebXR oturumu açık; konumlar metre cinsinden.');
    ui.pathLabel.textContent = 'WebXR yolu';
  } catch (error) {
    state.xr.running = false;
    state.xr.error = (error && error.message) || String(error);
    console.info('[VideoFEM tarama] WebXR izleyici başlatılamadı:', state.xr.error);
    setPill(ui.xrPill, ui.xrVal, 'warn', 'Aktif', 'WebXR destekleniyor; oturum açılamadı, GPS yolu kullanılır.');
    if (state.tracker) safeCall(() => state.tracker.stop());
    state.tracker = null;
  }
}

async function stopTracker() {
  const tracker = state.tracker;
  state.tracker = null;
  state.xr.running = false;
  if (tracker && typeof tracker.stop === 'function') {
    try { await tracker.stop(); } catch (error) { /* yoksay */ }
  }
  if (state.open && state.xr.supported) {
    setPill(ui.xrPill, ui.xrVal, 'warn', 'Aktif', 'WebXR destekleniyor; kayıtla birlikte başlatılır.');
  }
}

/** WebXRTracker.getPose(): { pos:[x,y,z], quat:[x,y,z,w], distance } */
function posePosition(pose) {
  if (!pose) return null;
  const arrayLike = (value) =>
    Array.isArray(value) && value.length >= 3 &&
    Number.isFinite(Number(value[0])) && Number.isFinite(Number(value[1])) && Number.isFinite(Number(value[2]));
  const pos = arrayLike(pose.pos)
    ? pose.pos
    : arrayLike(pose.position)
      ? pose.position
      : arrayLike(pose.translation)
        ? pose.translation
        : null;
  if (pos) return { x: Number(pos[0]), y: Number(pos[1]), z: Number(pos[2]) };
  const p = pose.position || pose.pos || pose.translation;
  if (p && typeof p === 'object' && !Array.isArray(p)) {
    const x = num(p.x);
    const y = num(p.y);
    const z = num(p.z);
    if (x !== null && y !== null && z !== null) return { x, y, z };
  }
  if (Array.isArray(pose) && pose.length >= 3) return { x: Number(pose[0]), y: Number(pose[1]), z: Number(pose[2]) };
  return null;
}

function poseRotation(pose) {
  if (!pose) return null;
  const q = Array.isArray(pose.quat) && pose.quat.length >= 4 ? pose.quat : null;
  if (q) {
    const [x, y, z, w] = q.map(Number);
    if ([x, y, z, w].every(Number.isFinite)) return { x, y, z, w };
  }
  const o = pose.orientation || pose.quaternion || pose.rot;
  if (o && typeof o === 'object') {
    const x = num(o.x);
    const y = num(o.y);
    const z = num(o.z);
    const w = num(o.w);
    if (x !== null && y !== null && z !== null && w !== null) return { x, y, z, w };
  }
  return null;
}

function clonePose(pose) {
  if (!pose) return null;
  return { t: pose.t, x: pose.x, y: pose.y, z: pose.z, qx: pose.qx, qy: pose.qy, qz: pose.qz, qw: pose.qw };
}

function samplePose() {
  if (!state.xr.running || !state.tracker) return;
  const raw = safeCall(() => (typeof state.tracker.getPose === 'function' ? state.tracker.getPose() : null));
  const pos = posePosition(raw);
  if (!pos) return;
  const rot = poseRotation(raw);
  const pose = {
    t: Math.max(0, performance.now() - state.startedAt) / 1000,
    x: pos.x,
    y: pos.y,
    z: pos.z,
    qx: rot ? rot.x : null,
    qy: rot ? rot.y : null,
    qz: rot ? rot.z : null,
    qw: rot ? rot.w : null
  };
  const stats = safeCall(() => (typeof state.tracker.getStats === 'function' ? state.tracker.getStats() : null));
  if (stats && Number.isFinite(stats.pathLengthM)) {
    state.xr.path = Math.max(state.xr.path, stats.pathLengthM);
  }
  if (raw && Number.isFinite(raw.distance)) {
    state.xr.path = Math.max(state.xr.path, raw.distance);
  }
  state.xr.poses += 1;
  state.lastPose = pose;
  state.currentPose = pose;
  state.poses.push(pose);
  if (state.poses.length > 900) state.poses.shift();
  if (state.pathPoints.length < 700) state.pathPoints.push({ x: pose.x, z: pose.z, src: 'xr' });
  if (ui) {
    ui.path.textContent = `${fmt(displayPath(), 1, 1)} m`;
    ui.pathLabel.textContent = 'WebXR yolu';
  }
}

/* --------------------------------------------------------------------- IMU */

function startImu() {
  if (state.imuTracker) return;
  if (typeof ImuTracker.isSupported === 'function' && !ImuTracker.isSupported()) {
    state.imu.supported = false;
    setPill(ui.imuPill, ui.imuVal, 'off', 'Desteklenmiyor', 'Bu cihaz/tarayıcı hareket sensörü verisi vermiyor.');
    return;
  }
  try {
    const tracker = new ImuTracker({
      onUpdate: (snapshot) => {
        state.imu.active = Boolean(snapshot && snapshot.active);
        state.imu.steps = snapshot && Number.isFinite(snapshot.steps) ? snapshot.steps : state.imu.steps;
        state.imu.walk = snapshot && Number.isFinite(snapshot.distanceM)
          ? snapshot.distanceM
          : snapshot && Number.isFinite(snapshot.walkingDistanceM)
            ? snapshot.walkingDistanceM
            : state.imu.walk;
        if (snapshot && Number.isFinite(snapshot.pitchDeg)) state.imu.pitch = snapshot.pitchDeg;
        if (snapshot && Number.isFinite(snapshot.headingDeg)) state.imu.heading = snapshot.headingDeg;
        if (!ui) return;
        const ok = snapshot && (snapshot.orientationAvailable || snapshot.motionAvailable || snapshot.active);
        if (ok) {
          setPill(ui.imuPill, ui.imuVal, 'ok', 'Aktif', `${state.imu.steps} adım · ${fmt(state.imu.walk, 1, 1)} m`);
        }
      }
    });
    state.imuTracker = tracker;
    // start() izinleri ister (iOS'ta kullanıcı hareketi içinde olmalı).
    Promise.resolve(tracker.start()).then((snapshot) => {
      state.imu.supported = true;
      state.imu.active = Boolean(snapshot && snapshot.active);
      if (Number.isFinite(snapshot && snapshot.distanceM)) state.imu.walk = snapshot.distanceM;
      if (Number.isFinite(snapshot && snapshot.pitchDeg)) state.imu.pitch = snapshot.pitchDeg;
      if (ui) {
        setPill(
          ui.imuPill,
          ui.imuVal,
          'ok',
          'Aktif',
          snapshot && snapshot.permission
            ? `Hareket sensörü açık · ${state.imu.steps} adım`
            : 'Hareket sensörü açık.'
        );
        ui.pathLabel.textContent = currentPathLabel();
      }
    }).catch((error) => {
      state.imu.error = (error && (error.code || error.message)) || 'error';
      const permission = state.imu.error === 'permission-denied' || state.imu.error === 'NotAllowedError';
      if (ui) {
        setPill(
          ui.imuPill,
          ui.imuVal,
          'off',
          permission ? 'İzin yok' : 'Desteklenmiyor',
          permission ? 'Hareket sensörü izni verilmedi.' : 'Hareket sensörü başlatılamadı.'
        );
      }
      state.imuTracker = null;
    });
  } catch (error) {
    state.imuTracker = null;
    setPill(ui.imuPill, ui.imuVal, 'off', 'Desteklenmiyor', 'Hareket sensörü başlatılamadı.');
  }
}

function stopImu() {
  const tracker = state.imuTracker;
  state.imuTracker = null;
  if (tracker && typeof tracker.stop === 'function') {
    try { tracker.stop(); } catch (error) { /* yoksay */ }
  }
}

/* --------------------------------------------------------------------- GPS */

function normalizeLocation(raw) {
  if (!raw) return null;
  const coords = raw.coords || raw.konum || raw.location || raw;
  let lat = num(pick(coords, ['lat', 'latitude', 'enlem']));
  let lon = num(pick(coords, ['lon', 'lng', 'longitude', 'boylam']));
  if (lat === null && Array.isArray(coords)) {
    lat = num(coords[0]);
    lon = num(coords[1]);
  }
  const accuracy =
    num(pick(raw, ['accuracyM', 'accuracy', 'dogruluk', 'acc'])) ??
    num(pick(coords, ['accuracyM', 'accuracy', 'dogruluk', 'acc']));
  if (lat === null || lon === null) return null;
  if (Math.abs(lat) > 90 || Math.abs(lon) > 180) return null;
  return { lat, lon, accuracy: accuracy !== null ? Math.abs(accuracy) : null };
}

function locate() {
  if (state.gps.promise) return state.gps.promise;
  state.gps.status = 'loading';
  if (ui) setPill(ui.osmPill, ui.osmVal, 'busy', 'Konum alınıyor…');
  state.gps.promise = (async () => {
    let location = null;
    const raw = await attempt([
      () => getCurrentLocation(9000),
      () => getCurrentLocation()
    ]);
    location = normalizeLocation(raw);
    if (!location && navigator.geolocation) {
      const fallback = await attempt([
        () => new Promise((resolve, reject) => {
          navigator.geolocation.getCurrentPosition(
            (pos) => resolve({ lat: pos.coords.latitude, lon: pos.coords.longitude, accuracy: pos.coords.accuracy }),
            (error) => reject(error),
            { enableHighAccuracy: true, timeout: 9000, maximumAge: 4000 }
          );
        })
      ]);
      location = normalizeLocation(fallback);
    }
    if (location) {
      state.gps.location = location;
      state.gps.status = 'ok';
      state.gps.error = null;
      if (ui) {
        setPill(
          ui.osmPill,
          ui.osmVal,
          'busy',
          'Bina aranıyor…',
          `Konum alındı (±${Math.round(location.accuracy || 0)} m). OSM binaları aranıyor.`
        );
      }
    } else {
      state.gps.status = 'error';
      state.gps.error = 'Konum alınamadı';
      if (ui) setPill(ui.osmPill, ui.osmVal, 'warn', 'Konum izni yok', 'Konum alınamadı; OSM binası otomatik bulunamıyor.');
    }
    return location;
  })();
  state.gps.promise.finally(() => { state.gps.promise = null; });
  return state.gps.promise;
}

async function findOsmBuilding(force = false) {
  if (!state.open) return;
  if (state.osm.status === 'loading') return;
  if (!force && state.osm.nearest) return;

  state.osm.status = 'loading';
  if (ui) {
    ui.osmBtn.disabled = true;
    ui.osmBtn.textContent = 'Aranıyor…';
    setPill(ui.osmPill, ui.osmVal, 'busy', 'Bina aranıyor…');
  }

  const run = (async () => {
    const location = state.gps.location || (await locate());
    if (!location) {
      state.osm.status = 'error';
      state.osm.error = 'Konum alınamadı';
      if (ui) setPill(ui.osmPill, ui.osmVal, 'warn', 'Konum izni yok', 'OSM için konum gerekli.');
      return;
    }
    let list = [];
    try {
      const raw = await fetchNearbyOsmBuildings(location, { radiusM: OSM_RADIUS_M, timeoutMs: 20000 });
      list = normalizeBuildings(raw, location);
    } catch (error) {
      state.osm.error = (error && error.message) || String(error);
      console.info('[VideoFEM tarama] OSM araması başarısız:', state.osm.error);
    }
    if (!list.length) {
      state.osm.status = 'none';
      state.osm.nearest = null;
      state.osm.list = [];
      if (ui) {
        setPill(
          ui.osmPill,
          ui.osmVal,
          'warn',
          'Bina bulunamadı',
          state.osm.error || 'Yakın çevrede OSM bina izi yok. Ölçek WebXR/IMU ile hesaplanır.'
        );
      }
      return;
    }
    list.sort((a, b) => a.distance - b.distance);
    state.osm.list = list.slice(0, 10);
    state.osm.nearest = state.osm.list[0];
    state.osm.status = 'ok';
    state.osm.error = null;
    updateOsmPill();
  })();

  state.osm.promise = run;
  try { await run; } catch (error) { /* durum yukarıda */ }
  finally {
    state.osm.promise = null;
    if (ui) {
      ui.osmBtn.disabled = false;
      ui.osmBtn.textContent = 'Otomatik bulma';
    }
  }
}

function updateOsmPill() {
  if (!ui) return;
  const nearest = state.osm.nearest;
  if (!nearest) return setPill(ui.osmPill, ui.osmVal, 'warn', 'Bina bulunamadı');
  const d = nearest.dims || {};
  const dimsText = Number.isFinite(d.W) && Number.isFinite(d.L)
    ? `${fmt(d.W, 1, 2)} × ${fmt(d.L, 1, 2)} m`
    : 'ölçü yok';
  const name = nearest.name || 'Yakın bina';
  const distanceText = Number.isFinite(nearest.distance) ? `${fmt(nearest.distance, 0, 0)} m uzakta` : 'mesafe bilinmiyor';
  const heightText = d.H
    ? ` · yükseklik ${fmt(d.H, 1, 1)} m (${nearest.heightSource === 'etiket' ? 'OSM etiketi' : 'kat sayısı'})`
    : ' · yükseklik OSM’de yok';
  setPill(ui.osmPill, ui.osmVal, 'ok', `${name} · ${dimsText}`, `${distanceText}${heightText}`);
}

/* --------------------------------------------------------- OSM normalizasyon */

function normalizeBuildings(raw, location) {
  const list = Array.isArray(raw)
    ? raw
    : pick(raw, ['buildings', 'binalar', 'elements', 'results', 'data', 'liste']);
  if (!Array.isArray(list)) return [];

  const output = [];
  for (const item of list) {
    if (!item || typeof item !== 'object') continue;
    const tags = item.tags || item.etiketler || {};
    const locationRing = Array.isArray(item.points) && item.points.length >= 3
      ? item.points // sensors-gps.js: [[east, north], ...] metre
      : null;

    const metricDims = sanityDims(
      num(pick(item, ['widthM', 'width_m', 'genislik_m'])),
      num(pick(item, ['lengthM', 'length_m', 'uzunluk_m'])),
      num(pick(item, ['heightM', 'height_m', 'yukseklik_m']))
    );
    const polygon = locationRing
      ? metricRingToLatLon(locationRing, location)
      : polygonLatLon(item);
    const computed = metricDims ? null : (polygon.length >= 3 ? footprintDimensions(polygon) : null);
    const dims = metricDims || computed || normalizeDims(pick(item, ['dims', 'dimensions', 'boyutlar', 'olcu', 'kutu']));
    if (!dims || !dims.W || !dims.L) continue;

    const center = locationRing
      ? ringCenterLatLon(locationRing, location)
      : normalizePoint(item.center || item.centroid || item.merkez) || (polygon.length ? centroidOf(polygon) : { ...location });
    const distance = num(pick(item, ['distanceM', 'distance', 'mesafe', 'distance_m'])) ?? haversine(location, center);
    const heightInfo = buildingHeight(tags, item);
    const name =
      tags.name ||
      item.name ||
      item.ad ||
      (tags['addr:street'] ? `Bina · ${tags['addr:street']}` : `OSM binası ${item.id || ''}`.trim());

    output.push({
      id: item.id ?? null,
      name,
      distance,
      center,
      dims: { W: dims.W, L: dims.L, H: heightInfo.height },
      heightSource: heightInfo.source,
      footprint: polygon.slice(0, 120),
      tags: simplifyTags(tags),
      levels: heightInfo.levels ?? item.levels ?? null
    });
  }
  output.sort((a, b) => a.distance - b.distance);
  return output;
}

function metricRingToLatLon(points, location) {
  if (!location) return [];
  const mPerLat = 111320;
  const mPerLon = 111320 * Math.cos((location.lat * Math.PI) / 180) || 1;
  return points
    .filter((p) => Array.isArray(p) && Number.isFinite(p[0]) && Number.isFinite(p[1]))
    .map((p) => ({ lat: location.lat + p[1] / mPerLat, lon: location.lon + p[0] / mPerLon }));
}

function ringCenterLatLon(points, location) {
  if (!location || !points.length) return { ...location };
  const center = metricRingToLatLon(points, location);
  return centroidOf(center);
}

function polygonLatLon(item) {
  const raw =
    (Array.isArray(item.geometry) && item.geometry) ||
    (Array.isArray(item.polygon) && item.polygon) ||
    (Array.isArray(item.footprint) && item.footprint) ||
    (Array.isArray(item.izin) && item.izin) ||
    null;
  if (!raw) return [];
  return raw
    .map((p) => {
      if (!p) return null;
      if (Array.isArray(p)) return { lat: num(p[0]), lon: num(p[1]) };
      return { lat: num(p.lat), lon: num(p.lon) };
    })
    .filter((p) => p && p.lat !== null && p.lon !== null && Math.abs(p.lat) <= 90 && Math.abs(p.lon) <= 180);
}

function normalizePoint(point) {
  if (!point || Array.isArray(point)) return null;
  const lat = num(pick(point, ['lat', 'latitude', 'enlem']));
  const lon = num(pick(point, ['lon', 'lng', 'longitude', 'boylam']));
  return lat !== null && lon !== null ? { lat, lon } : null;
}

function simplifyTags(tags) {
  if (!tags || typeof tags !== 'object') return {};
  const keys = ['name', 'building', 'building:levels', 'height', 'addr:street', 'addr:housenumber', 'amenity'];
  const output = {};
  for (const key of keys) {
    if (tags[key] !== undefined) output[key] = String(tags[key]);
  }
  return output;
}

function buildingHeight(tags, item) {
  // Önce gerçek OSM etiketi, sonra kat sayısı, en son modülün türettiği metre.
  const tagged = parseMeters(pick(tags, ['height', 'building:height', 'yukseklik']));
  if (tagged !== null && tagged > 1.2 && tagged < 200) return { height: tagged, source: 'etiket', levels: null };

  const levels = num(
    pick(tags, ['building:levels', 'building:levels:aboveground', 'levels']) ??
    pick(item, ['levels', 'kat', 'kat_sayisi'])
  );
  if (levels !== null && levels > 0 && levels < 80) return { height: levels * 3.2, source: 'kat', levels };

  const derived = parseMeters(pick(item, ['heightM', 'height_m', 'yukseklik_m', 'yukseklik']));
  if (derived !== null && derived > 1.2 && derived < 200) return { height: derived, source: 'etiket', levels: null };

  return { height: 3.2, source: 'varsayilan', levels: null };
}

function parseMeters(value) {
  if (value === undefined || value === null) return null;
  const n = num(value);
  if (n !== null) return n;
  const match = String(value).replace(',', '.').match(/\d+(?:\.\d+)?/);
  return match ? Number(match[0]) : null;
}

function centroidOf(points) {
  let lat = 0;
  let lon = 0;
  for (const p of points) { lat += p.lat; lon += p.lon; }
  return { lat: lat / points.length, lon: lon / points.length };
}

function haversine(a, b) {
  const R = 6371000;
  const toRad = (d) => (d * Math.PI) / 180;
  const dLat = toRad(b.lat - a.lat);
  const dLon = toRad(b.lon - a.lon);
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(toRad(a.lat)) * Math.cos(toRad(b.lat)) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(h)));
}

/** Nokta bulutundaki en/boy: yönlü sınırlayıcı kutu (metre). */
function footprintDimensions(points) {
  if (!points || points.length < 3) return null;
  const center = centroidOf(points);
  const mPerLat = 111320;
  const mPerLon = 111320 * Math.cos((center.lat * Math.PI) / 180) || 1;
  const pts = points.map((p) => ({ x: (p.lon - center.lon) * mPerLon, y: (p.lat - center.lat) * mPerLat }));
  let cx = 0;
  let cy = 0;
  for (const p of pts) { cx += p.x; cy += p.y; }
  cx /= pts.length;
  cy /= pts.length;
  let cxx = 0;
  let cyy = 0;
  let cxy = 0;
  for (const p of pts) {
    const x = p.x - cx;
    const y = p.y - cy;
    cxx += x * x;
    cyy += y * y;
    cxy += x * y;
  }
  cxx /= pts.length;
  cyy /= pts.length;
  cxy /= pts.length;
  const angle = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
  const ux = Math.cos(angle);
  const uy = Math.sin(angle);
  let minU = Infinity;
  let maxU = -Infinity;
  let minV = Infinity;
  let maxV = -Infinity;
  for (const p of pts) {
    const x = p.x - cx;
    const y = p.y - cy;
    const u = x * ux + y * uy;
    const v = -x * uy + y * ux;
    minU = Math.min(minU, u);
    maxU = Math.max(maxU, u);
    minV = Math.min(minV, v);
    maxV = Math.max(maxV, v);
  }
  let a = maxU - minU;
  let b = maxV - minV;
  if (!(a > 0.5) || !(b > 0.5)) return null;
  if (a > b) [a, b] = [b, a];
  return { W: a, L: b };
}

function startGpsWatch() {
  stopGpsWatch();
  if (!state.gps.location) return;
  state.lastGPSPoint = state.gps.location;
  state.gpsPoints = [{ ...state.gps.location, t: 0 }];
  const tick = async () => {
    if (!state.recording) return;
    const location = await locate();
    if (!location || !state.lastGPSPoint) return;
    const distance = haversine(state.lastGPSPoint, location);
    const accuracy = Math.max(state.lastGPSPoint.accuracy || 0, location.accuracy || 0);
    if (distance >= 2 && accuracy < 60) {
      state.gpsPath += distance;
      state.lastGPSPoint = location;
      state.gpsPoints.push({ lat: location.lat, lon: location.lon, t: Math.max(0, performance.now() - state.startedAt) / 1000 });
      if (state.gpsPoints.length > 400) state.gpsPoints.shift();
      const origin = state.gpsPoints[0];
      if (origin) {
        const mPerLat = 111320;
        const mPerLon = 111320 * Math.cos((origin.lat * Math.PI) / 180) || 1;
        state.pathPoints.push({
          x: (location.lon - origin.lon) * mPerLon,
          z: (location.lat - origin.lat) * mPerLat,
          src: 'gps'
        });
        if (state.pathPoints.length > 700) state.pathPoints.shift();
      }
      if (ui) {
        ui.path.textContent = `${fmt(displayPath(), 1, 1)} m`;
        ui.pathLabel.textContent = currentPathLabel();
      }
    }
  };
  state.gpsWatch = setInterval(tick, 2600);
}

function stopGpsWatch() {
  if (state.gpsWatch) {
    clearInterval(state.gpsWatch);
    state.gpsWatch = 0;
  }
}

/* ------------------------------------------------------------------- çizim */

function drawAr() {
  if (!ui || !ui.ar) return;
  const stage = ui.stage;
  if (!stage) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(1, stage.clientWidth);
  const height = Math.max(1, stage.clientHeight);
  if (ui.ar.width !== Math.round(width * dpr) || ui.ar.height !== Math.round(height * dpr)) {
    ui.ar.width = Math.round(width * dpr);
    ui.ar.height = Math.round(height * dpr);
  }
  const ctx = ui.ar.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  if (!state.recording || state.pathPoints.length < 2) return;

  let minX = Infinity;
  let maxX = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  for (const p of state.pathPoints) {
    minX = Math.min(minX, p.x);
    maxX = Math.max(maxX, p.x);
    minZ = Math.min(minZ, p.z);
    maxZ = Math.max(maxZ, p.z);
  }
  const spanX = Math.max(1, maxX - minX);
  const spanZ = Math.max(1, maxZ - minZ);
  const scale = Math.min((width * 0.6) / spanX, (height * 0.6) / spanZ);
  const mapX = (x) => width / 2 + (x - (minX + maxX) / 2) * scale;
  const mapY = (z) => height / 2 + (z - (minZ + maxZ) / 2) * scale;

  ctx.strokeStyle = 'rgba(188, 241, 121, 0.46)';
  ctx.lineWidth = 1.4;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  state.pathPoints.forEach((p, index) => {
    const x = mapX(p.x);
    const y = mapY(p.z);
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  const last = state.pathPoints[state.pathPoints.length - 1];
  ctx.fillStyle = 'rgba(188, 241, 121, 0.9)';
  ctx.beginPath();
  ctx.arc(mapX(last.x), mapY(last.z), 3.4, 0, Math.PI * 2);
  ctx.fill();
}

function clearArCanvas() {
  if (!ui || !ui.ar) return;
  const ctx = ui.ar.getContext('2d');
  if (ctx) ctx.clearRect(0, 0, ui.ar.width, ui.ar.height);
}

/* ------------------------------------------------------------------ ölçek */

function sanityDims(W, L, H) {
  if (W === null || L === null) return null;
  if (!(W > 0.3 && W < 300 && L > 0.3 && L < 300)) return null;
  return { W, L, H: H !== null && H > 0.3 && H < 300 ? H : null };
}

function normalizeDims(raw) {
  if (raw === undefined || raw === null) return null;
  if (Array.isArray(raw) && raw.length >= 3) {
    return sanityDims(num(raw[0]), num(raw[1]), num(raw[2]));
  }
  if (Array.isArray(raw) && raw.length === 2) return sanityDims(num(raw[0]), num(raw[1]), null);
  if (typeof raw !== 'object') return null;
  const direct = sanityDims(
    num(pick(raw, ['W', 'w', 'width', 'genislik', 'genişlik'])),
    num(pick(raw, ['L', 'l', 'length', 'uzunluk'])),
    num(pick(raw, ['H', 'h', 'height', 'yukseklik', 'yükseklik']))
  );
  if (direct) return direct;
  const nested = pick(raw, ['dims', 'dimensions', 'boyutlar', 'olcu', 'olçü', 'kutu', 'size']);
  return nested !== undefined ? normalizeDims(nested) : null;
}

function fallbackOsmEstimate(osm) {
  if (!osm || !osm.dims) return null;
  const heightKnown = osm.heightSource === 'etiket' || osm.heightSource === 'kat';
  return {
    source: 'OSM',
    dims: { W: osm.dims.W, L: osm.dims.L, H: osm.dims.H || 3.2 },
    uncertainty: heightKnown ? 0.1 : 0.26,
    heightKnown,
    detail: { name: osm.name, heightSource: osm.heightSource, levels: osm.levels },
    raw: osm
  };
}

async function buildScale(context) {
  const notes = [];
  const osm = context.osm || null;
  const osmEstimate = osm ? fallbackOsmEstimate(osm) : null;

  // Yürüyüş yolu: binanın etrafında bir tur ≈ bina çevresi.
  const walk = Math.max(
    Number(context.xr.path) || 0,
    Number(context.gpsPath) || 0,
    Number(context.imu.walk) || 0
  );
  const walkSource =
    walk === (Number(context.xr.path) || 0) && walk > 0
      ? 'WebXR'
      : walk === (Number(context.gpsPath) || 0) && walk > 0
        ? 'GPS'
        : walk > 0 ? 'IMU' : null;

  // OSM varsa en/boy ondan gelir; yürüyüş yolu yalnız doğrulama ve belirsizlik
  // katkısıdır. OSM yoksa yürüyüş çevresinden kaba bir iz tahmini yapılır.
  let dims = null;
  let method = 'Belirsiz';
  let uncertainty = null;
  let heightKnown = false;
  let heightSource = 'bilinmiyor';
  let perimeterCheck = null;

  if (osmEstimate) {
    dims = {
      W: osmEstimate.dims.W,
      L: osmEstimate.dims.L,
      H: osmEstimate.dims.H
    };
    heightKnown = Boolean(osmEstimate.heightKnown);
    heightSource = osm.heightSource === 'etiket'
      ? 'OSM etiketi'
      : osm.heightSource === 'kat'
        ? 'OSM kat sayısı'
        : 'varsayılan 1 kat';
    method = 'OSM';
    uncertainty = clamp(osmEstimate.uncertainty, 0.02, 0.7);

    if (walk > 5) {
      const perimeter = 2 * (dims.W + dims.L);
      const ratio = walk / perimeter;
      perimeterCheck = {
        oran: Number(ratio.toFixed(2)),
        beklenen_cevre_m: Number(perimeter.toFixed(1)),
        yol_m: Number(walk.toFixed(1)),
        kaynak: walkSource
      };
      if (ratio >= 0.75 && ratio <= 1.35) {
        // Yürüyüş OSM çevresiyle uyumlu: bağımsız iki kaynak aynı ölçeği
        // veriyor. Ters-varyans birleştirmesi belirsizliği düşürür.
        const fusedCheck = await attempt([
          () => fuseScaleEstimates([
            { method: 'osm-footprint', scale: 1, uncertaintyPct: uncertainty * 100, confidence: 'medium', detail: {} },
            { method: walkSource === 'IMU' ? 'imu-walk' : 'webxr-path', scale: 1, uncertaintyPct: walkSource === 'IMU' ? 22 : 8, confidence: 'medium', detail: {} }
          ])
        ]);
        if (fusedCheck && fusedCheck.valid && Number.isFinite(fusedCheck.uncertaintyPct)) {
          method = 'Hibrit';
          uncertainty = clamp(fusedCheck.uncertaintyPct / 100, 0.02, 0.35);
          notes.push(`Yürüyüş yolu (${fmt(walk, 1, 1)} m) OSM çevresiyle (${fmt(perimeter, 1, 1)} m) uyumlu; iki kaynak birleştirildi.`);
        }
      } else if (ratio > 1.35) {
        uncertainty = clamp(uncertainty + Math.min(0.15, (ratio - 1) * 0.12), 0.02, 0.6);
        notes.push(`Yürüyüş yolu (${fmt(walk, 1, 1)} m) OSM çevresinden uzun (${fmt(ratio, 2, 2)}×); bina izi dışında yürünmüş olabilir, belirsizlik artırıldı.`);
      } else {
        uncertainty = clamp(uncertainty + 0.05, 0.02, 0.6);
        notes.push(`Yürüyüş yolu (${fmt(walk, 1, 1)} m) OSM çevresinden kısa (${fmt(ratio, 2, 2)}×); tur tamamlanmamış olabilir.`);
      }
    }
  }

  if (!dims && walk > 5) {
    // OSM yok: çevre uzunluğundan kaba iz. En/boy oranı bilinmiyor; 1,4
    // (uzun kenar kısa kenarın 1,4 katı) varsayımı belirsizliğe yansıtılır.
    const aspect = 1.4;
    const perimeter = walk;
    const shortSide = perimeter / (2 * (1 + aspect));
    dims = { W: shortSide, L: shortSide * aspect, H: 3.2 };
    method = walkSource === 'WebXR' ? 'WebXR' : walkSource === 'GPS' ? 'GPS' : 'Yürüyüş';
    uncertainty = walkSource === 'WebXR' ? 0.3 : 0.4;
    heightKnown = false;
    heightSource = 'varsayılan 1 kat';
    notes.push(
      `OSM bina izi yok; yürüyüş çevresinden (${fmt(walk, 1, 1)} m) kaba iz tahmini yapıldı. En/boy oranı 1,4 varsayıldı; ölçü doğrulanmalı.`
    );
  }

  if (!dims) {
    return {
      dims: null,
      uncertainty: null,
      method: 'Belirsiz',
      sources: [],
      heightSource: 'bilinmiyor',
      notes,
      perimeterCheck: null,
      walk,
      rawEstimates: osmEstimate ? [{ source: 'OSM', uncertainty: osmEstimate.uncertainty, dims: osmEstimate.dims }] : [],
      femReady: false,
      femReason: 'Ölçü çıkarılamadı: çevrede OSM bina izi yok ve kayıt sırasında yeterli yürüyüş (WebXR/GPS/IMU) toplanmadı. Binanın etrafında yürüyüp yeniden deneyin.'
    };
  }

  // WebXR ↔ GPS ↔ IMU yolları aynı metrik uzayda olmalı; uyuşmazlık notu.
  if (context.xr.path >= 5 && context.gpsPath >= 5) {
    const gpsRatio = await attempt([() => scaleFromWebXR(context.gpsPath, context.xr.path)]);
    if (gpsRatio && gpsRatio.valid && Number.isFinite(gpsRatio.scale) && (gpsRatio.scale < 0.6 || gpsRatio.scale > 1.6)) {
      notes.push(`GPS yolu (${fmt(context.gpsPath, 0, 1)} m) ile WebXR yolu (${fmt(context.xr.path, 0, 1)} m) uyuşmuyor.`);
    }
  }
  if (context.xr.path >= 5 && context.imu.walk >= 3) {
    const imuRatio = await attempt([
      () => scaleFromImuFallback({ stepDistanceM: context.imu.walk, sfmPathUnits: context.xr.path, cameraHeightM: 1.5 }),
      () => scaleFromImuFallback(1, context.imu.walk / context.xr.path)
    ]);
    if (imuRatio && imuRatio.valid && Number.isFinite(imuRatio.scale) && (imuRatio.scale < 0.7 || imuRatio.scale > 1.4)) {
      notes.push(`IMU yürüyüşü (${fmt(context.imu.walk, 0, 1)} m) WebXR yoluyla (${fmt(context.xr.path, 0, 1)} m) uyuşmuyor (oran ${fmt(imuRatio.scale, 2, 2)}).`);
    }
  }

  // OSM izi ile yürüyüş çevresini ölçek motoruyla da kontrol et: OSM izinin
  // çevresi (kare kabul edilerek) yürüyüş uzunluğuna oranlanır.
  if (osm && walk > 5) {
    const perimeter = 2 * (osm.dims.W + osm.dims.L);
    const quarter = perimeter / 4;
    const check = await attempt([
      () => scaleFromOsmFootprint({ dimensionsM: [quarter, quarter] }, { dimensionsM: [osm.dims.W, osm.dims.L] }),
      () => scaleFromOsmFootprint(quarter, quarter, osm.dims.W, osm.dims.L)
    ]);
    if (check && check.valid && Number.isFinite(check.uncertaintyPct)) {
      // Yürüyüş çevresi ile OSM çevresi arasındaki oran 1'e yakın olmalı.
      const ratio = walk / perimeter;
      const mismatchPct = Math.abs(ratio - 1) * 100;
      const checkU = clamp(check.uncertaintyPct / 100, 0.02, 0.4);
      if (mismatchPct <= 20) {
        uncertainty = clamp(Math.hypot(uncertainty, checkU) / 1.5, 0.02, 0.2);
      } else {
        uncertainty = clamp(Math.max(uncertainty, checkU), 0.02, 0.6);
      }
    }
  }

  if (!heightKnown) {
    dims.H = dims.H || 3.2;
    notes.push('Yükseklik OSM’de yok; 1 kat (3,2 m) varsayıldı. FEM için yükseklik doğrulanmalı.');
  }

  let femReady = Boolean(dims.H && heightKnown && uncertainty <= FEM_UNCERTAINTY_LIMIT);
  const engineDims = await attempt([
    () => estimateBuildingDimensions([dims.W, dims.L, dims.H], {
      scale: 1,
      uncertaintyPct: uncertainty * 100,
      confidence: uncertainty <= 0.05 ? 'high' : uncertainty <= 0.2 ? 'medium' : 'low',
      method
    })
  ]);
  if (engineDims && engineDims.valid && Array.isArray(engineDims.dimensionsM)) {
    dims = { W: engineDims.dimensionsM[0], L: engineDims.dimensionsM[1], H: engineDims.dimensionsM[2] };
    femReady = Boolean(engineDims.femReady);
  }

  const sources = [];
  if (osmEstimate) sources.push('OSM');
  if (method === 'Hibrit') sources.push(walkSource || 'Yürüyüş');
  else if (!osmEstimate && walkSource) sources.push(walkSource);

  const reasons = [];
  if (!heightKnown) reasons.push('Yükseklik varsayıldı (1 kat, 3,2 m).');
  if (uncertainty > FEM_UNCERTAINTY_LIMIT) reasons.push(`Belirsizlik ±${fmtPercent(uncertainty)}; FEM için ±%5 gerekir.`);
  if (!osmEstimate) reasons.push('OSM bina izi yok; ölçü yürüyüş çevresinden kabaca tahmin edildi.');
  if (method === 'OSM') reasons.push('WebXR/GPS yürüyüşüyle doğrulanmadı.');
  const femReason = femReady
    ? 'Ölçüler FEM için yeterli. Malzeme, mesnet ve yük ayrıca girilecek.'
    : reasons.join(' ') || 'Ölçüler FEM için yeterli değil.';

  return {
    dims,
    uncertainty,
    method,
    sources,
    heightSource,
    heightKnown: Boolean(heightKnown),
    notes,
    perimeterCheck,
    walk,
    rawEstimates: osmEstimate
      ? [{ source: 'OSM', uncertainty: osmEstimate.uncertainty, dims: osmEstimate.dims }]
      : [{ source: walkSource || 'Yürüyüş', uncertainty, dims: { W: dims.W, L: dims.L, H: null } }],
    femReady,
    femReason
  };
}

/* ------------------------------------------------------------------ paket */

function roundOrNull(value) {
  return typeof value === 'number' && Number.isFinite(value) ? Number(value.toFixed(3)) : null;
}

function cameraInfo() {
  const width = ui && ui.video ? ui.video.videoWidth : 0;
  const height = ui && ui.video ? ui.video.videoHeight : 0;
  return {
    genislik_px: width || null,
    yukseklik_px: height || null,
    odak_px_tahmin: width ? Math.round(0.78 * Math.max(width, height)) : null,
    kaynak: state.source === 'kamera' ? 'canlı kamera' : state.mediaKind === 'fotograf' ? 'fotoğraf' : 'video',
    video_kaydi: state.videoBlob ? { tur: state.videoBlob.type || 'video/webm', boyut_bayt: state.videoBlob.size } : null
  };
}

function imuSummary(durationS) {
  return {
    destekleniyor: state.imu.supported,
    aktif: state.imu.active,
    adim: state.imu.steps,
    yuruyus_m: roundOrNull(state.imu.walk),
    egim_derece: roundOrNull(state.imu.pitch),
    yon_derece: roundOrNull(state.imu.heading),
    sure_s: Number(durationS.toFixed(2))
  };
}

async function buildPackage() {
  const durationS = Math.max(0, state.elapsedMs) / 1000;
  const frames = state.frames.map((frame) => ({
    t_s: Number(frame.t.toFixed(2)),
    keskinlik: Number(frame.sharpness.toFixed(5)),
    en_px: frame.width,
    boy_px: frame.height,
    poz: frame.pose || null,
    kucuk_resim: frame.thumb
  }));

  const context = {
    duration: durationS,
    keyframes: frames,
    poses: state.poses,
    xr: { supported: state.xr.supported, running: state.xr.running, path: state.xr.path, poses: state.xr.poses },
    gps: state.gps.location,
    gpsPath: state.gpsPath,
    gpsPoints: state.gpsPoints,
    imu: { walk: state.imu.walk, steps: state.imu.steps, pitch: state.imu.pitch, heading: state.imu.heading },
    osm: state.osm.nearest
  };

  const scale = await buildScale(context);
  const createdAt = new Date();
  const nearest = state.osm.nearest;
  const notes = [
    'Ölçek otomatik tahmindir; kritik FEM öncesi bir uzunlukla doğrulanmalıdır.',
    ...(scale.notes || [])
  ];
  if (state.source === 'dosya') notes.push('Tarama yüklenen dosyadan yapıldı; kamera hareketi gerçek saha yürüyüşü değildir.');
  if (!frames.length) notes.push('Keskin kare yakalanamadı; ölçek yalnız OSM/konum bilgisine dayanıyor.');

  const pkg = {
    uygulama: 'VideoFEM',
    bicim: 'tarama-paketi',
    surum: 1,
    olusturma: createdAt.toISOString(),
    olusturma_yerel: stampText(createdAt),
    durum: 'tamamlandi',
    tarama: {
      kaynak: state.source === 'kamera' ? 'canli-kamera' : state.mediaKind === 'fotograf' ? 'fotograf' : 'video',
      dosya_adi: state.file ? state.file.name : null,
      baslangic: state.sessionAt ? state.sessionAt.toISOString() : null,
      sure_s: Number(durationS.toFixed(2)),
      keskin_kare: frames.length,
      aday_kare: state.candidateCount,
      webxr_yolu_m: roundOrNull(state.xr.path) || 0,
      gps_yolu_m: roundOrNull(state.gpsPath) || 0,
      imu_yuruyus_m: roundOrNull(state.imu.walk) || 0,
      yol_kaynagi: state.xr.path >= state.gpsPath && state.xr.path >= state.imu.walk
        ? 'WebXR'
        : state.gpsPath >= state.imu.walk ? 'GPS' : 'IMU'
    },
    kamera: cameraInfo(),
    konum: state.gps.location
      ? { enlem: state.gps.location.lat, boylam: state.gps.location.lon, dogruluk_m: state.gps.location.accuracy }
      : null,
    osm: nearest
      ? {
          en_yakin: {
            id: nearest.id,
            ad: nearest.name,
            mesafe_m: roundOrNull(nearest.distance),
            boyut_m: {
              genislik: roundOrNull(nearest.dims.W),
              uzunluk: roundOrNull(nearest.dims.L),
              yukseklik: roundOrNull(nearest.dims.H)
            },
            yukseklik_kaynagi: nearest.heightSource,
            kat_sayisi: nearest.levels,
            etiketler: nearest.tags,
            iz: nearest.footprint
          },
          yakin_bina_sayisi: state.osm.list.length,
          arama_yaricapi_m: OSM_RADIUS_M
        }
      : null,
    olcek: {
      yontem: scale.method,
      belirsizlik: scale.uncertainty !== null ? Number(scale.uncertainty.toFixed(4)) : null,
      belirsizlik_yuzde: scale.uncertainty !== null ? Number((scale.uncertainty * 100).toFixed(1)) : null,
      genislik_m: scale.dims ? Number(scale.dims.W.toFixed(2)) : null,
      uzunluk_m: scale.dims ? Number(scale.dims.L.toFixed(2)) : null,
      yukseklik_m: scale.dims && scale.dims.H ? Number(scale.dims.H.toFixed(2)) : null,
      yukseklik_kaynagi: scale.heightSource,
      kaynaklar: scale.sources || [],
      fem_hazir: Boolean(scale.femReady),
      fem_not: scale.femReason,
      maksimum_yuruyus_m: roundOrNull(scale.walk) || 0,
      tahminler: scale.rawEstimates || []
    },
    keyframes: frames,
    pozlar: state.poses.map((pose) => ({
      t_s: Number(pose.t.toFixed(2)),
      x: roundOrNull(pose.x),
      y: roundOrNull(pose.y),
      z: roundOrNull(pose.z),
      qx: roundOrNull(pose.qx),
      qy: roundOrNull(pose.qy),
      qz: roundOrNull(pose.qz),
      qw: roundOrNull(pose.qw)
    })),
    imu: imuSummary(durationS),
    gps_rota: state.gpsPoints.length > 1 ? state.gpsPoints : null,
    notlar: notes
  };

  return JSON.parse(JSON.stringify(pkg));
}

/* ------------------------------------------------------------------ sonuç */

function packageToResult(pkg) {
  const scale = pkg.olcek || {};
  return {
    title: pkg.osm && pkg.osm.en_yakin ? pkg.osm.en_yakin.ad : 'Tarama sonucu',
    subtitle: `${pkg.olusturma_yerel} · ${durationText((pkg.tarama.sure_s || 0) * 1000)} · ${pkg.tarama.keskin_kare} kare`,
    dims: scale.genislik_m && scale.uzunluk_m
      ? { W: scale.genislik_m, L: scale.uzunluk_m, H: scale.yukseklik_m }
      : null,
    method: scale.yontem || 'Belirsiz',
    uncertainty: scale.belirsizlik,
    femReady: Boolean(scale.fem_hazir),
    femReason: scale.fem_not || '',
    frames: pkg.keyframes || [],
    xrPath: pkg.tarama.webxr_yolu_m || 0,
    gpsPath: pkg.tarama.gps_yolu_m || 0,
    imuWalk: pkg.tarama.imu_yuruyus_m || 0,
    osm: pkg.osm && pkg.osm.en_yakin ? pkg.osm.en_yakin : null,
    duration: pkg.tarama.sure_s || 0,
    heightSource: scale.yukseklik_kaynagi || '—',
    sources: scale.kaynaklar || [],
    notes: pkg.notlar || []
  };
}

function methodChipClass(method) {
  const text = String(method || '').toLocaleLowerCase('tr-TR');
  if (text.includes('hibrit')) return 'vfscan-chip--hibrit';
  if (text.includes('webxr')) return 'vfscan-chip--webxr';
  if (text.includes('osm')) return 'vfscan-chip--osm';
  if (text.includes('yürüyüş') || text.includes('imu')) return 'vfscan-chip--imu';
  return 'vfscan-chip--none';
}

function renderResult(result) {
  if (!ui) return;
  const framesHtml = result.frames.length
    ? `<div class="vfscan-strip" aria-label="Yakalanan keskin kareler">${result.frames.map((frame, index) => `
        <figure class="vfscan-frame">
          <img src="${frame.kucuk_resim}" alt="Keskin kare ${index + 1}" loading="lazy">
          <span class="vfscan-frame__sharp" aria-hidden="true"></span>
          <figcaption>${fmt(frame.t_s, 1, 1)} sn</figcaption>
        </figure>`).join('')}</div>`
    : '<div class="vfscan-empty">Keskin kare yakalanmadı. Daha aydınlık bir ortamda, yavaşça yeniden tarayın.</div>';

  const dims = result.dims;
  const dimensionsHtml = dims
    ? `<div class="vfscan-dims">
        <div class="vfscan-dim"><span class="vfscan-dim__k">Genişlik</span><span class="vfscan-dim__v">${fmt(dims.W)} <small>m</small></span></div>
        <div class="vfscan-dim"><span class="vfscan-dim__k">Uzunluk</span><span class="vfscan-dim__v">${fmt(dims.L)} <small>m</small></span></div>
        <div class="vfscan-dim"><span class="vfscan-dim__k">Yükseklik</span><span class="vfscan-dim__v">${dims.H ? `${fmt(dims.H)} <small>m</small>` : '—'}</span></div>
      </div>`
    : '<div class="vfscan-empty" style="margin-top:12px">Bina ölçüsü çıkarılamadı. OSM’de yakın bina yok; WebXR veya IMU ölçeği de yeterli değil.</div>';

  const uncertaintyClass = Number.isFinite(result.uncertainty)
    ? result.uncertainty <= 0.2 ? 'ok' : 'warn'
    : '';
  const sources = result.sources.length ? result.sources : [result.method];
  const sourcesHtml = sources.map((source) => `<span class="vfscan-source"><b>${esc(source)}</b> katmanı</span>`).join('');
  const osmMetric = result.osm
    ? `<div class="vfscan-metric"><dt>OSM binası</dt><dd>${fmt(result.osm.mesafe_m, 0, 0)} m</dd></div>`
    : '';
  const pathMetric = result.xrPath || result.gpsPath || result.imuWalk
    ? `<div class="vfscan-metric"><dt>Yürüyüş yolu</dt><dd>${fmt(Math.max(result.xrPath, result.gpsPath, result.imuWalk), 1, 1)} m</dd></div>`
    : '';

  ui.resultInner.innerHTML = `
    <div class="vfscan-result__head">
      <div>
        <span class="vfscan-kicker">TARAMA TAMAMLANDI</span>
        <h2>${esc(result.title)}</h2>
        <p class="vfscan-result__sub">${esc(result.subtitle)}</p>
      </div>
      <div class="vfscan-result__head-actions">
        <button type="button" class="vfscan-textbtn" data-act="retake">Yeniden tara</button>
        <button type="button" class="vfscan-close" data-act="close" aria-label="Sonucu kapat" title="Kapat">${SVG.close}</button>
      </div>
    </div>

    <div>
      <div class="vfscan-frames-head">
        <h3>Yakalanan kareler</h3>
        <span>${result.frames.length} keskin</span>
      </div>
      ${framesHtml}
    </div>

    <section class="vfscan-card" aria-label="Otomatik ölçek sonucu">
      <div class="vfscan-card__head">
        <div>
          <span class="vfscan-kicker">OTOMATİK ÖLÇEK</span>
          <h3>Tahmini bina ölçüleri</h3>
        </div>
        <span class="vfscan-chip ${methodChipClass(result.method)}">${esc(result.method)}</span>
      </div>
      ${dimensionsHtml}
      <div class="vfscan-fem ${result.femReady ? 'is-ready' : 'is-not-ready'}">
        <span>FEM hazır mı</span>
        <b>${result.femReady ? 'FEM için hazır' : 'FEM için hazır değil'}</b>
        <small>${esc(result.femReason)}</small>
      </div>
      <dl class="vfscan-metrics">
        <div class="vfscan-metric"><dt>Yöntem</dt><dd>${esc(result.method)}</dd></div>
        <div class="vfscan-metric"><dt>Belirsizlik</dt><dd class="${uncertaintyClass}">${Number.isFinite(result.uncertainty) ? `± ${fmtPercent(result.uncertainty)}` : '—'}</dd></div>
        <div class="vfscan-metric"><dt>Yükseklik kaynağı</dt><dd>${esc(result.heightSource)}</dd></div>
        <div class="vfscan-metric"><dt>Kayıt süresi</dt><dd>${durationText(result.duration * 1000)}</dd></div>
        ${osmMetric}
        ${pathMetric}
      </dl>
      <div class="vfscan-sources">${sourcesHtml || '<span class="vfscan-source">Otomatik tahmin</span>'}</div>
      <p class="vfscan-note">Ölçek; ${esc(result.sources.join(', ') || 'OSM ve sensör verisi')} üzerinden otomatik tahmin edildi. FEM için geometri yeterliliği gösterilir; malzeme, mesnet ve yük ayrıca girilir.</p>
    </section>

    <div class="vfscan-actions">
      <button type="button" class="vfscan-btn vfscan-btn--primary" data-act="download-package">${SVG.download} Paketi İndir (JSON)</button>
      <button type="button" class="vfscan-btn" data-act="download-video" ${state.videoBlob || (state.file && state.mediaKind === 'video') ? '' : 'disabled'}>${SVG.video} Videoyu İndir</button>
      <button type="button" class="vfscan-btn" data-act="preview" ${dims ? '' : 'disabled'}>${SVG.cube} 3B Sahnede Önizle</button>
    </div>

    <p class="vfscan-foot">Paket; tarama metadata’sı, pozlar, OSM bina izi, ölçek tahmini ve ${result.frames.length} keskin kare küçük görüntüsünü içerir. Görüntüler cihazdan çıkmaz.</p>`;

  ui.result.scrollTop = 0;
}

/* ----------------------------------------------------------------- indirme */

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  state.downloadUrls.push(url);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.rel = 'noopener';
  anchor.style.display = 'none';
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  toast('İndirme başladı.');
}

function downloadPackage() {
  if (!state.pkg) {
    toast('Paket henüz hazır değil.');
    return;
  }
  const blob = new Blob([JSON.stringify(state.pkg, null, 2)], { type: 'application/json;charset=utf-8' });
  downloadBlob(blob, `videofem-tarama-${fileStamp()}.json`);
}

function downloadVideo() {
  if (state.videoBlob) {
    const ext = state.videoBlob.type.includes('mp4') ? 'mp4' : 'webm';
    downloadBlob(state.videoBlob, `videofem-tarama-${fileStamp()}.${ext}`);
    return;
  }
  if (state.file && state.fileUrl && state.mediaKind === 'video') {
    const anchor = document.createElement('a');
    anchor.href = state.fileUrl;
    anchor.download = state.file.name || `videofem-video-${fileStamp()}`;
    anchor.rel = 'noopener';
    anchor.style.display = 'none';
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    toast('Video indiriliyor.');
    return;
  }
  toast('İndirilecek video yok. Kayıt sırasında video tutulamadı.');
}

function previewInScene() {
  if (!state.pkg || !state.pkg.olcek || !state.pkg.olcek.genislik_m) {
    toast('3B önizleme için ölçü gerekli.');
    return;
  }
  const W = state.pkg.olcek.genislik_m;
  const L = state.pkg.olcek.uzunluk_m;
  const H = state.pkg.olcek.yukseklik_m;
  if (!H) {
    toast('Yükseklik bilinmiyor; 3B önizleme için yükseklik gerekli.');
    return;
  }
  const meta = {
    yontem: state.pkg.olcek.yontem,
    method: state.pkg.olcek.yontem,
    belirsizlik: state.pkg.olcek.belirsizlik,
    uncertaintyPct: state.pkg.olcek.belirsizlik_yuzde,
    femHazir: state.pkg.olcek.fem_hazir,
    femReady: state.pkg.olcek.fem_hazir,
    osm: state.pkg.osm ? state.pkg.osm.en_yakin : null,
    sure_s: state.pkg.tarama.sure_s,
    keskin_kare: state.pkg.tarama.keskin_kare,
    webxr_yolu_m: state.pkg.tarama.webxr_yolu_m,
    kaynak: state.pkg.tarama.kaynak,
    paket: state.pkg
  };
  if (typeof callbacks.onPreviewBox === 'function') {
    try {
      callbacks.onPreviewBox({ W, L, H, meta });
      closeScanner();
    } catch (error) {
      console.error('[VideoFEM tarama] onPreviewBox hatası:', error);
      toast('3B önizleme açılamadı.');
    }
    return;
  }
  const event = new CustomEvent('videofem:previewbox', { detail: { W, L, H, meta } });
  const handled = !window.dispatchEvent(event);
  toast(handled ? '3B sahne kancası önizlemeyi aldı.' : '3B sahne kancası bağlı değil (onPreviewBox verilmedi).');
}

/* ------------------------------------------------------------ dışa aktarım */

export function initMobileScanner(options = {}) {
  callbacks.onPreviewBox = typeof options.onPreviewBox === 'function' ? options.onPreviewBox : callbacks.onPreviewBox;
  callbacks.onComplete = typeof options.onComplete === 'function' ? options.onComplete : callbacks.onComplete;
  callbacks.onOpen = typeof options.onOpen === 'function' ? options.onOpen : callbacks.onOpen;
  callbacks.onClose = typeof options.onClose === 'function' ? options.onClose : callbacks.onClose;
  callbacks.onLaunch = typeof options.onLaunch === 'function' ? options.onLaunch : callbacks.onLaunch;
  if (options.container) callbacks.container = options.container;

  injectStyles();

  const start = () => {
    ensureLaunchButton();
    observeHeader();
  };
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start, { once: true });
  } else {
    start();
  }

  return {
    open: () => openScanner(),
    close: () => closeScanner(),
    state: () => ({
      open: state.open,
      recording: state.recording,
      source: state.source,
      frames: state.frames.length,
      poses: state.poses.length,
      xrPath: state.xr.path,
      gpsPath: state.gpsPath,
      imuWalk: state.imu.walk,
      osm: state.osm.nearest,
      scale: state.pkg ? state.pkg.olcek : null
    })
  };
}

// VideoFEM yan modülleri bu katmanı import ettiğinde tek kopya kalsın.
window.VideoFEMScan = Object.assign(window.VideoFEMScan || {}, {
  initMobileScanner,
  open: () => openScanner(),
  close: () => closeScanner()
});
