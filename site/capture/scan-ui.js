/* =========================================================================
   VideoFEM · mobil kamera tarama arayüzü
   -------------------------------------------------------------------------
   Tek giriş noktası:  initMobileScanner({ onPreviewBox, onComplete })

   - site/index.html başlığına "Kamera ile Tara" düğmesi enjekte eder.
   - Tam ekran tarama katmanını (canlı kamera / dosya yedeği) yönetir.
   - WebXR, GPS + OSM ve IMU durumlarını tek bir ölçek sonucunda birleştirir.
   - Sonuç paketini (metadata + pozlar + OSM + ölçek + kareler) JSON indirir.

   Yan modüller (varsa kullanılır, yoksa yerleşik yedekler devreye girer):
     ./camera.js       detectCapabilities, CameraScanner
     ./webxr-scale.js  checkWebXRSupport, WebXRTracker
     ./sensors-gps.js  getCurrentLocation, fetchNearbyOsmBuildings, ImuTracker
     ./scale-engine.js scaleFromOsmFootprint, scaleFromWebXR,
                        scaleFromImuFallback, fuseScaleEstimates,
                        estimateBuildingDimensions

   Hiçbir dosya sunucuya yüklenmez; görüntü ve videolar tarayıcıda kalır.
   ========================================================================= */

const STYLE_ID = 'vfscan-style';
const CSS_URL = new URL('./scan-ui.css', import.meta.url).href;
const OSM_RADIUS_M = 150;
const MAX_FRAMES = 48;
const MIN_SHARPNESS = 0.0008;

const SVG = {
  camera:
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 8.5h3.2l1.5-2.2h6.6l1.5 2.2H20v9.2H4z"/><circle cx="12" cy="13" r="3.2"/></svg>',
  close:
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>',
  download:
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v11m0 0 4-4m-4 4-4-4"/><path d="M4 16.5v3.5h16v-3.5"/></svg>',
  video:
    '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3.5" y="6" width="12" height="12" rx="2.4"/><path d="m15.5 10 5-2.6v9.2l-5-2.6"/></svg>',
  cube:
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3 20 7.4v9.2L12 21l-8-4.4v-9.2z"/><path d="M12 3v18M4 7.4l8 4.4 8-4.4"/></svg>',
  upload:
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 17V5m0 0 4 4m-4-4-4 4"/><path d="M5 14v5h14v-5"/></svg>',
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
  videoBlob: null,
  cameraError: null,
  recording: false,
  busyStop: false,
  startedAt: 0,
  elapsedMs: 0,
  tickTimer: 0,
  sampleTimer: 0,
  frames: [],
  candidateCount: 0,
  maxSharpness: 0,
  lastKeepAt: -1,
  xr: { supported: false, running: false, path: 0, error: null },
  gps: { status: 'idle', location: null, error: null, permission: null, promise: null },
  gpsPath: 0,
  gpsPoints: [],
  lastGPSPoint: null,
  gpsWatch: 0,
  poses: [],
  pathPoints: [],
  lastPose: null,
  imu: {
    supported: false,
    permission: null,
    samples: 0,
    startedAt: 0,
    last: null,
    lastGravity: null,
    lastRotation: null
  },
  osm: { status: 'idle', nearest: null, list: [], error: null, promise: null },
  tracker: null,
  imuTracker: null,
  result: null,
  pkg: null,
  downloadUrls: [],
  sessionAt: null,
  currentPose: null
};

const callbacks = { onPreviewBox: null, onComplete: null, onOpen: null, onClose: null, container: null };
const MODS = { camera: null, webxr: null, sensors: null, engine: null };
let modsPromise = null;
let ui = null;
let launchObserver = null;
let lastFocus = null;
let toastTimer = 0;
let imuProbeTimer = 0;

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

function fmt(value, min = 1, max = 2) {
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  return n.toLocaleString('tr-TR', { minimumFractionDigits: min, maximumFractionDigits: max });
}

function fmtInt(value) {
  const n = Number(value);
  return Number.isFinite(n) ? n.toLocaleString('tr-TR', { maximumFractionDigits: 0 }) : '—';
}

function fmtPercent(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  const p = n * 100;
  return `%${p.toLocaleString('tr-TR', { maximumFractionDigits: p >= 10 ? 0 : 1 })}`;
}

function timerText(ms) {
  const total = Math.max(0, Math.floor(ms / 1000));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

function durationText(ms) {
  const total = Math.max(0, Math.round(ms / 1000));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return m > 0 ? `${m} dk ${String(s).padStart(2, '0')} sn` : `${s} sn`;
}

function stampText(date = new Date()) {
  return date.toLocaleString('tr-TR', {
    day: '2-digit',
    month: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit'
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

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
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
    const value = fn();
    return value;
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

/* ------------------------------------------------------------ modül yükleme */

async function loadModule(path, label) {
  try {
    return await import(new URL(path, import.meta.url).href);
  } catch (error) {
    console.info(`[VideoFEM tarama] ${path} yüklenemedi (${label}); yerleşik yedek kullanılacak.`);
    return null;
  }
}

function loadSiblings() {
  if (!modsPromise) {
    modsPromise = Promise.all([
      loadModule('./camera.js', 'kamera'),
      loadModule('./webxr-scale.js', 'WebXR'),
      loadModule('./sensors-gps.js', 'sensörler'),
      loadModule('./scale-engine.js', 'ölçek motoru')
    ]).then(([camera, webxr, sensors, engine]) => {
      MODS.camera = camera;
      MODS.webxr = webxr;
      MODS.sensors = sensors;
      MODS.engine = engine;
      return MODS;
    });
  }
  return modsPromise;
}

/* -------------------------------------------------------------- stil enjekte */

function injectStyles() {
  if (document.getElementById(STYLE_ID)) return;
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
  button.title = 'Kamera ile bina taraması başlat';
  button.innerHTML = `${SVG.camera}<span>Kamera ile Tara</span>`;
  button.addEventListener('click', () => {
    openScanner().catch((error) => {
      console.error(error);
      toast('Tarama açılamadı. Sayfayı yenileyip yeniden deneyin.');
    });
  });
  return button;
}

function ensureLaunchButton() {
  if (!state.built && !ui) buildDom();
  if (document.querySelector('.vfscan-launch')) return;
  const host =
    document.querySelector('.bldgs') ||
    document.querySelector('.top') ||
    document.querySelector('header');
  if (!host) return;
  const button = launchButton();
  host.appendChild(button);
}

function observeHeader() {
  if (launchObserver) return;
  const header = document.querySelector('.top') || document.querySelector('header');
  if (!header || typeof MutationObserver === 'undefined') return;
  launchObserver = new MutationObserver(() => {
    if (!document.querySelector('.vfscan-launch')) {
      ensureLaunchButton();
    }
  });
  launchObserver.observe(header, { childList: true, subtree: true });
}

/* --------------------------------------------------------------------- DOM */

function buildDom() {
  if (state.built) return;
  state.built = true;

  const embedded = Boolean(callbacks.container);
  const modal = document.createElement(embedded ? 'div' : 'div');
  modal.className = embedded ? 'vfscan-modal vfscan-embedded' : 'vfscan-modal';
  modal.hidden = true;
  if (!embedded) {
    modal.setAttribute('role', 'dialog');
    modal.setAttribute('aria-modal', 'true');
  } else {
    modal.setAttribute('role', 'region');
  }
  modal.setAttribute('aria-label', 'Kamera ile bina taraması');
  modal.innerHTML = `
    <div class="vfscan-shell">
      <header class="vfscan-head">
        <div class="vfscan-brand">
          <span class="vfscan-mark" aria-hidden="true">V</span>
          <div><b>Kamera ile Tara</b><small>Bina çevresinde 15–30 sn yürüyüş</small></div>
        </div>
        <div class="vfscan-pills" role="list">
          <span class="vfscan-pill" id="vf-pill-xr" role="listitem" data-state="busy">
            <span class="vfscan-dot" aria-hidden="true"></span>
            <span class="vfscan-pill__label">WebXR</span>
            <span class="vfscan-pill__val" id="vf-xr-val">Kontrol ediliyor…</span>
          </span>
          <span class="vfscan-pill vfscan-pill--osm" id="vf-pill-osm" role="listitem" data-state="busy">
            <span class="vfscan-dot" aria-hidden="true"></span>
            <span class="vfscan-pill__label">GPS + OSM</span>
            <span class="vfscan-pill__val" id="vf-osm-val">Konum bekleniyor…</span>
            <button type="button" class="vfscan-mini" id="vf-osm-btn">Konumdan Bina Bul</button>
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
            <b id="vf-rec-title">Taramayı Başlat</b>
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
    live: modal.querySelector('#vf-live'),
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
  ui.file.addEventListener('change', (event) => handleFile(event).catch((error) => {
    console.error(error);
    toast(error.message || 'Dosya açılamadı.');
  }));

  ui.video.addEventListener('loadedmetadata', () => {
    if (state.source === 'kamera' || state.source === 'dosya') refreshRecordButton();
  });
  ui.video.addEventListener('playing', () => {
    ui.stage.classList.add('is-live');
  });
  ui.video.addEventListener('error', () => {
    if (state.source === 'kamera') {
      showFallback('Kamera akışı kesildi. Kamerayı yeniden deneyin veya dosya yükleyin.');
    }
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

  setPill(ui.xrPill, ui.xrVal, 'busy', 'Kontrol ediliyor…');
  setPill(ui.osmPill, ui.osmVal, 'busy', 'Konum bekleniyor…');
  setPill(ui.imuPill, ui.imuVal, 'busy', 'Kontrol ediliyor…');
}

/* ------------------------------------------------------------------ katman */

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
  toastTimer = setTimeout(() => {
    node.hidden = true;
  }, 4200);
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
    (state.source === 'kamera' && state.stream) ||
    (state.source === 'dosya' && Boolean(state.fileUrl));
  if (state.recording) {
    ui.rec.disabled = state.busyStop;
    ui.recTitle.textContent = 'Taramayı Bitir';
    ui.recSub.textContent = 'Bitir ve ölçeği hesapla';
    return;
  }
  ui.rec.disabled = !ready;
  ui.recTitle.textContent = 'Taramayı Başlat';
  ui.recSub.textContent = ready ? 'Bina çevresinde 15–30 sn' : 'Kamera veya dosya gerekli';
}

/* ------------------------------------------------------------- oturum açma */

async function openScanner() {
  injectStyles();
  buildDom();
  if (state.open) return;

  state.open = true;
  lastFocus = document.activeElement;
  if (!callbacks.container) {
    document.documentElement.classList.add('vfscan-lock');
  }
  if (typeof callbacks.onOpen === 'function') callbacks.onOpen();
  const launchBtn = document.querySelector('.vfscan-launch');
  if (launchBtn) launchBtn.setAttribute('aria-pressed', 'true');
  ui.modal.hidden = false;
  ui.close.focus({ preventScroll: true });

  resetSession(false);
  ui.result.hidden = true;
  ui.resultInner.replaceChildren();
  ui.stage.classList.remove('is-live');
  ui.liveText.textContent = 'Kamera açılıyor…';
  setHint('Kamera izni verin veya bir dosya yükleyin.');
  ui.fileInfo.textContent = '';
  setPill(ui.xrPill, ui.xrVal, 'busy', 'Kontrol ediliyor…');
  setPill(ui.osmPill, ui.osmVal, 'busy', 'Konum bekleniyor…');
  setPill(ui.imuPill, ui.imuVal, 'busy', 'Kontrol ediliyor…');
  ui.osmBtn.disabled = false;
  ui.osmBtn.textContent = 'Konumdan Bina Bul';
  refreshRecordButton();

  // iOS'ta IMU izni kullanıcı hareketiyle istenmeli; ilk await'ten önce çağır.
  requestImuPermission();
  startImuProbe();

  loadSiblings().then(() => {
    detectEnvironment();
  });

  startCamera();
  findOsmBuilding(false);
}

function closeScanner() {
  if (!state.open) return;
  if (state.recording) abortRecording();
  state.open = false;
  releaseCamera();
  stopTracker();
  stopGpsWatch();
  stopSampleLoop();
  stopTickLoop();
  stopImuProbe();
  if (ui) {
    ui.modal.hidden = true;
    ui.result.hidden = true;
    ui.resultInner.replaceChildren();
    ui.stage.classList.remove('is-live', 'is-recording', 'is-still');
    ui.video.pause();
  }
  document.documentElement.classList.remove('vfscan-lock');
  const launchBtn = document.querySelector('.vfscan-launch');
  if (launchBtn) launchBtn.setAttribute('aria-pressed', 'false');
  if (typeof callbacks.onClose === 'function') callbacks.onClose();
  resetSession(true);
  if (lastFocus && lastFocus.focus) {
    try {
      lastFocus.focus({ preventScroll: true });
    } catch (error) {
      /* yoksay */
    }
  }
}

function resetSession(revoke) {
  stopSampleLoop();
  stopTickLoop();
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
  state.gpsPath = 0;
  state.gpsPoints = [];
  state.lastGPSPoint = null;
  state.poses = [];
  state.pathPoints = [];
  state.lastPose = null;
  state.currentPose = null;
  state.osm = { status: 'idle', nearest: null, list: [], error: null, promise: null };
  state.gps = { status: 'idle', location: null, error: null, permission: null, promise: null };
  state.imu.samples = 0;
  state.imu.last = null;
  state.imu.lastGravity = null;
  state.imu.lastRotation = null;
  state.result = null;
  state.pkg = null;
  if (revoke) {
    state.source = 'none';
    state.stream = null;
    state.cameraError = null;
  }
  if (ui) {
    ui.video.srcObject = null;
    ui.video.removeAttribute('src');
    ui.video.load();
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
    setPill(ui.imuPill, ui.imuVal, 'busy', 'Kontrol ediliyor…');
  }
  clearArCanvas();
  refreshRecordButton();
}

function retake() {
  if (!state.open) return;
  if (state.recording) abortRecording();
  stopTracker();
  const hadFile = Boolean(state.file);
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
  state.result = null;
  state.pkg = null;
  state.videoBlob = null;
  state.downloadUrls.forEach((url) => URL.revokeObjectURL(url));
  state.downloadUrls = [];
  ui.result.hidden = true;
  ui.resultInner.replaceChildren();
  ui.timer.textContent = '0:00';
  ui.keys.textContent = '0';
  ui.path.textContent = '0,0 m';
  ui.stage.classList.remove('is-recording');
  ui.rec.classList.remove('is-recording');
  clearArCanvas();
  if (!hadFile) {
    state.source = 'kamera';
    startCamera();
  } else {
    hideFallback();
    refreshRecordButton();
  }
  setHint('Yeni tarama hazır. Kaydı başlatın.');
  refreshRecordButton();
}

/* ---------------------------------------------------------------- kamera */

async function startCamera() {
  if (!ui || state.open === false) return;
  if (state.source === 'dosya' && state.fileUrl) return;
  if (state.source === 'kamera' && state.stream) {
    attachStream(state.stream);
    return;
  }
  await loadSiblings();

  state.source = 'kamera';
  state.mediaKind = 'video';
  ui.video.hidden = false;
  ui.stage.classList.remove('is-still');
  ui.still.hidden = true;
  ui.fallback.hidden = true;
  ui.liveText.textContent = 'Kamera açılıyor…';
  setHint('Kamera izni verin veya bir dosya yükleyin.');
  refreshRecordButton();

  let scanner = null;
  let stream = null;
  const cameraModule = MODS.camera;

  if (cameraModule && typeof cameraModule.CameraScanner === 'function') {
    try {
      scanner = new cameraModule.CameraScanner({ video: ui.video, facingMode: 'environment' });
      const result = await withTimeout(
        attempt([
          () => scanner.start(),
          () => scanner.open(),
          () => scanner.connect(),
          () => scanner.startCamera()
        ]),
        7000,
        'Kamera'
      );
      stream =
        (result && typeof result.getTracks === 'function' && result) ||
        (result && result.stream) ||
        (typeof scanner.getStream === 'function' ? scanner.getStream() : null) ||
        ui.video.srcObject;
      if (!stream && scanner.stream) stream = scanner.stream;
      if (stream && typeof stream.getTracks !== 'function' && stream.video) stream = stream.video;
      if (!stream && scanner.video && scanner.video.srcObject) stream = scanner.video.srcObject;
      if (!stream && ui.video.srcObject) stream = ui.video.srcObject;
    } catch (error) {
      console.info('[VideoFEM tarama] CameraScanner kullanılamadı:', error.message || error);
      if (scanner && typeof scanner.stop === 'function') safeCall(() => scanner.stop());
      scanner = null;
    }
  }

  if (!stream) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      state.cameraError = 'unsupported';
      showFallback('Bu tarayıcı kamera erişimini desteklemiyor. Dosya yükleyerek devam edebilirsiniz.', 'Kamera desteklenmiyor');
      refreshRecordButton();
      return;
    }
    if (!window.isSecureContext) {
      state.cameraError = 'insecure';
      showFallback('Kamera için güvenli bağlantı (HTTPS) gerekir. Dosya yükleyerek devam edebilirsiniz.', 'Güvenli bağlantı gerekli');
      refreshRecordButton();
      return;
    }
    try {
      stream = await withTimeout(
        navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            facingMode: { ideal: 'environment' },
            width: { ideal: 1920 },
            height: { ideal: 1080 }
          }
        }),
        12000,
        'Kamera izni'
      );
      scanner = null;
    } catch (error) {
      state.cameraError = error && error.name ? error.name : 'error';
      const message = cameraErrorMessage(error);
      showFallback(message);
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
    if (ui.video.srcObject !== stream) ui.video.srcObject = stream;
    ui.video.muted = true;
    ui.video.playsInline = true;
    const play = ui.video.play();
    if (play && play.catch) play.catch(() => {});
    ui.stage.classList.add('is-live');
    ui.liveText.textContent = 'Canlı kamera · arka kamera';
    if (state.mediaKind === 'fotograf') return;
    const track = stream && stream.getVideoTracks ? stream.getVideoTracks()[0] : null;
    if (track && track.label) {
      ui.liveText.textContent = `Canlı kamera · ${track.label}`;
    }
  } catch (error) {
    showFallback('Kamera görüntüsü başlatılamadı. Dosya yükleyerek devam edebilirsiniz.');
  }
}

function releaseCamera() {
  if (state.scanner && typeof state.scanner.stop === 'function') {
    safeCall(() => state.scanner.stop());
  }
  state.scanner = null;
  if (state.stream) {
    try {
      state.stream.getTracks().forEach((track) => track.stop());
    } catch (error) {
      /* yoksay */
    }
  }
  state.stream = null;
  if (ui) {
    try {
      ui.video.pause();
      ui.video.srcObject = null;
    } catch (error) {
      /* yoksay */
    }
    ui.stage.classList.remove('is-live');
  }
}

function cameraErrorMessage(error) {
  const name = error && error.name ? error.name : '';
  if (name === 'NotAllowedError' || name === 'SecurityError') {
    return 'Kamera izni verilmedi. Taramayı dosyadan sürdürebilirsiniz.';
  }
  if (name === 'NotFoundError' || name === 'OverconstrainedError') {
    return 'Kamera bulunamadı. Dosya yükleyerek devam edebilirsiniz.';
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return 'Kamera başka bir uygulama tarafından kullanılıyor. Dosya yükleyerek devam edebilirsiniz.';
  }
  if (name === 'AbortError') return 'Kamera başlatma iptal edildi. Yeniden deneyin.';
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
  if (file.size > 500 * 1024 * 1024) {
    throw new Error('Dosya 500 MB sınırını aşıyor.');
  }
  const isVideo = file.type.startsWith('video/');
  const isImage = file.type.startsWith('image/');
  if (!isVideo && !isImage) {
    throw new Error('Video veya fotoğraf seçin.');
  }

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
    ui.video.hidden = false;
    ui.video.loop = true;
    ui.video.muted = true;
    ui.video.playsInline = true;
    ui.video.src = state.fileUrl;
    ui.video.load();
    try {
      await withTimeout(
        new Promise((resolve, reject) => {
          const ok = () => {
            cleanup();
            resolve();
          };
          const fail = () => {
            cleanup();
            reject(new Error('Video açılamadı; MP4 (H.264) veya WebM deneyin.'));
          };
          const cleanup = () => {
            ui.video.removeEventListener('loadeddata', ok);
            ui.video.removeEventListener('error', fail);
          };
          ui.video.addEventListener('loadeddata', ok);
          ui.video.addEventListener('error', fail);
        }),
        15000,
        'Video'
      );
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
    setHint('Fotoğraf hazır. Kaydı başlatın; ölçek çıkarımı tek kareyle yapılır.');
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
  state.gpsPath = 0;
  state.gpsPoints = [];
  state.pathPoints = [];
  state.lastPose = null;
  state.lastGPSPoint = null;
  state.poses = [];
  state.videoBlob = null;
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
    startMediaRecorder(state.stream);
  } else if (state.mediaKind === 'video' && state.source === 'dosya' && ui.video) {
    try {
      ui.video.currentTime = 0;
      const play = ui.video.play();
      if (play && play.catch) play.catch(() => {});
    } catch (error) {
      /* yoksay */
    }
  }

  if (state.mediaKind === 'fotograf' && state.source === 'dosya') {
    captureStillFrame();
  }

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
  stopRecorder();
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

  if (ui) {
    ui.stage.classList.remove('is-recording');
    ui.rec.classList.remove('is-recording');
    ui.guide.classList.remove('is-recording');
    ui.guideSub.textContent = 'Köşeleri kadrajda tutun; hızlı dönmeyin.';
    ui.recTitle.textContent = 'Taramayı Bitir';
    ui.recSub.textContent = 'Ölçek hesaplanıyor…';
    ui.rec.disabled = true;
    ui.timer.textContent = timerText(state.elapsedMs);
  }
  vibrate([35, 40, 35]);

  if (state.elapsedMs < 2500) {
    toast('Kayıt kısa sürdü; ölçek güvenilirliği düşük olabilir.');
  }

  if (state.source === 'dosya' && state.mediaKind === 'video') {
    try {
      ui.video.pause();
    } catch (error) {
      /* yoksay */
    }
  }

  releaseCamera();
  ui.result.hidden = false;
  ui.resultInner.innerHTML = `
    <div class="vfscan-result__inner">
      <div class="vfscan-processing">
        <span class="vfscan-spinner" aria-hidden="true"></span>
        <span id="vf-processing-text">Kareler seçiliyor ve ölçek hesaplanıyor…</span>
      </div>
    </div>`;

  if (state.osm.status === 'loading' && state.osm.promise) {
    try {
      await withTimeout(state.osm.promise, 9000, 'OSM araması');
    } catch (error) {
      console.info('[VideoFEM tarama] OSM beklemesi:', error.message);
    }
  }

  pruneFrames();
  const pkg = await buildPackage();
  state.pkg = pkg;
  state.result = packageToResult(pkg);
  renderResult(state.result, pkg);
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
    ui.path.textContent = `${fmt(Math.max(state.xr.path, state.gpsPath), 1, 1)} m`;
    ui.keys.textContent = String(state.frames.length);
  }, 120);
}

function stopTickLoop() {
  if (state.tickTimer) {
    clearInterval(state.tickTimer);
    state.tickTimer = 0;
  }
}

function startSampleLoop() {
  stopSampleLoop();
  if (state.mediaKind === 'fotograf') return;
  state.sampleTimer = setInterval(() => {
    sampleVideoFrame();
  }, 280);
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

/* Tracker varsa güncel pozu yolu ekler; XR mesafesini biriktirir. */
function samplePose() {
  if (!state.xr.running) return;
  const pose = readPose();
  if (!pose) return;
  if (state.lastPose) {
    const dx = pose.x - state.lastPose.x;
    const dy = (pose.y || 0) - (state.lastPose.y || 0);
    const dz = pose.z - state.lastPose.z;
    const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (Number.isFinite(d) && d > 0.01 && d < 5) state.xr.path += d;
  }
  state.lastPose = pose;
  state.currentPose = pose;
  state.poses.push(pose);
  if (state.poses.length > 900) state.poses.shift();
  if (state.pathPoints.length < 700) {
    state.pathPoints.push({ x: pose.x, z: pose.z, src: 'xr' });
  }
  if (ui && ui.path) ui.path.textContent = `${fmt(Math.max(state.xr.path, state.gpsPath), 1, 1)} m`;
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
  return ui && ui.video && ui.video.readyState >= 2 && ui.video.videoWidth > 0 && ui.video.videoHeight > 0;
}

function laplacianVariance(source, sw, sh) {
  if (!grayCtx) return 0;
  const w = 96;
  const h = Math.max(32, Math.round((w * sh) / sw));
  grayCanvas.width = w;
  grayCanvas.height = h;
  try {
    grayCtx.drawImage(source, 0, 0, w, h);
  } catch (error) {
    return 0;
  }
  let data;
  try {
    data = grayCtx.getImageData(0, 0, w, h).data;
  } catch (error) {
    return 0;
  }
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
      const lap =
        4 * gray[idx] - gray[idx - 1] - gray[idx + 1] - gray[idx - w] - gray[idx + w];
      sum += lap;
      sumSq += lap * lap;
      n++;
    }
  }
  if (!n) return 0;
  const mean = sum / n;
  return Math.max(0, sumSq / n - mean * mean) / (255 * 255);
}

function thumbnail(source, sw, sh) {
  if (!thumbCtx) return null;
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
  if (
    state.frames.length < MAX_FRAMES &&
    sharp >= threshold &&
    (t - state.lastKeepAt >= 0.3 || state.lastKeepAt < 0)
  ) {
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
    state.frames.push({
      t: 0,
      sharpness: sharp,
      width,
      height,
      thumb: image,
      pose: null
    });
    ui.keys.textContent = '1';
  }
}

function pruneFrames() {
  if (state.frames.length <= 36) {
    state.frames.sort((a, b) => a.t - b.t);
    return;
  }
  const ranked = state.frames.slice().sort((a, b) => b.sharpness - a.sharpness);
  const accepted = [];
  for (const frame of ranked) {
    if (accepted.length >= 36) break;
    if (accepted.every((other) => Math.abs(other.t - frame.t) >= 0.35)) accepted.push(frame);
  }
  if (!accepted.length) accepted.push(ranked[0]);
  accepted.sort((a, b) => a.t - b.t);
  state.frames = accepted;
}

/* ------------------------------------------------------------ MediaRecorder */

function startMediaRecorder(stream) {
  stopRecorder(false);
  if (typeof window.MediaRecorder === 'undefined') {
    console.info('[VideoFEM tarama] MediaRecorder desteklenmiyor; video indirme kapalı.');
    return;
  }
  const types = [
    'video/webm;codecs=vp9',
    'video/webm;codecs=vp8',
    'video/webm',
    'video/mp4'
  ];
  const mimeType = types.find((type) => {
    try {
      return window.MediaRecorder.isTypeSupported && window.MediaRecorder.isTypeSupported(type);
    } catch (error) {
      return false;
    }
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
      console.info('[VideoFEM tarama] Kayıt hatası:', event.error || event);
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
  if (!recorder) {
    return Promise.resolve(null);
  }
  state.recorder = null;
  if (recorder.state === 'inactive') {
    const chunks = state.recorderChunks || [];
    if (!chunks.length) return Promise.resolve(null);
    return Promise.resolve(new Blob(chunks, { type: state.recorderMime || 'video/webm' }));
  }
  const done = new Promise((resolve) => {
    const finish = () => {
      const chunks = state.recorderChunks || [];
      resolve(chunks.length ? new Blob(chunks, { type: state.recorderMime || 'video/webm' }) : null);
    };
    recorder.addEventListener('stop', finish, { once: true });
    setTimeout(finish, 3000);
  });
  try {
    recorder.stop();
  } catch (error) {
    console.info('[VideoFEM tarama] Kayıt durdurulamadı:', error.message || error);
  }
  return wait ? done : Promise.resolve(null);
}

/* ------------------------------------------------------------------- WebXR */

function requestImuPermission() {
  try {
    if (typeof window.DeviceMotionEvent === 'undefined') return;
    if (typeof window.DeviceMotionEvent.requestPermission === 'function') {
      window.DeviceMotionEvent.requestPermission()
        .then((permission) => {
          state.imu.permission = permission;
          if (permission !== 'granted') {
            setPill(ui.imuPill, ui.imuVal, 'off', 'İzin yok', 'Hareket sensörü izni verilmedi.');
          }
        })
        .catch(() => {
          state.imu.permission = 'denied';
          setPill(ui.imuPill, ui.imuVal, 'off', 'İzin yok', 'Hareket sensörü izni verilmedi.');
        });
    }
  } catch (error) {
    /* yoksay */
  }
}

function startImuProbe() {
  stopImuProbe();
  state.imu.supported = typeof window.DeviceMotionEvent !== 'undefined';
  state.imu.startedAt = performance.now();
  state.imu.samples = 0;
  state.imu.last = null;
  state.imu.lastGravity = null;
  state.imu.lastRotation = null;

  if (state.imu.supported) {
    state.imuHandler = (event) => {
      state.imu.samples += 1;
      const acc = event.accelerationIncludingGravity || event.acceleration;
      const rot = event.rotationRate;
      if (acc) {
        state.imu.lastGravity = {
          x: Number.isFinite(acc.x) ? acc.x : null,
          y: Number.isFinite(acc.y) ? acc.y : null,
          z: Number.isFinite(acc.z) ? acc.z : null
        };
        state.imu.last = state.imu.lastGravity;
      }
      if (rot) {
        state.imu.lastRotation = {
          alpha: Number.isFinite(rot.alpha) ? rot.alpha : null,
          beta: Number.isFinite(rot.beta) ? rot.beta : null,
          gamma: Number.isFinite(rot.gamma) ? rot.gamma : null
        };
      }
      if (state.imu.samples === 1) {
        setPill(ui.imuPill, ui.imuVal, 'ok', 'Aktif', 'Hareket sensörü verisi geliyor.');
      }
    };
    window.addEventListener('devicemotion', state.imuHandler, { passive: true });
  }

  // Bazı masaüstü tarayıcılar olay göndermez; kısa süre sonra "desteklenmiyor" de.
  imuProbeTimer = setTimeout(() => {
    if (!state.open) return;
    if (!state.imu.samples) {
      setPill(
        ui.imuPill,
        ui.imuVal,
        'off',
        'Desteklenmiyor',
        'Bu cihaz/tarayıcı hareket sensörü verisi vermiyor.'
      );
    }
  }, 1800);
}

function stopImuProbe() {
  if (state.imuHandler) {
    window.removeEventListener('devicemotion', state.imuHandler);
    state.imuHandler = null;
  }
  if (imuProbeTimer) {
    clearTimeout(imuProbeTimer);
    imuProbeTimer = 0;
  }
}

async function checkXrSupport() {
  if (!state.open) return;
  if (!navigator.xr || typeof navigator.xr.isSessionSupported !== 'function') {
    state.xr.supported = false;
    setPill(ui.xrPill, ui.xrVal, 'off', 'Desteklenmiyor', 'WebXR bu tarayıcıda yok.');
    return;
  }
  const module = MODS.webxr;
  let support = null;
  if (module && typeof module.checkWebXRSupport === 'function') {
    support = await attempt([
      () => module.checkWebXRSupport(),
      () => module.checkWebXRSupport('immersive-ar')
    ]);
  }
  let supported = false;
  if (typeof support === 'boolean') {
    supported = support;
  } else if (support && typeof support === 'object') {
    supported = Boolean(
      pick(support, ['supported', 'destekleniyor', 'destek', 'ok', 'available', 'availableAR', 'ar'])
    );
  }
  if (!supported) {
    supported = await attempt([() => navigator.xr.isSessionSupported('immersive-ar')]);
  }
  state.xr.supported = Boolean(supported);
  if (state.xr.supported) {
    setPill(ui.xrPill, ui.xrVal, 'warn', 'Hazır', 'WebXR destekleniyor; kayıtla birlikte başlatılır.');
  } else {
    setPill(
      ui.xrPill,
      ui.xrVal,
      'off',
      'Desteklenmiyor',
      'Bu tarayıcı/cihaz WebXR AR oturumunu desteklemiyor; GPS yolu kullanılır.'
    );
  }
  ui.pathLabel.textContent = currentPathLabel();
}

async function startTracker() {
  if (!state.xr.supported) return;
  const module = MODS.webxr;
  if (!module || typeof module.WebXRTracker !== 'function') return;
  if (state.tracker) return;
  try {
    const tracker = new module.WebXRTracker({ referenceSpace: 'local-floor' });
    state.tracker = tracker;
    await withTimeout(
      attempt([
        () => tracker.start(),
        () => tracker.startSession && tracker.startSession(),
        () => tracker.open && tracker.open()
      ]),
      8000,
      'WebXR'
    );
    state.xr.running = true;
    state.xr.error = null;
    setPill(ui.xrPill, ui.xrVal, 'ok', 'Aktif', 'WebXR oturumu açık; konumlar metre cinsinden.');
    ui.pathLabel.textContent = 'WebXR yolu';
  } catch (error) {
    state.xr.running = false;
    state.xr.error = error.message || String(error);
    console.info('[VideoFEM tarama] WebXR izleyici başlatılamadı:', state.xr.error);
    setPill(ui.xrPill, ui.xrVal, 'warn', 'Hazır', 'WebXR destekleniyor; oturum açılamadı, GPS yolu kullanılır.');
    if (state.tracker && typeof state.tracker.stop === 'function') safeCall(() => state.tracker.stop());
    state.tracker = null;
  }
}

async function stopTracker() {
  const tracker = state.tracker;
  state.tracker = null;
  state.xr.running = false;
  if (tracker && typeof tracker.stop === 'function') {
    try {
      await tracker.stop();
    } catch (error) {
      /* yoksay */
    }
  }
  if (state.open && ui && state.xr.supported) {
    setPill(ui.xrPill, ui.xrVal, 'warn', 'Hazır', 'WebXR destekleniyor; kayıtla birlikte başlatılır.');
  }
}

function posePosition(pose) {
  if (!pose) return null;
  if (Array.isArray(pose) && pose.length >= 3) {
    return { x: Number(pose[0]), y: Number(pose[1]), z: Number(pose[2]) };
  }
  if (Array.isArray(pose.position) && pose.position.length >= 3) {
    return { x: Number(pose.position[0]), y: Number(pose.position[1]), z: Number(pose.position[2]) };
  }
  if (Array.isArray(pose.translation) && pose.translation.length >= 3) {
    return {
      x: Number(pose.translation[0]),
      y: Number(pose.translation[1]),
      z: Number(pose.translation[2])
    };
  }
  const p = pose.position || pose.pos || pose.translation || pose.transform && pose.transform.position;
  if (p && typeof p === 'object') {
    const x = num(p.x);
    const y = num(p.y);
    const z = num(p.z);
    if (x !== null && y !== null && z !== null) return { x, y, z };
  }
  if (pose.transform && pose.transform.matrix && pose.transform.matrix.length >= 16) {
    const m = pose.transform.matrix;
    return { x: Number(m[12]), y: Number(m[13]), z: Number(m[14]) };
  }
  return null;
}

function poseRotation(pose) {
  if (!pose) return null;
  const q = pose.orientation || pose.quaternion || pose.rot;
  if (q && typeof q === 'object') {
    const x = num(q.x);
    const y = num(q.y);
    const z = num(q.z);
    const w = num(q.w);
    if (x !== null && y !== null && z !== null && w !== null) return { x, y, z, w };
  }
  return null;
}

function clonePose(pose) {
  if (!pose) return null;
  return {
    t: pose.t,
    x: pose.x,
    y: pose.y,
    z: pose.z,
    qx: pose.qx,
    qy: pose.qy,
    qz: pose.qz,
    qw: pose.qw
  };
}

function readPose() {
  const tracker = state.tracker;
  if (!tracker) return null;
  const raw =
    safeCall(() => (typeof tracker.getPose === 'function' ? tracker.getPose() : null)) ||
    safeCall(() => (typeof tracker.pose === 'function' ? tracker.pose() : null)) ||
    safeCall(() => tracker.pose) ||
    safeCall(() => (typeof tracker.getPosition === 'function' ? tracker.getPosition() : null)) ||
    safeCall(() => tracker.position);
  const pos = posePosition(raw);
  if (!pos) return null;
  const rot = poseRotation(raw);
  return {
    t: Math.max(0, performance.now() - state.startedAt) / 1000,
    x: pos.x,
    y: pos.y,
    z: pos.z,
    qx: rot ? rot.x : null,
    qy: rot ? rot.y : null,
    qz: rot ? rot.z : null,
    qw: rot ? rot.w : null
  };
}

/* --------------------------------------------------------------------- GPS */

function normalizeLocation(raw) {
  if (!raw) return null;
  const coords = raw.coords || raw.konum || raw.location || raw;
  const lat = num(
    pick(coords, ['lat', 'latitude', 'enlem']) ??
      (Array.isArray(coords) ? coords[0] : undefined)
  );
  const lon = num(
    pick(coords, ['lon', 'lng', 'longitude', 'boylam']) ??
      (Array.isArray(coords) ? coords[1] : undefined)
  );
  const accuracy = num(pick(coords, ['accuracy', 'dogruluk', 'acc'])) ??
    num(pick(raw, ['accuracy', 'dogruluk', 'acc']));
  if (lat === null || lon === null) return null;
  if (Math.abs(lat) > 90 || Math.abs(lon) > 180) return null;
  return { lat, lon, accuracy: accuracy !== null ? Math.abs(accuracy) : null };
}

function locate() {
  if (state.gps.promise) return state.gps.promise;
  state.gps.status = 'loading';
  if (ui) setPill(ui.osmPill, ui.osmVal, 'busy', 'Konum alınıyor…');
  const module = MODS.sensors;
  state.gps.promise = (async () => {
    let location = null;
    if (module && typeof module.getCurrentLocation === 'function') {
      const raw = await attempt([
        () => module.getCurrentLocation({ timeout: 9000, maximumAge: 4000 }),
        () => module.getCurrentLocation({ timeout: 9000 }),
        () => module.getCurrentLocation()
      ]);
      location = normalizeLocation(raw);
    }
    if (!location && navigator.geolocation) {
      location = await attempt([
        () =>
          new Promise((resolve, reject) => {
            navigator.geolocation.getCurrentPosition(
              (pos) => resolve({ lat: pos.coords.latitude, lon: pos.coords.longitude, accuracy: pos.coords.accuracy }),
              (error) => reject(error),
              { enableHighAccuracy: true, timeout: 9000, maximumAge: 4000 }
            );
          })
      ]);
      location = normalizeLocation(location);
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
      if (ui) {
        setPill(
          ui.osmPill,
          ui.osmVal,
          'warn',
          'Konum izni yok',
          'Konum alınamadı; OSM binası otomatik bulunamıyor.'
        );
      }
    }
    return location;
  })();
  state.gps.promise.finally(() => {
    state.gps.promise = null;
  });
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
      throw new Error('Konum alınamadı');
    }
    let list = [];
    try {
      list = await fetchNearbyBuildings(location);
    } catch (error) {
      state.osm.error = error.message || String(error);
      console.info('[VideoFEM tarama] OSM araması başarısız:', state.osm.error);
    }
    if (!Array.isArray(list) || !list.length) {
      state.osm.status = 'none';
      state.osm.nearest = null;
      state.osm.list = [];
      if (ui) {
        setPill(
          ui.osmPill,
          ui.osmVal,
          'warn',
          'Bina bulunamadı',
          'Yakın çevrede OSM bina izi yok. Yaklaşık ölçü WebXR/IMU ile hesaplanır.'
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
  try {
    await run;
  } catch (error) {
    /* durum yukarıda işaretlendi */
  } finally {
    state.osm.promise = null;
    if (ui) {
      ui.osmBtn.disabled = false;
      ui.osmBtn.textContent = 'Konumdan Bina Bul';
    }
  }
}

function updateOsmPill() {
  if (!ui) return;
  const nearest = state.osm.nearest;
  if (!nearest) {
    setPill(ui.osmPill, ui.osmVal, 'warn', 'Bina bulunamadı');
    return;
  }
  const d = nearest.dims || {};
  const dimsText =
    d.W !== undefined && d.W !== null && d.L !== undefined && d.L !== null
      ? `${fmt(d.W, 1, 2)} × ${fmt(d.L, 1, 2)} m`
      : 'ölçü yok';
  const name = nearest.name || 'Yakın bina';
  const distanceText = Number.isFinite(nearest.distance)
    ? `${fmt(nearest.distance, 0, 0)} m uzakta`
    : 'mesafe bilinmiyor';
  const heightText = d.H
    ? ` · yükseklik ${fmt(d.H, 1, 1)} m (${nearest.heightSource === 'etiket' ? 'OSM etiketi' : 'kat sayısı'})`
    : ' · yükseklik OSM’de yok';
  setPill(
    ui.osmPill,
    ui.osmVal,
    'ok',
    `${name} · ${dimsText}`,
    `${distanceText}${heightText}`
  );
}

async function fetchNearbyBuildings(location) {
  const module = MODS.sensors;
  if (module && typeof module.fetchNearbyOsmBuildings === 'function') {
    const raw = await attempt([
      () =>
        module.fetchNearbyOsmBuildings({
          lat: location.lat,
          lon: location.lon,
          radius: OSM_RADIUS_M,
          around: OSM_RADIUS_M
        }),
      () => module.fetchNearbyOsmBuildings(location, OSM_RADIUS_M),
      () => module.fetchNearbyOsmBuildings(location.lat, location.lon, OSM_RADIUS_M),
      () => module.fetchNearbyOsmBuildings(location)
    ]);
    const list = normalizeBuildings(raw, location);
    if (list.length) return list;
  }
  return fetchOverpassBuildings(location);
}

function normalizeBuildings(raw, location) {
  if (!raw) return [];
  let list = raw;
  if (!Array.isArray(list)) {
    list = pick(raw, ['buildings', 'binalar', 'elements', 'results', 'data', 'liste']);
  }
  if (!Array.isArray(list)) return [];
  const output = [];
  for (const item of list) {
    if (!item || typeof item !== 'object') continue;
    const tags = item.tags || item.etiketler || {};
    const center = item.center || item.centroid || item.merkez || null;
    // sensors-gps.js izleri `points: [[east, north], ...]` metre cinsindendir.
    // Onları derece sanmamak için ayrı tutulur.
    const metricPoints = Array.isArray(item.points) && item.points.length >= 3
      ? item.points
          .filter((p) => Array.isArray(p) && Number.isFinite(p[0]) && Number.isFinite(p[1]))
          .map((p) => ({ east: p[0], north: p[1] }))
      : null;
    const polygonRaw =
      item.geometry ||
      item.polygon ||
      item.footprint ||
      item.izin ||
      (Array.isArray(item.nodes) ? item.nodes : null) ||
      (metricPoints ? null : Array.isArray(item.points) ? item.points : null);
    let polygon = [];
    if (Array.isArray(polygonRaw)) {
      polygon = polygonRaw
        .map((p) => {
          if (!p) return null;
          if (Array.isArray(p)) return { lat: num(p[0]), lon: num(p[1]) };
          return { lat: num(p.lat), lon: num(p.lon) };
        })
        .filter((p) => p && p.lat !== null && p.lon !== null);
    } else if (item.members && Array.isArray(item.members)) {
      const ring = item.members
        .filter((m) => m && m.role !== 'inner' && Array.isArray(m.geometry))
        .map((m) => m.geometry)
        .sort((a, b) => b.length - a.length)[0];
      if (Array.isArray(ring)) {
        polygon = ring
          .map((p) => ({ lat: num(p.lat), lon: num(p.lon) }))
          .filter((p) => p.lat !== null && p.lon !== null);
      }
    }

    const computed = metricPoints
      ? footprintDimensions(metricPoints)
      : polygon.length >= 3
        ? footprintDimensions(polygon)
        : null;
    // Modülün kendi metrik ölçüleri en güvenilir kaynaktır.
    const moduleDims = sanityDims(
      num(pick(item, ['widthM', 'genislik_m', 'width_m'])) ?? null,
      num(pick(item, ['lengthM', 'uzunluk_m', 'length_m'])) ?? null,
      num(pick(item, ['heightM', 'yukseklik_m', 'height_m'])) ?? null
    );
    const directDims = normalizeDims(
      pick(item, ['dims', 'dimensions', 'boyutlar', 'olcu', 'kutu']) || item
    );
    const dims = moduleDims || computed || directDims;
    if (!dims || !dims.W || !dims.L) continue;

    const centerPoint =
      (center && normalizePoint(center)) ||
      (polygon.length ? centroidOf(polygon) : { lat: location.lat, lon: location.lon });
    const distance =
      num(pick(item, ['distance', 'mesafe', 'distance_m'])) ??
      haversine(location, centerPoint);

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
      center: centerPoint,
      dims: { W: dims.W, L: dims.L, H: heightInfo.height },
      heightSource: heightInfo.source,
      footprint: polygon.slice(0, 120),
      tags: simplifyTags(tags),
      levels: heightInfo.levels
    });
  }
  output.sort((a, b) => a.distance - b.distance);
  return output;
}

function normalizePoint(point) {
  const lat = num(pick(point, ['lat', 'latitude', 'enlem']));
  const lon = num(pick(point, ['lon', 'lng', 'longitude', 'boylam']));
  return lat !== null && lon !== null ? { lat, lon } : null;
}

function simplifyTags(tags) {
  if (!tags || typeof tags !== 'object') return {};
  const keys = [
    'name',
    'building',
    'building:levels',
    'height',
    'addr:street',
    'addr:housenumber',
    'amenity'
  ];
  const output = {};
  for (const key of keys) {
    if (tags[key] !== undefined) output[key] = String(tags[key]);
  }
  return output;
}

function buildingHeight(tags, item) {
  const heightRaw =
    pick(tags, ['height', 'building:height', 'yukseklik']) ??
    pick(item, ['height', 'height_m', 'yukseklik_m', 'yukseklik']);
  const direct = parseMeters(heightRaw);
  if (direct !== null && direct > 1.2 && direct < 200) {
    return { height: direct, source: 'etiket', levels: null };
  }
  const levelsRaw =
    pick(tags, ['building:levels', 'building:levels:aboveground', 'levels']) ??
    pick(item, ['levels', 'kat', 'kat_sayisi']);
  const levels = num(levelsRaw);
  if (levels !== null && levels > 0 && levels < 80) {
    return { height: levels * 3.2, source: 'kat', levels };
  }
  return { height: 3.2, source: 'varsayilan', levels: null };
}

function parseMeters(value) {
  if (value === undefined || value === null) return null;
  const n = num(value);
  if (n !== null) return n;
  const match = String(value).replace(',', '.').match(/\d+(?:\.\d+)?/);
  return match ? Number(match[0]) : null;
}

async function fetchOverpassBuildings(location) {
  const query = `[out:json][timeout:18];(
    way["building"](around:${OSM_RADIUS_M},${location.lat},${location.lon});
    relation["building"](around:${OSM_RADIUS_M},${location.lat},${location.lon});
  );out tags geom 60;`;
  const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
  const timeout = setTimeout(() => {
    if (controller) controller.abort();
  }, 16000);
  try {
    const response = await fetch('https://overpass-api.de/api/interpreter', {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded; charset=UTF-8' },
      body: `data=${encodeURIComponent(query)}`,
      signal: controller ? controller.signal : undefined
    });
    if (!response.ok) throw new Error(`OSM servisi ${response.status} döndü.`);
    const data = await response.json();
    return normalizeBuildings(data, location);
  } finally {
    clearTimeout(timeout);
  }
}

function centroidOf(points) {
  let lat = 0;
  let lon = 0;
  for (const p of points) {
    lat += p.lat;
    lon += p.lon;
  }
  return { lat: lat / points.length, lon: lon / points.length };
}

function haversine(a, b) {
  const R = 6371000;
  const toRad = (d) => (d * Math.PI) / 180;
  const dLat = toRad(b.lat - a.lat);
  const dLon = toRad(b.lon - a.lon);
  const lat1 = toRad(a.lat);
  const lat2 = toRad(b.lat);
  const h =
    Math.sin(dLat / 2) ** 2 + Math.cos(lat1) * Math.cos(lat2) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(h)));
}

function footprintDimensions(points) {
  if (!points || points.length < 3) return null;

  // sensors-gps.js izleri yerel ENU [east, north] METRE olarak döndürür.
  // Daha önce bu noktalar lat/lon sanılıp derece farkı × 111320 ile
  // çarpılıyordu; bu, 8 m'lik bir binayı 97 km gibi gösteriyordu.
  // Burada hem {x,y} metre hem {lat,lon} girdisi desteklenir.
  const asMeters = (p) =>
    (Number.isFinite(p.east) && Number.isFinite(p.north))
      ? { x: p.east, y: p.north }
      : (Number.isFinite(p.x) && Number.isFinite(p.y) && !Number.isFinite(p.lat))
        ? { x: p.x, y: p.y }
        : null;

  const metric = points.map(asMeters);
  let pts;

  if (metric.every(Boolean)) {
    pts = metric;
  } else {
    // Coğrafi girdi: yalnızca burada derece → metre dönüşümü yapılır.
    const center = centroidOf(points);
    const mPerLat = 111320;
    const mPerLon = 111320 * Math.cos((center.lat * Math.PI) / 180);
    pts = points.map((p) => ({
      x: (p.lon - center.lon) * mPerLon,
      y: (p.lat - center.lat) * mPerLat
    }));
  }

  let cx = 0;
  let cy = 0;
  for (const p of pts) {
    cx += p.x;
    cy += p.y;
  }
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
  if (a > b) {
    const tmp = a;
    a = b;
    b = tmp;
  }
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
    if (distance >= 1.6 && accuracy < 60) {
      state.gpsPath += distance;
      state.lastGPSPoint = location;
      state.gpsPoints.push({
        lat: location.lat,
        lon: location.lon,
        t: Math.max(0, performance.now() - state.startedAt) / 1000
      });
      if (state.gpsPoints.length > 400) state.gpsPoints.shift();
      const origin = state.gpsPoints[0];
      if (origin) {
        const mPerLat = 111320;
        const mPerLon = 111320 * Math.cos((origin.lat * Math.PI) / 180);
        state.pathPoints.push({
          x: (location.lon - origin.lon) * mPerLon,
          z: (location.lat - origin.lat) * mPerLat,
          src: 'gps'
        });
        if (state.pathPoints.length > 700) state.pathPoints.shift();
      }
      if (ui) ui.path.textContent = `${fmt(Math.max(state.xr.path, state.gpsPath), 1, 1)} m`;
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

function currentPathLabel() {
  if (state.xr.running) return 'WebXR yolu';
  if (state.gps.location) return 'GPS yolu';
  return 'WebXR yolu';
}

/* ------------------------------------------------------------------- çizim */

function drawAr() {
  if (!ui || !ui.ar) return;
  const canvas = ui.ar;
  const stage = ui.stage;
  if (!canvas || !stage) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(1, stage.clientWidth);
  const height = Math.max(1, stage.clientHeight);
  if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
  }
  const ctx = canvas.getContext('2d');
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
  const insetX = width * 0.2;
  const insetY = height * 0.18;
  const scale = Math.min((width - insetX * 2) / spanX, (height - insetY * 2) / spanZ);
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
  if (!ctx) return;
  ctx.clearRect(0, 0, ui.ar.width, ui.ar.height);
}

/* ------------------------------------------------------------ kapasite tespiti */

async function detectEnvironment() {
  await loadSiblings();
  let caps = null;
  if (MODS.camera && typeof MODS.camera.detectCapabilities === 'function') {
    caps = await attempt([
      () => MODS.camera.detectCapabilities(),
      () => MODS.camera.detectCapabilities({})
    ]);
  }
  state.capabilities = caps || null;
  await checkXrSupport();
}

/* ------------------------------------------------------------ ölçek motoru */

function normalizeDims(raw, depth = 0) {
  if (raw === undefined || raw === null || depth > 2) return null;
  if (Array.isArray(raw) && raw.length >= 3) {
    const W = num(raw[0]);
    const L = num(raw[1]);
    let H = num(raw[2]);
    if (W === null || L === null) return null;
    if (H === 0) H = null;
    return sanityDims(W, L, H);
  }
  if (Array.isArray(raw) && raw.length === 2) {
    const W = num(raw[0]);
    const L = num(raw[1]);
    return sanityDims(W, L, null);
  }
  if (typeof raw === 'number') return null;
  if (typeof raw !== 'object') return null;

  const directW = num(pick(raw, ['W', 'w', 'width', 'genislik', 'genişlik']));
  const directL = num(pick(raw, ['L', 'l', 'length', 'uzunluk']));
  const directH = num(
    pick(raw, ['H', 'h', 'height', 'yukseklik', 'yükseklik'])
  );
  if (directW !== null && directL !== null) {
    return sanityDims(directW, directL, directH === 0 ? null : directH);
  }

  const nested = pick(raw, ['dims', 'dimensions', 'boyutlar', 'olcu', 'olçü', 'kutu', 'size']);
  if (nested !== undefined) {
    const result = normalizeDims(nested, depth + 1);
    if (result) return result;
  }

  const wM = num(pick(raw, ['genislik_m', 'genişlik_m', 'width_m', 'w_m']));
  const lM = num(pick(raw, ['uzunluk_m', 'length_m', 'l_m']));
  const hM = num(pick(raw, ['yukseklik_m', 'yükseklik_m', 'height_m', 'h_m']));
  if (wM !== null && lM !== null) return sanityDims(wM, lM, hM);

  return null;
}

function sanityDims(W, L, H) {
  if (W === null || L === null) return null;
  if (!(W > 0.3 && W < 300 && L > 0.3 && L < 300)) return null;
  const height = H !== null && H > 0.3 && H < 300 ? H : null;
  return { W, L, H: height };
}

function uncertaintyValue(raw) {
  if (!raw || typeof raw !== 'object') return null;
  let value = pick(raw, [
    'uncertainty',
    'belirsizlik',
    'sigma',
    'std',
    'relativeError',
    'relative_error',
    'hata',
    'error',
    'erreur'
  ]);
  if (typeof value === 'string') {
    const match = value.match(/-?\d+(?:[.,]\d+)?/);
    value = match ? Number(match[0].replace(',', '.')) : null;
    if (value !== null) {
      if (value > 1 || String(raw.belirsizlik || raw.uncertainty || '').includes('%')) value /= 100;
    }
  }
  if (typeof value === 'number' && Number.isFinite(value)) {
    if (value > 1) value /= 100;
    return Math.min(0.9, Math.max(0.005, Math.abs(value)));
  }
  const confidence = num(pick(raw, ['confidence', 'guven', 'güven', 'reliability']));
  if (confidence !== null) {
    const c = confidence > 1 ? confidence / 100 : confidence;
    if (c >= 0 && c <= 1) return Math.min(0.9, Math.max(0.005, 1 - c));
  }
  return null;
}

function sourceName(raw, fallback) {
  const value = raw && typeof raw === 'object' ? pick(raw, ['method', 'source', 'yontem', 'yöntem', 'kaynak']) : null;
  if (!value) return fallback;
  const text = String(value).toLocaleLowerCase('tr-TR');
  if (text.includes('hibrit') || text.includes('hybrid') || text.includes('fused')) return 'Hibrit';
  if (text.includes('webxr') || text.includes('xr')) return 'WebXR';
  if (text.includes('osm') || text.includes('footprint') || text.includes('bina izi')) return 'OSM';
  if (text.includes('imu') || text.includes('hareket')) return 'IMU';
  return fallback;
}

function normalizeEstimate(raw, fallbackSource, fallbackUncertainty) {
  if (raw === undefined || raw === null) return null;
  if (typeof raw === 'number') {
    if (!Number.isFinite(raw)) return null;
    return {
      source: fallbackSource,
      scale: raw,
      dims: null,
      uncertainty: fallbackUncertainty,
      raw
    };
  }
  if (Array.isArray(raw)) {
    const dims = normalizeDims(raw);
    if (!dims) return null;
    return {
      source: fallbackSource,
      scale: null,
      dims,
      uncertainty: fallbackUncertainty,
      raw
    };
  }
  if (typeof raw !== 'object') return null;

  let object = raw;
  if (
    !object.dims &&
    !object.dimensions &&
    !object.boyutlar &&
    !object.kutu &&
    !pick(object, ['W', 'w', 'width', 'genislik'])
  ) {
    const nested = pick(object, ['result', 'estimate', 'olcek', 'ölçek', 'scaleResult']);
    if (nested && typeof nested === 'object') object = nested;
  }

  const dims = normalizeDims(object);
  const scale = num(
    pick(object, [
      'scale',
      'olcek',
      'ölçek',
      'metersPerUnit',
      'meters_per_unit',
      'm_per_unit',
      'metre_per_birim',
      'factor',
      's',
      'value'
    ])
  );
  const uncertainty = uncertaintyValue(object) ?? fallbackUncertainty;
  const source = sourceName(object, fallbackSource);
  if (!dims && (scale === null || !Number.isFinite(scale))) return null;
  return { source, scale, dims, uncertainty, raw: object };
}

function fallbackOsmEstimate(osm) {
  if (!osm || !osm.dims) return null;
  const heightKnown = osm.heightSource === 'etiket' || osm.heightSource === 'kat';
  const u = Math.sqrt(0.15 ** 2 + (heightKnown ? 0.1 ** 2 : 0.25 ** 2));
  return {
    source: 'OSM',
    scale: null,
    dims: {
      W: osm.dims.W,
      L: osm.dims.L,
      H: osm.dims.H || 3.2
    },
    uncertainty: u,
    heightSource: osm.heightSource || 'varsayilan',
    osmName: osm.name,
    raw: osm
  };
}

function compatibleDims(a, b) {
  if (!a || !b) return true;
  for (const axis of ['W', 'L']) {
    if (a[axis] !== undefined && a[axis] !== null && b[axis] !== undefined && b[axis] !== null) {
      const ratio = a[axis] / b[axis];
      if (!(ratio > 0.45 && ratio < 2.2)) return false;
    }
  }
  return true;
}

function manualFuse(estimates) {
  const valid = estimates.filter((e) => e && e.dims);
  if (!valid.length) return null;
  const keys = ['W', 'L', 'H'];
  const values = {};
  for (const key of keys) {
    let weightSum = 0;
    let valueSum = 0;
    for (const estimate of valid) {
      const value = estimate.dims[key];
      if (value === undefined || value === null) continue;
      const u = Math.max(0.02, Math.min(0.7, estimate.uncertainty || 0.2));
      const weight = 1 / (u * u);
      weightSum += weight;
      valueSum += value * weight;
    }
    values[key] = weightSum ? valueSum / weightSum : null;
  }
  let variance = 0;
  for (const estimate of valid) {
    const u = Math.max(0.02, Math.min(0.7, estimate.uncertainty || 0.2));
    variance += 1 / (u * u);
  }
  let uncertainty = variance ? 1 / Math.sqrt(variance) : null;
  if (!uncertainty) uncertainty = 0.25;
  uncertainty = Math.min(0.6, Math.max(0.04, uncertainty));
  const sources = [...new Set(valid.map((e) => e.source).filter(Boolean))];
  const source =
    sources.includes('WebXR') && sources.includes('OSM')
      ? 'Hibrit'
      : sources.includes('WebXR')
        ? 'WebXR'
        : sources.includes('OSM')
          ? 'OSM'
          : sources.includes('IMU')
            ? 'IMU'
            : 'Belirsiz';
  return {
    source,
    scale: null,
    dims: { W: values.W, L: values.L, H: values.H },
    uncertainty,
    sources,
    raw: null
  };
}

async function buildScale(context) {
  const engine = MODS.engine || null;
  const notes = [];
  const estimates = [];

  const osmEstimate = context.osm ? fallbackOsmEstimate(context.osm) : null;
  if (osmEstimate) {
    let raw = null;
    if (engine && typeof engine.scaleFromOsmFootprint === 'function') {
      raw = await attempt([
        () =>
          engine.scaleFromOsmFootprint({
            osm: context.osm,
            building: context.osm,
            footprint: context.osm.footprint,
            dims: context.osm.dims,
            distance: context.osm.distance,
            gps: context.gps,
            keyframes: context.keyframes.map((f) => ({ t: f.t, sharpness: f.sharpness })),
            meta: context.meta
          }),
        () => engine.scaleFromOsmFootprint(context.osm, context.gps, context.keyframes),
        () => engine.scaleFromOsmFootprint(context.osm.dims),
        () => engine.scaleFromOsmFootprint(context.osm)
      ]);
    }
    const normalized = normalizeEstimate(raw, 'OSM', 0.18);
    if (normalized && normalized.dims) {
      if (compatibleDims(normalized.dims, osmEstimate.dims)) {
        estimates.push(normalized);
      } else {
        notes.push('Ölçek motorunun OSM çıktısı bina iziyle uyuşmadığı için elendi.');
      }
    }
    if (!estimates.length) estimates.push(osmEstimate);
  }

  let xrEstimate = null;
  if (context.xr.supported && (context.poses.length || context.xr.running)) {
    let raw = null;
    if (engine && typeof engine.scaleFromWebXR === 'function') {
      raw = await attempt([
        () =>
          engine.scaleFromWebXR({
            poses: context.poses,
            path: context.xr.path,
            tracker: state.tracker,
            duration: context.duration,
            keyframes: context.keyframes.map((f) => ({ t: f.t })),
            meta: context.meta
          }),
        () => engine.scaleFromWebXR(context.poses, context.xr.path),
        () => engine.scaleFromWebXR(context.poses),
        () => (state.tracker ? engine.scaleFromWebXR(state.tracker) : null)
      ]);
    }
    xrEstimate = normalizeEstimate(raw, 'WebXR', 0.09);
    if (xrEstimate && xrEstimate.dims) {
      if (!context.osm || compatibleDims(xrEstimate.dims, context.osm.dims)) {
        estimates.push(xrEstimate);
      } else {
        notes.push('WebXR ölçüsü OSM bina izinden çok farklı; güvenilmez sayıldı.');
        xrEstimate = null;
      }
    } else if (xrEstimate && xrEstimate.scale !== null) {
      // Ölçek bilgisi var ama boyut yok; doğrudan kullanılamaz.
      xrEstimate = null;
    }
  }

  let imuEstimate = null;
  if (context.imu.samples > 2) {
    let raw = null;
    if (engine && typeof engine.scaleFromImuFallback === 'function') {
      raw = await attempt([
        () =>
          engine.scaleFromImuFallback({
            imu: context.imu,
            keyframes: context.keyframes,
            cameraHeight: 1.5,
            meta: context.meta
          }),
        () => engine.scaleFromImuFallback(context.imu, context.keyframes),
        () => engine.scaleFromImuFallback(context.imu)
      ]);
    }
    imuEstimate = normalizeEstimate(raw, 'IMU', 0.32);
    if (imuEstimate && imuEstimate.dims) {
      if (!context.osm || compatibleDims(imuEstimate.dims, context.osm.dims)) {
        estimates.push(imuEstimate);
      } else {
        notes.push('IMU ölçüsü OSM bina iziyle uyuşmadığı için elendi.');
        imuEstimate = null;
      }
    }
  }

  let fused = null;
  if (estimates.length > 1 && engine && typeof engine.fuseScaleEstimates === 'function') {
    const raw = await attempt([
      () => engine.fuseScaleEstimates(estimates),
      () => engine.fuseScaleEstimates(...estimates),
      () => engine.fuseScaleEstimates(estimates.map((e) => e.raw || e))
    ]);
    fused = normalizeEstimate(raw, null, null);
    if (fused && !fused.dims) fused = null;
  }
  if (!fused) fused = manualFuse(estimates);
  if (!fused && estimates.length === 1) {
    fused = { ...estimates[0] };
  }
  if (!fused) {
    fused = { source: 'Belirsiz', dims: null, uncertainty: null, scale: null, sources: [] };
  }

  let engineDims = null;
  if (engine && typeof engine.estimateBuildingDimensions === 'function') {
    const raw = await attempt([
      () =>
        engine.estimateBuildingDimensions({
          olcek: fused.scale,
          scale: fused.scale,
          osm: context.osm,
          webxr: xrEstimate,
          imu: imuEstimate,
          keyframes: context.keyframes
        }),
      () => engine.estimateBuildingDimensions(fused.scale, context.osm),
      () => engine.estimateBuildingDimensions(context.osm && context.osm.dims),
      () => engine.estimateBuildingDimensions(context.osm)
    ]);
    const normalized = normalizeEstimate(raw, null, null);
    if (normalized && normalized.dims) {
      const ok =
        !context.osm || !context.osm.dims || compatibleDims(normalized.dims, context.osm.dims);
      if (ok) {
        engineDims = normalized;
      } else {
        notes.push('Ölçek motorunun bina boyutu OSM iziyle uyuşmadı; yok sayıldı.');
      }
    }
  }

  if (engineDims) {
    fused = {
      ...fused,
      dims: engineDims.dims,
      uncertainty: Math.min(
        fused.uncertainty || engineDims.uncertainty || 0.2,
        engineDims.uncertainty || 0.2
      ),
      source: fused.source === 'Belirsiz' ? sourceName(engineDims.raw, 'OSM') : fused.source
    };
  }

  if (!fused.dims) {
    return {
      dims: null,
      uncertainty: null,
      method: 'Belirsiz',
      sources: [],
      heightSource: 'bilinmiyor',
      notes,
      rawEstimates: estimates,
      femReady: false,
      femReason: 'Ölçü çıkarılamadı; çevrede OSM bina izi yok ve WebXR/IMU ölçek vermedi.'
    };
  }

  // Yürüyüş yolu ile OSM çevresini karşılaştır (kayıt sırasında binanın etrafında yüründü).
  const walk = Math.max(context.xr.path || 0, context.gpsPath || 0);
  const dependsOnOsm = ['OSM', 'Hibrit'].includes(fused.source) && context.osm && context.osm.dims;
  let perimeterCheck = null;
  if (dependsOnOsm && walk >= 5) {
    const perimeter = 2 * (context.osm.dims.W + context.osm.dims.L);
    const ratio = walk / perimeter;
    let factor = 1;
    if (ratio > 0.55 && ratio < 1.6) {
      factor = 0.9;
      notes.push(
        `Yürüyüş yolu (${fmt(walk, 1, 1)} m) OSM çevresiyle uyumlu; belirsizlik bir miktar düşürüldü.`
      );
      perimeterCheck = { uyumlu: true, oran: ratio };
    } else if (ratio >= 1.6) {
      factor = 1.08;
      notes.push(`Yürüyüş yolu OSM çevresinden uzun (${fmt(ratio, 1, 1)}×); belirsizlik artırıldı.`);
      perimeterCheck = { uyumlu: false, oran: ratio };
    } else {
      factor = 1.05;
      notes.push(`Yürüyüş yolu OSM çevresinden kısa (${fmt(ratio, 2, 2)}×); belirsizlik artırıldı.`);
      perimeterCheck = { uyumlu: false, oran: ratio };
    }
    if (fused.uncertainty) {
      fused.uncertainty = Math.min(0.7, Math.max(0.05, fused.uncertainty * factor));
    }
  }

  const dims = fused.dims;
  const heightKnown =
    (xrEstimate && xrEstimate.dims && xrEstimate.dims.H) ||
    (engineDims && engineDims.dims && engineDims.dims.H) ||
    (context.osm && (context.osm.heightSource === 'etiket' || context.osm.heightSource === 'kat'));
  const heightSource =
    engineDims && engineDims.dims.H
      ? 'ölçek motoru'
      : xrEstimate && xrEstimate.dims.H
        ? 'WebXR'
        : context.osm && context.osm.heightSource === 'etiket'
          ? 'OSM etiketi'
          : context.osm && context.osm.heightSource === 'kat'
            ? 'OSM kat sayısı'
            : 'varsayılan 1 kat';

  if (!heightKnown) {
    notes.push('Yükseklik OSM’de yok; 1 kat (3,2 m) varsayıldı. FEM için yükseklik doğrulanmalı.');
  }

  const uncertainty = Math.min(0.7, Math.max(0.04, fused.uncertainty || 0.3));
  // scale-engine FEM eşiği %5 (FEM_READY_MAX_UNCERTAINTY_PCT). Arayüz de
  // aynı eşiği kullanır; daha gevşek bir kapı "hazır" diyerek yanıltırdı.
  const FEM_UNCERTAINTY_LIMIT = 0.05;
  const femReady = Boolean(dims.H && heightKnown && uncertainty <= FEM_UNCERTAINTY_LIMIT);
  const reasons = [];
  if (!dims.H) reasons.push('Yükseklik yok.');
  if (!heightKnown) reasons.push('Yükseklik varsayıldı (1 kat, 3,2 m).');
  if (uncertainty > FEM_UNCERTAINTY_LIMIT) {
    reasons.push(`Belirsizlik yüksek (±${fmtPercent(uncertainty)}; FEM için ±%5 gerekir).`);
  }
  if (fused.source === 'IMU') reasons.push('Yalnız IMU yedeği; ölçek kaba.');
  let femReason;
  if (femReady) {
    femReason = 'Ölçüler FEM için yeterli. Malzeme, mesnet ve yük ayrıca girilecek.';
  } else {
    femReason = reasons.join(' ') || 'Ölçüler FEM için yeterli değil.';
  }

  return {
    dims,
    uncertainty,
    method: fused.source || 'OSM',
    sources: fused.sources || estimates.map((e) => e.source).filter(Boolean),
    heightSource,
    heightKnown: Boolean(heightKnown),
    notes,
    perimeterCheck,
    walk,
    rawEstimates: estimates,
    femReady,
    femReason
  };
}

/* ------------------------------------------------------------------ paket */

function cameraInfo() {
  const width = ui && ui.video ? ui.video.videoWidth : 0;
  const height = ui && ui.video ? ui.video.videoHeight : 0;
  return {
    genislik_px: width || null,
    yukseklik_px: height || null,
    odak_px_tahmin: width ? Math.round(0.78 * Math.max(width, height)) : null,
    kaynak: state.source === 'kamera' ? 'canlı kamera' : state.mediaKind === 'fotograf' ? 'fotoğraf' : 'video',
    video_kaydi: state.videoBlob
      ? { tur: state.videoBlob.type || 'video/webm', boyut_bayt: state.videoBlob.size }
      : null
  };
}

function collectImuSummary(durationS) {
  return {
    destekleniyor: state.imu.supported,
    ornek_sayisi: state.imu.samples,
    son_ivme_m_s2: state.imu.lastGravity,
    son_donus_hizi_derece_s: state.imu.lastRotation,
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
    xr: state.xr,
    gps: state.gps.location,
    gpsPath: state.gpsPath,
    osm: state.osm.nearest,
    imu: {
      ...collectImuSummary(durationS),
      samples: state.imu.samples,
      last: state.imu.lastGravity,
      rotation: state.imu.lastRotation
    },
    meta: {
      sure_s: durationS,
      kaynak: state.source,
      ortam: 'mobil tarayıcı',
      webxr_destek: state.xr.supported
    }
  };

  if (!context.osm && state.osm.list.length) context.osm = state.osm.list[0];
  const scale = await buildScale(context);
  const createdAt = new Date();
  const nearest = context.osm;

  const notes = [
    'Ölçek otomatik tahmindir; kritik FEM öncesi bir uzunlukla doğrulanmalıdır.',
    ...scale.notes
  ];
  if (state.source === 'dosya') {
    notes.push('Tarama yüklenen dosyadan yapıldı; kamera hareketi gerçek saha yürüyüşü değildir.');
  }
  if (!frames.length) {
    notes.push('Keskin kare yakalanamadı; ölçek yalnız OSM/konum bilgisine dayanıyor.');
  }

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
      webxr_yolu_m: Number((state.xr.path || 0).toFixed(2)),
      gps_yolu_m: Number((state.gpsPath || 0).toFixed(2)),
      yol_kaynagi: state.xr.path >= state.gpsPath ? 'WebXR' : 'GPS'
    },
    kamera: cameraInfo(),
    konum: state.gps.location
      ? {
          enlem: state.gps.location.lat,
          boylam: state.gps.location.lon,
          dogruluk_m: state.gps.location.accuracy
        }
      : null,
    osm: nearest
      ? {
          en_yakin: {
            id: nearest.id,
            ad: nearest.name,
            mesafe_m: Number(nearest.distance.toFixed(1)),
            boyut_m: {
              genislik: Number(nearest.dims.W.toFixed(2)),
              uzunluk: Number(nearest.dims.L.toFixed(2)),
              yukseklik: nearest.dims.H ? Number(nearest.dims.H.toFixed(2)) : null
            },
            yukseklik_kaynagi: nearest.heightSource,
            kat_sayisi: nearest.levels,
            etiketler: nearest.tags
          },
          yakin_bina_sayisi: state.osm.list.length,
          arama_yaricapi_m: OSM_RADIUS_M
        }
      : null,
    olcek: {
      yontem: scale.method,
      belirsizlik: Number((scale.uncertainty || 0).toFixed(4)),
      belirsizlik_yuzde: scale.uncertainty ? Number((scale.uncertainty * 100).toFixed(1)) : null,
      genislik_m: scale.dims ? Number(scale.dims.W.toFixed(2)) : null,
      uzunluk_m: scale.dims ? Number(scale.dims.L.toFixed(2)) : null,
      yukseklik_m: scale.dims && scale.dims.H ? Number(scale.dims.H.toFixed(2)) : null,
      yukseklik_kaynagi: scale.heightSource,
      kaynaklar: scale.sources || [],
      fem_hazir: scale.femReady,
      fem_not: scale.femReason,
      cevre_kontrolu: scale.perimeterCheck,
      maksimum_yuruyus_m: scale.walk || 0,
      motor: MODS.engine ? true : false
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
    imu: collectImuSummary(durationS),
    gps_rota: state.gpsPoints.length > 1 ? state.gpsPoints : null,
    notlar: notes
  };

  return JSON.parse(JSON.stringify(pkg));
}

function roundOrNull(value) {
  return typeof value === 'number' && Number.isFinite(value) ? Number(value.toFixed(3)) : null;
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
    osm: pkg.osm && pkg.osm.en_yakin ? pkg.osm.en_yakin : null,
    duration: pkg.tarama.sure_s || 0,
    heightSource: scale.yukseklik_kaynagi || '—',
    sources: scale.kaynaklar || [],
    notes: pkg.notlar || []
  };
}

function methodChipClass(method) {
  const text = String(method || '').toLocaleLowerCase('tr-TR');
  if (text.includes('webxr') && text.includes('osm')) return 'vfscan-chip--hibrit';
  if (text.includes('webxr')) return 'vfscan-chip--webxr';
  if (text.includes('osm')) return 'vfscan-chip--osm';
  if (text.includes('imu')) return 'vfscan-chip--imu';
  if (text.includes('hibrit')) return 'vfscan-chip--hibrit';
  return 'vfscan-chip--none';
}

function renderResult(result, pkg) {
  if (!ui) return;
  const framesHtml = result.frames.length
    ? `<div class="vfscan-strip" aria-label="Yakalanan keskin kareler">${result.frames
        .map(
          (frame, index) => `
          <figure class="vfscan-frame">
            <img src="${frame.kucuk_resim}" alt="Keskin kare ${index + 1}" loading="lazy">
            <span class="vfscan-frame__sharp" aria-hidden="true"></span>
            <figcaption>${fmt(frame.t_s, 1, 1)} sn</figcaption>
          </figure>`
        )
        .join('')}</div>`
    : '<div class="vfscan-empty">Keskin kare yakalanmadı. Daha aydınlık bir ortamda, yavaşça yeniden tarayın.</div>';

  const dims = result.dims;
  const dimensionsHtml = dims
    ? `
      <div class="vfscan-dims">
        <div class="vfscan-dim"><span class="vfscan-dim__k">Genişlik</span><span class="vfscan-dim__v">${fmt(dims.W)} <small>m</small></span></div>
        <div class="vfscan-dim"><span class="vfscan-dim__k">Uzunluk</span><span class="vfscan-dim__v">${fmt(dims.L)} <small>m</small></span></div>
        <div class="vfscan-dim"><span class="vfscan-dim__k">Yükseklik</span><span class="vfscan-dim__v">${dims.H ? `${fmt(dims.H)} <small>m</small>` : '—'}</span></div>
      </div>`
    : '<div class="vfscan-empty" style="margin-top:12px">Bina ölçüsü çıkarılamadı. OSM’de yakın bina yok; WebXR veya IMU ölçeği de yeterli değil.</div>';

  const uncertaintyClass =
    typeof result.uncertainty === 'number'
      ? result.uncertainty <= 0.2
        ? 'ok'
        : 'warn'
      : '';
  const sourcesHtml = (result.sources.length ? result.sources : [result.method])
    .map((source) => `<span class="vfscan-source"><b>${esc(source)}</b> katmanı</span>`)
    .join('');
  const osmMetric = result.osm
    ? `<div class="vfscan-metric"><dt>OSM binası</dt><dd>${fmt(result.osm.mesafe_m, 0, 0)} m</dd></div>`
    : '';
  const pathMetric = result.xrPath || result.gpsPath
    ? `<div class="vfscan-metric"><dt>Yürüyüş yolu</dt><dd>${fmt(Math.max(result.xrPath, result.gpsPath), 1, 1)} m</dd></div>`
    : '';
  const sourceText = sourcesHtml || '<span class="vfscan-source">Otomatik tahmin</span>';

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
        <span>${result.frames.length} / ${result.frames.length} keskin</span>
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
        <div class="vfscan-metric"><dt>Belirsizlik</dt><dd class="${uncertaintyClass}">${result.uncertainty !== null ? `± ${fmtPercent(result.uncertainty)}` : '—'}</dd></div>
        <div class="vfscan-metric"><dt>Yükseklik kaynağı</dt><dd>${esc(result.heightSource)}</dd></div>
        <div class="vfscan-metric"><dt>Kayıt süresi</dt><dd>${durationText(result.duration * 1000)}</dd></div>
        ${osmMetric}
        ${pathMetric}
      </dl>
      <div class="vfscan-sources">${sourceText}</div>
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
  const json = JSON.stringify(state.pkg, null, 2);
  const blob = new Blob([json], { type: 'application/json;charset=utf-8' });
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
    belirsizlik: state.pkg.olcek.belirsizlik,
    femHazir: state.pkg.olcek.fem_hazir,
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
      toast('3B sahnede önizleme açıldı.');
    } catch (error) {
      console.error('[VideoFEM tarama] onPreviewBox hatası:', error);
      toast('3B önizleme açılamadı.');
    }
    return;
  }
  const event = new CustomEvent('videofem:previewbox', { detail: { W, L, H, meta } });
  const handled = !window.dispatchEvent(event);
  if (handled) {
    toast('3B sahne kancası önizlemeyi aldı.');
  } else {
    toast('3B sahne kancası bağlı değil (onPreviewBox verilmedi).');
  }
}

/* ------------------------------------------------------------ dışa aktarım */

export function initMobileScanner(options = {}) {
  callbacks.onPreviewBox =
    typeof options.onPreviewBox === 'function' ? options.onPreviewBox : callbacks.onPreviewBox;
  callbacks.onComplete =
    typeof options.onComplete === 'function' ? options.onComplete : callbacks.onComplete;
  callbacks.onOpen =
    typeof options.onOpen === 'function' ? options.onOpen : callbacks.onOpen;
  callbacks.onClose =
    typeof options.onClose === 'function' ? options.onClose : callbacks.onClose;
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
      xrPath: state.xr.path,
      gpsPath: state.gpsPath,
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
