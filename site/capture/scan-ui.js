// scan-ui.js — Mobil kamera + WebXR/IMU/GPS-OSM tarama arayüzü
import { detectCapabilities, CameraScanner } from './camera.js';
import { checkWebXRSupport, WebXRTracker } from './webxr-scale.js';
import { getCurrentLocation, fetchNearbyOsmBuildings, ImuTracker } from './sensors-gps.js';
import {
  scaleFromOsmFootprint,
  scaleFromWebXR,
  scaleFromImuFallback,
  fuseScaleEstimates,
  estimateBuildingDimensions,
} from './scale-engine.js';

const MAX_KEYFRAMES = 36;
const SAMPLE_MS = 700;
const KEYFRAME_MAX_WIDTH = 960;
const ANALYSIS_MAX_WIDTH = 160;

const T = {
  cta: 'Kamera ile Tara',
  title: 'Kamera ile Tarama',
  subtitle: 'Yavaş yürüyüşle ölçek çıkarımı',
  close: 'Kapat',
  opening: 'Kamera hazırlanıyor…',
  cameraFail: 'Kamera açılamadı.',
  retry: 'Kamerayı Yeniden Dene',
  pickVideo: 'Video Seç',
  fileLoaded: 'Video dosyası hazır. Taramayı başlatabilirsiniz.',
  start: 'Taramayı Başlat',
  stop: 'Taramayı Bitir',
  guide: 'Binanın etrafında yavaşça yürüyün (15–30 sn)',
  webxr: 'WebXR',
  gps: 'GPS+OSM Bina İzi',
  imu: 'IMU',
  active: 'Aktif',
  missing: 'Yok',
  findBuilding: 'Konumdan Bina Bul',
  locating: 'Konum alınıyor…',
  searching: 'Bina aranıyor…',
  noBuilding: 'Yakınlarda OSM binası bulunamadı',
  nearest: 'En yakın bina',
  result: 'Tarama Sonucu',
  method: 'Yöntem',
  dims: 'Tahmini en×boy×yükseklik',
  uncertainty: 'Belirsizlik',
  fem: 'FEM',
  femReady: 'Hazır',
  femLocked: 'Kilitli',
  keyframes: 'Keyframe',
  duration: 'Süre',
  webxrDist: 'WebXR mesafe',
  imuDist: 'IMU yürüyüş',
  downloadJson: 'Paketi İndir (JSON)',
  downloadVideo: 'Videoyu İndir',
  preview3d: '3B Sahnede Önizle',
  noKeyframes: 'Henüz keyframe yok',
  seconds: 'sn',
  meters: 'm',
  recordingFailed: 'Kayıt başlatılamadı; yalnızca keyframe toplanıyor.',
  noPackage: 'Önce bir tarama tamamlayın.',
  highUncertainty: 'Belirsizlik yüksek. Daha uzun ve yavaş bir tarama daha iyi sonuç verebilir.',
  noPreviewHook: '3B önizleme kancası tanımlı değil.',
  noVideo: 'İndirilecek video bulunamadı.',
  methods: {
    osm: 'OSM bina izi (metrik)',
    osmXr: 'OSM izi + WebXR doğrulama',
    osmImu: 'OSM izi + IMU yürüyüş',
    xrOnly: 'WebXR birim ölçeği (metrik çıpa yok)',
    imuOnly: 'IMU yürüyüşü (metrik çıpa yok)',
    none: 'Ölçek çıkarılamadı',
  },
};

const ICONS = {
  camera:
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 8.5A2.5 2.5 0 0 1 5.5 6h13a2.5 2.5 0 0 1 2.5 2.5v7A2.5 2.5 0 0 1 18.5 18H5.5A2.5 2.5 0 0 1 3 15.5z"/><circle cx="12" cy="12" r="3.2"/></svg>',
  close:
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>',
  play:
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M7 5.5v13l11-6.5z"/></svg>',
  stop:
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2.5"/></svg>',
  pin:
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 21s7-4.6 7-10a7 7 0 1 0-14 0c0 5.4 7 10 7 10z"/><circle cx="12" cy="10" r="2.4"/></svg>',
  download:
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 4v10"/><path d="M8 10.5l4 4 4-4"/><path d="M4.5 18.5h15"/></svg>',
  cube:
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3 20 7.5v9L12 21 4 16.5V7.5z"/><path d="M12 3v18M4 7.5l8 4.5 8-4.5"/></svg>',
};

const isNum = (v) => typeof v === 'number' && Number.isFinite(v);

function clamp(v, lo, hi) {
  return Math.min(hi, Math.max(lo, v));
}

function fmt(v, digits = 1) {
  if (!isNum(v)) return '—';
  return v.toFixed(digits).replace(/\.0+$/, '');
}

function fmtDims(W, L, H) {
  return `${fmt(W)} × ${fmt(L)} × ${fmt(H)} m`;
}

function fmtFem(ready) {
  return ready
    ? `<span class="scan-badge" data-state="ok">${T.femReady}</span>`
    : `<span class="scan-badge" data-state="warn">${T.femLocked}</span>`;
}

/** scale-engine çıktıları farklı adlarla sayı döndürebilir; tek biçime indirger. */
function readScaleValue(result) {
  if (isNum(result)) return result;
  if (!result || typeof result !== 'object') return null;
  for (const key of ['scale', 'scale_m_per_unit', 'fusedScale', 's']) {
    if (isNum(result[key]) && result[key] > 0) return result[key];
  }
  return null;
}

/** scale-engine'den dönen tahminin güvenini oku. */
function readConfidence(result, fallback = 0.5) {
  if (!result || typeof result !== 'object') return fallback;
  for (const key of ['confidence', 'conf', 'weight']) {
    if (isNum(result[key])) return clamp(result[key], 0, 1);
  }
  if (isNum(result.uncertainty)) return clamp(1 - result.uncertainty, 0, 1);
  return fallback;
}

/**
 * WebXR yolunu IMU ölü hesap (dead reckoning) yoluyla karşılaştırıp
 * birim↔metre ölçeğini çıkarır. Referans yol yoksa null döner.
 *
 * @param {object|null} tracker
 * @param {Array<{x:number,y:number,z:number}>|null} referencePath metre cinsinden ENU yol
 */
function tryWebXRScale(tracker, referencePath) {
  if (!tracker) return null;

  const xrPath =
    (typeof tracker.getTrajectory === 'function' ? tracker.getTrajectory() : null) ||
    tracker.trajectory ||
    tracker.path ||
    null;

  if (!Array.isArray(xrPath) || xrPath.length < 3) return null;
  if (!Array.isArray(referencePath) || referencePath.length < 3) return null;

  try {
    const result = scaleFromWebXR(referencePath, xrPath);
    const scale = readScaleValue(result);
    if (!scale || scale <= 0) return null;
    return { scale, confidence: readConfidence(result, 0.75) };
  } catch (err) {
    console.warn('[scan-ui] WebXR ölçeği hesaplanamadı', err);
    return null;
  }
}

/**
 * Mobil tarama arayüzünü kurar. Header'daki .bldgs içine
 * "Kamera ile Tara" butonu ekler ve tam ekran tarayıcı modalını yönetir.
 *
 * @param {{
 *   onPreviewBox?: (box: { W:number, L:number, H:number, meta:object }) => void,
 *   onComplete?: (pkg: object) => void,
 * }} [options]
 * @returns {{ open: () => Promise<void>, close: () => Promise<void>, destroy: () => void, element: HTMLElement }}
 */
export function initMobileScanner({ onPreviewBox, onComplete } = {}) {
  const root = document.createElement('div');
  root.className = 'scan-modal';
  root.hidden = true;
  root.setAttribute('role', 'dialog');
  root.setAttribute('aria-modal', 'true');
  root.setAttribute('aria-label', T.title);

  root.innerHTML = `
    <header class="scan-header">
      <div class="scan-title">${T.title}<small>${T.subtitle}</small></div>
      <button type="button" class="scan-icon-btn" data-act="close" aria-label="${T.close}">${ICONS.close}</button>
    </header>

    <div class="scan-body">
      <section class="scan-stage">
        <video class="scan-video" data-el="video" playsinline muted autoplay></video>

        <div class="scan-stage-fallback" data-el="fallback" hidden>
          <span data-el="fallback-text">${T.opening}</span>
          <button type="button" class="scan-file-btn" data-act="retry">${T.retry}</button>
          <button type="button" class="scan-file-btn scan-file-btn--ghost" data-act="pick">${T.pickVideo}</button>
        </div>

        <input class="scan-file-input" data-el="file" type="file" accept="video/*" capture="environment" />

        <div class="scan-guide-frame" data-el="frame" hidden></div>
        <div class="scan-recording-dot" data-el="rec" hidden></div>
        <div class="scan-guide-text">${T.guide}</div>
      </section>

      <div class="scan-pills">
        <span class="scan-pill" data-state="off" data-el="webxr-pill">
          <i class="scan-dot"></i>${T.webxr}: <b data-el="webxr-state">—</b>
        </span>
        <span class="scan-pill" data-state="off" data-el="imu-pill">
          <i class="scan-dot"></i>${T.imu}: <b data-el="imu-state">—</b>
        </span>
        <button type="button" class="scan-pill scan-pill-action" data-act="find-building">
          ${ICONS.pin}<span data-el="osm-label">${T.findBuilding}</span>
        </button>
      </div>

      <div class="scan-controls">
        <button type="button" class="scan-btn scan-btn--primary" data-act="toggle">
          <span data-el="toggle-icon">${ICONS.play}</span>
          <span data-el="toggle-label">${T.start}</span>
        </button>
      </div>

      <div class="scan-metrics">
        <div class="scan-metric">
          <span class="scan-metric-label">${T.duration}</span>
          <span class="scan-metric-value" data-el="timer">0.0 ${T.seconds}</span>
        </div>
        <div class="scan-metric">
          <span class="scan-metric-label">${T.keyframes}</span>
          <span class="scan-metric-value" data-el="kf">0</span>
        </div>
        <div class="scan-metric">
          <span class="scan-metric-label">${T.webxrDist}</span>
          <span class="scan-metric-value" data-el="dist">—</span>
        </div>
      </div>

      <p class="scan-note" data-el="note" hidden></p>

      <section class="scan-result" data-el="result" hidden>
        <article class="scan-card">
          <h3 class="scan-card-title">${T.result}<span data-el="result-kf">0 ${T.keyframes}</span></h3>
          <dl class="scan-kv">
            <dt>${T.method}</dt><dd data-el="r-method">—</dd>
            <dt>${T.dims}</dt><dd data-el="r-dims" class="is-accent">—</dd>
            <dt>${T.uncertainty}</dt><dd data-el="r-unc">—</dd>
            <dt>${T.fem}</dt><dd data-el="r-fem">${fmtFem(false)}</dd>
          </dl>
        </article>

        <article class="scan-card">
          <h3 class="scan-card-title">${T.keyframes}</h3>
          <div class="scan-strip" data-el="strip"></div>
        </article>

        <div class="scan-actions">
          <button type="button" class="scan-btn" data-act="json">
            ${ICONS.download}<span>${T.downloadJson}</span>
          </button>
          <button type="button" class="scan-btn" data-act="video">
            ${ICONS.download}<span>${T.downloadVideo}</span>
          </button>
          <button type="button" class="scan-btn scan-btn--primary scan-btn--span2" data-act="preview">
            ${ICONS.cube}<span>${T.preview3d}</span>
          </button>
        </div>
      </section>
    </div>
  `;

  const el = (name) => root.querySelector(`[data-el="${name}"]`);
  const video = el('video');
  const fallback = el('fallback');
  const fallbackText = el('fallback-text');
  const fileInput = el('file');
  const frame = el('frame');
  const recDot = el('rec');
  const noteEl = el('note');
  const resultEl = el('result');
  const stripEl = el('strip');
  const toggleBtn = root.querySelector('[data-act="toggle"]');
  const toggleIcon = el('toggle-icon');
  const toggleLabel = el('toggle-label');
  const timerEl = el('timer');
  const kfEl = el('kf');
  const distEl = el('dist');
  const webxrPill = el('webxr-pill');
  const imuPill = el('imu-pill');
  const webxrState = el('webxr-state');
  const imuState = el('imu-state');
  const osmLabel = el('osm-label');
  const osmBtn = root.querySelector('[data-act="find-building"]');

  const state = {
    open: false,
    mode: null, // 'camera' | 'file'
    scanner: null,
    streaming: false,
    recording: false,
    recordingActive: false,
    startedAt: 0,
    timerId: 0,
    keyframes: [],
    fileBlob: null,
    fileTimer: 0,
    capture: null, // { canvas, ctx } — dosya modu örnekleyici
    recordingResult: null,
    lastPackage: null,
    summary: null,
    webxr: null,
    webxrSupported: false,
    imu: null,
    imuSupported: false,
    imuPath: [],
    gps: null,
    osm: null,
    osmDims: null,
    busy: false,
    caps: null,
  };

  /* ------------------------------------------------------------------ */
  /* header butonu                                                       */
  /* ------------------------------------------------------------------ */

  let headerBtn = null;
  let headerObserver = null;

  function mountHeaderButton() {
    const host = document.querySelector('.bldgs');
    if (!host) return;

    if (!headerBtn) {
      headerBtn = document.createElement('button');
      headerBtn.type = 'button';
      headerBtn.className = 'scan-cta';
      headerBtn.innerHTML = `${ICONS.camera}<span>${T.cta}</span>`;
      headerBtn.addEventListener('click', () => open());
    }
    // .bldgs innerHTML ile yenilenebiliyor; buton kopmuşsa yeniden eklenir.
    if (headerBtn.parentElement !== host) host.appendChild(headerBtn);
  }

  const headerHost = document.querySelector('.bldgs');
  if (headerHost) {
    mountHeaderButton();
    headerObserver = new MutationObserver(() => {
      if (headerBtn && headerBtn.parentElement !== headerHost) headerHost.appendChild(headerBtn);
    });
    headerObserver.observe(headerHost, { childList: true });
  }

  /* ------------------------------------------------------------------ */
  /* küçük UI yardımcıları                                               */
  /* ------------------------------------------------------------------ */

  function setPill(pill, textEl, text, tone = 'off') {
    pill.dataset.state = tone;
    textEl.textContent = text;
  }

  function showNote(message) {
    if (!message) {
      noteEl.hidden = true;
      noteEl.textContent = '';
      return;
    }
    noteEl.hidden = false;
    noteEl.textContent = message;
  }

  function elapsedMs() {
    return state.recording ? Date.now() - state.startedAt : 0;
  }

  function updateLive() {
    timerEl.textContent = `${(elapsedMs() / 1000).toFixed(1)} ${T.seconds}`;
    kfEl.textContent = String(state.keyframes.length);

    const xrDistance = readWebXRDistance();
    distEl.textContent = isNum(xrDistance) ? `${fmt(xrDistance, 1)} m` : '—';
    distEl.classList.toggle('is-accent', isNum(xrDistance));
  }

  function setToggle(recording) {
    toggleLabel.textContent = recording ? T.stop : T.start;
    toggleIcon.innerHTML = recording ? ICONS.stop : ICONS.play;
    toggleBtn.classList.toggle('scan-btn--stop', recording);
    toggleBtn.classList.toggle('scan-btn--primary', !recording);
    recDot.hidden = !recording;
    frame.hidden = !recording;
  }

  function readWebXRDistance() {
    const reads = [
      () => state.webxr?.getDistance?.(),
      () => state.webxr?.distance,
      () => state.webxr?.distanceM,
      () => state.webxr?.pose?.distance,
      () => state.recordingResult?.xrDistanceM,
    ];
    for (const read of reads) {
      try {
        const value = read();
        // 0.3–500 m: tarama ölçeğinde anlamlı bir aralık.
        if (isNum(value) && value >= 0.3 && value <= 500) return value;
      } catch {
        /* bu kaynak okunamadı, sıradakine geç */
      }
    }
    return null;
  }

  /* ------------------------------------------------------------------ */
  /* keyframe yönetimi                                                   */
  /* ------------------------------------------------------------------ */

  function pushKeyframe(frameData) {
    if (!frameData || !frameData.dataUrl) return;
    const t = isNum(frameData.t) ? frameData.t : elapsedMs();
    state.keyframes.push({
      t,
      sharpness: isNum(frameData.sharpness) ? frameData.sharpness : 0,
      dataUrl: frameData.dataUrl,
    });
    state.keyframes.sort((a, b) => a.t - b.t);
    if (state.keyframes.length > MAX_KEYFRAMES) {
      // En keskin olanları tut: en düşük skorlu kareyi at.
      let worst = 0;
      for (let i = 1; i < state.keyframes.length; i += 1) {
        if (state.keyframes[i].sharpness < state.keyframes[worst].sharpness) worst = i;
      }
      state.keyframes.splice(worst, 1);
    }
    kfEl.textContent = String(state.keyframes.length);
  }

  function laplacianVariance(data, width, height) {
    let sum = 0;
    let sumSquares = 0;
    let count = 0;
    for (let y = 1; y < height - 1; y += 1) {
      for (let x = 1; x < width - 1; x += 1) {
        const i = (y * width + x) * 4;
        const lum = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
        const left = (y * width + x - 1) * 4;
        const right = (y * width + x + 1) * 4;
        const up = ((y - 1) * width + x) * 4;
        const down = ((y + 1) * width + x) * 4;
        const avg4 =
          (data[left] + data[right] + data[up] + data[down]) / 4;
        const lap = lum - avg4;
        sum += lap;
        sumSquares += lap * lap;
        count += 1;
      }
    }
    if (!count) return 0;
    const mean = sum / count;
    return Math.max(0, sumSquares / count - mean * mean);
  }

  function captureFileKeyframe() {
    if (!state.capture || !video.videoWidth) return;
    const { canvas, ctx } = state.capture;

    const analysisWidth = Math.min(ANALYSIS_MAX_WIDTH, video.videoWidth);
    const analysisHeight = Math.max(
      1,
      Math.round((video.videoHeight / video.videoWidth) * analysisWidth),
    );
    if (canvas.width !== analysisWidth || canvas.height !== analysisHeight) {
      canvas.width = analysisWidth;
      canvas.height = analysisHeight;
    }

    let sharpness = 0;
    try {
      ctx.drawImage(video, 0, 0, analysisWidth, analysisHeight);
      sharpness = laplacianVariance(
        ctx.getImageData(0, 0, analysisWidth, analysisHeight).data,
        analysisWidth,
        analysisHeight,
      );
    } catch {
      sharpness = 0;
    }

    const captureWidth = Math.min(KEYFRAME_MAX_WIDTH, video.videoWidth);
    const captureHeight = Math.max(
      1,
      Math.round((video.videoHeight / video.videoWidth) * captureWidth),
    );
    const full = document.createElement('canvas');
    full.width = captureWidth;
    full.height = captureHeight;
    const fullCtx = full.getContext('2d');
    if (!fullCtx) return;
    fullCtx.drawImage(video, 0, 0, captureWidth, captureHeight);

    let dataUrl;
    try {
      dataUrl = full.toDataURL('image/jpeg', 0.82);
    } catch {
      return;
    }

    pushKeyframe({ t: elapsedMs(), sharpness, dataUrl });
  }

  function startFileSampling() {
    stopFileSampling();
    if (!state.capture) {
      const canvas = document.createElement('canvas');
      state.capture = { canvas, ctx: canvas.getContext('2d', { willReadFrequently: true }) };
    }
    state.fileTimer = globalThis.setInterval(captureFileKeyframe, SAMPLE_MS);
  }

  function stopFileSampling() {
    if (state.fileTimer) {
      globalThis.clearInterval(state.fileTimer);
      state.fileTimer = 0;
    }
  }

  /* ------------------------------------------------------------------ */
  /* yetenekler                                                          */
  /* ------------------------------------------------------------------ */

  async function probeCapabilities() {
    try {
      state.caps = await detectCapabilities();
    } catch {
      state.caps = null;
    }

    let webxrSupported = Boolean(state.caps?.hasWebXR);
    if (!webxrSupported) {
      try {
        const support = await checkWebXRSupport();
        webxrSupported = Boolean(support && (support.supported ?? support.available ?? support));
      } catch {
        webxrSupported = false;
      }
    }
    state.webxrSupported = webxrSupported;
    setPill(
      webxrPill,
      webxrState,
      webxrSupported ? T.active : T.missing,
      webxrSupported ? 'ok' : 'off',
    );

    state.imuSupported = Boolean(ImuTracker?.isSupported?.());
    setPill(imuPill, imuState, state.imuSupported ? T.active : T.missing, state.imuSupported ? 'ok' : 'off');
  }

  /* ------------------------------------------------------------------ */
  /* kamera / dosya                                                      */
  /* ------------------------------------------------------------------ */

  async function releaseCamera() {
    if (state.scanner) {
      try {
        await state.scanner.stop();
      } catch (err) {
        console.warn('[scan-ui] kamera kapatılamadı', err);
      }
    }
    state.scanner = null;
    state.streaming = false;
  }

  async function attachCamera() {
    await releaseCamera();
    if (state.mode === 'file') {
      try {
        video.pause();
        video.removeAttribute('src');
        video.load();
      } catch {
        /* yoksay */
      }
    }

    state.mode = 'camera';
    state.scanner = new CameraScanner({
      maxFrames: MAX_KEYFRAMES,
      keyframeIntervalMs: SAMPLE_MS,
      keyframeMaxWidth: KEYFRAME_MAX_WIDTH,
    });

    try {
      await state.scanner.start(video, { facingMode: 'environment' });
      state.streaming = true;
      fallback.hidden = true;
    } catch (err) {
      console.warn('[scan-ui] kamera açılamadı', err);
      fallbackText.textContent = err?.message || T.cameraFail;
      fallback.hidden = false;
    }
  }

  function attachFile(file) {
    if (!file) return;
    releaseCamera();
    state.mode = 'file';
    state.fileBlob = file;
    state.keyframes = [];
    kfEl.textContent = '0';

    video.srcObject = null;
    video.src = URL.createObjectURL(file);
    video.loop = false;
    video.play().catch(() => {
      /* kullanıcı etkileşimi gerekebilir */
    });

    fallbackText.textContent = T.fileLoaded;
    fallback.hidden = false;
  }

  /* ------------------------------------------------------------------ */
  /* GPS + OSM                                                           */
  /* ------------------------------------------------------------------ */

  function readOsmDims(building) {
    if (!building) return null;
    const W = isNum(building.widthM) ? building.widthM : isNum(building.width) ? building.width : null;
    const L = isNum(building.lengthM) ? building.lengthM : isNum(building.length) ? building.length : null;
    const H = isNum(building.heightM) ? building.heightM : isNum(building.height) ? building.height : null;
    if (!isNum(W) || !isNum(L)) return null;
    return { W, L, H, area: W * L };
  }

  async function findBuilding() {
    if (state.busy) return;
    state.busy = true;
    osmBtn.disabled = true;
    osmLabel.textContent = T.locating;

    try {
      state.gps = await getCurrentLocation();
      osmLabel.textContent = T.searching;

      const buildings = await fetchNearbyOsmBuildings(state.gps.lat, state.gps.lon, 120);
      const nearest = Array.isArray(buildings) && buildings.length ? buildings[0] : null;
      state.osm = nearest || null;
      state.osmDims = readOsmDims(nearest);

      if (!state.osmDims) {
        osmLabel.textContent = T.noBuilding;
        osmBtn.dataset.state = 'warn';
        return;
      }

      const label = nearest.name || `#${nearest.id ?? '—'}`;
      osmLabel.textContent = `${T.nearest}: ${fmt(state.osmDims.W)} × ${fmt(state.osmDims.L)} m · ${label}`;
      osmBtn.dataset.state = 'ok';
    } catch (err) {
      console.warn('[scan-ui] OSM sorgusu başarısız', err);
      osmLabel.textContent = err?.message || T.noBuilding;
      osmBtn.dataset.state = 'warn';
    } finally {
      state.busy = false;
      osmBtn.disabled = false;
    }
  }

  /* ------------------------------------------------------------------ */
  /* ölçek özeti                                                         */
  /* ------------------------------------------------------------------ */

  function osmConfidence(dims, gps) {
    let confidence = 0.9;
    if (dims.area < 20) confidence -= 0.12; // çok küçük iz = daha az güvenilir
    if (!isNum(dims.H)) confidence -= 0.22; // yükseklik etiketi yok
    if (isNum(gps?.accuracyM)) confidence -= Math.min(0.25, gps.accuracyM / 120);
    return clamp(confidence, 0.15, 0.95);
  }

  /** OSM izini (metrik) doğrular: iz ↔ OBB oranı 1'den sapıyorsa güven düşer. */
  function osmFootprintFactor(dims) {
    if (!dims || typeof scaleFromOsmFootprint !== 'function') return null;
    try {
      const model = {
        length: dims.L,
        width: dims.W,
        area: dims.L * dims.W,
        perimeter: 2 * (dims.L + dims.W),
      };
      // OSM tarafı iki adlandırma biçimini de taşısın (m ve son-eki yok).
      const reference = {
        length: dims.L,
        width: dims.W,
        area: dims.L * dims.W,
        perimeter: 2 * (dims.L + dims.W),
        length_m: dims.L,
        width_m: dims.W,
        area_m2: dims.L * dims.W,
        perimeter_m: 2 * (dims.L + dims.W),
        ...(state.osm || {}),
      };
      const factor = readScaleValue(scaleFromOsmFootprint(model, reference));
      return isNum(factor) && factor > 0 ? factor : null;
    } catch (err) {
      console.warn('[scan-ui] OSM iz doğrulaması yapılamadı', err);
      return null;
    }
  }

  /** WebXR yolunun kaba kutusu (birim cinsinden) — OSM yokken boyut tahmini için. */
  function xrExtent() {
    const tracker = state.webxr;
    const path =
      (typeof tracker?.getTrajectory === 'function' ? tracker.getTrajectory() : null) ||
      tracker?.trajectory ||
      tracker?.path ||
      null;
    if (!Array.isArray(path) || path.length < 3) return null;

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    let minZ = Infinity;
    let maxZ = -Infinity;

    for (const point of path) {
      const { x, y, z } = point || {};
      if (!isNum(x) || !isNum(y) || !isNum(z)) continue;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }

    if (!Number.isFinite(minX) || !Number.isFinite(minY)) return null;
    return {
      width: Math.max(0.1, maxX - minX),
      length: Math.max(0.1, maxY - minY),
      height: Number.isFinite(minZ) ? Math.max(0.1, maxZ - minZ) : 0.1,
    };
  }

  function collectEstimates() {
    // Yalnızca birim (model birimi/görsel birim → metre) tahminleri toplanır.
    // OSM izi zaten metrik olduğu için füzyona girmez, çıpa olarak kullanılır.
    const estimates = [];
    const flags = [];

    const xr = tryWebXRScale(state.webxr, state.imuPath);
    if (xr) estimates.push({ source: 'webxr', scale: xr.scale, confidence: xr.confidence });

    const imuDistance = isNum(state.imu?.distanceM) ? state.imu.distanceM : null;

    // IMU/Camera tabanlı yedek birim ölçeği: yalnızca OSM çıpası yokken denenir.
    if (!state.osmDims && state.imu && imuDistance && imuDistance > 2) {
      try {
        const result = scaleFromImuFallback(state.imu, {
          keyframes: state.keyframes.length,
          distanceM: imuDistance,
        });
        const scale = readScaleValue(result);
        if (isNum(scale) && scale > 0) {
          estimates.push({ source: 'imu', scale, confidence: readConfidence(result, 0.3) });
        } else {
          flags.push('imu-birim-yok');
        }
      } catch (err) {
        console.warn('[scan-ui] IMU ölçek yedeği yok', err);
        flags.push('imu-birim-yok');
      }
    }

    return { estimates, flags, imuDistance };
  }

  function summarize({ estimates, flags, imuDistance }) {
    const fusedList = estimates.map(({ source, scale, confidence }) => ({
      source,
      scale,
      confidence,
    }));

    let fusedScale = null;
    if (fusedList.length) {
      try {
        fusedScale = readScaleValue(fuseScaleEstimates(fusedList));
      } catch (err) {
        console.warn('[scan-ui] ölçek füzyonu başarısız', err);
      }
    }

    const dims = state.osmDims;
    let W = dims?.W ?? null;
    let L = dims?.L ?? null;
    let H = dims?.H ?? null;

    // Metrik çıpa yoksa: birim ölçeği × WebXR kaba kutusu = tahmini boyut.
    let extentSource = null;
    if (!dims) {
      const extent = xrExtent();
      if (extent && isNum(fusedScale) && fusedScale > 0 && typeof estimateBuildingDimensions === 'function') {
        try {
          const scaled = estimateBuildingDimensions(extent, fusedScale);
          const w = scaled?.width ?? scaled?.width_m ?? scaled?.length ?? scaled?.length_m;
          const l = scaled?.length ?? scaled?.length_m ?? scaled?.depth ?? scaled?.depth_m;
          const h = scaled?.height ?? scaled?.height_m;
          if (isNum(w)) W = w;
          if (isNum(l)) L = l;
          if (isNum(h)) H = h;
          extentSource = 'webxr-kaba-kutu';
        } catch (err) {
          console.warn('[scan-ui] WebXR kaba kutu ölçeklemesi yapılamadı', err);
        }
      }
    }

    // OSM iz doğrulaması: iz ↔ OBB oranı 1'den uzaksa çıpa şüpheli.
    const footprintFactor = dims ? osmFootprintFactor(dims) : null;
    const footprintDeviation = isNum(footprintFactor) ? Math.abs(footprintFactor - 1) : null;
    if (footprintDeviation !== null && footprintDeviation > 0.2) flags.push('osm-iz-obbsiz');

    const sources = [];
    if (dims) sources.push('osm');
    if (estimates.some((e) => e.source === 'webxr')) sources.push('webxr');
    if (imuDistance && imuDistance > 2) sources.push('imu');

    // 1) Metrik çıpa: OSM izi. Yoksa elde mutlak boyut ya WebXR kutusu ya hiç.
    let confidence = dims ? osmConfidence(dims, state.gps) : extentSource ? 0.3 : 0.2;
    if (footprintDeviation !== null) confidence -= 0.12 * clamp(footprintDeviation / 0.3, 0, 1);

    // 2) Birim ölçeği, metrik çıpayı doğruluyor mu?
    if (dims && isNum(fusedScale)) {
      const deviation = Math.abs(fusedScale - 1);
      const agreement = clamp(1 - deviation / 0.5, 0, 1);
      if (deviation <= 0.25) {
        confidence += 0.1 * agreement;
      } else if (deviation > 0.5) {
        confidence -= 0.15;
        flags.push('birim-olcek-uyumsuz');
      }
    }

    // 3) Yürüyüş mesafesi binanın çevresiyle tutarlı mı?
    if (dims && imuDistance && imuDistance > 2) {
      const perimeter = 2 * (dims.W + dims.L);
      const ratio = imuDistance / Math.max(1, perimeter);
      if (ratio > 0.35) confidence += 0.05;
      else flags.push('kisa-yuruyus');
    }

    // 4) Keyframe kanıtı zayıfsa güven düşer.
    const kfCount = state.keyframes.length;
    if (kfCount === 0) confidence -= 0.2;
    else if (kfCount < 8) confidence -= 0.1;

    const uncertainty = clamp(1 - clamp(confidence, 0, 1), 0.03, 0.75);

    const hasOsm = Boolean(dims);
    const hasXr = sources.includes('webxr');

    let method = T.methods.none;
    if (hasOsm) {
      method = hasXr ? T.methods.osmXr : sources.includes('imu') ? T.methods.osmImu : T.methods.osm;
    } else if (extentSource) {
      method = T.methods.xrOnly;
    } else if (sources.includes('imu')) {
      method = T.methods.imuOnly;
    }

    const femReady = Boolean(isNum(W) && isNum(L) && isNum(H) && uncertainty <= 0.15);

    return {
      W,
      L,
      H,
      method,
      uncertainty,
      uncertaintyPct: uncertainty * 100,
      femReady,
      sources,
      flags,
      fusedScale,
      footprintFactor,
      confidence: 1 - uncertainty,
    };
  }

  /* ------------------------------------------------------------------ */
  /* tarama akışı                                                        */
  /* ------------------------------------------------------------------ */

  /**
   * IMU'dan kaba bir metre cinsinden ENU yolu kurar (ölü hesap):
   * her adımda yön (heading) boyunca yürünen mesafe kadar ilerlenir.
   */
  function makeImuPathBuilder() {
    let lastDistance = 0;
    let x = 0;
    let y = 0;
    const path = [{ x: 0, y: 0, z: 0 }];

    return (snapshot) => {
      const distance = isNum(snapshot?.distanceM) ? snapshot.distanceM : 0;
      const delta = distance - lastDistance;
      if (delta <= 0) return;
      lastDistance = distance;

      const headingDeg = isNum(snapshot?.headingDeg) ? snapshot.headingDeg : null;
      // Yön yoksa (göreli sensör) düz kuzeye yürüme varsayımıyla ilerlenir.
      const headingRad = ((headingDeg ?? 0) * Math.PI) / 180;
      x += delta * Math.sin(headingRad);
      y += delta * Math.cos(headingRad);

      path.push({ x, y, z: 0 });
      if (path.length > 512) path.splice(1, path.length - 512);
      state.imuPath = path;
    };
  }

  function beginSensors() {
    // iOS sensör izni ilk kullanıcı hareketinde istenir: burada await yok.
    const jobs = [];

    if (state.imuSupported && !state.imu) {
      try {
        const pushPathPoint = makeImuPathBuilder();
        state.imu = new ImuTracker({
          onUpdate: (snapshot) => {
            pushPathPoint(snapshot);
            if (isNum(snapshot?.distanceM)) {
              el('imu-pill').title = `${fmt(snapshot.distanceM, 1)} m · ${snapshot.steps ?? 0} adım`;
            }
          },
        });
        jobs.push(state.imu.start());
      } catch (err) {
        console.warn('[scan-ui] IMU başlatılamadı', err);
        state.imu = null;
      }
    }

    if (state.webxrSupported && !state.webxr) {
      try {
        state.webxr = new WebXRTracker();
        const started = state.webxr.start?.();
        if (started && typeof started.then === 'function') jobs.push(started);
      } catch (err) {
        console.warn('[scan-ui] WebXR başlatılamadı', err);
        state.webxr = null;
      }
    }

    return jobs;
  }

  async function startScan() {
    if (state.recording) return;

    state.keyframes = [];
    state.recordingResult = null;
    state.lastPackage = null;
    resultEl.hidden = true;
    showNote('');
    kfEl.textContent = '0';

    const sensorJobs = beginSensors();

    state.startedAt = Date.now();
    state.recording = true;
    setToggle(true);
    updateLive();

    state.timerId = globalThis.setInterval(updateLive, 100);

    if (state.mode === 'camera' && state.streaming && state.scanner) {
      try {
        state.scanner.startRecording((frameData) => pushKeyframe(frameData));
        state.recordingActive = true;
      } catch (err) {
        console.warn('[scan-ui] kayıt başlatılamadı', err);
        state.recordingActive = false;
        showNote(T.recordingFailed);
      }
    } else if (state.mode === 'file') {
      startFileSampling();
    }

    await Promise.allSettled(sensorJobs);

    const imuTone = state.imu?.active ? 'ok' : 'off';
    setPill(imuPill, imuState, state.imu?.active ? T.active : T.missing, imuTone);
  }

  function stopSensors() {
    try {
      state.imu?.stop?.();
    } catch {
      /* yoksay */
    }
    try {
      state.webxr?.stop?.();
    } catch {
      /* yoksay */
    }
  }

  async function stopScan() {
    if (!state.recording) return null;

    state.recording = false;
    if (state.timerId) {
      globalThis.clearInterval(state.timerId);
      state.timerId = 0;
    }
    updateLive();
    setToggle(false);

    stopFileSampling();

    if (state.recordingActive && state.mode === 'camera' && state.scanner) {
      try {
        state.recordingResult = await state.scanner.stopRecording();
        const frames = state.recordingResult?.keyframes;
        if (Array.isArray(frames) && frames.length) {
          state.keyframes = frames
            .map((f) => ({ t: f.t, sharpness: f.sharpness, dataUrl: f.dataUrl }))
            .filter((f) => f.dataUrl)
            .slice(0, MAX_KEYFRAMES)
            .sort((a, b) => a.t - b.t);
        }
      } catch (err) {
        console.warn('[scan-ui] kayıt durdurulamadı', err);
      }
    }
    state.recordingActive = false;

    // Ölçümler sensörler kapanmadan alınır; stop() bazı izleri temizleyebilir.
    const capturedDistance = readWebXRDistance();
    const imuDistanceM = isNum(state.imu?.distanceM) ? state.imu.distanceM : null;
    const imuSteps = isNum(state.imu?.steps) ? state.imu.steps : null;

    const collected = collectEstimates();
    const summary = summarize(collected);

    stopSensors();

    const durationS = (Date.now() - state.startedAt) / 1000;

    const meta = {
      startedAt: new Date(state.startedAt).toISOString(),
      durationS,
      keyframes: state.keyframes.length,
      webxr: state.webxrSupported,
      webxrDistanceM: capturedDistance,
      imu: state.imuSupported,
      imuDistanceM,
      imuSteps,
      gps: state.gps
        ? { lat: state.gps.lat, lon: state.gps.lon, accuracyM: state.gps.accuracyM }
        : null,
      osm: state.osm
        ? {
            id: state.osm.id ?? null,
            name: state.osm.name ?? null,
            distanceM: state.osm.distanceM ?? null,
            widthM: state.osmDims?.W ?? null,
            lengthM: state.osmDims?.L ?? null,
            heightM: state.osmDims?.H ?? null,
          }
        : null,
      method: summary.method,
      uncertaintyPct: summary.uncertaintyPct,
      femReady: summary.femReady,
      fusedScale: summary.fusedScale,
      estimates: collected.estimates,
      flags: summary.flags,
    };

    const pkg = {
      version: 1,
      kind: 'camera-scan',
      createdAt: new Date().toISOString(),
      dimensions: { W: summary.W, L: summary.L, H: summary.H },
      scale: {
        method: summary.method,
        uncertainty: summary.uncertainty,
        femReady: summary.femReady,
        fusedScale: summary.fusedScale,
        sources: summary.sources,
        estimates: collected.estimates,
      },
      meta,
      keyframes: state.keyframes.map((k, index) => ({
        index,
        tMs: k.t,
        tS: k.t / 1000,
        sharpness: k.sharpness,
      })),
    };

    state.summary = summary;
    state.lastPackage = pkg;

    renderResult(summary, pkg);

    try {
      if (typeof onComplete === 'function') onComplete(pkg);
    } catch (err) {
      console.warn('[scan-ui] onComplete hatası', err);
    }

    return pkg;
  }

  /* ------------------------------------------------------------------ */
  /* sonuç görünümü                                                      */
  /* ------------------------------------------------------------------ */

  function renderResult(summary, pkg) {
    resultEl.hidden = false;
    el('r-method').textContent = summary.method;
    el('r-dims').textContent = fmtDims(summary.W, summary.L, summary.H);

    const uncertaintyEl = el('r-unc');
    uncertaintyEl.textContent = `±%${fmt(summary.uncertaintyPct, 1)}`;
    uncertaintyEl.classList.toggle('is-warn', summary.uncertainty > 0.2);
    uncertaintyEl.classList.toggle('is-accent', summary.uncertainty <= 0.2);

    el('r-fem').innerHTML = fmtFem(summary.femReady);
    el('result-kf').textContent = `${pkg.keyframes.length} ${T.keyframes}`;

    stripEl.replaceChildren();
    if (!state.keyframes.length) {
      const empty = document.createElement('p');
      empty.className = 'scan-strip-empty';
      empty.textContent = T.noKeyframes;
      stripEl.appendChild(empty);
    } else {
      for (const keyframe of state.keyframes) {
        const thumb = document.createElement('div');
        thumb.className = 'scan-thumb';

        const img = document.createElement('img');
        img.src = keyframe.dataUrl;
        img.alt = `Keyframe ${(keyframe.t / 1000).toFixed(1)} ${T.seconds}`;
        img.loading = 'lazy';

        const time = document.createElement('span');
        time.className = 'scan-thumb-time';
        time.textContent = `${(keyframe.t / 1000).toFixed(1)}s`;

        thumb.append(img, time);
        stripEl.appendChild(thumb);
      }
    }

    if (summary.uncertainty > 0.2) showNote(T.highUncertainty);
    else showNote('');
  }

  /* ------------------------------------------------------------------ */
  /* indirmeler                                                          */
  /* ------------------------------------------------------------------ */

  function triggerDownloadUrl(href, filename) {
    const link = document.createElement('a');
    link.href = href;
    link.download = filename;
    link.style.display = 'none';
    root.appendChild(link);
    link.click();
    link.remove();
  }

  function triggerDownloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    triggerDownloadUrl(url, filename);
    globalThis.setTimeout(() => URL.revokeObjectURL(url), 10_000);
  }

  function downloadJson() {
    if (!state.lastPackage) {
      showNote(T.noPackage);
      return;
    }
    const blob = new Blob([JSON.stringify(state.lastPackage, null, 2)], {
      type: 'application/json',
    });
    triggerDownloadBlob(blob, `tarama-${Date.now()}.json`);
  }

  function downloadVideo() {
    const recorded = state.recordingResult;
    const blob = recorded?.videoBlob || state.fileBlob || null;
    if (!blob) {
      showNote(T.noVideo);
      return;
    }
    const mimeType = recorded?.mimeType || blob.type || 'video/webm';
    const ext = mimeType.includes('mp4') ? 'mp4' : 'webm';
    triggerDownloadBlob(blob, `tarama-${Date.now()}.${ext}`);
  }

  function preview3d() {
    const summary = state.summary;
    if (!summary || !state.lastPackage) {
      showNote(T.noPackage);
      return;
    }

    const box = {
      W: isNum(summary.W) ? summary.W : 0,
      L: isNum(summary.L) ? summary.L : 0,
      H: isNum(summary.H) ? summary.H : 0,
      meta: state.lastPackage.meta,
    };

    if (typeof onPreviewBox !== 'function') {
      showNote(T.noPreviewHook);
      return;
    }

    try {
      onPreviewBox(box);
    } catch (err) {
      console.warn('[scan-ui] onPreviewBox hatası', err);
      showNote('3B önizleme başlatılamadı.');
      return;
    }
    close();
  }

  /* ------------------------------------------------------------------ */
  /* aç / kapat                                                          */
  /* ------------------------------------------------------------------ */

  async function open() {
    if (state.open) return;
    state.open = true;
    root.hidden = false;
    document.documentElement.classList.add('scan-open');
    document.body.style.overflow = 'hidden';

    state.keyframes = [];
    state.lastPackage = null;
    state.summary = null;
    state.recordingResult = null;
    resultEl.hidden = true;
    showNote('');
    setToggle(false);
    kfEl.textContent = '0';
    timerEl.textContent = `0.0 ${T.seconds}`;
    distEl.textContent = '—';
    osmLabel.textContent = T.findBuilding;
    delete osmBtn.dataset.state;

    await probeCapabilities();
    await attachCamera();
  }

  async function close() {
    if (!state.open) return;

    if (state.recording) await stopScan();

    state.open = false;
    root.hidden = true;
    document.documentElement.classList.remove('scan-open');
    document.body.style.overflow = '';

    if (state.timerId) {
      globalThis.clearInterval(state.timerId);
      state.timerId = 0;
    }
    stopFileSampling();

    if (state.imu) {
      try {
        state.imu.stop();
      } catch {
        /* yoksay */
      }
      state.imu = null;
    }
    if (state.webxr) {
      try {
        state.webxr.stop?.();
      } catch {
        /* yoksay */
      }
      state.webxr = null;
    }

    await releaseCamera();

    if (state.mode === 'file') {
      const src = video.getAttribute('src');
      if (src && src.startsWith('blob:')) URL.revokeObjectURL(src);
      try {
        video.pause();
        video.removeAttribute('src');
        video.load();
      } catch {
        /* yoksay */
      }
      state.fileBlob = null;
    }
    state.mode = null;
  }

  function destroy() {
    close();
    headerObserver?.disconnect();
    headerBtn?.remove();
    document.removeEventListener('keydown', onKeydown);
    root.remove();
  }

  /* ------------------------------------------------------------------ */
  /* olaylar                                                             */
  /* ------------------------------------------------------------------ */

  root.addEventListener('click', (event) => {
    const button = event.target.closest('[data-act]');
    if (!button || button.disabled) return;

    switch (button.dataset.act) {
      case 'close':
        close();
        break;
      case 'toggle':
        if (state.recording) stopScan();
        else startScan();
        break;
      case 'find-building':
        findBuilding();
        break;
      case 'retry':
        attachCamera();
        break;
      case 'pick':
        fileInput.click();
        break;
      case 'json':
        downloadJson();
        break;
      case 'video':
        downloadVideo();
        break;
      case 'preview':
        preview3d();
        break;
      default:
        break;
    }
  });

  fileInput.addEventListener('change', () => {
    const file = fileInput.files?.[0];
    if (file) attachFile(file);
    fileInput.value = '';
  });

  video.addEventListener('error', () => {
    if (state.mode === 'camera' && !video.srcObject) fallback.hidden = false;
  });

  function onKeydown(event) {
    if (!state.open) return;
    if (event.key === 'Escape') close();
  }
  document.addEventListener('keydown', onKeydown);

  document.body.appendChild(root);

  return { open, close, destroy, element: root };
}
