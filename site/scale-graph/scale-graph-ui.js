import {
  PRESET_ANCHORS,
  DEMO_SCENARIOS,
  solveMeasurementGraph,
} from './graph-solver.js';

const WORKER_STORAGE_KEY = 'videofem_scale_worker_url';

const PIPELINE_STEPS = [
  { id: 'upload', label: 'Video gönderiliyor' },
  { id: 'frames', label: 'Kareler çıkarılıyor' },
  { id: 'detect', label: 'Nesne tespiti ve takip (AI)' },
  { id: 'depth', label: 'Derinlik ve denklem ağı üretimi' },
  { id: 'solve', label: 'Global ölçek çözümü (cm / m)' },
];

function fmtNum(val, digits = 2) {
  if (val === null || val === undefined || !Number.isFinite(Number(val))) return '—';
  return Number(val).toLocaleString('tr-TR', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function fmtLength(cm) {
  if (cm === null || cm === undefined || !Number.isFinite(Number(cm))) return '?';
  const n = Number(cm);
  if (n >= 100) {
    return `${fmtNum(n / 100, 2)} m`;
  }
  if (n < 10) {
    return `${fmtNum(n, 2)} cm`;
  }
  return `${fmtNum(n, 1)} cm`;
}

function fmtBytes(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n <= 0) return '0 B';
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${fmtNum(n / 1024, 1)} KB`;
  return `${fmtNum(n / (1024 * 1024), 2)} MB`;
}

function fmtDuration(sec) {
  const s = Math.max(0, Math.floor(Number(sec) || 0));
  const mm = String(Math.floor(s / 60)).padStart(2, '0');
  const ss = String(s % 60).padStart(2, '0');
  return `${mm}:${ss}`;
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function normalizeWorkerBase(raw) {
  const trimmed = String(raw || '').trim();
  if (!trimmed) return '';
  return trimmed.replace(/\/+$/, '');
}

function readSavedWorkerUrl() {
  try {
    if (typeof window !== 'undefined' && window.location && window.location.search) {
      const q = new URLSearchParams(window.location.search).get('worker');
      const fromQuery = normalizeWorkerBase(q);
      if (fromQuery && /^https?:\/\//i.test(fromQuery)) {
        saveWorkerUrl(fromQuery);
        return fromQuery;
      }
    }
  } catch (_) {
    // URLSearchParams erişimi kapalı olabilir
  }
  try {
    if (typeof localStorage !== 'undefined') {
      return normalizeWorkerBase(localStorage.getItem(WORKER_STORAGE_KEY) || '');
    }
  } catch (_) {
    // storage erişimi kapalı olabilir
  }
  return '';
}

function saveWorkerUrl(url) {
  try {
    if (typeof localStorage !== 'undefined') {
      const clean = normalizeWorkerBase(url);
      if (clean) {
        localStorage.setItem(WORKER_STORAGE_KEY, clean);
      } else {
        localStorage.removeItem(WORKER_STORAGE_KEY);
      }
    }
  } catch (_) {
    // storage erişimi kapalı olabilir
  }
}

function pickSupportedRecorderMime() {
  if (typeof MediaRecorder === 'undefined' || typeof MediaRecorder.isTypeSupported !== 'function') {
    return '';
  }
  const candidates = [
    'video/webm;codecs=vp9',
    'video/webm;codecs=vp8',
    'video/webm',
    'video/mp4;codecs=h264',
    'video/mp4',
  ];
  for (const mime of candidates) {
    try {
      if (MediaRecorder.isTypeSupported(mime)) return mime;
    } catch (_) {}
  }
  return '';
}

/**
 * Mod 2: Ölçek Sistemi — Otomatik Video Analizi (Sadece Video Alma + AI/GPU Çözüm)
 *
 * @param {Object} options
 * @param {HTMLElement} options.container
 * @param {string} [options.apiUrl='/api/scale/graph/solve']
 * @param {Function} [options.onStatusChange]
 */
export function initScaleGraphMode({
  container,
  apiUrl = '/api/scale/graph/solve',
  onStatusChange,
} = {}) {
  if (!container) {
    throw new Error('initScaleGraphMode için geçerli bir container elemanı gereklidir.');
  }

  let rootEl = null;
  let active = false;
  let destroyed = false;

  const state = {
    // Worker durumu
    workerBase: readSavedWorkerUrl(),
    workerStatus: 'checking', // 'checking' | 'ready' | 'offline'
    workerDevice: '',
    workerMessage: 'GPU/AI sunucusu kontrol ediliyor…',
    workerPanelOpen: false,

    // Video / Kamera durumu
    cameraActive: false,
    cameraStream: null,
    recording: false,
    mediaRecorder: null,
    recordedChunks: [],
    recordStartMs: 0,
    recordTimer: null,
    videoBlob: null,
    videoObjectUrl: null,
    videoFilename: '',
    videoMime: 'video/webm',
    videoDurationSec: 0,

    // Analiz hattı durumu
    analyzing: false,
    pipelineStates: PIPELINE_STEPS.map(() => 'idle'), // 'idle' | 'active' | 'done' | 'error'
    pipelineTimings: {},
    analysisNotice: null, // { level: 'warn' | 'err' | 'ok', text: string }
    progressTimers: [],

    // Denklem ağı & çözüm durumu
    isDemoMode: false,
    demoScenarioId: 'oda',
    deviceLabel: '—',
    framesProcessed: 0,
    nodes: [],
    observations: [],
    anchors: [],
    solution: null,
    selectedAnchorNodeId: '',
  };

  const dom = {};

  function notifyStatus(message, level = 'info') {
    if (typeof onStatusChange === 'function') {
      try {
        onStatusChange({ message, level, state: getState() });
      } catch (_) {}
    }
  }

  function workerEndpoint(path) {
    const base = normalizeWorkerBase(state.workerBase);
    return base ? `${base}${path}` : path;
  }

  function clearProgressTimers() {
    while (state.progressTimers.length > 0) {
      clearTimeout(state.progressTimers.pop());
    }
  }

  // ---- AI/GPU İşçi Durum Kontrolü ----

  async function checkWorkerCapabilities() {
    state.workerStatus = 'checking';
    state.workerMessage = 'GPU/AI sunucusu kontrol ediliyor…';
    renderWorkerStatus();

    if (typeof fetch !== 'function') {
      state.workerStatus = 'offline';
      state.workerDevice = '';
      state.workerMessage = 'GPU İşçi Bağlı Değil (Statik Mod)';
      renderWorkerStatus();
      return;
    }

    const url = workerEndpoint('/api/scale/video/capabilities');
    const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
    const timeoutId = controller ? setTimeout(() => controller.abort(), 5000) : null;

    try {
      const res = await fetch(url, {
        method: 'GET',
        headers: { Accept: 'application/json' },
        signal: controller ? controller.signal : undefined,
      });
      if (timeoutId) clearTimeout(timeoutId);

      if (!res.ok) {
        state.workerStatus = 'offline';
        state.workerDevice = '';
        state.workerMessage = 'GPU İşçi Bağlı Değil (Statik Mod)';
        renderWorkerStatus();
        return;
      }

      const data = await res.json().catch(() => null);
      if (data && data.ready !== false && data.available !== false) {
        const dev = String(data.device || data.accelerator || 'CPU').toUpperCase();
        state.workerStatus = 'ready';
        state.workerDevice = dev;
        state.workerMessage = `GPU/AI Sunucusu Hazır (${dev})`;
      } else {
        state.workerStatus = 'offline';
        state.workerDevice = '';
        state.workerMessage = 'GPU İşçi Bağlı Değil (Statik Mod)';
      }
    } catch (_) {
      if (timeoutId) clearTimeout(timeoutId);
      state.workerStatus = 'offline';
      state.workerDevice = '';
      state.workerMessage = 'GPU İşçi Bağlı Değil (Statik Mod)';
    }

    renderWorkerStatus();
  }

  function renderWorkerStatus() {
    if (!dom.workerPill) return;
    dom.workerPill.dataset.status = state.workerStatus;
    dom.workerPill.textContent = state.workerMessage;
    if (dom.workerUrlInput && document.activeElement !== dom.workerUrlInput) {
      dom.workerUrlInput.value = state.workerBase;
    }
    if (dom.workerConfigBar) {
      dom.workerConfigBar.hidden = !state.workerPanelOpen;
    }
    if (dom.workerToggleBtn) {
      dom.workerToggleBtn.setAttribute('aria-expanded', String(state.workerPanelOpen));
      dom.workerToggleBtn.classList.toggle('sg-btn-active', state.workerPanelOpen);
    }
  }

  // ---- Kamera & Video Kaydı ----

  function revokeVideoUrl() {
    if (state.videoObjectUrl) {
      try {
        URL.revokeObjectURL(state.videoObjectUrl);
      } catch (_) {}
      state.videoObjectUrl = null;
    }
  }

  function stopRecordTimer() {
    if (state.recordTimer) {
      clearInterval(state.recordTimer);
      state.recordTimer = null;
    }
  }

  function stopCameraStream() {
    if (state.recording && state.mediaRecorder) {
      try {
        if (state.mediaRecorder.state !== 'inactive') {
          state.mediaRecorder.stop();
        }
      } catch (_) {}
    }
    stopRecordTimer();
    state.recording = false;

    if (state.cameraStream) {
      for (const track of state.cameraStream.getTracks()) {
        try {
          track.stop();
        } catch (_) {}
      }
      state.cameraStream = null;
    }
    state.cameraActive = false;
    if (dom.video && dom.video.srcObject) {
      dom.video.srcObject = null;
    }
    updateVideoUI();
  }

  async function openCamera() {
    if (state.analyzing) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setAnalysisNotice(
        'warn',
        'Bu tarayıcıda kamera erişimi desteklenmiyor. "Galeriden Video Seç" ile telefonundan veya bilgisayarından video yükleyebilirsin.',
      );
      return;
    }

    clearAnalysisNotice();

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });

      state.cameraStream = stream;
      state.cameraActive = true;

      if (dom.video) {
        dom.video.pause();
        dom.video.removeAttribute('src');
        dom.video.controls = false;
        dom.video.muted = true;
        dom.video.srcObject = stream;
        await dom.video.play().catch(() => {});
      }

      notifyStatus('Kamera açık. Video kaydını başlatmak için "Video Kaydet" düğmesine bas.', 'ok');
      updateVideoUI();
    } catch (err) {
      const msg =
        err && err.name === 'NotAllowedError'
          ? 'Kamera izni verilmedi. İzin verip tekrar deneyebilir veya "Galeriden Video Seç" ile hazır video yükleyebilirsin.'
          : 'Kamera açılamadı (cihaz bulunamadı veya başka bir uygulamada açık). "Galeriden Video Seç" ile devam edebilirsin.';
      state.cameraActive = false;
      setAnalysisNotice('warn', msg);
      notifyStatus(msg, 'warn');
      updateVideoUI();
    }
  }

  function startRecording() {
    if (!state.cameraActive || !state.cameraStream || state.recording) return;
    if (typeof MediaRecorder === 'undefined') {
      setAnalysisNotice(
        'warn',
        'Bu tarayıcı doğrudan video kaydını (MediaRecorder) desteklemiyor. Telefon kameranla videoyu çekip "Galeriden Video Seç" ile yükleyebilirsin.',
      );
      return;
    }

    clearAnalysisNotice();
    state.recordedChunks = [];
    const mime = pickSupportedRecorderMime();
    let recorder;
    try {
      recorder = mime
        ? new MediaRecorder(state.cameraStream, { mimeType: mime })
        : new MediaRecorder(state.cameraStream);
    } catch (_) {
      try {
        recorder = new MediaRecorder(state.cameraStream);
      } catch (err) {
        setAnalysisNotice('err', `Video kaydı başlatılamadı: ${err.message || 'Desteklenmeyen format'}`);
        return;
      }
    }

    state.mediaRecorder = recorder;
    state.recording = true;
    state.recordStartMs = Date.now();

    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) {
        state.recordedChunks.push(ev.data);
      }
    };

    recorder.onstop = () => {
      stopRecordTimer();
      state.recording = false;
      const elapsedSec = Math.max(1, Math.round((Date.now() - state.recordStartMs) / 1000));
      const actualMime = recorder.mimeType || mime || 'video/webm';
      const ext = actualMime.includes('mp4') ? 'mp4' : 'webm';
      const blob = new Blob(state.recordedChunks, { type: actualMime });
      state.recordedChunks = [];
      state.mediaRecorder = null;

      if (blob.size > 0) {
        const ts = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
        setLoadedVideo(blob, `videofem-olcek-${ts}.${ext}`, elapsedSec);
        stopCameraStream();
        notifyStatus('Video kaydı tamamlandı. "Yapay Zeka ile Otomatik Ölç" ile analizi başlat.', 'ok');
      } else {
        updateVideoUI();
      }
    };

    recorder.start(250);
    if (dom.recBadgeText) {
      dom.recBadgeText.textContent = 'KAYIT 00:00';
    }
    state.recordTimer = setInterval(() => {
      if (!state.recording) return;
      const sec = Math.floor((Date.now() - state.recordStartMs) / 1000);
      if (dom.recBadgeText) {
        dom.recBadgeText.textContent = `KAYIT ${fmtDuration(sec)}`;
      }
    }, 300);

    notifyStatus('Video kaydı başladı. Nesneleri kamerada gezdirip "Kaydı Bitir"e bas.', 'info');
    updateVideoUI();
  }

  function stopRecording() {
    if (!state.recording || !state.mediaRecorder) return;
    try {
      if (state.mediaRecorder.state !== 'inactive') {
        state.mediaRecorder.stop();
      }
    } catch (_) {
      stopRecordTimer();
      state.recording = false;
      updateVideoUI();
    }
  }

  function setLoadedVideo(blob, filename, durationSec = 0) {
    revokeVideoUrl();
    state.videoBlob = blob;
    state.videoFilename = filename || 'olcek-video.webm';
    state.videoMime = blob.type || 'video/webm';
    state.videoDurationSec = durationSec;
    state.videoObjectUrl = URL.createObjectURL(blob);
    resetPipelineVisuals();
    clearAnalysisNotice();

    if (dom.video) {
      dom.video.srcObject = null;
      dom.video.src = state.videoObjectUrl;
      dom.video.muted = false;
      dom.video.controls = true;
      dom.video.onloadedmetadata = () => {
        if (dom.video && Number.isFinite(dom.video.duration) && dom.video.duration > 0) {
          state.videoDurationSec = dom.video.duration;
          updateVideoUI();
        }
      };
    }

    updateVideoUI();
  }

  function handleFileSelected(file) {
    if (!file) return;
    stopCameraStream();
    setLoadedVideo(file, file.name || 'secilen-video.mp4', 0);
    notifyStatus(`Video yüklendi: ${file.name}. "Yapay Zeka ile Otomatik Ölç" ile analizi başlat.`, 'ok');
  }

  function downloadCurrentVideo() {
    if (!state.videoBlob) return;
    const url = state.videoObjectUrl || URL.createObjectURL(state.videoBlob);
    const a = document.createElement('a');
    a.href = url;
    a.download = state.videoFilename || 'videofem-olcek.webm';
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  function clearVideo() {
    if (state.analyzing) return;
    stopCameraStream();
    revokeVideoUrl();
    state.videoBlob = null;
    state.videoFilename = '';
    state.videoDurationSec = 0;
    if (dom.video) {
      dom.video.pause();
      dom.video.removeAttribute('src');
      dom.video.load();
      dom.video.controls = false;
    }
    if (dom.fileInput) {
      dom.fileInput.value = '';
    }
    resetPipelineVisuals();
    clearAnalysisNotice();
    updateVideoUI();
    notifyStatus('Video temizlendi. Yeni video çekebilir veya galeriden seçebilirsin.', 'info');
  }

  function updateVideoUI() {
    const hasVideo = Boolean(state.videoBlob);
    const showVideoEl = state.cameraActive || hasVideo;

    if (dom.video) {
      dom.video.hidden = !showVideoEl;
    }
    if (dom.viewportEmpty) {
      dom.viewportEmpty.hidden = showVideoEl;
    }
    if (dom.recBadge) {
      dom.recBadge.hidden = !state.recording;
    }
    if (dom.videoMetaChip) {
      if (hasVideo && !state.cameraActive) {
        const durPart = state.videoDurationSec > 0 ? ` · ${fmtDuration(state.videoDurationSec)}` : '';
        dom.videoMetaChip.textContent = `${state.videoFilename} · ${fmtBytes(state.videoBlob.size)}${durPart}`;
        dom.videoMetaChip.hidden = false;
      } else {
        dom.videoMetaChip.hidden = true;
      }
    }

    // Birincil düğmeler
    if (dom.camActionBtn) {
      if (!state.cameraActive) {
        dom.camActionBtn.textContent = 'Kamerayı Aç';
        dom.camActionBtn.classList.remove('sg-btn-rec', 'sg-btn-active');
        dom.camActionBtn.disabled = state.analyzing;
      } else if (!state.recording) {
        dom.camActionBtn.textContent = 'Video Kaydet';
        dom.camActionBtn.classList.add('sg-btn-rec');
        dom.camActionBtn.classList.remove('sg-btn-active');
        dom.camActionBtn.disabled = state.analyzing;
      } else {
        dom.camActionBtn.textContent = 'Kaydı Bitir';
        dom.camActionBtn.classList.add('sg-btn-rec', 'sg-btn-active');
        dom.camActionBtn.disabled = false;
      }
    }

    if (dom.camCloseBtn) {
      dom.camCloseBtn.hidden = !state.cameraActive;
      dom.camCloseBtn.disabled = state.recording || state.analyzing;
    }

    if (dom.pickVideoBtn) {
      dom.pickVideoBtn.disabled = state.recording || state.analyzing;
    }

    // Video hazır olduğunda çıkan analiz çubuğu
    if (dom.postCaptureBar) {
      dom.postCaptureBar.hidden = !hasVideo || state.cameraActive;
    }
    if (dom.analyzeBtn) {
      dom.analyzeBtn.disabled = !hasVideo || state.analyzing;
      dom.analyzeBtn.textContent = state.analyzing
        ? 'Yapay Zeka Analiz Ediyor…'
        : 'Yapay Zeka ile Otomatik Ölç';
    }
    if (dom.downloadVideoBtn) {
      dom.downloadVideoBtn.disabled = !hasVideo;
    }
    if (dom.clearVideoBtn) {
      dom.clearVideoBtn.disabled = !hasVideo || state.analyzing;
    }
  }

  // ---- 5 Adımlı Otomatik Boru Hattı Görünümü ----

  function resetPipelineVisuals() {
    clearProgressTimers();
    state.pipelineStates = PIPELINE_STEPS.map(() => 'idle');
    state.pipelineTimings = {};
    renderPipeline();
  }

  function setAnalysisNotice(level, text) {
    state.analysisNotice = { level, text };
    renderAnalysisNotice();
  }

  function clearAnalysisNotice() {
    state.analysisNotice = null;
    renderAnalysisNotice();
  }

  function renderAnalysisNotice() {
    if (!dom.analysisNotice) return;
    if (!state.analysisNotice) {
      dom.analysisNotice.hidden = true;
      dom.analysisNotice.textContent = '';
      dom.analysisNotice.dataset.level = '';
      return;
    }
    dom.analysisNotice.hidden = false;
    dom.analysisNotice.dataset.level = state.analysisNotice.level || 'warn';
    dom.analysisNotice.textContent = state.analysisNotice.text;
  }

  function renderPipeline() {
    if (!dom.pipelineList) return;
    dom.pipelineList.innerHTML = PIPELINE_STEPS.map((step, idx) => {
      const st = state.pipelineStates[idx] || 'idle';
      const ms = state.pipelineTimings[step.id];
      const timingHtml = Number.isFinite(Number(ms))
        ? `<span class="sg-step-time">${Math.round(Number(ms))} ms</span>`
        : '';
      const icon =
        st === 'done'
          ? '✓'
          : st === 'error'
            ? '!'
            : st === 'active'
              ? '●'
              : String(idx + 1);
      return `
        <li class="sg-step sg-step-${st}">
          <span class="sg-step-dot" aria-hidden="true">${icon}</span>
          <span class="sg-step-label">${escapeHtml(step.label)}</span>
          ${timingHtml}
        </li>
      `;
    }).join('');
  }

  // ---- Otomatik AI/GPU Video Analizi ----

  async function runAutomaticVideoAnalysis() {
    if (!state.videoBlob || state.analyzing) return;

    state.analyzing = true;
    clearAnalysisNotice();
    clearProgressTimers();
    state.pipelineStates = ['active', 'idle', 'idle', 'idle', 'idle'];
    state.pipelineTimings = {};
    renderPipeline();
    updateVideoUI();

    notifyStatus('Video AI/GPU sunucusuna gönderiliyor…', 'info');

    // Sunucu işlerken adım göstergesini yumuşak ilerlet (sahte sonuç üretmeden)
    state.progressTimers.push(
      setTimeout(() => {
        if (!state.analyzing) return;
        state.pipelineStates = ['done', 'active', 'idle', 'idle', 'idle'];
        renderPipeline();
      }, 450),
      setTimeout(() => {
        if (!state.analyzing) return;
        state.pipelineStates = ['done', 'done', 'active', 'idle', 'idle'];
        renderPipeline();
      }, 1200),
      setTimeout(() => {
        if (!state.analyzing) return;
        state.pipelineStates = ['done', 'done', 'done', 'active', 'idle'];
        renderPipeline();
      }, 2400),
    );

    const url = workerEndpoint('/api/scale/video/analyze');
    const contentType = state.videoBlob.type || state.videoMime || 'video/webm';

    try {
      const res = await fetch(url, {
        method: 'POST',
        headers: {
          'Content-Type': contentType,
          'X-Filename': encodeURIComponent(state.videoFilename || 'olcek-video.webm'),
        },
        body: state.videoBlob,
      });

      clearProgressTimers();

      if (!res.ok) {
        let serverDetail = '';
        try {
          const errJson = await res.json();
          if (errJson && (errJson.detail || errJson.error || errJson.message)) {
            serverDetail = String(errJson.detail || errJson.error || errJson.message);
          }
        } catch (_) {}

        markPipelineFailed();
        const isServiceMissing =
          res.status === 404 || res.status === 405 || res.status === 501 || res.status === 502 || res.status === 503;

        if (isServiceMissing) {
          state.workerStatus = 'offline';
          state.workerMessage = 'GPU İşçi Bağlı Değil (Statik Mod)';
          renderWorkerStatus();
          const honestMsg =
            'Bu sunucuda AI/GPU işleme servisi bağlı değil. Çektiğin video hazır — \'Videoyu İndir\' ile indirip GPU makinesinde işleyebilir veya üstteki \'İşçi Adresi\'nden kendi GPU sunucunu bağlayabilirsin.';
          setAnalysisNotice('warn', serverDetail ? `${honestMsg} (${serverDetail})` : honestMsg);
          notifyStatus('AI/GPU işleme servisi bağlı değil.', 'warn');
        } else {
          setAnalysisNotice(
            'err',
            serverDetail
              ? `Video analizi başarısız oldu (HTTP ${res.status}): ${serverDetail}`
              : `Video analizi başarısız oldu (HTTP ${res.status}). Videoyu indirip yerel GPU işçisinde deneyebilirsin.`,
          );
          notifyStatus(`Analiz hatası (HTTP ${res.status}).`, 'warn');
        }
        return;
      }

      const data = await res.json();
      applyAiAnalysisResult(data);
    } catch (_) {
      clearProgressTimers();
      markPipelineFailed();
      state.workerStatus = 'offline';
      state.workerMessage = 'GPU İşçi Bağlı Değil (Statik Mod)';
      renderWorkerStatus();
      setAnalysisNotice(
        'warn',
        'Bu sunucuda AI/GPU işleme servisi bağlı değil. Çektiğin video hazır — \'Videoyu İndir\' ile indirip GPU makinesinde işleyebilir veya üstteki \'İşçi Adresi\'nden kendi GPU sunucunu bağlayabilirsin.',
      );
      notifyStatus('AI/GPU sunucusuna ulaşılamadı.', 'warn');
    } finally {
      state.analyzing = false;
      updateVideoUI();
    }
  }

  function markPipelineFailed() {
    const activeIdx = state.pipelineStates.indexOf('active');
    const failIdx = activeIdx >= 0 ? activeIdx : 0;
    state.pipelineStates = state.pipelineStates.map((st, idx) => {
      if (idx < failIdx) return st === 'done' ? 'done' : 'idle';
      if (idx === failIdx) return 'error';
      return 'idle';
    });
    renderPipeline();
  }

  function applyAiAnalysisResult(data) {
    if (!data || typeof data !== 'object') {
      markPipelineFailed();
      setAnalysisNotice('err', 'AI sunucusundan geçersiz yanıt alındı.');
      return;
    }

    const graphObj = data.graph && typeof data.graph === 'object' ? data.graph : data;
    const rawNodes = Array.isArray(data.nodes)
      ? data.nodes
      : Array.isArray(graphObj.nodes)
        ? graphObj.nodes
        : [];
    const rawObs = Array.isArray(data.observations)
      ? data.observations
      : Array.isArray(graphObj.observations)
        ? graphObj.observations
        : [];
    const rawAnchors = Array.isArray(data.anchors)
      ? data.anchors
      : Array.isArray(graphObj.anchors)
        ? graphObj.anchors
        : [];

    state.nodes = rawNodes.map((n) => ({
      id: n.id,
      label: n.label || n.id,
    }));
    state.observations = rawObs.map((o, i) => ({
      ...o,
      id: o.id || `ai_obs_${i + 1}`,
      from: o.from || o.nodeA,
      to: o.to || o.nodeB,
    }));
    state.anchors = rawAnchors.map((a) => ({
      nodeId: a.nodeId,
      cm: Number(a.cm ?? a.valueCm ?? a.lengthCm),
      label: a.label || 'AI Referans',
    }));

    state.isDemoMode = false;
    state.deviceLabel = String(data.device || state.workerDevice || 'GPU/CPU').toUpperCase();
    state.framesProcessed = Number(data.frames_processed ?? data.framesProcessed ?? 0);

    const timings = data.timings_ms || data.timingsMs || {};
    state.pipelineTimings = {
      upload: timings.upload ?? timings.receive ?? null,
      frames: timings.frames ?? timings.extract ?? null,
      detect: timings.detect ?? timings.tracking ?? null,
      depth: timings.depth ?? timings.equations ?? null,
      solve: timings.solve ?? timings.graph ?? null,
    };
    state.pipelineStates = PIPELINE_STEPS.map(() => 'done');
    renderPipeline();

    state.selectedAnchorNodeId = state.anchors[0]?.nodeId || state.nodes[0]?.id || '';
    recomputeSolution();

    const frameTxt = state.framesProcessed > 0 ? `${state.framesProcessed} kare işlendi, ` : '';
    setAnalysisNotice(
      'ok',
      `Analiz tamamlandı (${state.deviceLabel}): ${frameTxt}${state.nodes.length} nesne ve ${state.observations.length} denklem otomatik çıkarıldı.`,
    );
    notifyStatus('Otomatik AI video analizi tamamlandı.', 'ok');
  }

  // ---- Örnek AI Çıktısı Önizleme (Açıkça Demo Etiketli) ----

  function loadDemoPreview(scenarioId = 'oda') {
    const scenario = DEMO_SCENARIOS[scenarioId] || DEMO_SCENARIOS.oda;
    state.demoScenarioId = scenario.id;
    state.isDemoMode = true;
    state.deviceLabel = 'Örnek';
    state.framesProcessed = scenario.observations.length;
    state.nodes = scenario.nodes.map((n) => ({ ...n }));
    state.observations = scenario.observations.map((o) => ({ ...o }));
    state.anchors = [
      {
        nodeId: scenario.defaultAnchor.nodeId,
        cm: scenario.defaultAnchor.cm,
        label: scenario.defaultAnchor.label,
      },
    ];
    state.selectedAnchorNodeId = scenario.defaultAnchor.nodeId;

    state.pipelineStates = PIPELINE_STEPS.map(() => 'done');
    state.pipelineTimings = {};
    renderPipeline();
    clearAnalysisNotice();

    recomputeSolution();
    notifyStatus(`Örnek AI çıktısı yüklendi (${scenario.title}). Gerçek ölçüm değildir.`, 'info');
  }

  // ---- Denklem Ağı Çözümü & Sağ Kolon Render ----

  function recomputeSolution() {
    state.solution = solveMeasurementGraph({
      nodes: state.nodes,
      observations: state.observations,
      anchors: state.anchors,
    });
    renderRightColumn();
  }

  function renderRightColumn() {
    const sol = state.solution || solveMeasurementGraph({ nodes: [], observations: [], anchors: [] });
    renderMetrics(sol.summary);
    renderGraphSvg(sol);
    renderSolvedTable(sol);
    renderReferenceOverride(sol);
    renderObservationStream(sol);

    if (dom.demoBadge) {
      dom.demoBadge.hidden = !state.isDemoMode;
    }
    if (dom.demoSwitchBar) {
      dom.demoSwitchBar.hidden = !state.isDemoMode;
      if (dom.demoOdaBtn) dom.demoOdaBtn.classList.toggle('sg-btn-active', state.demoScenarioId === 'oda');
      if (dom.demoSahaBtn) dom.demoSahaBtn.classList.toggle('sg-btn-active', state.demoScenarioId === 'saha');
    }
    if (dom.exportJsonBtn) {
      dom.exportJsonBtn.disabled = state.nodes.length === 0 && state.observations.length === 0;
    }
  }

  function renderMetrics(s) {
    if (!dom.metricsStrip) return;
    const deviceCls = state.isDemoMode
      ? 'sg-val-warn'
      : state.deviceLabel !== '—'
        ? 'sg-val-ok'
        : '';
    dom.metricsStrip.innerHTML = `
      <div class="sg-metric">
        <span class="sg-metric-k">Nesne</span>
        <strong class="sg-metric-v">${s.nodeCount}</strong>
      </div>
      <div class="sg-metric">
        <span class="sg-metric-k">Denklem</span>
        <strong class="sg-metric-v">${s.observationCount}</strong>
      </div>
      <div class="sg-metric">
        <span class="sg-metric-k">Çözülen</span>
        <strong class="sg-metric-v ${s.fullyResolved ? 'sg-val-ok' : ''}">${s.resolvedCount}/${s.nodeCount}</strong>
      </div>
      <div class="sg-metric">
        <span class="sg-metric-k">Ağ Tutarlılığı</span>
        <strong class="sg-metric-v ${s.consistencyPct >= 90 ? 'sg-val-ok' : 'sg-val-warn'}">%${fmtNum(s.consistencyPct, 1)}</strong>
      </div>
      <div class="sg-metric">
        <span class="sg-metric-k">Aykırı Kare</span>
        <strong class="sg-metric-v ${s.outlierCount > 0 ? 'sg-val-err' : ''}">${s.outlierCount}</strong>
      </div>
      <div class="sg-metric">
        <span class="sg-metric-k">Cihaz</span>
        <strong class="sg-metric-v ${deviceCls}">${escapeHtml(state.deviceLabel)}</strong>
      </div>
    `;
  }

  function renderGraphSvg(sol) {
    if (!dom.graphWrap) return;
    const nodes = sol.nodes || [];
    const obsList = sol.observations || [];

    if (nodes.length === 0) {
      dom.graphWrap.innerHTML = `
        <div class="sg-graph-empty">
          Henüz analiz sonucu yok. Soldan video çekip veya seçip <b>Yapay Zeka ile Otomatik Ölç</b> düğmesine bas; denklem ağı burada otomatik oluşur.
        </div>
      `;
      return;
    }

    const W = 540;
    const H = 300;
    const cx = W / 2;
    const cy = H / 2;
    const rx = nodes.length <= 2 ? 130 : Math.min(185, W * 0.36);
    const ry = nodes.length <= 2 ? 60 : Math.min(104, H * 0.35);

    const pos = new Map();
    nodes.forEach((n, idx) => {
      const angle = -Math.PI / 2 + (2 * Math.PI * idx) / nodes.length;
      pos.set(n.id, {
        x: cx + rx * Math.cos(angle),
        y: cy + ry * Math.sin(angle),
      });
    });

    const pairGroups = new Map();
    obsList.forEach((o) => {
      const key = o.from < o.to ? `${o.from}__${o.to}` : `${o.to}__${o.from}`;
      if (!pairGroups.has(key)) pairGroups.set(key, []);
      pairGroups.get(key).push(o);
    });

    const edgesSvg = [];
    pairGroups.forEach((group) => {
      group.forEach((o, idxInGroup) => {
        const p1 = pos.get(o.from);
        const p2 = pos.get(o.to);
        if (!p1 || !p2) return;

        const mx = (p1.x + p2.x) / 2;
        const my = (p1.y + p2.y) / 2;
        const dx = p2.x - p1.x;
        const dy = p2.y - p1.y;
        const dist = Math.hypot(dx, dy) || 1;
        const nx = -dy / dist;
        const ny = dx / dist;

        const spread = group.length > 1 ? (idxInGroup - (group.length - 1) / 2) * 32 : 0;
        const qx = mx + nx * spread;
        const qy = my + ny * spread;

        const lx = 0.25 * p1.x + 0.5 * qx + 0.25 * p2.x;
        const ly = 0.25 * p1.y + 0.5 * qy + 0.25 * p2.y;

        const strokeColor = o.isOutlier ? '#ff6b6b' : '#5f8a7c';
        const strokeWidth = o.isOutlier ? 2 : (1.3 + (o.confidence || 0.8) * 1.8).toFixed(2);
        const opacity = o.isOutlier ? 0.92 : (0.45 + (o.confidence || 0.8) * 0.5).toFixed(2);
        const dash = o.isOutlier ? 'stroke-dasharray="6 4"' : '';

        edgesSvg.push(`
          <path d="M ${p1.x.toFixed(1)} ${p1.y.toFixed(1)} Q ${qx.toFixed(1)} ${qy.toFixed(1)} ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}"
                fill="none" stroke="${strokeColor}" stroke-width="${strokeWidth}" stroke-opacity="${opacity}" ${dash} />
          <g transform="translate(${lx.toFixed(1)}, ${ly.toFixed(1)})">
            <rect x="-24" y="-10" width="48" height="18" rx="5"
                  fill="#0d1416" fill-opacity="0.92"
                  stroke="${o.isOutlier ? '#ff6b6b' : '#2e4043'}" stroke-width="1" />
            <text text-anchor="middle" y="3" font-size="10.5" font-weight="700"
                  fill="${o.isOutlier ? '#ff8e8e' : '#a3b7b9'}">×${fmtNum(o.ratio, 2)}</text>
          </g>
        `);
      });
    });

    const nodesSvg = nodes.map((n) => {
      const p = pos.get(n.id);
      const isSelected = state.selectedAnchorNodeId === n.id;
      const borderColor = n.isAnchor
        ? '#bcf179'
        : n.resolved
          ? '#6ee7a8'
          : isSelected
            ? '#ffb478'
            : '#3d5559';
      const fillColor = n.isAnchor ? '#1f2f24' : n.resolved ? '#162624' : '#151f22';
      const valText = n.resolved ? fmtLength(n.lengthCm) : '?';
      const valColor = n.resolved ? '#bcf179' : '#ffb478';
      const shortLabel = n.label.length > 16 ? `${n.label.slice(0, 15)}…` : n.label;

      return `
        <g class="sg-svg-node" data-node-id="${escapeHtml(n.id)}" transform="translate(${p.x.toFixed(1)}, ${p.y.toFixed(1)})" style="cursor:pointer">
          <rect x="-56" y="-27" width="112" height="54" rx="11"
                fill="${fillColor}" stroke="${borderColor}" stroke-width="${n.isAnchor || isSelected ? 2.2 : 1.4}" />
          ${
            n.isAnchor
              ? `<g transform="translate(34, -27)">
                   <rect x="-15" y="-8" width="30" height="15" rx="4" fill="#bcf179" />
                   <text text-anchor="middle" y="3" font-size="9" font-weight="800" fill="#101719">REF</text>
                 </g>`
              : ''
          }
          <text text-anchor="middle" y="-6" font-size="11" font-weight="600" fill="#edf4ef">${escapeHtml(shortLabel)}</text>
          <text text-anchor="middle" y="14" font-size="13" font-weight="800" fill="${valColor}">${escapeHtml(valText)}</text>
        </g>
      `;
    });

    dom.graphWrap.innerHTML = `
      <svg class="sg-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Otomatik denklem ağı grafı">
        ${edgesSvg.join('')}
        ${nodesSvg.join('')}
      </svg>
    `;

    dom.graphWrap.querySelectorAll('.sg-svg-node').forEach((el) => {
      el.addEventListener('click', () => {
        const nid = el.getAttribute('data-node-id');
        if (!nid) return;
        state.selectedAnchorNodeId = nid;
        if (dom.anchorNodeSelect) dom.anchorNodeSelect.value = nid;
        if (dom.refDetails) dom.refDetails.open = true;
        renderGraphSvg(state.solution);
      });
    });
  }

  function renderSolvedTable(sol) {
    if (!dom.tableBody) return;
    const nodes = sol.nodes || [];
    if (nodes.length === 0) {
      dom.tableBody.innerHTML = `
        <tr>
          <td colspan="4" class="sg-table-empty">Henüz ölçülen nesne yok.</td>
        </tr>
      `;
      return;
    }

    dom.tableBody.innerHTML = nodes
      .map((n) => {
        const statusBadge = n.isAnchor
          ? '<span class="sg-badge sg-badge-ref">Referans</span>'
          : n.resolved
            ? '<span class="sg-badge sg-badge-ok">Çözüldü</span>'
            : '<span class="sg-badge sg-badge-wait">Referans Bekliyor</span>';
        const lenStr = n.resolved
          ? `<strong>${fmtNum(n.lengthCm, n.lengthCm < 10 ? 2 : 1)} cm</strong> <span class="sg-sub-m">(${fmtNum(n.lengthM, 2)} m)</span>`
          : '<span class="sg-val-warn">?</span>';
        const uncStr =
          n.resolved && n.uncertaintyPct !== null
            ? `±%${fmtNum(n.uncertaintyPct, 1)}`
            : '—';

        return `
          <tr>
            <td>${escapeHtml(n.label)}</td>
            <td>${lenStr}</td>
            <td class="sg-cell-muted">${uncStr}</td>
            <td>${statusBadge}</td>
          </tr>
        `;
      })
      .join('');
  }

  function renderReferenceOverride(sol) {
    if (!dom.anchorNodeSelect) return;
    const nodes = sol.nodes || [];
    const current = state.selectedAnchorNodeId || (nodes[0] ? nodes[0].id : '');
    state.selectedAnchorNodeId = current;

    dom.anchorNodeSelect.innerHTML =
      nodes.length === 0
        ? '<option value="">— Henüz tespit edilen nesne yok —</option>'
        : nodes
            .map(
              (n) =>
                `<option value="${escapeHtml(n.id)}" ${n.id === current ? 'selected' : ''}>${escapeHtml(n.label)}</option>`,
            )
            .join('');

    if (dom.anchorApplyBtn) {
      dom.anchorApplyBtn.disabled = nodes.length === 0;
    }

    if (dom.activeAnchorsList) {
      if (state.anchors.length === 0) {
        dom.activeAnchorsList.innerHTML =
          '<span class="sg-muted-note">Referans atanmadı — AI otomatik referans bulamazsa buradan tek bir nesneye gerçek uzunluk girebilirsin.</span>';
      } else {
        dom.activeAnchorsList.innerHTML = state.anchors
          .map((a) => {
            const node = state.nodes.find((n) => n.id === a.nodeId);
            const name = node ? node.label : a.nodeId;
            return `
              <span class="sg-anchor-chip">
                <b>REF</b> ${escapeHtml(name)} = ${fmtNum(a.cm, 2)} cm
                <button type="button" class="sg-chip-x" data-remove-anchor="${escapeHtml(a.nodeId)}" title="Referansı kaldır">×</button>
              </span>
            `;
          })
          .join('');

        dom.activeAnchorsList.querySelectorAll('[data-remove-anchor]').forEach((btn) => {
          btn.addEventListener('click', () => {
            const rid = btn.getAttribute('data-remove-anchor');
            state.anchors = state.anchors.filter((a) => a.nodeId !== rid);
            recomputeSolution();
          });
        });
      }
    }
  }

  function renderObservationStream(sol) {
    if (!dom.obsList) return;
    const list = sol.observations || [];
    if (dom.obsCount) {
      dom.obsCount.textContent = String(list.length);
    }
    if (list.length === 0) {
      dom.obsList.innerHTML =
        '<div class="sg-stream-empty">AI tarafından çıkarılan kare denklemleri burada listelenir.</div>';
      return;
    }

    const labelById = new Map(state.nodes.map((n) => [n.id, n.label]));

    dom.obsList.innerHTML = list
      .slice()
      .reverse()
      .map((o) => {
        const aName = labelById.get(o.from) || o.from;
        const bName = labelById.get(o.to) || o.to;
        const outlierBadge = o.isOutlier
          ? `<span class="sg-badge sg-badge-err">Aykırı (%${fmtNum(o.errorPct, 1)})</span>`
          : '';
        const metaParts = [];
        if (o.frameId) metaParts.push(o.frameId);
        if (o.pxA && o.pxB) metaParts.push(`${Math.round(o.pxA)}px / ${Math.round(o.pxB)}px`);
        if (o.depthA && o.depthB) metaParts.push(`d=${fmtNum(o.depthA, 1)} / ${fmtNum(o.depthB, 1)}`);
        if (o.note) metaParts.push(o.note);

        return `
          <div class="sg-obs-row ${o.isOutlier ? 'sg-obs-outlier' : ''}">
            <div class="sg-obs-main">
              <div class="sg-obs-title">
                <strong>${escapeHtml(aName)}</strong> / <strong>${escapeHtml(bName)}</strong>
                <code>= ×${fmtNum(o.ratio, 3)}</code>
                ${outlierBadge}
              </div>
              <div class="sg-obs-meta">${escapeHtml(metaParts.join(' · '))}</div>
            </div>
          </div>
        `;
      })
      .join('');
  }

  function applyManualReference(cmVal, labelText) {
    const nodeId = state.selectedAnchorNodeId || (dom.anchorNodeSelect ? dom.anchorNodeSelect.value : '');
    const cm = Number(cmVal);
    if (!nodeId || !Number.isFinite(cm) || cm <= 0) {
      notifyStatus('Referans sabitlemek için bir nesne seçip pozitif cm değeri girin.', 'warn');
      return;
    }
    state.anchors = state.anchors.filter((a) => a.nodeId !== nodeId);
    state.anchors.push({
      nodeId,
      cm,
      label: labelText || 'Kullanıcı Referansı',
    });
    recomputeSolution();
    notifyStatus(`Referans güncellendi (${fmtNum(cm, 2)} cm) — tüm ağ yeniden çözüldü.`, 'ok');
  }

  function exportJson() {
    const payload = {
      mode: 'videofem_scale_graph_auto_v2',
      exportedAt: new Date().toISOString(),
      isDemoPreview: state.isDemoMode,
      device: state.deviceLabel,
      framesProcessed: state.framesProcessed,
      apiUrl,
      nodes: state.nodes,
      observations: state.observations,
      anchors: state.anchors,
      solution: state.solution,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `videofem-olcek-${Date.now()}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // ---- DOM Kurulumu ----

  function buildDom() {
    rootEl = document.createElement('div');
    rootEl.className = 'sg-root';

    const presetButtonsHtml = PRESET_ANCHORS.map(
      (p) =>
        `<button type="button" class="sg-preset-btn" data-preset-cm="${p.cm}" data-preset-label="${escapeHtml(p.label)}">${escapeHtml(p.label)} <span>${escapeHtml(p.hint)}</span></button>`,
    ).join('');

    rootEl.innerHTML = `
      <header class="sg-topbar">
        <div class="sg-topbar-left">
          <h2 class="sg-title">ÖLÇEK SİSTEMİ · OTOMATİK VİDEO ANALİZİ</h2>
          <p class="sg-subtitle">Sadece videoyu çek veya yükle — nesne tespiti, takip, derinlik ve denklem ağı otomatik çalışır.</p>
        </div>
        <div class="sg-topbar-right">
          <span class="sg-worker-pill" data-ref="workerPill" data-status="checking">GPU/AI sunucusu kontrol ediliyor…</span>
          <button type="button" class="sg-btn sg-btn-sm sg-btn-ghost" data-ref="workerToggleBtn" aria-expanded="false">İşçi Adresi</button>
        </div>
      </header>

      <div class="sg-worker-bar" data-ref="workerConfigBar" hidden>
        <label class="sg-worker-label" for="sg-worker-url-input">Özel GPU/AI İşçi Adresi</label>
        <input id="sg-worker-url-input" type="url" class="sg-input sg-worker-input" data-ref="workerUrlInput" placeholder="https://xxxx.trycloudflare.com veya http://127.0.0.1:8000" />
        <button type="button" class="sg-btn sg-btn-sm sg-btn-primary" data-ref="workerSaveBtn">Kaydet &amp; Bağlan</button>
        <button type="button" class="sg-btn sg-btn-sm sg-btn-ghost" data-ref="workerResetBtn">Varsayılan</button>
        <a class="sg-btn sg-btn-sm sg-btn-ghost" href="https://colab.research.google.com/github/Blitz00X/videofem/blob/site-dijital-ikiz/colab/videofem_gpu_worker.ipynb" target="_blank" rel="noopener noreferrer">Colab T4 GPU Başlat ↗</a>
      </div>

      <div class="sg-grid">
        <!-- SOL KOLON: Sadece Video Alma -->
        <section class="sg-col sg-col-left" aria-label="Video Alma ve Otomatik Analiz">
          <div class="sg-card">
            <div class="sg-card-head">
              <h3 class="sg-card-title">1. Video Al <small>Kamera veya Galeri</small></h3>
              <span class="sg-video-meta" data-ref="videoMetaChip" hidden></span>
            </div>

            <div class="sg-viewport">
              <video class="sg-video" data-ref="video" playsinline muted hidden></video>
              <div class="sg-rec-badge" data-ref="recBadge" hidden>
                <span class="sg-rec-dot" aria-hidden="true"></span>
                <span data-ref="recBadgeText">KAYIT 00:00</span>
              </div>
              <div class="sg-viewport-empty" data-ref="viewportEmpty">
                <div class="sg-empty-icon" aria-hidden="true">◉</div>
                <p><strong>Sadece videoyu çek veya yükle.</strong></p>
                <p>Çizim, derinlik ayarı veya manuel denklem yok — yapay zekâ ve GPU tüm nesneleri otomatik ölçer.</p>
              </div>
            </div>

            <div class="sg-action-row">
              <button type="button" class="sg-btn sg-btn-primary" data-ref="camActionBtn">Kamerayı Aç</button>
              <button type="button" class="sg-btn sg-btn-ghost" data-ref="camCloseBtn" hidden>Kamerayı Kapat</button>
              <button type="button" class="sg-btn" data-ref="pickVideoBtn">Galeriden Video Seç</button>
              <input type="file" accept="video/*" class="sg-sr-only" data-ref="fileInput" />
            </div>

            <div class="sg-post-capture" data-ref="postCaptureBar" hidden>
              <button type="button" class="sg-btn sg-btn-accent sg-btn-full" data-ref="analyzeBtn">Yapay Zeka ile Otomatik Ölç</button>
              <div class="sg-secondary-row">
                <button type="button" class="sg-btn sg-btn-sm" data-ref="downloadVideoBtn">Videoyu İndir</button>
                <button type="button" class="sg-btn sg-btn-sm sg-btn-ghost" data-ref="clearVideoBtn">Temizle</button>
              </div>
            </div>

            <div class="sg-notice" data-ref="analysisNotice" hidden role="status"></div>
          </div>

          <div class="sg-card">
            <div class="sg-card-head">
              <h3 class="sg-card-title">2. Otomatik İşleme Hattı <small>5 Aşamalı AI/GPU</small></h3>
            </div>
            <ol class="sg-pipeline" data-ref="pipelineList"></ol>
          </div>

          <div class="sg-demo-footer">
            <button type="button" class="sg-link-btn" data-ref="demoPreviewBtn">Örnek AI Çıktısını Önizle (Demo)</button>
            <div class="sg-demo-switch" data-ref="demoSwitchBar" hidden>
              <button type="button" class="sg-btn sg-btn-sm" data-ref="demoOdaBtn">Oda Örneği</button>
              <button type="button" class="sg-btn sg-btn-sm" data-ref="demoSahaBtn">Saha / Cephe Örneği</button>
            </div>
          </div>
        </section>

        <!-- SAĞ KOLON: Otomatik Çıkan Ölçüler & Denklem Ağı -->
        <section class="sg-col sg-col-right" aria-label="Otomatik Ölçüm Sonuçları">
          <div class="sg-metrics" data-ref="metricsStrip"></div>

          <div class="sg-card">
            <div class="sg-card-head">
              <div class="sg-card-title-row">
                <h3 class="sg-card-title">Canlı Denklem Ağı Grafı</h3>
                <span class="sg-badge sg-badge-demo" data-ref="demoBadge" hidden>ÖRNEK ÇIKTI</span>
              </div>
              <div class="sg-legend">
                <span><i class="sg-dot sg-dot-ok"></i>Çözülen</span>
                <span><i class="sg-dot sg-dot-wait"></i>Bekleyen</span>
                <span><i class="sg-dot sg-dot-err"></i>Aykırı</span>
              </div>
            </div>
            <div class="sg-graph-wrap" data-ref="graphWrap"></div>
          </div>

          <div class="sg-card">
            <div class="sg-card-head">
              <h3 class="sg-card-title">Ölçülen Nesneler</h3>
              <button type="button" class="sg-btn sg-btn-sm sg-btn-ghost" data-ref="exportJsonBtn" disabled>JSON Dışa Aktar</button>
            </div>
            <div class="sg-table-wrap">
              <table class="sg-table">
                <thead>
                  <tr>
                    <th>Nesne</th>
                    <th>Uzunluk (cm / m)</th>
                    <th>Belirsizlik</th>
                    <th>Durum</th>
                  </tr>
                </thead>
                <tbody data-ref="tableBody"></tbody>
              </table>
            </div>

            <details class="sg-ref-details" data-ref="refDetails">
              <summary class="sg-details-summary">İsteğe Bağlı Referans Sabitleme</summary>
              <div class="sg-ref-body">
                <div class="sg-anchor-controls">
                  <select class="sg-select" data-ref="anchorNodeSelect" aria-label="Referans nesnesi"></select>
                  <input type="number" step="0.01" min="0.1" class="sg-input sg-input-num" data-ref="anchorCmInput" placeholder="cm (ör. 90)" />
                  <button type="button" class="sg-btn sg-btn-accent sg-btn-sm" data-ref="anchorApplyBtn">Sabitle</button>
                </div>
                <div class="sg-preset-row">${presetButtonsHtml}</div>
                <div class="sg-active-anchors" data-ref="activeAnchorsList"></div>
              </div>
            </details>
          </div>

          <details class="sg-card sg-stream-details">
            <summary class="sg-details-summary">
              <span>AI Denklem Akışı</span>
              <span class="sg-count-pill" data-ref="obsCount">0</span>
            </summary>
            <div class="sg-obs-list" data-ref="obsList"></div>
          </details>
        </section>
      </div>
    `;

    rootEl.querySelectorAll('[data-ref]').forEach((el) => {
      dom[el.getAttribute('data-ref')] = el;
    });

    // Olay Dinleyicileri
    dom.workerToggleBtn.addEventListener('click', () => {
      state.workerPanelOpen = !state.workerPanelOpen;
      renderWorkerStatus();
      if (state.workerPanelOpen && dom.workerUrlInput) {
        dom.workerUrlInput.focus();
      }
    });

    dom.workerSaveBtn.addEventListener('click', () => {
      state.workerBase = normalizeWorkerBase(dom.workerUrlInput.value);
      saveWorkerUrl(state.workerBase);
      checkWorkerCapabilities();
    });

    dom.workerResetBtn.addEventListener('click', () => {
      state.workerBase = '';
      saveWorkerUrl('');
      if (dom.workerUrlInput) dom.workerUrlInput.value = '';
      checkWorkerCapabilities();
    });

    dom.camActionBtn.addEventListener('click', () => {
      if (!state.cameraActive) {
        openCamera();
      } else if (!state.recording) {
        startRecording();
      } else {
        stopRecording();
      }
    });

    dom.camCloseBtn.addEventListener('click', () => {
      stopCameraStream();
    });

    dom.pickVideoBtn.addEventListener('click', () => {
      if (dom.fileInput) dom.fileInput.click();
    });

    dom.fileInput.addEventListener('change', (ev) => {
      const file = ev.target.files && ev.target.files[0];
      if (file) handleFileSelected(file);
    });

    dom.analyzeBtn.addEventListener('click', () => {
      runAutomaticVideoAnalysis();
    });

    dom.downloadVideoBtn.addEventListener('click', () => {
      downloadCurrentVideo();
    });

    dom.clearVideoBtn.addEventListener('click', () => {
      clearVideo();
    });

    dom.demoPreviewBtn.addEventListener('click', () => {
      loadDemoPreview(state.demoScenarioId || 'oda');
    });

    dom.demoOdaBtn.addEventListener('click', () => {
      loadDemoPreview('oda');
    });

    dom.demoSahaBtn.addEventListener('click', () => {
      loadDemoPreview('saha');
    });

    dom.anchorNodeSelect.addEventListener('change', () => {
      state.selectedAnchorNodeId = dom.anchorNodeSelect.value;
      renderGraphSvg(state.solution);
    });

    dom.anchorApplyBtn.addEventListener('click', () => {
      applyManualReference(dom.anchorCmInput.value, 'Kullanıcı Referansı');
    });

    rootEl.querySelectorAll('[data-preset-cm]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const cm = Number(btn.getAttribute('data-preset-cm'));
        const label = btn.getAttribute('data-preset-label') || 'Standart Referans';
        if (dom.anchorCmInput) dom.anchorCmInput.value = String(cm);
        applyManualReference(cm, label);
      });
    });

    dom.exportJsonBtn.addEventListener('click', exportJson);

    container.appendChild(rootEl);
    renderWorkerStatus();
    renderPipeline();
    updateVideoUI();
    recomputeSolution();
  }

  // ---- Dışa Aktarılan Yaşam Döngüsü Sözleşmesi ----

  function mount() {
    if (destroyed) return;
    if (!rootEl) {
      buildDom();
    }
    rootEl.hidden = false;
    active = true;
    checkWorkerCapabilities();
  }

  function unmount() {
    if (destroyed) return;
    stopCameraStream();
    clearProgressTimers();
    if (dom.video) {
      try {
        dom.video.pause();
      } catch (_) {}
    }
    if (rootEl) {
      rootEl.hidden = true;
    }
    active = false;
  }

  function destroy() {
    if (destroyed) return;
    unmount();
    revokeVideoUrl();
    if (rootEl && rootEl.parentNode) {
      rootEl.parentNode.removeChild(rootEl);
    }
    rootEl = null;
    destroyed = true;
    active = false;
  }

  function isActive() {
    return active && !destroyed;
  }

  function getState() {
    return {
      active: isActive(),
      workerBase: state.workerBase,
      workerStatus: state.workerStatus,
      workerDevice: state.workerDevice,
      hasVideo: Boolean(state.videoBlob),
      videoFilename: state.videoFilename,
      cameraActive: state.cameraActive,
      recording: state.recording,
      analyzing: state.analyzing,
      isDemoMode: state.isDemoMode,
      deviceLabel: state.deviceLabel,
      framesProcessed: state.framesProcessed,
      nodes: state.nodes.map((n) => ({ ...n })),
      observations: state.observations.map((o) => ({ ...o })),
      anchors: state.anchors.map((a) => ({ ...a })),
      solution: state.solution,
    };
  }

  return {
    mount,
    unmount,
    destroy,
    isActive,
    getState,
  };
}
