import {
  PRESET_ANCHORS,
  DEMO_SCENARIOS,
  computeDepthCorrectedRatio,
  solveMeasurementGraph,
} from './graph-solver.js';

const DEFAULT_OBJECT_SUGGESTIONS = [
  '1 TL Bozuk Para',
  'Kredi Kartı',
  'Sandalye Genişliği',
  'Masa Uzunluğu',
  'Kapı Genişliği',
  'Kapı Yüksekliği',
  'Duvar Uzunluğu',
  'Pencere Genişliği',
  'Tuğla / Blok',
  'Kolon Genişliği',
];

function slugifyId(label) {
  const trMap = {
    ç: 'c', Ç: 'c', ğ: 'g', Ğ: 'g', ı: 'i', İ: 'i',
    ö: 'o', Ö: 'o', ş: 's', Ş: 's', ü: 'u', Ü: 'u',
  };
  return String(label || '')
    .trim()
    .replace(/[çÇğĞıİöÖşŞüÜ]/g, (ch) => trMap[ch] || ch)
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '') || `nesne_${Date.now()}`;
}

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

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

/**
 * Mod 2: Ölçek Sistemi (Birikimli Denklem Ağı / Temporal Measurement Graph)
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

  // Uygulama durumu
  const state = {
    scenarioId: 'oda',
    nodes: [],
    observations: [],
    anchors: [],
    solution: null,
    solverSource: 'yerel',
    cameraActive: false,
    cameraFrozen: false,
    cameraStream: null,
    cameraNotice: '',
    demoPlaying: false,
    demoTimer: null,
    demoStepIndex: 0,
    demoCurrentFrame: null,
    // Çizim durumu
    activeLine: 'A',
    drawing: false,
    lineA: null, // { x1, y1, x2, y2, px }
    lineB: null, // { x1, y1, x2, y2, px }
    nameA: 'Masa Uzunluğu',
    nameB: 'Sandalye Genişliği',
    depthA: 2.2,
    depthB: 1.8,
    angleA: 0,
    angleB: 0,
    selectedAnchorNodeId: '',
    customAnchorCm: '',
    frameCounter: 1,
  };

  // DOM referansları
  const dom = {};

  function notifyStatus(message, level = 'info') {
    if (dom.statusBanner) {
      dom.statusBanner.textContent = message;
      dom.statusBanner.dataset.level = level;
    }
    if (typeof onStatusChange === 'function') {
      try {
        onStatusChange({ message, level, state: getState() });
      } catch (_) {
        // dış dinleyici hatası arayüzü durdurmasın
      }
    }
  }

  function ensureNode(labelOrId, explicitLabel) {
    const trimmed = String(labelOrId || '').trim();
    if (!trimmed) return null;
    // Önce id veya etiketle eşleşen var mı bak
    const existing = state.nodes.find(
      (n) => n.id === trimmed || n.label.toLowerCase() === trimmed.toLowerCase(),
    );
    if (existing) return existing;
    const id = slugifyId(trimmed);
    const bySlug = state.nodes.find((n) => n.id === id);
    if (bySlug) return bySlug;
    const created = { id, label: explicitLabel || trimmed };
    state.nodes.push(created);
    return created;
  }

  function recomputeSolution({ syncBackend = false } = {}) {
    state.solution = solveMeasurementGraph({
      nodes: state.nodes,
      observations: state.observations,
      anchors: state.anchors,
    });
    state.solverSource = 'yerel';
    renderRightColumn();
    renderNodeSuggestions();

    if (syncBackend && apiUrl && typeof fetch === 'function' && state.observations.length > 0) {
      tryBackendSync();
    }
  }

  async function tryBackendSync() {
    try {
      const res = await fetch(apiUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          nodes: state.nodes,
          observations: state.observations,
          anchors: state.anchors,
        }),
      });
      if (!res.ok) return;
      const data = await res.json();
      if (data && Array.isArray(data.nodes) && data.summary) {
        state.solverSource = 'sunucu';
        if (dom.solverBadge) {
          dom.solverBadge.textContent = 'Sunucu + Yerel Çözücü';
        }
      }
    } catch (_) {
      // Çevrimdışı veya uç nokta kapalıysa sessizce yerel çözücüde kal
    }
  }

  // ---- Kamera & Canvas İşlemleri ----

  async function startCamera() {
    stopDemo();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      state.cameraNotice =
        'Bu tarayıcıda kamera erişimi desteklenmiyor. Tuval üzerinde doğrudan çizim yapabilir veya demo akışını oynatabilirsiniz.';
      notifyStatus(state.cameraNotice, 'warn');
      updateCameraUI();
      return;
    }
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
      state.cameraFrozen = false;
      state.cameraNotice = '';
      state.demoCurrentFrame = null;
      if (dom.video) {
        dom.video.srcObject = stream;
        await dom.video.play().catch(() => {});
      }
      notifyStatus('Kamera aktif. Kareyi dondurup iki nesne üzerine ölçüm çizgisi çizin.', 'ok');
      updateCameraUI();
      drawOverlayCanvas();
    } catch (err) {
      const msg =
        err && err.name === 'NotAllowedError'
          ? 'Kamera izni verilmedi. Örnek video akışını oynatabilir veya hızlı denklem ekleyebilirsiniz.'
          : 'Kamera açılamadı (cihaz bulunamadı veya meşgul). Demo akışı ve manuel çizim kullanıma hazır.';
      state.cameraNotice = msg;
      state.cameraActive = false;
      notifyStatus(msg, 'warn');
      updateCameraUI();
    }
  }

  function stopCamera() {
    if (state.cameraStream) {
      for (const track of state.cameraStream.getTracks()) {
        try {
          track.stop();
        } catch (_) {}
      }
      state.cameraStream = null;
    }
    if (dom.video) {
      dom.video.srcObject = null;
    }
    state.cameraActive = false;
    state.cameraFrozen = false;
    updateCameraUI();
    drawOverlayCanvas();
  }

  function toggleFreezeFrame() {
    if (!state.cameraActive || !dom.video || !dom.freezeCanvas) return;
    if (state.cameraFrozen) {
      state.cameraFrozen = false;
      notifyStatus('Canlı kamera görünümüne dönüldü.', 'info');
    } else {
      const vw = dom.video.videoWidth || 640;
      const vh = dom.video.videoHeight || 360;
      dom.freezeCanvas.width = vw;
      dom.freezeCanvas.height = vh;
      const fctx = dom.freezeCanvas.getContext('2d');
      fctx.drawImage(dom.video, 0, 0, vw, vh);
      state.cameraFrozen = true;
      notifyStatus('Kare donduruldu. Şimdi Nesne A (yeşil) ve Nesne B (turuncu) çizgilerini çizin.', 'ok');
    }
    updateCameraUI();
    drawOverlayCanvas();
  }

  function updateCameraUI() {
    if (!dom.camToggleBtn) return;
    dom.camToggleBtn.textContent = state.cameraActive ? 'Kamerayı Kapat' : 'Kamerayı Aç';
    dom.camToggleBtn.classList.toggle('sg-btn-active', state.cameraActive);
    if (dom.freezeBtn) {
      dom.freezeBtn.disabled = !state.cameraActive;
      dom.freezeBtn.textContent = state.cameraFrozen ? 'Canlıya Dön' : 'Kare Dondur & Ölç';
      dom.freezeBtn.classList.toggle('sg-btn-active', state.cameraFrozen);
    }
    if (dom.video) {
      dom.video.hidden = !state.cameraActive || state.cameraFrozen;
    }
    if (dom.freezeCanvas) {
      dom.freezeCanvas.hidden = !state.cameraFrozen;
    }
    if (dom.viewportEmpty) {
      dom.viewportEmpty.hidden = state.cameraActive || state.cameraFrozen || Boolean(state.demoCurrentFrame) || Boolean(state.lineA || state.lineB);
    }
  }

  function getCanvasCoords(ev) {
    const rect = dom.overlayCanvas.getBoundingClientRect();
    const scaleX = dom.overlayCanvas.width / (rect.width || 1);
    const scaleY = dom.overlayCanvas.height / (rect.height || 1);
    return {
      x: Math.max(0, Math.min(dom.overlayCanvas.width, (ev.clientX - rect.left) * scaleX)),
      y: Math.max(0, Math.min(dom.overlayCanvas.height, (ev.clientY - rect.top) * scaleY)),
    };
  }

  function linePixelLength(line) {
    if (!line) return 0;
    return Math.hypot(line.x2 - line.x1, line.y2 - line.y1);
  }

  function drawLineWithLabel(ctx, line, color, tag, text) {
    if (!line) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(line.x1, line.y1);
    ctx.lineTo(line.x2, line.y2);
    ctx.stroke();

    // Uç noktalar
    ctx.fillStyle = color;
    for (const [px, py] of [
      [line.x1, line.y1],
      [line.x2, line.y2],
    ]) {
      ctx.beginPath();
      ctx.arc(px, py, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#0d1416';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    // Orta etiket
    const mx = (line.x1 + line.x2) / 2;
    const my = (line.y1 + line.y2) / 2 - 14;
    const label = `${tag}: ${text}`;
    ctx.font = '700 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    const tw = ctx.measureText(label).width;
    const padX = 7;
    const boxW = tw + padX * 2;
    const boxH = 22;
    const bx = Math.max(6, Math.min(ctx.canvas.width - boxW - 6, mx - boxW / 2));
    const by = Math.max(6, Math.min(ctx.canvas.height - boxH - 6, my - boxH / 2));

    ctx.fillStyle = 'rgba(13, 20, 22, 0.88)';
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.roundRect(bx, by, boxW, boxH, 6);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = color;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, bx + padX, by + boxH / 2 + 0.5);
    ctx.restore();
  }

  function drawDemoFrameSchematic(ctx, obs) {
    const w = ctx.canvas.width;
    const h = ctx.canvas.height;
    ctx.save();
    // İnce ızgara arka plan
    ctx.strokeStyle = 'rgba(163, 183, 185, 0.08)';
    ctx.lineWidth = 1;
    for (let x = 40; x < w; x += 40) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    for (let y = 40; y < h; y += 40) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    // Kare bilgi şeridi
    ctx.fillStyle = 'rgba(21, 31, 34, 0.92)';
    ctx.strokeStyle = '#2e4043';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(14, 14, w - 28, 34, 8);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = '#bcf179';
    ctx.font = '700 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(`${obs.frameId || 'Kare'} · Canlı Demo Akışı`, 26, 31);

    ctx.fillStyle = '#a3b7b9';
    ctx.font = '500 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText(`Oran: ×${fmtNum(obs.ratio, 2)}`, w - 26, 31);

    const nodeA = state.nodes.find((n) => n.id === obs.from);
    const nodeB = state.nodes.find((n) => n.id === obs.to);
    const labelA = nodeA ? nodeA.label : obs.from;
    const labelB = nodeB ? nodeB.label : obs.to;

    // İki temsili ölçüm çubuğu (pxA ve pxB oranlı)
    const maxPx = Math.max(obs.pxA || 300, obs.pxB || 200, 1);
    const barMaxW = w * 0.62;
    const lenA = Math.max(48, ((obs.pxA || 300) / maxPx) * barMaxW);
    const lenB = Math.max(36, ((obs.pxB || 200) / maxPx) * barMaxW);

    const lineA = { x1: 60, y1: h * 0.42, x2: 60 + lenA, y2: h * 0.42 };
    const lineB = { x1: 60, y1: h * 0.68, x2: 60 + lenB, y2: h * 0.68 };

    drawLineWithLabel(
      ctx,
      lineA,
      '#bcf179',
      `A (${labelA})`,
      `${Math.round(obs.pxA || 0)} px · d=${fmtNum(obs.depthA || 1, 1)}`,
    );
    drawLineWithLabel(
      ctx,
      lineB,
      '#ffb478',
      `B (${labelB})`,
      `${Math.round(obs.pxB || 0)} px · d=${fmtNum(obs.depthB || 1, 1)}`,
    );

    if (obs.note) {
      ctx.fillStyle = '#a3b7b9';
      ctx.font = '500 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText(obs.note, 20, h - 18);
    }
    ctx.restore();
  }

  function drawOverlayCanvas() {
    if (!dom.overlayCanvas) return;
    const ctx = dom.overlayCanvas.getContext('2d');
    ctx.clearRect(0, 0, dom.overlayCanvas.width, dom.overlayCanvas.height);

    if (state.demoCurrentFrame && !state.cameraActive && !state.lineA && !state.lineB) {
      drawDemoFrameSchematic(ctx, state.demoCurrentFrame);
      return;
    }

    if (state.lineA) {
      drawLineWithLabel(
        ctx,
        state.lineA,
        '#bcf179',
        'A',
        `${Math.round(state.lineA.px)} px`,
      );
    }
    if (state.lineB) {
      drawLineWithLabel(
        ctx,
        state.lineB,
        '#ffb478',
        'B',
        `${Math.round(state.lineB.px)} px`,
      );
    }
    updateLiveFormula();
  }

  function updateLiveFormula() {
    if (!dom.formulaReadout) return;
    const pxA = state.lineA ? state.lineA.px : 0;
    const pxB = state.lineB ? state.lineB.px : 0;
    if (pxA >= 4 && pxB >= 4) {
      try {
        const res = computeDepthCorrectedRatio({
          pxA,
          depthA: state.depthA,
          pxB,
          depthB: state.depthB,
          angleADeg: state.angleA,
          angleBDeg: state.angleB,
        });
        const hasAngle = Math.abs(state.angleA) > 0.1 || Math.abs(state.angleB) > 0.1;
        dom.formulaReadout.innerHTML = `
          <div class="sg-formula-eq">
            <span>L<sub>A</sub> / L<sub>B</sub> = (${Math.round(pxA)} · ${fmtNum(state.depthA, 1)}${hasAngle ? ` · cos ${state.angleB}°` : ''}) / (${Math.round(pxB)} · ${fmtNum(state.depthB, 1)}${hasAngle ? ` · cos ${state.angleA}°` : ''})</span>
            <strong class="sg-formula-val">= ×${fmtNum(res.ratio, 3)}</strong>
          </div>
        `;
        if (dom.addDrawnEqBtn) dom.addDrawnEqBtn.disabled = false;
      } catch (e) {
        dom.formulaReadout.textContent = e.message;
        if (dom.addDrawnEqBtn) dom.addDrawnEqBtn.disabled = true;
      }
    } else {
      dom.formulaReadout.innerHTML = `
        <div class="sg-formula-eq sg-formula-muted">
          <span>L<sub>A</sub> / L<sub>B</sub> = (p<sub>A</sub> · d<sub>A</sub>) / (p<sub>B</sub> · d<sub>B</sub>)</span>
          <span>Tuval üzerinde iki çizgi çizin</span>
        </div>
      `;
      if (dom.addDrawnEqBtn) dom.addDrawnEqBtn.disabled = true;
    }
  }

  // ---- Demo Akışı ----

  function stopDemo() {
    if (state.demoTimer) {
      clearTimeout(state.demoTimer);
      state.demoTimer = null;
    }
    state.demoPlaying = false;
    if (dom.demoPlayBtn) {
      dom.demoPlayBtn.textContent = 'Adım Adım Oynat';
      dom.demoPlayBtn.classList.remove('sg-btn-active');
    }
  }

  function resetAll({ keepScenario = true } = {}) {
    stopDemo();
    state.nodes = [];
    state.observations = [];
    state.anchors = [];
    state.lineA = null;
    state.lineB = null;
    state.demoCurrentFrame = null;
    state.selectedAnchorNodeId = '';
    state.customAnchorCm = '';
    state.frameCounter = 1;
    if (!keepScenario) {
      state.scenarioId = 'oda';
    }
    recomputeSolution();
    updateCameraUI();
    drawOverlayCanvas();
    notifyStatus('Denklem ağı sıfırlandı. Yeni ölçüm çizebilir veya demo akışını başlatabilirsiniz.', 'info');
  }

  function startDemoPlayback() {
    if (state.demoPlaying) {
      stopDemo();
      notifyStatus('Demo akışı duraklatıldı.', 'info');
      return;
    }

    stopCamera();
    const scenario = DEMO_SCENARIOS[state.scenarioId] || DEMO_SCENARIOS.oda;
    state.nodes = scenario.nodes.map((n) => ({ ...n }));
    state.observations = [];
    state.anchors = [];
    state.lineA = null;
    state.lineB = null;
    state.demoStepIndex = 0;
    state.demoPlaying = true;
    state.selectedAnchorNodeId = scenario.defaultAnchor.nodeId;
    state.customAnchorCm = String(scenario.defaultAnchor.cm);

    if (dom.demoPlayBtn) {
      dom.demoPlayBtn.textContent = 'Akışı Durdur';
      dom.demoPlayBtn.classList.add('sg-btn-active');
    }

    recomputeSolution();
    updateCameraUI();
    notifyStatus(`"${scenario.title}" akışı başladı — kareler birikiyor (henüz referans yok)...`, 'info');

    const stepNext = () => {
      if (!state.demoPlaying || destroyed) return;

      if (state.demoStepIndex < scenario.observations.length) {
        const obs = { ...scenario.observations[state.demoStepIndex] };
        state.observations.push(obs);
        state.demoCurrentFrame = obs;
        state.demoStepIndex += 1;

        recomputeSolution();
        updateCameraUI();
        drawOverlayCanvas();

        const isLastObs = state.demoStepIndex === scenario.observations.length;
        notifyStatus(
          isLastObs
            ? `${obs.frameId} eklendi (${state.observations.length} denklem). Referans nesnesi algılanıyor...`
            : `${obs.frameId} yakalandı (${state.demoStepIndex}/${scenario.observations.length}) — oranlar birikiyor...`,
          'info',
        );

        state.demoTimer = setTimeout(stepNext, 700);
      } else {
        // Son adımda referans nesnesini otomatik uygula ve zincirleme çöz!
        const def = scenario.defaultAnchor;
        state.anchors = [{ nodeId: def.nodeId, cm: def.cm, label: def.label }];
        state.selectedAnchorNodeId = def.nodeId;
        state.customAnchorCm = String(def.cm);
        stopDemo();
        recomputeSolution({ syncBackend: true });
        notifyStatus(
          `Referans algılandı: ${def.label} (${fmtNum(def.cm, 2)} cm) → Tüm ${state.nodes.length} nesne zincirleme çözüldü!`,
          'ok',
        );
      }
    };

    state.demoTimer = setTimeout(stepNext, 450);
  }

  // ---- Sağ Kolon Render (Graf, Referans, Tablo, Akış) ----

  function renderRightColumn() {
    const sol = state.solution || solveMeasurementGraph({ nodes: [], observations: [], anchors: [] });
    renderMetrics(sol.summary);
    renderGraphSvg(sol);
    renderAnchorPanel(sol);
    renderSolvedTable(sol);
    renderObservationStream(sol);
  }

  function renderMetrics(s) {
    if (!dom.metricsStrip) return;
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
    `;
  }

  function renderGraphSvg(sol) {
    if (!dom.graphWrap) return;
    const nodes = sol.nodes || [];
    const obsList = sol.observations || [];

    if (nodes.length === 0) {
      dom.graphWrap.innerHTML = `
        <div class="sg-graph-empty">
          Henüz denklem ağı boş. Soldan <b>Adım Adım Oynat</b> ile örnek akışı başlatın veya iki nesne çizip denklem ekleyin.
        </div>
      `;
      return;
    }

    const W = 540;
    const H = 310;
    const cx = W / 2;
    const cy = H / 2;
    const rx = nodes.length <= 2 ? 130 : Math.min(185, W * 0.36);
    const ry = nodes.length <= 2 ? 60 : Math.min(108, H * 0.35);

    const pos = new Map();
    nodes.forEach((n, idx) => {
      const angle = -Math.PI / 2 + (2 * Math.PI * idx) / nodes.length;
      pos.set(n.id, {
        x: cx + rx * Math.cos(angle),
        y: cy + ry * Math.sin(angle),
      });
    });

    // Aynı düğüm çifti arasındaki çoklu kenarları grupla (üst üste binmesin)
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

        const spread = group.length > 1 ? (idxInGroup - (group.length - 1) / 2) * 34 : 0;
        const qx = mx + nx * spread;
        const qy = my + ny * spread;

        // Eğri orta noktası (t=0.5)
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
      <svg class="sg-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Birikimli denklem ağı grafı">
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
        renderGraphSvg(state.solution);
      });
    });
  }

  function renderAnchorPanel(sol) {
    if (!dom.anchorNodeSelect) return;
    const nodes = sol.nodes || [];
    const current = state.selectedAnchorNodeId || (nodes[0] ? nodes[0].id : '');
    state.selectedAnchorNodeId = current;

    dom.anchorNodeSelect.innerHTML =
      nodes.length === 0
        ? '<option value="">— Önce nesne ekleyin —</option>'
        : nodes
            .map(
              (n) =>
                `<option value="${escapeHtml(n.id)}" ${n.id === current ? 'selected' : ''}>${escapeHtml(n.label)}</option>`,
            )
            .join('');

    if (dom.activeAnchorsList) {
      if (state.anchors.length === 0) {
        dom.activeAnchorsList.innerHTML =
          '<span class="sg-muted-note">Henüz referans tanımlı değil — tüm nesneler <b>?</b> (göreli oran) durumunda.</span>';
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
            const nid = btn.getAttribute('data-remove-anchor');
            state.anchors = state.anchors.filter((a) => a.nodeId !== nid);
            recomputeSolution();
            notifyStatus('Referans kaldırıldı. Ağ güncellendi.', 'info');
          });
        });
      }
    }
  }

  function renderSolvedTable(sol) {
    if (!dom.solvedTbody) return;
    const nodes = sol.nodes || [];
    if (nodes.length === 0) {
      dom.solvedTbody.innerHTML =
        '<tr><td colspan="5" class="sg-table-empty">Henüz ölçülen nesne yok.</td></tr>';
      return;
    }

    dom.solvedTbody.innerHTML = nodes
      .map((n) => {
        const statusBadge = n.isAnchor
          ? '<span class="sg-badge sg-badge-ref">Referans</span>'
          : n.resolved
            ? '<span class="sg-badge sg-badge-ok">Çözüldü</span>'
            : '<span class="sg-badge sg-badge-wait">Bekliyor</span>';
        const lengthText = n.resolved
          ? `<strong>${fmtNum(n.lengthCm, 1)} cm</strong> <small class="sg-sub-m">(${fmtNum(n.lengthM, 2)} m)</small>`
          : '<span class="sg-val-warn">?</span>';
        const uncText =
          n.uncertaintyPct !== null && n.uncertaintyPct !== undefined
            ? `±%${fmtNum(n.uncertaintyPct, 1)}`
            : '—';

        return `
          <tr>
            <td><strong>${escapeHtml(n.label)}</strong></td>
            <td>${statusBadge}</td>
            <td>${lengthText}</td>
            <td>${uncText}</td>
            <td class="sg-cell-muted">${escapeHtml(n.source)}</td>
          </tr>
        `;
      })
      .join('');
  }

  function renderObservationStream(sol) {
    if (!dom.obsList) return;
    const obsList = sol.observations || [];
    if (obsList.length === 0) {
      dom.obsList.innerHTML =
        '<div class="sg-stream-empty">Henüz kaydedilmiş kare denklemi yok.</div>';
      return;
    }

    const labelById = new Map(state.nodes.map((n) => [n.id, n.label]));

    // En yeni üstte görünsün
    const ordered = [...obsList].reverse();
    dom.obsList.innerHTML = ordered
      .map((o) => {
        const nameA = labelById.get(o.from) || o.from;
        const nameB = labelById.get(o.to) || o.to;
        const errStr = `%${fmtNum(o.errorPct, 1)}`;
        return `
          <div class="sg-obs-row ${o.isOutlier ? 'sg-obs-outlier' : ''}">
            <div class="sg-obs-main">
              <div class="sg-obs-title">
                <span class="sg-obs-frame">${escapeHtml(o.frameId || 'Kare')}</span>
                <strong>${escapeHtml(nameA)}</strong> = <code>${fmtNum(o.ratio, 2)}</code> × <strong>${escapeHtml(nameB)}</strong>
                ${o.isOutlier ? '<span class="sg-badge sg-badge-err">AYKIRI</span>' : ''}
              </div>
              <div class="sg-obs-meta">
                <span>Hata: <b>${errStr}</b></span>
                <span>Güven: ${Math.round((o.confidence || 1) * 100)}%</span>
                ${o.note ? `<span class="sg-obs-note">${escapeHtml(o.note)}</span>` : ''}
              </div>
            </div>
            <button type="button" class="sg-obs-del" data-del-obs="${escapeHtml(o.id)}" title="Denklemi sil">Sil</button>
          </div>
        `;
      })
      .join('');

    dom.obsList.querySelectorAll('[data-del-obs]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const oid = btn.getAttribute('data-del-obs');
        state.observations = state.observations.filter((o) => o.id !== oid);
        recomputeSolution();
        notifyStatus('Denklem ağdan silindi ve çözüm güncellendi.', 'info');
      });
    });
  }

  function renderNodeSuggestions() {
    if (!dom.nodeDatalist) return;
    const names = new Set(DEFAULT_OBJECT_SUGGESTIONS);
    for (const n of state.nodes) names.add(n.label);
    dom.nodeDatalist.innerHTML = Array.from(names)
      .map((name) => `<option value="${escapeHtml(name)}"></option>`)
      .join('');
  }

  // ---- JSON Dışa Aktar ----

  function exportJson() {
    const payload = {
      exportedAt: new Date().toISOString(),
      mode: 'scale-graph',
      scenarioId: state.scenarioId,
      solverSource: state.solverSource,
      nodes: state.nodes,
      observations: state.observations,
      anchors: state.anchors,
      solution: state.solution,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    const day = new Date().toISOString().slice(0, 10);
    a.href = url;
    a.download = `videofem-olcek-agi-${day}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    notifyStatus('Denklem ağı ve çözülen ölçüler JSON olarak indirildi.', 'ok');
  }

  // ---- DOM Kurulumu ----

  function buildDom() {
    rootEl = document.createElement('div');
    rootEl.className = 'sg-root';
    rootEl.innerHTML = `
      <datalist id="sg-object-suggestions"></datalist>

      <div class="sg-topbar">
        <div class="sg-topbar-left">
          <div class="sg-title-wrap">
            <h2 class="sg-title">Ölçek Sistemi · Birikimli Denklem Ağı</h2>
            <span class="sg-solver-badge" data-ref="solverBadge">Yerel IRLS Huber Çözücü</span>
          </div>
          <div class="sg-status-banner" data-ref="statusBanner" data-level="info">
            Kamerayı açın veya örnek video akışını oynatarak denklem ağının zincirleme çözümünü izleyin.
          </div>
        </div>
        <div class="sg-topbar-actions">
          <button type="button" class="sg-btn sg-btn-ghost" data-ref="exportBtn">JSON Dışa Aktar</button>
          <button type="button" class="sg-btn sg-btn-ghost" data-ref="resetBtn">Sıfırla</button>
        </div>
      </div>

      <div class="sg-grid">
        <!-- SOL KOLON: Kamera, Kare Yakalama, Çizim ve Demo Akışı -->
        <section class="sg-col sg-col-left" aria-label="Kamera ve Kare Ölçümü">
          <div class="sg-card">
            <div class="sg-toolbar">
              <div class="sg-toolbar-group">
                <button type="button" class="sg-btn sg-btn-primary" data-ref="camToggleBtn">Kamerayı Aç</button>
                <button type="button" class="sg-btn" data-ref="freezeBtn" disabled>Kare Dondur &amp; Ölç</button>
              </div>
              <div class="sg-toolbar-group sg-demo-controls">
                <label class="sg-sr-only" for="sg-demo-select">Örnek Video Akışı</label>
                <select id="sg-demo-select" class="sg-select" data-ref="demoSelect" title="Örnek Video Akışı (Demo)">
                  <option value="oda">Oda Taraması (Bozuk Para → Duvar)</option>
                  <option value="saha">Saha / Cephe (Kredi Kartı → Kolon)</option>
                </select>
                <button type="button" class="sg-btn sg-btn-accent" data-ref="demoPlayBtn">Adım Adım Oynat</button>
              </div>
            </div>

            <div class="sg-viewport" data-ref="viewport">
              <video class="sg-video" data-ref="video" playsinline muted hidden></video>
              <canvas class="sg-freeze-canvas" data-ref="freezeCanvas" hidden></canvas>
              <canvas class="sg-overlay-canvas" data-ref="overlayCanvas" width="640" height="360"></canvas>
              <div class="sg-viewport-empty" data-ref="viewportEmpty">
                <p><strong>Çizim Alanı Hazır</strong></p>
                <p>Kamerayı açıp kare dondurabilir, <b>Adım Adım Oynat</b> ile demo akışını izleyebilir veya doğrudan bu alan üzerinde iki çizgi sürükleyebilirsiniz.</p>
              </div>
            </div>

            <div class="sg-draw-bar">
              <div class="sg-line-pills" role="group" aria-label="Aktif ölçüm çizgisi">
                <button type="button" class="sg-pill sg-pill-a sg-pill-active" data-ref="pillA">Nesne A (Yeşil)</button>
                <button type="button" class="sg-pill sg-pill-b" data-ref="pillB">Nesne B (Turuncu)</button>
              </div>
              <button type="button" class="sg-btn sg-btn-sm sg-btn-ghost" data-ref="clearLinesBtn">Çizgileri Temizle</button>
            </div>

            <div class="sg-pair-inputs">
              <div class="sg-obj-box sg-obj-a">
                <label class="sg-label">Nesne A (Yeşil)</label>
                <input type="text" class="sg-input" data-ref="nameAInput" list="sg-object-suggestions" value="Masa Uzunluğu" placeholder="Örn: masa" />
                <div class="sg-slider-row">
                  <span>Derinlik d<sub>A</sub></span>
                  <input type="range" min="0.5" max="10" step="0.1" value="2.2" data-ref="depthASlider" />
                  <strong data-ref="depthAVal">2,2</strong>
                </div>
                <div class="sg-slider-row">
                  <span>Açı θ<sub>A</sub></span>
                  <input type="range" min="-60" max="60" step="1" value="0" data-ref="angleASlider" />
                  <strong data-ref="angleAVal">0°</strong>
                </div>
              </div>

              <div class="sg-obj-box sg-obj-b">
                <label class="sg-label">Nesne B (Turuncu)</label>
                <input type="text" class="sg-input" data-ref="nameBInput" list="sg-object-suggestions" value="Sandalye Genişliği" placeholder="Örn: sandalye" />
                <div class="sg-slider-row">
                  <span>Derinlik d<sub>B</sub></span>
                  <input type="range" min="0.5" max="10" step="0.1" value="1.8" data-ref="depthBSlider" />
                  <strong data-ref="depthBVal">1,8</strong>
                </div>
                <div class="sg-slider-row">
                  <span>Açı θ<sub>B</sub></span>
                  <input type="range" min="-60" max="60" step="1" value="0" data-ref="angleBSlider" />
                  <strong data-ref="angleBVal">0°</strong>
                </div>
              </div>
            </div>

            <div class="sg-formula-box" data-ref="formulaReadout"></div>

            <div class="sg-draw-footer">
              <button type="button" class="sg-btn sg-btn-accent sg-btn-full" data-ref="addDrawnEqBtn" disabled>
                Denklem Ekle
              </button>
            </div>
          </div>

          <!-- Hızlı Manuel Denklem Formu -->
          <div class="sg-card">
            <h3 class="sg-card-title">Hızlı Denklem Ekle <small>(A = k × B)</small></h3>
            <form class="sg-manual-form" data-ref="manualForm">
              <div class="sg-manual-row">
                <input type="text" class="sg-input" data-ref="manualA" list="sg-object-suggestions" placeholder="Nesne A (ör. masa)" required />
                <span class="sg-eq-sym">=</span>
                <input type="number" class="sg-input sg-input-num" data-ref="manualRatio" step="0.01" min="0.01" placeholder="oran (2.6)" required />
                <span class="sg-eq-sym">×</span>
                <input type="text" class="sg-input" data-ref="manualB" list="sg-object-suggestions" placeholder="Nesne B (ör. sandalye)" required />
              </div>
              <div class="sg-manual-row sg-manual-row-2">
                <input type="text" class="sg-input" data-ref="manualNote" placeholder="İsteğe bağlı kare notu (ör. yan açı teyidi)" />
                <button type="submit" class="sg-btn sg-btn-primary">Hızlı Ekle</button>
              </div>
            </form>
          </div>
        </section>

        <!-- SAĞ KOLON: Birikimli Denklem Ağı, Referans ve Çözülen Ölçüler -->
        <section class="sg-col sg-col-right" aria-label="Birikimli Denklem Ağı ve Çözücü">
          <div class="sg-metrics" data-ref="metricsStrip"></div>

          <div class="sg-card">
            <div class="sg-card-head">
              <h3 class="sg-card-title">Canlı Denklem Ağı Grafı</h3>
              <span class="sg-legend">
                <span class="sg-dot sg-dot-ok"></span>Çözüldü
                <span class="sg-dot sg-dot-wait"></span>Belirsiz (?)
                <span class="sg-dot sg-dot-err"></span>Aykırı
              </span>
            </div>
            <div class="sg-graph-wrap" data-ref="graphWrap"></div>
          </div>

          <div class="sg-card">
            <div class="sg-card-head">
              <h3 class="sg-card-title">Tek Referans ile Zincirleme Çöz</h3>
              <button type="button" class="sg-btn sg-btn-sm sg-btn-ghost" data-ref="clearAnchorsBtn">Referansları Temizle</button>
            </div>
            <div class="sg-anchor-controls">
              <select class="sg-select" data-ref="anchorNodeSelect" aria-label="Referans nesnesi seç"></select>
              <input type="number" class="sg-input sg-input-num" data-ref="anchorCmInput" step="0.001" min="0.1" placeholder="Gerçek boyut (cm)" />
              <button type="button" class="sg-btn sg-btn-accent" data-ref="applyAnchorBtn">Referansı Uygula ve Ağı Çöz</button>
            </div>
            <div class="sg-preset-row" data-ref="presetRow">
              ${PRESET_ANCHORS.map(
                (p) =>
                  `<button type="button" class="sg-preset-btn" data-preset-cm="${p.cm}" data-preset-label="${escapeHtml(p.label)}">${escapeHtml(p.label)} <span>${escapeHtml(p.hint)}</span></button>`,
              ).join('')}
            </div>
            <div class="sg-active-anchors" data-ref="activeAnchorsList"></div>
          </div>

          <div class="sg-card">
            <h3 class="sg-card-title">Çözülen Ölçüler</h3>
            <div class="sg-table-wrap">
              <table class="sg-table">
                <thead>
                  <tr>
                    <th>Nesne</th>
                    <th>Durum</th>
                    <th>Hesaplanan Uzunluk</th>
                    <th>Belirsizlik</th>
                    <th>Kaynak</th>
                  </tr>
                </thead>
                <tbody data-ref="solvedTbody"></tbody>
              </table>
            </div>
          </div>

          <div class="sg-card">
            <h3 class="sg-card-title">Biriken Denklem Akışı</h3>
            <div class="sg-obs-list" data-ref="obsList"></div>
          </div>
        </section>
      </div>
    `;

    // Referansları topla
    rootEl.querySelectorAll('[data-ref]').forEach((el) => {
      dom[el.getAttribute('data-ref')] = el;
    });
    dom.nodeDatalist = rootEl.querySelector('#sg-object-suggestions');

    bindEvents();
    renderNodeSuggestions();
    updateLiveFormula();
    recomputeSolution();
    updateCameraUI();
    container.appendChild(rootEl);
  }

  function bindEvents() {
    dom.camToggleBtn.addEventListener('click', () => {
      if (state.cameraActive) stopCamera();
      else startCamera();
    });

    dom.freezeBtn.addEventListener('click', toggleFreezeFrame);

    dom.demoSelect.addEventListener('change', () => {
      state.scenarioId = dom.demoSelect.value;
      if (state.demoPlaying) {
        stopDemo();
        startDemoPlayback();
      }
    });

    dom.demoPlayBtn.addEventListener('click', startDemoPlayback);
    dom.resetBtn.addEventListener('click', () => resetAll());
    dom.exportBtn.addEventListener('click', exportJson);

    // Çizgi seçici
    const setActiveLine = (which) => {
      state.activeLine = which;
      dom.pillA.classList.toggle('sg-pill-active', which === 'A');
      dom.pillB.classList.toggle('sg-pill-active', which === 'B');
    };
    dom.pillA.addEventListener('click', () => setActiveLine('A'));
    dom.pillB.addEventListener('click', () => setActiveLine('B'));

    dom.clearLinesBtn.addEventListener('click', () => {
      state.lineA = null;
      state.lineB = null;
      setActiveLine('A');
      drawOverlayCanvas();
      updateCameraUI();
    });

    // Pointer ile çizim
    dom.overlayCanvas.addEventListener('pointerdown', (ev) => {
      ev.preventDefault();
      stopDemo();
      state.demoCurrentFrame = null;
      dom.overlayCanvas.setPointerCapture?.(ev.pointerId);
      const pt = getCanvasCoords(ev);
      state.drawing = true;
      const line = { x1: pt.x, y1: pt.y, x2: pt.x, y2: pt.y, px: 0 };
      if (state.activeLine === 'A') state.lineA = line;
      else state.lineB = line;
      updateCameraUI();
      drawOverlayCanvas();
    });

    dom.overlayCanvas.addEventListener('pointermove', (ev) => {
      if (!state.drawing) return;
      const pt = getCanvasCoords(ev);
      const line = state.activeLine === 'A' ? state.lineA : state.lineB;
      if (!line) return;
      line.x2 = pt.x;
      line.y2 = pt.y;
      line.px = linePixelLength(line);
      drawOverlayCanvas();
    });

    const finishDraw = () => {
      if (!state.drawing) return;
      state.drawing = false;
      const line = state.activeLine === 'A' ? state.lineA : state.lineB;
      if (line && line.px < 6) {
        if (state.activeLine === 'A') state.lineA = null;
        else state.lineB = null;
      } else if (state.activeLine === 'A' && !state.lineB) {
        setActiveLine('B');
      }
      drawOverlayCanvas();
    };
    dom.overlayCanvas.addEventListener('pointerup', finishDraw);
    dom.overlayCanvas.addEventListener('pointercancel', finishDraw);

    // Derinlik ve açı sürgüleri
    dom.nameAInput.addEventListener('input', () => {
      state.nameA = dom.nameAInput.value;
    });
    dom.nameBInput.addEventListener('input', () => {
      state.nameB = dom.nameBInput.value;
    });

    dom.depthASlider.addEventListener('input', () => {
      state.depthA = Number(dom.depthASlider.value);
      dom.depthAVal.textContent = fmtNum(state.depthA, 1);
      updateLiveFormula();
    });
    dom.depthBSlider.addEventListener('input', () => {
      state.depthB = Number(dom.depthBSlider.value);
      dom.depthBVal.textContent = fmtNum(state.depthB, 1);
      updateLiveFormula();
    });
    dom.angleASlider.addEventListener('input', () => {
      state.angleA = Number(dom.angleASlider.value);
      dom.angleAVal.textContent = `${state.angleA}°`;
      updateLiveFormula();
    });
    dom.angleBSlider.addEventListener('input', () => {
      state.angleB = Number(dom.angleBSlider.value);
      dom.angleBVal.textContent = `${state.angleB}°`;
      updateLiveFormula();
    });

    // Çizilen iki nesneden denklem ekle
    dom.addDrawnEqBtn.addEventListener('click', () => {
      if (!state.lineA || !state.lineB) return;
      const labelA = (dom.nameAInput.value || '').trim();
      const labelB = (dom.nameBInput.value || '').trim();
      if (!labelA || !labelB) {
        notifyStatus('Lütfen her iki nesne için de ad girin.', 'warn');
        return;
      }
      const nodeA = ensureNode(labelA);
      const nodeB = ensureNode(labelB);
      if (nodeA.id === nodeB.id) {
        notifyStatus('Nesne A ve Nesne B farklı olmalıdır.', 'warn');
        return;
      }
      const res = computeDepthCorrectedRatio({
        pxA: state.lineA.px,
        depthA: state.depthA,
        pxB: state.lineB.px,
        depthB: state.depthB,
        angleADeg: state.angleA,
        angleBDeg: state.angleB,
      });
      const frameLabel = `Kare #${String(state.frameCounter++).padStart(2, '0')}`;
      state.observations.push({
        id: `obs_${Date.now()}_${state.observations.length}`,
        frameId: frameLabel,
        from: nodeA.id,
        to: nodeB.id,
        pxA: Math.round(state.lineA.px),
        pxB: Math.round(state.lineB.px),
        depthA: state.depthA,
        depthB: state.depthB,
        angleADeg: state.angleA,
        angleBDeg: state.angleB,
        ratio: res.ratio,
        confidence: 0.9,
        note: `Tuval çizimi (dA=${fmtNum(state.depthA, 1)}, dB=${fmtNum(state.depthB, 1)})`,
      });
      state.lineA = null;
      state.lineB = null;
      setActiveLine('A');
      drawOverlayCanvas();
      recomputeSolution({ syncBackend: true });
      notifyStatus(`${frameLabel} eklendi: ${nodeA.label} = ${fmtNum(res.ratio, 2)} × ${nodeB.label}`, 'ok');
    });

    // Hızlı manuel denklem formu
    dom.manualForm.addEventListener('submit', (ev) => {
      ev.preventDefault();
      const labelA = (dom.manualA.value || '').trim();
      const labelB = (dom.manualB.value || '').trim();
      const ratio = Number(dom.manualRatio.value);
      const note = (dom.manualNote.value || '').trim();

      if (!labelA || !labelB || !Number.isFinite(ratio) || ratio <= 0) {
        notifyStatus('Geçerli iki nesne adı ve pozitif bir oran girin.', 'warn');
        return;
      }
      const nodeA = ensureNode(labelA);
      const nodeB = ensureNode(labelB);
      if (nodeA.id === nodeB.id) {
        notifyStatus('Nesne A ve Nesne B farklı olmalıdır.', 'warn');
        return;
      }

      const frameLabel = `Kare #${String(state.frameCounter++).padStart(2, '0')}`;
      state.observations.push({
        id: `obs_${Date.now()}_${state.observations.length}`,
        frameId: frameLabel,
        from: nodeA.id,
        to: nodeB.id,
        ratio,
        confidence: 0.9,
        note: note || 'Hızlı denklem girişi',
      });
      dom.manualRatio.value = '';
      dom.manualNote.value = '';
      recomputeSolution({ syncBackend: true });
      notifyStatus(`${frameLabel} eklendi: ${nodeA.label} = ${fmtNum(ratio, 2)} × ${nodeB.label}`, 'ok');
    });

    // Referans uygulama & hazır referanslar
    dom.anchorNodeSelect.addEventListener('change', () => {
      state.selectedAnchorNodeId = dom.anchorNodeSelect.value;
      renderGraphSvg(state.solution);
    });

    dom.presetRow.querySelectorAll('[data-preset-cm]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const cm = btn.getAttribute('data-preset-cm');
        dom.anchorCmInput.value = cm;
        dom.anchorCmInput.dataset.presetLabel = btn.getAttribute('data-preset-label') || 'Referans';
      });
    });

    dom.applyAnchorBtn.addEventListener('click', () => {
      const nodeId = dom.anchorNodeSelect.value;
      const cm = Number(dom.anchorCmInput.value);
      if (!nodeId) {
        notifyStatus('Önce ağda bir referans nesnesi seçin.', 'warn');
        return;
      }
      if (!Number.isFinite(cm) || cm <= 0) {
        notifyStatus('Lütfen pozitif bir gerçek uzunluk (cm) girin veya hazır bir referans seçin.', 'warn');
        return;
      }
      const label = dom.anchorCmInput.dataset.presetLabel || 'Özel Referans';
      const idx = state.anchors.findIndex((a) => a.nodeId === nodeId);
      const entry = { nodeId, cm, label };
      if (idx >= 0) state.anchors[idx] = entry;
      else state.anchors.push(entry);
      delete dom.anchorCmInput.dataset.presetLabel;

      recomputeSolution({ syncBackend: true });
      const node = state.nodes.find((n) => n.id === nodeId);
      notifyStatus(
        `Referans uygulandı: ${node ? node.label : nodeId} = ${fmtNum(cm, 2)} cm → Ağ zincirleme çözüldü.`,
        'ok',
      );
    });

    dom.clearAnchorsBtn.addEventListener('click', () => {
      state.anchors = [];
      recomputeSolution();
      notifyStatus('Tüm referanslar temizlendi. Nesneler yeniden göreli (?) durumuna döndü.', 'info');
    });
  }

  // ---- Dışa Aktarılan Yaşam Döngüsü API'si ----

  function mount() {
    if (destroyed) {
      throw new Error('destroy() çağrıldıktan sonra mount() kullanılamaz.');
    }
    if (!rootEl) {
      buildDom();
    }
    rootEl.hidden = false;
    active = true;
    recomputeSolution();
    drawOverlayCanvas();
    return api;
  }

  function unmount() {
    stopDemo();
    stopCamera();
    if (rootEl) {
      rootEl.hidden = true;
    }
    active = false;
    return api;
  }

  function destroy() {
    stopDemo();
    stopCamera();
    if (rootEl && rootEl.parentNode) {
      rootEl.parentNode.removeChild(rootEl);
    }
    rootEl = null;
    active = false;
    destroyed = true;
  }

  function isActive() {
    return active;
  }

  function getState() {
    return {
      active,
      scenarioId: state.scenarioId,
      solverSource: state.solverSource,
      cameraActive: state.cameraActive,
      cameraFrozen: state.cameraFrozen,
      demoPlaying: state.demoPlaying,
      nodes: state.nodes.map((n) => ({ ...n })),
      observations: state.observations.map((o) => ({ ...o })),
      anchors: state.anchors.map((a) => ({ ...a })),
      solution: state.solution,
    };
  }

  const api = {
    mount,
    unmount,
    destroy,
    isActive,
    getState,
  };

  return api;
}
