/**
 * recon-result-ui.js — "3B Bina · Sonuç" bileşeni (recon/PLAN2.md · C3).
 *
 *     import { mountReconResult } from './recon-result-ui.js';
 *     const view = mountReconResult(document.querySelector('#slot'), { apiBase: '' });
 *     // iş kimliği verilmezse localStorage'daki son işe döner
 *
 * Sunucu sözleşmesi (PLAN2 · HTTP):
 *   GET /api/recon/jobs/<id>              → yükleme durumu + `progress` + (bittiyse) `result`
 *   GET /api/recon/jobs/<id>/files/<ad>   → building.ply · preview_top.png · preview_3d.png · result.json
 * `progress` = iş klasöründeki `progress.json`, `result` = `result.json` (C2).
 *
 * 3B görüntüleyici three.js'i tembel yükler (`three` çıplak adı `site/index.html`
 * içindeki importmap ile `./vendor/three.module.js`'e bağlanır). Böylece bu modül
 * Node testlerinde DOM ve WebGL olmadan da import edilebilir.
 *
 * Dosyanın üst yarısı saf fonksiyonlardır; `tests/test_recon_result.cjs` onları sınar.
 */

/* -------------------------------------------------------------------------- */
/* sabitler                                                                   */
/* -------------------------------------------------------------------------- */

export const LAST_JOB_KEY = 'videofem.recon.lastjob';

/** İşçinin `progress.json` içindeki aşama sırası (PLAN2 · progress.json). */
export const STAGE_ORDER = Object.freeze([
  'masks',
  'sfm',
  'dense',
  'facades',
  'estimate',
  'export',
]);

export const STAGE_LABELS = Object.freeze({
  masks: 'Maskeler',
  sfm: 'Kamera pozları',
  dense: 'Yoğun bulut',
  facades: 'Cepheler',
  estimate: 'Ölçek ve hata',
  export: 'Dışa aktarım',
});

export const STAGE_MESSAGES = Object.freeze({
  masks: 'Gökyüzü ve hareketli nesneler maskeleniyor',
  sfm: 'Kamera pozları çıkarılıyor',
  dense: 'Yoğun nokta bulutu üretiliyor',
  facades: 'Cepheler uyduruluyor',
  estimate: 'Ölçek ve tahmini hata hesaplanıyor',
  export: 'Bina modeli ve önizlemeler hazırlanıyor',
});

export const DIMENSION_LABELS = Object.freeze({
  uzun: 'Uzun kenar',
  kisa: 'Kısa kenar',
  yukseklik: 'Yükseklik',
});

export const SCALE_SOURCE_LABELS = Object.freeze({
  known: 'Girilen ölçü',
  known_facade: 'Girilen cephe ölçüsü',
  webxr: 'WebXR yolu (Umeyama)',
  osm: 'OSM ayak izi',
  camera_height: 'Kamera yüksekliği önseli',
});

export const JOB_ID_RE = /^[0-9a-f]{8,64}$/;

/** Kullanıcıya gösterilen durum metinleri (hepsi Türkçe, uydurma yok). */
export const MESSAGES = Object.freeze({
  missing:
    'Bu iş bulunamadı. Sunucu yeniden başlatıldıysa kaybolmuş olabilir; videoyu yeniden yükleyin.',
  uploading: 'Kareler yükleniyor…',
  queued: 'Sırada bekliyor…',
  running: 'Sunucu işliyor…',
  done: 'Bitti.',
  failed: 'İş tamamlanamadı.',
  finishedWithoutResult:
    'Aşamalar bitti ama sonuç dosyası henüz yok. Birkaç saniye sonra yeniden denenecek.',
});

const PHASE_LIST = Object.freeze(['missing', 'uploading', 'queued', 'running', 'done', 'failed']);

/* -------------------------------------------------------------------------- */
/* biçimlendirme (saf)                                                        */
/* -------------------------------------------------------------------------- */

/**
 * `null`/`undefined`/`''` "ölçülmedi" demektir; `Number(null) === 0` tuzağına
 * düşmemek için tek geçiş noktası.
 */
function toFinite(value) {
  if (value === null || value === undefined || value === '' || typeof value === 'boolean') {
    return null;
  }
  const v = Number(value);
  return Number.isFinite(v) ? v : null;
}

/**
 * Türkçe ondalık ayraçlı sabit basamaklı sayı. ICU'ya bağlı değildir.
 * `trNumber(3.56)` → `'3,56'` · `trNumber(NaN)` → `'—'`
 */
export function trNumber(value, digits = 2) {
  const v = toFinite(value);
  if (v === null) return '—';
  const places = Math.max(0, Math.min(6, Math.trunc(toFinite(digits) ?? 0)));
  const fixed = Object.is(v, -0) ? (0).toFixed(places) : v.toFixed(places);
  return fixed.replace('.', ',');
}

/** `'3,56 m'`; sayı yoksa `'—'`. */
export function formatMeters(value, digits = 2) {
  const v = toFinite(value);
  if (v === null) return '—';
  return `${trNumber(v, digits)} m`;
}

/** Hata/σ oranı: `35` → `'%35'`, `17.2` → `'%17,2'`. İşaret taşımaz. */
export function formatPercent(value, digits = 0) {
  const v = toFinite(value);
  if (v === null) return '—';
  return `%${trNumber(Math.abs(v), digits)}`;
}

export function dimensionLabel(key) {
  const k = String(key ?? '');
  return DIMENSION_LABELS[k] || (k ? k.replace(/_/g, ' ') : 'boyut');
}

/**
 * PLAN2'nin istediği tek satır: `'Uzun kenar 3,56 m ± %35 (en az)'`.
 * Ölçek yoksa (`hasScale: false`) metre yerine birim yazılır.
 */
export function describeDimension(key, dim, options = {}) {
  const { hasScale = true, digits = 2 } = options;
  const label = dimensionLabel(key);
  const m = toFinite(dim?.m);
  if (m === null) return `${label}: ölçülmedi`;
  const value = hasScale ? formatMeters(m, digits) : `${trNumber(m, 3)} birim (ölçek yok)`;
  const x95 = toFinite(dim?.x95_pct);
  const spread = x95 === null ? '' : ` ± ${formatPercent(x95, 0)}`;
  const lower = dim?.lower_bound === true ? ' (en az)' : '';
  return `${label} ${value}${spread}${lower}`;
}

/**
 * Sonuçtaki boyutları tablo satırlarına çevirir. Sıra: uzun, kısa, yükseklik,
 * ardından şemada olmayan ek boyutlar (alfabetik).
 */
export function dimensionRows(result) {
  const dims = result?.dims;
  if (!dims || typeof dims !== 'object') return [];
  const hasScale = toFinite(result?.scale?.m_per_unit) !== null;
  const keys = Object.keys(dims).filter((k) => dims[k] && typeof dims[k] === 'object');
  const first = ['uzun', 'kisa', 'yukseklik'].filter((k) => keys.includes(k));
  const rest = keys.filter((k) => !first.includes(k)).sort();
  return [...first, ...rest].map((key) => {
    const dim = dims[key] ?? {};
    const x95 = toFinite(dim.x95_pct);
    const sigmaG = toFinite(dim.sigma_g_pct);
    return {
      key,
      label: dimensionLabel(key),
      text: describeDimension(key, dim, { hasScale }),
      valueText: hasScale ? formatMeters(dim.m, 2) : `${trNumber(dim.m, 3)} birim`,
      uncertaintyText: x95 === null ? 'ölçülmedi' : `± ${formatPercent(x95, 0)}`,
      lowerBound: dim.lower_bound === true,
      method: typeof dim.method === 'string' ? dim.method : '',
      sigmaG,
      x95,
      hasScale,
    };
  });
}

/** Genel sayı: `'Tahmini hata ±%35 (95%)'`. Uydurma yok: veri yoksa `'ölçülmedi'`. */
export function describeOverallError(result) {
  const hasScale = toFinite(result?.scale?.m_per_unit) !== null;
  const x95 = toFinite(result?.error_x95_pct);
  if (!hasScale) {
    return {
      text: 'Ölçek yok — mutlak hata hesaplanmadı',
      short: 'ölçek yok',
      hasScale: false,
      x95: null,
    };
  }
  if (x95 === null) {
    return { text: 'Tahmini hata ölçülmedi', short: 'ölçülmedi', hasScale: true, x95: null };
  }
  return {
    text: `Tahmini hata ±${formatPercent(x95, 0)} (95%)`,
    short: `±${formatPercent(x95, 0)}`,
    hasScale: true,
    x95,
  };
}

/** `calibrated: false` bilgisini arayüzün yazacağı cümleye çevirir. */
export function calibrationNote(result) {
  if (result?.calibrated === true) {
    return 'Hata oranı gerçek ölçülü binalarla kalibre edildi.';
  }
  return 'Kalibre edilmedi: bu oran gerçek ölçülü binalarla sınanmadı, mühendislik önsellerine dayanır.';
}

export function formatRegistered(registered, total) {
  const r = toFinite(registered);
  const t = toFinite(total);
  if (r === null || t === null || t <= 0) return '—';
  return `${trNumber(r, 0)} / ${trNumber(t, 0)} kare (%${trNumber((r / t) * 100, 0)})`;
}

export function formatReprojPx(px) {
  const v = toFinite(px);
  return v !== null && v > 0 ? `${trNumber(v, 2)} px` : 'ölçülmedi';
}

/** `scale.sources` listesini tablo satırlarına çevirir (kullanılanlar önce). */
export function scaleSourceRows(result) {
  const sources = result?.scale?.sources;
  if (!Array.isArray(sources)) return [];
  const rows = sources
    .filter((source) => source && typeof source === 'object')
    .map((source) => {
      const name = typeof source.name === 'string' ? source.name : '';
      return {
        name,
        label: SCALE_SOURCE_LABELS[name] || (name ? name.replace(/_/g, ' ') : 'kaynak'),
        mPerUnit: toFinite(source.m_per_unit),
        sigmaPct: toFinite(source.sigma_pct),
        used: source.used !== false,
        note: typeof source.note === 'string' ? source.note : '',
      };
    });
  return [...rows.filter((r) => r.used), ...rows.filter((r) => !r.used)];
}

/** Ölçek cümlesi + tutarlılık (Q testi) bilgisi. */
export function scaleSummary(result) {
  const scale = result?.scale ?? {};
  const m = toFinite(scale.m_per_unit);
  const sigma = toFinite(scale.sigma_pct);
  const pieces = [];
  if (m !== null) {
    pieces.push(`1 model birimi = ${trNumber(m, 3)} m`);
  } else {
    pieces.push('ölçek yok');
  }
  if (sigma !== null) pieces.push(`belirsizlik ±${formatPercent(sigma, 1)}`);
  const q = toFinite(scale.Q);
  return {
    text: pieces.join(' · '),
    hasScale: m !== null,
    mPerUnit: m,
    sigmaPct: sigma,
    consistent: scale.consistent === true,
    q,
    consistencyText:
      scale.consistent === false
        ? 'Ölçek kaynakları uyuşmuyor: en güvenilir tek kaynak kullanıldı.'
        : scale.consistent === true
          ? 'Ölçek kaynakları uyuşuyor.'
          : 'Ölçek tutarlılığı ölçülmedi.',
  };
}

export function warningList(result) {
  const warnings = result?.warnings;
  if (!Array.isArray(warnings)) return [];
  return warnings
    .filter((item) => typeof item === 'string' && item.trim())
    .map((item) => item.trim());
}

/* -------------------------------------------------------------------------- */
/* aşama çubuğu + durum makinesi (saf)                                        */
/* -------------------------------------------------------------------------- */

/**
 * `progress.json` → çubuk modeli.
 * `{state, stage, stage_index, stage_total, message}` beklenir; eksik alanlar
 * aşama sırasından türetilir.
 */
export function stageInfo(progress) {
  const declaredTotal = toFinite(progress?.stage_total);
  const total = declaredTotal !== null && declaredTotal > 0 ? Math.trunc(declaredTotal) : STAGE_ORDER.length;
  const stage = typeof progress?.stage === 'string' ? progress.stage : null;
  let index = toFinite(progress?.stage_index) ?? 0;
  if (index < 1) {
    const found = stage ? STAGE_ORDER.indexOf(stage) : -1;
    index = found >= 0 ? found + 1 : 0;
  }
  index = Math.max(0, Math.min(total, Math.trunc(index)));
  const state = typeof progress?.state === 'string' ? progress.state : 'running';
  const fraction =
    state === 'done' ? 1 : total > 0 ? Math.max(0, index - 1) / total : 0;
  const label = stage ? STAGE_LABELS[stage] ?? stage : 'Hazırlanıyor';
  const message =
    (typeof progress?.message === 'string' && progress.message.trim()) ||
    (stage ? STAGE_MESSAGES[stage] : '') ||
    MESSAGES.running;
  return {
    stage,
    state,
    index,
    total,
    fraction,
    percent: Math.round(fraction * 100),
    label,
    message,
    counterText: index > 0 ? `Aşama ${index}/${total} · ${label}` : `Aşama —/${total}`,
  };
}

/** Durumdaki `progress` nesnesi (birkaç olası sarmalayıcıya toleranslı). */
export function extractProgress(status) {
  if (!status || typeof status !== 'object') return null;
  for (const key of ['progress', 'job_progress', 'worker']) {
    const value = status[key];
    if (value && typeof value === 'object' && !Array.isArray(value)) return value;
  }
  return null;
}

/** Durumdaki `result.json` nesnesi (birkaç olası sarmalayıcıya toleranslı). */
export function extractResult(status) {
  if (!status || typeof status !== 'object') return null;
  const candidates = [status.result, status.result_json, status.resultData];
  for (const value of candidates) {
    if (value && typeof value === 'object' && !Array.isArray(value)) return value;
  }
  return null;
}

/**
 * Sunucu durumundan arayüz durumu. Tek doğruluk kaynağı; DOM'a dokunmaz.
 * @returns {{phase: string, message: string, progress: object|null,
 *            result: object|null, error: string|null, stage: object|null}}
 */
export function resolveJobState(status) {
  const progress = extractProgress(status);
  const stage = progress ? stageInfo(progress) : null;
  const base = { progress, result: null, error: null, stage };

  if (!status || typeof status !== 'object') {
    return { ...base, phase: 'missing', message: MESSAGES.missing };
  }

  if (progress && progress.state === 'failed') {
    const detail = typeof progress.error === 'string' && progress.error.trim()
      ? progress.error.trim()
      : MESSAGES.failed;
    return { ...base, phase: 'failed', message: detail, error: detail };
  }

  const result = extractResult(status);
  if (result) {
    if (result.ok === false) {
      const detail =
        (typeof result.error === 'string' && result.error.trim()) ||
        (typeof result.message === 'string' && result.message.trim()) ||
        warningList(result)[0] ||
        MESSAGES.failed;
      return { ...base, result, phase: 'failed', message: detail, error: detail };
    }
    return { ...base, result, phase: 'done', message: MESSAGES.done };
  }

  if (status.finalized === false) {
    const count = toFinite(status.frame_count);
    const detail = count !== null && count > 0
      ? `Kareler yükleniyor… (${trNumber(count, 0)} kare sunucuda)`
      : MESSAGES.uploading;
    return { ...base, phase: 'uploading', message: detail };
  }

  if (progress && progress.state === 'queued') {
    return { ...base, phase: 'queued', message: progress.message || MESSAGES.queued };
  }

  if (progress && progress.state === 'done') {
    return { ...base, phase: 'running', message: MESSAGES.finishedWithoutResult };
  }

  if (progress) {
    return { ...base, phase: 'running', message: stage?.message || MESSAGES.running };
  }

  if (status.finalized === true) {
    return { ...base, phase: 'queued', message: 'Sırada: sunucu işi alacak.' };
  }

  return { ...base, phase: 'uploading', message: MESSAGES.uploading };
}

export function isPollingPhase(phase) {
  return phase === 'uploading' || phase === 'queued' || phase === 'running';
}

/* -------------------------------------------------------------------------- */
/* dosya adresleri + localStorage (saf)                                       */
/* -------------------------------------------------------------------------- */

export function fileUrl(apiBase, jobId, name) {
  const base = String(apiBase ?? '').replace(/\/+$/, '');
  return `${base}/api/recon/jobs/${encodeURIComponent(String(jobId ?? ''))}/files/${encodeURIComponent(
    String(name ?? '')
  )}`;
}

/** `result.files` sözleşmesi (PLAN2) → görüntüleyicinin kullanacağı adlar. */
export function resultFiles(result) {
  const files = result?.files && typeof result.files === 'object' ? result.files : {};
  const pick = (value, fallback) => (typeof value === 'string' && value.trim() ? value.trim() : fallback);
  return {
    buildingPly: pick(files.building_ply, 'building.ply'),
    previewTop: pick(files.preview_top, 'preview_top.png'),
    preview3d: pick(files.preview_3d, 'preview_3d.png'),
    resultJson: pick(files.result_json, 'result.json'),
  };
}

export function isValidJobId(jobId) {
  return JOB_ID_RE.test(String(jobId ?? ''));
}

export function rememberJob(storage, jobId) {
  if (!storage || !isValidJobId(jobId)) return false;
  try {
    storage.setItem(LAST_JOB_KEY, String(jobId));
    return true;
  } catch (error) {
    return false;
  }
}

export function recallJob(storage) {
  if (!storage) return null;
  try {
    const value = storage.getItem(LAST_JOB_KEY);
    return isValidJobId(value) ? String(value) : null;
  } catch (error) {
    return null;
  }
}

export function forgetJob(storage) {
  if (!storage) return;
  try {
    storage.removeItem(LAST_JOB_KEY);
  } catch (error) {
    /* gizli sekme / kota: yok sayılır */
  }
}

/** `GET /api/recon/jobs/<id>` — ağ hatasını fırlatmaz, `{error}` döndürür. */
export async function fetchJobStatus({ apiBase = '', jobId, fetchImpl } = {}) {
  const doFetch = fetchImpl ?? (typeof fetch === 'function' ? fetch : null);
  if (!doFetch) return { ok: false, httpStatus: 0, status: null, error: 'fetch yok' };
  if (!isValidJobId(jobId)) {
    return { ok: false, httpStatus: 0, status: null, error: 'geçersiz iş kimliği' };
  }
  const base = String(apiBase ?? '').replace(/\/+$/, '');
  const url = `${base}/api/recon/jobs/${encodeURIComponent(String(jobId))}`;
  try {
    const response = await doFetch(url, { headers: { Accept: 'application/json' } });
    let body = null;
    try {
      body = await response.json();
    } catch (error) {
      body = null;
    }
    if (!response.ok) {
      return {
        ok: false,
        httpStatus: response.status,
        status: body,
        error: (body && (body.message || body.error)) || `HTTP ${response.status}`,
      };
    }
    return { ok: true, httpStatus: response.status, status: body, error: null };
  } catch (error) {
    return { ok: false, httpStatus: 0, status: null, error: error?.message ?? String(error) };
  }
}

/* -------------------------------------------------------------------------- */
/* stil + küçük DOM yardımcıları                                              */
/* -------------------------------------------------------------------------- */

const CSS_FLAG = 'data-vfrecon-result-css';

function styleHref(file, importMetaUrl) {
  try {
    return new URL(file, importMetaUrl).href;
  } catch (error) {
    return `./${file}`;
  }
}

function ensureStyles(doc) {
  if (!doc || typeof doc.querySelector !== 'function') return;
  if (doc.querySelector(`link[${CSS_FLAG}]`)) return;
  const link = doc.createElement('link');
  link.rel = 'stylesheet';
  link.href = styleHref('recon-result-ui.css', import.meta.url);
  link.setAttribute(CSS_FLAG, '');
  doc.head?.appendChild(link);
}

function el(doc, tag, className, text) {
  const node = doc.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

const TEMPLATE = `
  <header class="vfrecon-r-head">
    <h2 class="vfrecon-r-title">3B Bina · Sonuç</h2>
    <p class="vfrecon-r-sub" data-role="job">iş —</p>
  </header>
  <div class="vfrecon-r-progress" data-role="progress-block">
    <div class="vfrecon-r-steps" data-role="steps" role="progressbar"
         aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"
         aria-label="İşleme aşamaları"><span></span><span></span><span></span><span></span><span></span><span></span></div>
    <p class="vfrecon-r-stage" data-role="stage" aria-live="polite">Hazır.</p>
    <p class="vfrecon-r-stage-note" data-role="note"></p>
  </div>
  <p class="vfrecon-r-alert" data-role="alert" hidden></p>
  <section class="vfrecon-r-result" data-role="result" hidden>
    <div class="vfrecon-r-hero">
      <p class="vfrecon-r-hero-value" data-role="x95">—</p>
      <p class="vfrecon-r-hero-note" data-role="x95-note"></p>
      <p class="vfrecon-r-hero-cal" data-role="calibrated"></p>
    </div>
    <dl class="vfrecon-r-facts" data-role="facts"></dl>
    <div class="vfrecon-r-viewer-wrap">
      <div class="vfrecon-r-viewer" data-role="viewer">
        <p class="vfrecon-r-overlay" data-role="viewer-note">3B model hazırlanıyor…</p>
      </div>
      <p class="vfrecon-r-hint">sürükle: döndür · iki parmak / tekerlek: yakınlaş</p>
    </div>
    <table class="vfrecon-r-dims">
      <caption>Boyutlar</caption>
      <thead><tr><th scope="col">Kenar</th><th scope="col">Ölçü</th><th scope="col">Belirsizlik</th></tr></thead>
      <tbody data-role="dims-body"></tbody>
    </table>
    <section class="vfrecon-r-block" data-role="sources-wrap" hidden>
      <h3>Ölçek kaynakları</h3>
      <ul class="vfrecon-r-sources" data-role="sources"></ul>
    </section>
    <section class="vfrecon-r-block vfrecon-r-warnblock" data-role="warnings-wrap" hidden>
      <h3 data-role="warnings-title">Uyarılar</h3>
      <ul class="vfrecon-r-warnings" data-role="warnings"></ul>
    </section>
    <div class="vfrecon-r-previews">
      <figure class="vfrecon-r-figure" data-role="preview-top-wrap" hidden>
        <img data-role="preview-top" alt="Üstten görünüm: ölçü çizgileri ve belirsizlik etiketleri" loading="lazy">
        <figcaption>Üstten</figcaption>
      </figure>
      <figure class="vfrecon-r-figure" data-role="preview-3d-wrap" hidden>
        <img data-role="preview-3d" alt="3B önizleme" loading="lazy">
        <figcaption>3B önizleme</figcaption>
      </figure>
    </div>
    <div class="vfrecon-r-actions">
      <a class="vfrecon-r-btn vfrecon-r-btn-primary" data-role="download" download>Nokta bulutunu indir (.ply)</a>
      <button class="vfrecon-r-btn vfrecon-r-btn-ghost" type="button" data-role="again">Başka video</button>
    </div>
  </section>
`;

/**
 * Kadraj kutusu: her eksende %2–%98 aralığı (en fazla 20 000 nokta örneklenir).
 * Nokta bulutunun tamamı çizilir; yalnız kamera/grid ölçüsü kırpılır.
 */
function percentileBox(THREE, geometry, lowPct = 0.02, highPct = 0.98) {
  const position = geometry?.getAttribute?.('position');
  const count = position?.count ?? 0;
  if (!count) return null;
  const stride = Math.max(1, Math.floor(count / 20000));
  const axes = [[], [], []];
  for (let i = 0; i < count; i += stride) {
    axes[0].push(position.getX(i));
    axes[1].push(position.getY(i));
    axes[2].push(position.getZ(i));
  }
  const span = (values) => {
    if (!values.length) return [0, 0];
    values.sort((a, b) => a - b);
    const lo = values[Math.floor((values.length - 1) * lowPct)];
    const hi = values[Math.floor((values.length - 1) * highPct)];
    return [lo, hi];
  };
  const [x0, x1] = span(axes[0]);
  const [y0, y1] = span(axes[1]);
  const [z0, z1] = span(axes[2]);
  return new THREE.Box3(new THREE.Vector3(x0, y0, z0), new THREE.Vector3(x1, y1, z1));
}

/* -------------------------------------------------------------------------- */
/* bileşen                                                                    */
/* -------------------------------------------------------------------------- */

/**
 * @param {HTMLElement} container
 * @param {{apiBase?: string, jobId?: string|null, intervalMs?: number,
 *          fetchImpl?: typeof fetch, storage?: Storage|null, autoStart?: boolean,
 *          onResult?: (result: object) => void, onError?: (message: string) => void,
 *          onReset?: () => void}} options
 * @returns {{element: HTMLElement, get state(): object, refresh: () => Promise<object>,
 *           start: () => void, stop: () => void, unmount: () => void}}
 */
export function mountReconResult(container, options = {}) {
  if (!container || typeof container.appendChild !== 'function') {
    throw new Error('mountReconResult needs a container element');
  }
  const doc = container.ownerDocument ?? (typeof document !== 'undefined' ? document : null);
  ensureStyles(doc);

  const root = doc.createElement('section');
  root.className = 'vfrecon-r';
  root.setAttribute('data-phase', 'idle');
  root.innerHTML = TEMPLATE;
  container.appendChild(root);

  const view = doc.defaultView ?? (typeof window !== 'undefined' ? window : null);
  const storage = options.storage ?? view?.localStorage ?? null;
  const $ = (role) => root.querySelector(`[data-role="${role}"]`);
  const stepsEl = $('steps');
  const stepEls = [...stepsEl.querySelectorAll('span')];

  const state = {
    jobId: options.jobId ?? recallJob(storage),
    phase: 'idle',
    status: null,
    progress: null,
    result: null,
    stage: null,
    error: null,
    polling: false,
    timer: null,
    viewer: null,
  };

  const setText = (role, text) => {
    const node = $(role);
    if (node) node.textContent = text === undefined || text === null ? '' : String(text);
  };
  const show = (role, visible) => {
    const node = $(role);
    if (node) node.hidden = !visible;
  };

  function renderJobId() {
    setText('job', state.jobId ? `iş ${state.jobId}` : 'iş yok');
  }

  function renderProgress(resolved) {
    const stage = resolved.stage ?? stageInfo(null);
    const percent = resolved.phase === 'done' ? 100 : stage.percent;
    stepsEl.setAttribute('aria-valuenow', String(percent));
    const current = resolved.phase === 'done' ? state.progress ? STAGE_ORDER.length : 0 : stage.index;
    stepEls.forEach((step, i) => {
      const position = i + 1;
      let status = 'pending';
      if (resolved.phase === 'done') status = 'done';
      else if (position < current) status = 'done';
      else if (position === current) {
        status = resolved.phase === 'failed' ? 'failed' : 'current';
      }
      step.setAttribute('data-state', status);
    });
    setText('stage', stage.counterText);
    setText('note', resolved.phase === 'done' ? MESSAGES.done : resolved.message);
  }

  function renderFacts(result) {
    const facts = $('facts');
    facts.replaceChildren();
    const scale = scaleSummary(result);
    const rows = [
      ['Kayıtlı kare', formatRegistered(result?.registered, result?.total)],
      ['İzdüşüm hatası', formatReprojPx(result?.reproj_px)],
      ['Ölçek', scale.text],
      ['Ölçek tutarlılığı', scale.consistencyText],
    ];
    for (const [label, value] of rows) {
      const wrap = el(doc, 'div');
      wrap.append(el(doc, 'dt', null, label), el(doc, 'dd', null, value));
      facts.append(wrap);
    }
  }

  function renderDims(result) {
    const body = $('dims-body');
    body.replaceChildren();
    const rows = dimensionRows(result);
    if (!rows.length) {
      const tr = el(doc, 'tr');
      const td = el(doc, 'td', null, 'Boyut ölçülmedi.');
      td.colSpan = 3;
      tr.append(td);
      body.append(tr);
      return;
    }
    for (const row of rows) {
      const tr = el(doc, 'tr');
      tr.setAttribute('data-dim', row.key);
      if (row.lowerBound) tr.setAttribute('data-lower-bound', 'true');
      tr.title = row.text;
      const th = el(doc, 'th', null, row.label);
      th.scope = 'row';
      const valueCell = el(doc, 'td', 'vfrecon-r-dim-value', row.valueText);
      if (row.lowerBound) valueCell.append(el(doc, 'small', 'vfrecon-r-badge', 'en az'));
      tr.append(th, valueCell, el(doc, 'td', 'vfrecon-r-dim-sigma', row.uncertaintyText));
      body.append(tr);
    }
  }

  function renderSources(result) {
    const list = $('sources');
    list.replaceChildren();
    const rows = scaleSourceRows(result);
    show('sources-wrap', rows.length > 0);
    for (const row of rows) {
      const li = el(doc, 'li');
      li.setAttribute('data-used', row.used ? 'true' : 'false');
      const head = el(doc, 'span', 'vfrecon-r-source-name', row.label);
      const bits = [];
      if (row.mPerUnit !== null) bits.push(`${trNumber(row.mPerUnit, 3)} m`);
      if (row.sigmaPct !== null) bits.push(`±${formatPercent(row.sigmaPct, 1)}`);
      if (!row.used) bits.push('kullanılmadı');
      const meta = el(doc, 'span', 'vfrecon-r-source-meta', bits.join(' · '));
      li.append(head, meta);
      if (row.note) li.append(el(doc, 'span', 'vfrecon-r-source-note', row.note));
      list.append(li);
    }
  }

  function renderWarnings(result) {
    const list = $('warnings');
    list.replaceChildren();
    const warnings = warningList(result);
    show('warnings-wrap', warnings.length > 0);
    setText('warnings-title', warnings.length === 1 ? 'Uyarı' : `Uyarılar (${warnings.length})`);
    for (const warning of warnings) list.append(el(doc, 'li', null, warning));
  }

  function renderPreviews(result) {
    const files = resultFiles(result);
    const pairs = [
      ['preview-top', 'preview-top-wrap', files.previewTop],
      ['preview-3d', 'preview-3d-wrap', files.preview3d],
    ];
    for (const [imgRole, wrapRole, name] of pairs) {
      const wrap = $(wrapRole);
      const img = $(imgRole);
      if (!wrap || !img) continue;
      if (!name) {
        wrap.hidden = true;
        continue;
      }
      wrap.hidden = false;
      img.onerror = () => {
        wrap.hidden = true;
      };
      img.src = fileUrl(options.apiBase ?? '', state.jobId, name);
    }
  }

  function renderDownload(result) {
    const link = $('download');
    const files = resultFiles(result);
    if (!link) return;
    link.href = fileUrl(options.apiBase ?? '', state.jobId, files.buildingPly);
    link.setAttribute('download', files.buildingPly);
    link.textContent = `Nokta bulutunu indir (${files.buildingPly})`;
  }

  function renderResult(result) {
    show('result', true);
    const overall = describeOverallError(result);
    setText('x95', overall.short);
    setText('x95-note', overall.text);
    setText('calibrated', calibrationNote(result));
    root.setAttribute('data-calibrated', result?.calibrated === true ? 'true' : 'false');
    renderFacts(result);
    renderDims(result);
    renderSources(result);
    renderWarnings(result);
    renderPreviews(result);
    renderDownload(result);
    void showViewer(result);
  }

  function showAlert(message) {
    const node = $('alert');
    if (!node) return;
    node.hidden = !message;
    node.textContent = message || '';
  }

  function applyStatus(status, httpStatus = 0) {
    const resolved = resolveJobState(httpStatus === 404 ? null : status);
    state.status = status;
    state.phase = resolved.phase;
    state.progress = resolved.progress;
    state.stage = resolved.stage;
    state.error = resolved.error;
    root.setAttribute('data-phase', resolved.phase);
    renderProgress(resolved);

    if (resolved.phase === 'done') {
      state.result = resolved.result;
      showAlert('');
      renderResult(resolved.result);
      stop();
      options.onResult?.(resolved.result);
      return resolved;
    }

    state.result = null;
    show('result', false);
    if (resolved.phase === 'failed' || resolved.phase === 'missing') {
      showAlert(resolved.message);
      stop();
      options.onError?.(resolved.message);
    } else {
      showAlert('');
    }
    return resolved;
  }

  async function refresh() {
    if (state.polling) return null;
    if (!state.jobId) return applyStatus(null);
    state.polling = true;
    try {
      const reply = await fetchJobStatus({
        apiBase: options.apiBase ?? '',
        jobId: state.jobId,
        fetchImpl: options.fetchImpl,
      });
      if (!reply.ok && reply.httpStatus !== 404) {
        showAlert(`Sunucuya ulaşılamadı: ${reply.error ?? 'bilinmeyen hata'}`);
        return null;
      }
      return applyStatus(reply.status, reply.httpStatus);
    } finally {
      state.polling = false;
    }
  }

  function start() {
    stop();
    renderJobId();
    if (!state.jobId) {
      // Henüz iş yok: "iş bulunamadı" hatası değil, nötr bekleme durumu.
      root.setAttribute('data-phase', 'idle');
      show('result', false);
      showAlert('');
      setText('stage', 'Hazır.');
      setText('note', 'Önce bir video yükleyin.');
      stepEls.forEach((step) => step.setAttribute('data-state', 'pending'));
      return;
    }
    void refresh();
    const interval = Math.max(500, Number(options.intervalMs) || 3000);
    state.timer = view?.setInterval
      ? view.setInterval(() => {
          if (isPollingPhase(state.phase)) void refresh();
          else if (state.phase === 'idle') void refresh();
        }, interval)
      : null;
  }

  function stop() {
    if (state.timer !== null && view?.clearInterval) view.clearInterval(state.timer);
    state.timer = null;
  }

  /* ---- three.js görüntüleyici (tembel yüklenir) ---- */

  async function showViewer(result) {
    const host = $('viewer');
    if (!host || state.viewer || !state.jobId) return;
    const files = resultFiles(result);
    // Şablonun kendi "hazırlanıyor" yazısı durum satırı olarak kullanılır; tuval
    // kurulunca kaldırılır (üst üste iki yazı kalmasın).
    let noteEl = $('viewer-note');
    if (!noteEl) {
      noteEl = el(doc, 'p', 'vfrecon-r-overlay');
      noteEl.setAttribute('data-role', 'viewer-note');
      host.append(noteEl);
    }
    const note = (text) => {
      if (!noteEl) return;
      if (text === null) {
        noteEl.remove();
        noteEl = null;
        return;
      }
      noteEl.hidden = false;
      noteEl.textContent = text;
    };
    note('3B model yükleniyor…');

    let THREE;
    let OrbitControls;
    let PLYLoader;
    try {
      const three = await import('three');
      const [controlsMod, loaderMod] = await Promise.all([
        import('../vendor/OrbitControls.js'),
        import('../vendor/PLYLoader.js'),
      ]);
      THREE = three;
      OrbitControls = controlsMod.OrbitControls;
      PLYLoader = loaderMod.PLYLoader;
    } catch (error) {
      note('Üç boyut görüntüleyici açılamadı: three.js bu sayfada bulunamadı (importmap eksik olabilir).');
      return;
    }
    if (!THREE || !OrbitControls || !PLYLoader) {
      note('Üç boyut görüntüleyici açılamadı.');
      return;
    }

    let geometry;
    try {
      const loader = new PLYLoader();
      geometry = await new Promise((resolve, reject) => {
        loader.load(fileUrl(options.apiBase ?? '', state.jobId, files.buildingPly), resolve, undefined, reject);
      });
    } catch (error) {
      note('Nokta bulutu yüklenemedi. Tablo ve önizlemeler yine geçerli.');
      return;
    }

    try {
      const canvas = el(doc, 'canvas', 'vfrecon-r-canvas');
      host.append(canvas);
      const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
      renderer.setPixelRatio(Math.min(view?.devicePixelRatio ?? 1, 2));
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      const scene = new THREE.Scene();
      scene.background = new THREE.Color('#0d1416');
      const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 10000);
      camera.up.set(0, 0, 1);
      const controls = new OrbitControls(camera, canvas);
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;

      // Kadraj için %2–%98 aralığı: seyrek kaçak noktalar kamerayı uzaklaştırmasın.
      const box = percentileBox(THREE, geometry) ?? (geometry.computeBoundingBox(), geometry.boundingBox);
      const size = box.getSize(new THREE.Vector3());
      const center = box.getCenter(new THREE.Vector3());
      const extent = Math.max(size.x, size.y, size.z, 0.5);
      const hasColor = Boolean(geometry.getAttribute?.('color'));
      const material = new THREE.PointsMaterial({
        size: extent / 190,
        sizeAttenuation: true,
        color: hasColor ? 0xffffff : 0xbcf179,
        vertexColors: hasColor,
      });
      const points = new THREE.Points(geometry, material);
      scene.add(points);

      const gridSize = Math.max(size.x, size.y, 1) * 1.4;
      const grid = new THREE.GridHelper(gridSize, Math.max(4, Math.round(gridSize)), 0x2c4448, 0x1b282b);
      grid.rotation.x = Math.PI / 2;
      grid.position.set(center.x, center.y, 0);
      grid.material.transparent = true;
      grid.material.opacity = 0.55;
      scene.add(grid);
      scene.add(new THREE.HemisphereLight(0xffffff, 0x3a4446, 1.4));

      const radius = Math.max(size.length() / 2, 0.5);
      const distance = (radius / Math.sin((camera.fov * Math.PI) / 360)) * 1.05;
      camera.position
        .copy(center)
        .add(new THREE.Vector3(0.55, -1, 0.42).normalize().multiplyScalar(distance));
      camera.near = Math.max(radius / 200, 0.001);
      camera.far = radius * 60 + 20;
      camera.updateProjectionMatrix();
      controls.target.copy(center);
      controls.update();

      const fit = () => {
        const width = Math.max(1, host.clientWidth || canvas.clientWidth || 1);
        const height = Math.max(1, host.clientHeight || canvas.clientHeight || 1);
        renderer.setSize(width, height, false);
        camera.aspect = width / height;
        camera.updateProjectionMatrix();
      };
      fit();
      const observer =
        typeof ResizeObserver === 'function' ? new ResizeObserver(fit) : null;
      observer?.observe(host);
      const onWindowResize = () => fit();
      view?.addEventListener?.('resize', onWindowResize);

      renderer.setAnimationLoop(() => {
        controls.update();
        renderer.render(scene, camera);
      });
      note(null);

      state.viewer = {
        THREE,
        renderer,
        scene,
        camera,
        controls,
        geometry,
        material,
        observer,
        onWindowResize,
        canvas,
        dispose() {
          renderer.setAnimationLoop(null);
          observer?.disconnect();
          view?.removeEventListener?.('resize', onWindowResize);
          controls.dispose?.();
          geometry.dispose?.();
          material.dispose?.();
          renderer.dispose?.();
          canvas.remove();
        },
      };
    } catch (error) {
      note('Üç boyut görüntüleyici kurulamadı (WebGL yok olabilir).');
    }
  }

  const onAgain = () => {
    stop();
    state.viewer?.dispose?.();
    state.viewer = null;
    forgetJob(storage);
    state.jobId = null;
    state.result = null;
    root.setAttribute('data-phase', 'idle');
    show('result', false);
    showAlert('');
    setText('stage', 'Hazır.');
    setText('note', 'Yeni video seçebilirsiniz.');
    renderJobId();
    stepEls.forEach((step) => step.setAttribute('data-state', 'pending'));
    options.onReset?.();
  };
  $('again')?.addEventListener('click', onAgain);

  if (options.autoStart !== false) start();
  else renderJobId();

  return {
    element: root,
    get state() {
      return { ...state, viewer: Boolean(state.viewer) };
    },
    get phase() {
      return state.phase;
    },
    refresh,
    start,
    stop,
    unmount() {
      stop();
      state.viewer?.dispose?.();
      state.viewer = null;
      $('again')?.removeEventListener('click', onAgain);
      root.remove();
    },
  };
}

export { PHASE_LIST };
export default mountReconResult;
