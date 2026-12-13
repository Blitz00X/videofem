// C3 testleri: site/recon/recon-result-ui.js ve site/recon/recon-upload-ui.js
// içindeki saf fonksiyonlar (DOM, WebGL ve three.js yok).
//
// Çalıştır: node tests/test_recon_result.cjs
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');

const RECON_DIR = path.resolve(__dirname, '../site/recon');

async function load(file) {
  const abs = path.join(RECON_DIR, file);
  return import(pathToFileURL(abs).href);
}

/* PLAN2'deki örnek result.json — sayılar plandan birebir alındı. */
function planSample() {
  return {
    ok: true,
    registered: 65,
    total: 65,
    reproj_px: 0.55,
    scale: {
      m_per_unit: 0.96,
      sigma_pct: 17.2,
      consistent: true,
      Q: 0.4,
      sources: [
        { name: 'camera_height', m_per_unit: 0.97, sigma_pct: 17.2, used: true, note: 'zemin düzlemi' },
        { name: 'osm', m_per_unit: 0.93, sigma_pct: 10.0, used: false, note: 'eşleşme doğrulanmadı' },
      ],
    },
    dims: {
      uzun: { m: 3.56, x95_pct: 35.0, lower_bound: true, method: 'extent', sigma_g_pct: 3.1 },
      kisa: { m: 2.3, x95_pct: 34.2, lower_bound: false, method: 'separation', sigma_g_pct: 1.2 },
      yukseklik: { m: 2.48, x95_pct: 36.0, lower_bound: false, method: 'zemin→P98', sigma_g_pct: 4.0 },
    },
    error_x95_pct: 35.0,
    calibrated: false,
    warnings: [
      'Uzun cephenin bir ucu görünmüyor: ölçü alt sınır.',
      'Zemin düzlemi tam oturmadı.',
    ],
    files: {
      building_ply: 'building.ply',
      preview_top: 'preview_top.png',
      preview_3d: 'preview_3d.png',
    },
  };
}

function fakeStorage(initial = {}) {
  const map = new Map(Object.entries(initial));
  return {
    getItem: (key) => (map.has(key) ? map.get(key) : null),
    setItem: (key, value) => map.set(key, String(value)),
    removeItem: (key) => map.delete(key),
    get size() {
      return map.size;
    },
    _map: map,
  };
}

async function run() {
  const ui = await load('recon-result-ui.js');
  const upload = await load('recon-upload-ui.js');

  /* ------------------------------------------------------------------ */
  /* 1. sayı biçimlendirme                                              */
  /* ------------------------------------------------------------------ */
  assert.equal(ui.trNumber(3.56), '3,56', 'trNumber ondalık virgül');
  assert.equal(ui.trNumber(2.3, 2), '2,30', 'trNumber basamak doldurur');
  assert.equal(ui.trNumber(70 / 142 * 100, 0), '49', 'trNumber tam sayı');
  assert.equal(ui.trNumber(-0, 2), '0,00', 'trNumber -0 gösterilmez');
  assert.equal(ui.trNumber('abc'), '—', 'trNumber sayı değilse tire');
  assert.equal(ui.trNumber(null), '—', 'trNumber null tire');
  assert.equal(ui.trNumber(1.005, 2), '1,00', 'trNumber toFixed davranışı (yuvarlama)');
  assert.equal(ui.trNumber(5, 99), '5,000000', 'trNumber basamak üst sınırı 6');

  assert.equal(ui.formatMeters(3.56), '3,56 m');
  assert.equal(ui.formatMeters(undefined), '—');
  assert.equal(ui.formatPercent(35), '%35');
  assert.equal(ui.formatPercent(17.2, 1), '%17,2');
  assert.equal(ui.formatPercent(-12), '%12', 'formatPercent işareti atar');
  assert.equal(ui.formatPercent(null), '—');

  assert.equal(ui.formatRegistered(65, 65), '65 / 65 kare (%100)');
  assert.equal(ui.formatRegistered(70, 142), '70 / 142 kare (%49)', 'SONUC.md WC oranı');
  assert.equal(ui.formatRegistered(null, 65), '—');
  assert.equal(ui.formatRegistered(1, 0), '—');
  assert.equal(ui.formatReprojPx(0.55), '0,55 px');
  assert.equal(ui.formatReprojPx(0), 'ölçülmedi');
  assert.equal(ui.formatReprojPx(undefined), 'ölçülmedi');
  console.log('PASS: biçimlendirme (trNumber, m, %, kayıt, izdüşüm)');

  /* ------------------------------------------------------------------ */
  /* 2. boyut satırları (PLAN2 cümlesi)                                 */
  /* ------------------------------------------------------------------ */
  const sample = planSample();
  assert.equal(
    ui.describeDimension('uzun', sample.dims.uzun),
    'Uzun kenar 3,56 m ± %35 (en az)',
    'PLAN2 cümlesi birebir'
  );
  assert.equal(ui.describeDimension('kisa', sample.dims.kisa), 'Kısa kenar 2,30 m ± %34');
  assert.equal(ui.describeDimension('yukseklik', sample.dims.yukseklik), 'Yükseklik 2,48 m ± %36');
  assert.equal(ui.describeDimension('uzun', {}), 'Uzun kenar: ölçülmedi');
  assert.equal(
    ui.describeDimension('uzun', sample.dims.uzun, { hasScale: false }),
    'Uzun kenar 3,560 birim (ölçek yok) ± %35 (en az)',
    'ölçek yokken metre yazılmaz'
  );

  const rows = ui.dimensionRows(sample);
  assert.deepEqual(rows.map((r) => r.key), ['uzun', 'kisa', 'yukseklik'], 'boyut sırası');
  assert.equal(rows[0].lowerBound, true);
  assert.equal(rows[0].uncertaintyText, '± %35');
  assert.equal(rows[0].valueText, '3,56 m');
  assert.equal(rows[0].sigmaG, 3.1);
  assert.equal(rows[2].method, 'zemin→P98');
  assert.deepEqual(ui.dimensionRows({}), [], 'boyut yoksa boş');
  const extra = ui.dimensionRows({ scale: { m_per_unit: 1 }, dims: { derinlik: { m: 1.5 }, uzun: { m: 2 } } });
  assert.deepEqual(extra.map((r) => r.key), ['uzun', 'derinlik'], 'bilinmeyen boyut sona eklenir');
  assert.equal(extra[1].label, 'derinlik');
  console.log('PASS: boyut tablosu (PLAN2 cümlesi, alt sınır işareti, sıra)');

  /* ------------------------------------------------------------------ */
  /* 3. genel hata + kalibrasyon notu                                   */
  /* ------------------------------------------------------------------ */
  const overall = ui.describeOverallError(sample);
  assert.equal(overall.text, 'Tahmini hata ±%35 (95%)');
  assert.equal(overall.short, '±%35');
  assert.equal(overall.hasScale, true);
  assert.equal(ui.describeOverallError({ scale: { m_per_unit: null }, error_x95_pct: null }).hasScale, false);
  assert.equal(
    ui.describeOverallError({ scale: { m_per_unit: null } }).text,
    'Ölçek yok — mutlak hata hesaplanmadı'
  );
  assert.equal(
    ui.describeOverallError({ scale: { m_per_unit: 0.9 } }).text,
    'Tahmini hata ölçülmedi',
    'X95 yoksa uydurulmaz'
  );
  assert.match(ui.calibrationNote({ calibrated: false }), /^Kalibre edilmedi/);
  assert.match(ui.calibrationNote({ calibrated: true }), /kalibre edildi/);
  assert.match(ui.calibrationNote({}), /^Kalibre edilmedi/, 'alan yoksa kalibre sayılmaz');
  console.log('PASS: genel hata ve kalibrasyon notu');

  /* ------------------------------------------------------------------ */
  /* 4. ölçek kaynakları + uyarılar                                     */
  /* ------------------------------------------------------------------ */
  const sources = ui.scaleSourceRows(sample);
  assert.equal(sources.length, 2);
  assert.equal(sources[0].name, 'camera_height', 'kullanılan kaynak önce');
  assert.equal(sources[0].label, 'Kamera yüksekliği önseli');
  assert.equal(sources[1].used, false);
  assert.equal(sources[1].label, 'OSM ayak izi');
  assert.deepEqual(ui.scaleSourceRows({}), []);
  assert.equal(ui.scaleSourceRows({ scale: { sources: [{ name: 'bilinmeyen_kaynak' }] } })[0].label, 'bilinmeyen kaynak');

  const scale = ui.scaleSummary(sample);
  assert.equal(scale.text, '1 model birimi = 0,960 m · belirsizlik ±%17,2');
  assert.equal(scale.consistencyText, 'Ölçek kaynakları uyuşuyor.');
  assert.equal(ui.scaleSummary({ scale: { m_per_unit: null } }).hasScale, false);
  assert.match(
    ui.scaleSummary({ scale: { m_per_unit: 1, consistent: false } }).consistencyText,
    /uyuşmuyor/
  );

  assert.deepEqual(ui.warningList(sample), sample.warnings);
  assert.deepEqual(ui.warningList({ warnings: ['  ', 3, null, 'gerçek'] }), ['gerçek']);
  assert.deepEqual(ui.warningList({}), []);
  console.log('PASS: ölçek kaynakları, ölçek cümlesi, uyarılar');

  /* ------------------------------------------------------------------ */
  /* 5. aşama çubuğu                                                    */
  /* ------------------------------------------------------------------ */
  const running = ui.stageInfo({ state: 'running', stage: 'estimate', stage_index: 5, stage_total: 6, message: 'Ölçek hesaplanıyor' });
  assert.equal(running.index, 5);
  assert.equal(running.total, 6);
  assert.equal(running.percent, 67, 'tamamlanan aşama oranı');
  assert.equal(running.label, 'Ölçek ve hata');
  assert.equal(running.message, 'Ölçek hesaplanıyor', 'işçinin mesajı korunur');
  assert.equal(running.counterText, 'Aşama 5/6 · Ölçek ve hata');

  const first = ui.stageInfo({ state: 'running', stage: 'masks' });
  assert.equal(first.index, 1, 'stage_index yoksa sıradan türetilir');
  assert.equal(first.percent, 0);
  assert.equal(first.message, ui.STAGE_MESSAGES.masks);

  const doneStage = ui.stageInfo({ state: 'done', stage: 'export', stage_index: 6, stage_total: 6 });
  assert.equal(doneStage.percent, 100);
  assert.equal(ui.stageInfo(null).total, 6, 'durum yoksa 6 aşama');
  assert.equal(ui.stageInfo(null).counterText, 'Aşama —/6');
  assert.equal(ui.stageInfo({ stage: 'bilinmeyen' }).label, 'bilinmeyen');
  assert.equal(ui.stageInfo({ stage: 'sfm', stage_index: 99, stage_total: 6 }).index, 6, 'indeks sınırlanır');
  console.log('PASS: aşama çubuğu (6 aşama, Türkçe etiket, tamamlanma oranı)');

  /* ------------------------------------------------------------------ */
  /* 6. durum makinesi                                                  */
  /* ------------------------------------------------------------------ */
  assert.equal(ui.resolveJobState(null).phase, 'missing');
  assert.match(ui.resolveJobState(null).message, /yeniden yükleyin/);

  const uploading = ui.resolveJobState({ finalized: false, frame_count: 21 });
  assert.equal(uploading.phase, 'uploading');
  assert.match(uploading.message, /21 kare/);

  assert.equal(ui.resolveJobState({ finalized: true }).phase, 'queued', 'işçi henüz başlamadı');
  assert.equal(
    ui.resolveJobState({ finalized: true, progress: { state: 'queued' } }).phase,
    'queued'
  );

  const stageRun = ui.resolveJobState({
    finalized: true,
    progress: { state: 'running', stage: 'sfm', stage_index: 2, stage_total: 6, message: 'Kamera pozları çıkarılıyor' },
  });
  assert.equal(stageRun.phase, 'running');
  assert.equal(stageRun.message, 'Kamera pozları çıkarılıyor');
  assert.equal(stageRun.stage.index, 2);

  const failed = ui.resolveJobState({ progress: { state: 'failed', stage: 'sfm', error: 'COLMAP çöktü' } });
  assert.equal(failed.phase, 'failed');
  assert.equal(failed.message, 'COLMAP çöktü');
  assert.equal(ui.resolveJobState({ progress: { state: 'failed' } }).message, ui.MESSAGES.failed);

  const done = ui.resolveJobState({ result: sample, progress: { state: 'done' } });
  assert.equal(done.phase, 'done');
  assert.equal(done.result, sample);
  assert.equal(ui.resolveJobState({ result: { ok: false, error: 'kare yok' } }).phase, 'failed');
  assert.equal(ui.resolveJobState({ result: { ok: false, error: 'kare yok' } }).message, 'kare yok');
  assert.equal(
    ui.resolveJobState({ result: { ok: false, warnings: ['sadece uyarı'] } }).message,
    'sadece uyarı',
    'hata alanı yoksa ilk uyarı'
  );
  assert.equal(
    ui.resolveJobState({ progress: { state: 'done', stage: 'export' } }).message,
    ui.MESSAGES.finishedWithoutResult,
    'aşamalar bitti ama result.json yok'
  );
  assert.equal(ui.resolveJobState({ result_json: { ok: true } }).phase, 'done', 'result_json sarmalayıcısı');
  assert.equal(
    ui.resolveJobState({ job_progress: { state: 'running', stage: 'masks' } }).phase,
    'running',
    'job_progress sarmalayıcısı'
  );
  assert.deepEqual(
    ['uploading', 'queued', 'running', 'done', 'failed', 'missing'].filter((p) => !ui.PHASE_LIST.includes(p)),
    [],
    'PHASE_LIST arayüz durumlarını kapsar'
  );
  assert.equal(ui.isPollingPhase('running') && ui.isPollingPhase('queued') && !ui.isPollingPhase('done'), true);
  console.log('PASS: durum makinesi (uploading → queued → running → done/failed, 404)');

  /* ------------------------------------------------------------------ */
  /* 7. dosya adresleri + localStorage                                  */
  /* ------------------------------------------------------------------ */
  assert.equal(
    ui.fileUrl('', '0123456789abcdef', 'building.ply'),
    '/api/recon/jobs/0123456789abcdef/files/building.ply'
  );
  assert.equal(
    ui.fileUrl('http://127.0.0.1:8000/', '0123456789abcdef', 'preview top.png'),
    'http://127.0.0.1:8000/api/recon/jobs/0123456789abcdef/files/preview%20top.png'
  );
  assert.deepEqual(ui.resultFiles(sample), {
    buildingPly: 'building.ply',
    previewTop: 'preview_top.png',
    preview3d: 'preview_3d.png',
    resultJson: 'result.json',
  });
  assert.deepEqual(ui.resultFiles({}), {
    buildingPly: 'building.ply',
    previewTop: 'preview_top.png',
    preview3d: 'preview_3d.png',
    resultJson: 'result.json',
  });
  assert.equal(ui.resultFiles({ files: { building_ply: '  x.ply ' } }).buildingPly, 'x.ply', 'boşluk kırpılır');

  assert.equal(ui.isValidJobId('0123456789abcdef'), true);
  assert.equal(ui.isValidJobId('0123456789ABCDEF'), false, 'büyük harf reddedilir');
  assert.equal(ui.isValidJobId('kisa'), false);
  assert.equal(ui.isValidJobId(null), false);

  const storage = fakeStorage();
  assert.equal(ui.rememberJob(storage, '0123456789abcdef'), true);
  assert.equal(storage.getItem(ui.LAST_JOB_KEY), '0123456789abcdef');
  assert.equal(ui.recallJob(storage), '0123456789abcdef');
  assert.equal(ui.rememberJob(storage, 'gecersiz'), false, 'geçersiz kimlik yazılmaz');
  ui.forgetJob(storage);
  assert.equal(ui.recallJob(storage), null);
  assert.equal(ui.recallJob(fakeStorage({ [ui.LAST_JOB_KEY]: 'bozuk' })), null);
  const throwing = {
    getItem() {
      throw new Error('gizli sekme');
    },
    setItem() {
      throw new Error('kota');
    },
    removeItem() {
      throw new Error('kota');
    },
  };
  assert.equal(ui.rememberJob(throwing, '0123456789abcdef'), false);
  assert.equal(ui.recallJob(throwing), null);
  ui.forgetJob(throwing); // fırlatmamalı
  assert.equal(ui.recallJob(null), null);
  console.log('PASS: dosya adresi + iş kimliği hatırlama (localStorage, kota hatası)');

  /* ------------------------------------------------------------------ */
  /* 8. sunucu durumu okuma                                            */
  /* ------------------------------------------------------------------ */
  const calls = [];
  const okFetch = async (url) => {
    calls.push(url);
    return { ok: true, status: 200, json: async () => ({ finalized: true, progress: { state: 'running' } }) };
  };
  const reply = await ui.fetchJobStatus({ apiBase: '', jobId: '0123456789abcdef', fetchImpl: okFetch });
  assert.equal(reply.ok, true);
  assert.equal(reply.status.finalized, true);
  assert.equal(calls[0], '/api/recon/jobs/0123456789abcdef');

  const notFound = await ui.fetchJobStatus({
    apiBase: '',
    jobId: '0123456789abcdef',
    fetchImpl: async () => ({ ok: false, status: 404, json: async () => ({ error: 'not_found' }) }),
  });
  assert.equal(notFound.ok, false);
  assert.equal(notFound.httpStatus, 404);

  const offline = await ui.fetchJobStatus({
    apiBase: '',
    jobId: '0123456789abcdef',
    fetchImpl: async () => {
      throw new Error('ağ yok');
    },
  });
  assert.equal(offline.ok, false);
  assert.equal(offline.httpStatus, 0);
  assert.equal(offline.error, 'ağ yok');
  let touched = false;
  const invalid = await ui.fetchJobStatus({
    apiBase: '',
    jobId: 'yok',
    fetchImpl: async () => {
      touched = true;
      return { ok: true, status: 200, json: async () => ({}) };
    },
  });
  assert.equal(invalid.ok, false);
  assert.equal(touched, false, 'geçersiz kimlikle istek atılmaz');
  console.log('PASS: sunucu durumu (200 / 404 / ağ hatası / geçersiz kimlik)');

  /* ------------------------------------------------------------------ */
  /* 9. bileşen girişleri                                              */
  /* ------------------------------------------------------------------ */
  assert.throws(() => ui.mountReconResult(null), /container/);
  assert.equal(typeof upload.mountReconUpload, 'function');
  assert.throws(() => upload.mountReconUpload(undefined), /container/);
  console.log('PASS: bileşen girişleri (DOM yoksa anlaşılır hata)');

  /* ------------------------------------------------------------------ */
  /* 10. konum (meta.gps) ve bilinen ölçü (meta.known)                  */
  /* ------------------------------------------------------------------ */
  assert.equal(upload.parseMetersInput('4,49'), 4.49, 'virgüllü ondalık');
  assert.equal(upload.parseMetersInput('4.49'), 4.49);
  assert.equal(upload.parseMetersInput(' 2,30 '), 2.3);
  assert.equal(upload.parseMetersInput('4,49 m'), null, 'birim yazılırsa reddedilir');
  assert.equal(upload.parseMetersInput(''), null);
  assert.equal(upload.parseMetersInput('abc'), null);
  assert.equal(upload.parseMetersInput('0'), null, 'sıfır ölçü değil');
  assert.equal(upload.parseMetersInput('0,01'), null, 'alt sınır');
  assert.equal(upload.parseMetersInput('-3'), null);
  assert.equal(upload.parseMetersInput('1001'), null, 'üst sınır');
  assert.equal(upload.parseMetersInput(5), 5, 'sayı girdisi');

  assert.deepEqual(upload.buildKnownMeasure('uzun', '4,49'), { name: 'uzun', m: 4.49 });
  assert.deepEqual(upload.buildKnownMeasure('kisa', '2.30'), { name: 'kisa', m: 2.3 });
  assert.equal(upload.buildKnownMeasure('derinlik', '4'), null, 'bilinmeyen kenar adı');
  assert.equal(upload.buildKnownMeasure('uzun', 'yok'), null);

  const position = { coords: { latitude: 38.4, longitude: 27.1, accuracy: 12.3 } };
  assert.deepEqual(upload.geolocationMeta(position), { lat: 38.4, lon: 27.1, accuracy_m: 12.3 });
  assert.deepEqual(upload.geolocationMeta({ latitude: 1, longitude: 2 }), {
    lat: 1,
    lon: 2,
    accuracy_m: null,
  });
  assert.equal(upload.geolocationMeta({ coords: { latitude: 91, longitude: 0 } }), null, 'enlem aralığı');
  assert.equal(upload.geolocationMeta({ coords: { latitude: 'x', longitude: 0 } }), null);
  assert.equal(upload.geolocationMeta(null), null);

  assert.equal(upload.geolocationErrorMessage({ code: 1 }), 'Konum izni verilmedi.');
  assert.equal(upload.geolocationErrorMessage({ code: 2 }), 'Konum alınamadı (sinyal yok).');
  assert.match(upload.geolocationErrorMessage({ code: 3 }), /zaman aşımı/);
  assert.match(upload.geolocationErrorMessage({ message: 'tarayıcı desteklemiyor' }), /tarayıcı desteklemiyor/);

  assert.equal(upload.describeGps({ lat: 38.4, lon: 27.1, accuracy_m: 12.3 }), '38,40000, 27,10000 · ±12 m');
  assert.equal(upload.describeGps({ lat: 38.4, lon: 27.1 }), '38,40000, 27,10000 · hassasiyet bilinmiyor');
  assert.equal(upload.describeGps(null), null);

  const extras = upload.buildMetaExtras(
    { fps: 2, duration: 21 },
    { gps: { lat: 38.4, lon: 27.1, accuracy_m: 12.3 }, known: { name: 'uzun', m: '4,49' } }
  );
  assert.equal(extras.fps, 2, 'temel meta korunur');
  assert.deepEqual(extras.gps, { lat: 38.4, lon: 27.1, accuracy_m: 12.3 }, 'PLAN2 nesne biçimi');
  assert.deepEqual(extras.known, { name: 'uzun', m: 4.49 }, 'PLAN2 known biçimi');
  const noExtras = upload.buildMetaExtras({ fps: 2 }, {});
  assert.deepEqual(noExtras, { fps: 2 }, 'ek yoksa meta değişmez');
  const badExtras = upload.buildMetaExtras({}, { gps: { lat: 200, lon: 0 }, known: { name: 'yok', m: 1 } });
  assert.deepEqual(badExtras, {}, 'geçersiz ekler yazılmaz');

  const legacy = upload.toArrayGpsMeta(extras);
  assert.deepEqual(legacy.gps, [38.4, 27.1], 'upload_store [lat, lon] bekliyor');
  assert.deepEqual(legacy.gps_detail, { lat: 38.4, lon: 27.1, accuracy_m: 12.3 });
  assert.equal(legacy.gps_accuracy_m, 12.3);
  assert.deepEqual(legacy.known, { name: 'uzun', m: 4.49 }, 'known değişmez');
  const legacyNoAcc = upload.toArrayGpsMeta({ gps: { lat: 1, lon: 2, accuracy_m: null } });
  assert.equal('gps_accuracy_m' in legacyNoAcc, false);
  assert.deepEqual(legacyNoAcc.gps_detail, { lat: 1, lon: 2, accuracy_m: null });
  assert.deepEqual(upload.toArrayGpsMeta({ gps: [1, 2] }).gps, [1, 2], 'liste biçimi olduğu gibi kalır');
  assert.deepEqual(upload.toArrayGpsMeta({ fps: 2 }), { fps: 2 });
  console.log('PASS: konum ve bilinen ölçü (PLAN2 sözleşmesi + upload_store geri dönüşü)');

  /* ------------------------------------------------------------------ */
  /* 11. kaynak ve stil denetimleri                                     */
  /* ------------------------------------------------------------------ */
  const resultSrc = fs.readFileSync(path.join(RECON_DIR, 'recon-result-ui.js'), 'utf8');
  const uploadSrc = fs.readFileSync(path.join(RECON_DIR, 'recon-upload-ui.js'), 'utf8');
  assert.equal(/^\s*import[^;]*from 'three'/m.test(resultSrc), false, 'three üstte import edilmez (node testleri)');
  assert.match(resultSrc, /await import\('three'\)/, 'three tembel yüklenir');
  assert.match(resultSrc, /import\('\.\.\/vendor\/OrbitControls\.js'\)/);
  assert.match(resultSrc, /import\('\.\.\/vendor\/PLYLoader\.js'\)/);
  assert.equal(/from 'three'/.test(uploadSrc), false, 'yükleme bileşeni three.js istemez');
  assert.match(uploadSrc, /data-vfrecon-extra-css/, 'ek alanların stili de yüklenir');

  const css = fs.readFileSync(path.join(RECON_DIR, 'recon-result-ui.css'), 'utf8');
  assert.match(css, /\.vfrecon-r \{/);
  assert.match(css, /\.vfrecon-extra \{/);
  assert.match(css, /@media \(max-width: 400px\)/, '375 px için daraltma');
  assert.match(css, /prefers-reduced-motion/);
  assert.equal(/https?:\/\//.test(css), false, 'dış kaynak/font yok');
  assert.equal(/@import/.test(css), false, 'CSS @import yok');
  console.log('PASS: kaynak denetimleri (tembel three.js, kapsamlı CSS, dış kaynak yok)');

  console.log('\nTamam: C3 testleri geçti.');
}

run().catch((error) => {
  console.error('FAIL:', error && error.stack ? error.stack : error);
  process.exitCode = 1;
});
