'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { pathToFileURL } = require('url');

async function inlineRelativeImports(filePath) {
  const dir = path.dirname(filePath);
  const code = fs.readFileSync(filePath, 'utf8');
  const importRe = /(from\s+['"])(\.\.?\/[^'"]+)(['"])/g;
  let result = '';
  let lastIndex = 0;
  for (const match of code.matchAll(importRe)) {
    const [, prefix, rel, suffix] = match;
    result += code.slice(lastIndex, match.index);
    const target = path.resolve(dir, rel);
    const nested = await inlineRelativeImports(target);
    const nestedUrl = `data:text/javascript;base64,${Buffer.from(nested, 'utf8').toString('base64')}`;
    result += `${prefix}${nestedUrl}${suffix}`;
    lastIndex = match.index + match[0].length;
  }
  result += code.slice(lastIndex);
  return result;
}

async function importEsm(filePath) {
  const abs = path.resolve(filePath);
  try {
    return await import(pathToFileURL(abs).href);
  } catch (err) {
    if (!(err instanceof SyntaxError)) throw err;
    const src = await inlineRelativeImports(abs);
    const dataUrl = `data:text/javascript;base64,${Buffer.from(src, 'utf8').toString('base64')}`;
    return await import(dataUrl);
  }
}

async function run() {
  const solverMod = await importEsm(
    path.resolve(__dirname, '../site/scale-graph/graph-solver.js'),
  );
  const uiMod = await importEsm(
    path.resolve(__dirname, '../site/scale-graph/scale-graph-ui.js'),
  );

  const {
    PRESET_ANCHORS,
    DEMO_SCENARIOS,
    computeDepthCorrectedRatio,
    solveMeasurementGraph,
  } = solverMod;

  let passed = 0;
  function test(name, fn) {
    fn();
    passed += 1;
    console.log(`  ✓ ${name}`);
  }

  console.log('Mod 2 · Birikimli Denklem Ağı (graph-solver.js & scale-graph-ui.js) testleri:');

  test('scale-graph-ui.js modülü initScaleGraphMode fonksiyonunu dışa aktarır', () => {
    assert.strictEqual(typeof uiMod.initScaleGraphMode, 'function');
    assert.throws(() => uiMod.initScaleGraphMode({}), /container/i);

    const dummyContainer = { appendChild() {} };
    const ctrl = uiMod.initScaleGraphMode({ container: dummyContainer });
    assert.strictEqual(typeof ctrl.mount, 'function');
    assert.strictEqual(typeof ctrl.unmount, 'function');
    assert.strictEqual(typeof ctrl.destroy, 'function');
    assert.strictEqual(typeof ctrl.isActive, 'function');
    assert.strictEqual(typeof ctrl.getState, 'function');
    assert.strictEqual(ctrl.isActive(), false);
  });

  test('scale-graph-ui.js ve CSS manuel çizim, kaydırıcı ve manuel denklem formu kalıntısı içermez', () => {
    const uiSrc = fs.readFileSync(
      path.resolve(__dirname, '../site/scale-graph/scale-graph-ui.js'),
      'utf8',
    );
    const cssSrc = fs.readFileSync(
      path.resolve(__dirname, '../site/scale-graph/scale-graph-ui.css'),
      'utf8',
    );

    const forbiddenInUi = [
      'type="range"',
      'overlayCanvas',
      'freezeCanvas',
      'drawLineWithLabel',
      'lineA',
      'lineB',
      'state.depthA',
      'state.angleA',
      'sg-slider-row',
      'sg-manual-form',
      'Kare Dondur',
    ];
    for (const token of forbiddenInUi) {
      assert.strictEqual(
        uiSrc.includes(token),
        false,
        `scale-graph-ui.js içinde manuel kalıntı bulundu: ${token}`,
      );
    }

    const forbiddenInCss = [
      'sg-slider-row',
      'sg-manual-form',
      'sg-overlay-canvas',
      'sg-freeze-canvas',
      'sg-draw-bar',
      'input[type="range"]',
    ];
    for (const token of forbiddenInCss) {
      assert.strictEqual(
        cssSrc.includes(token),
        false,
        `scale-graph-ui.css içinde manuel kalıntı bulundu: ${token}`,
      );
    }

    // Zorunlu otomatik video alma & AI/GPU analiz özellikleri mevcut olmalı
    const requiredInUi = [
      '/api/scale/video/capabilities',
      '/api/scale/video/analyze',
      'MediaRecorder',
      'Yapay Zeka ile Otomatik Ölç',
      'Video gönderiliyor',
      'Kareler çıkarılıyor',
      'Nesne tespiti ve takip (AI)',
      'Derinlik ve denklem ağı üretimi',
      'Global ölçek çözümü (cm / m)',
      'ÖRNEK ÇIKTI',
      'GPU İşçi Bağlı Değil (Statik Mod)',
    ];
    for (const token of requiredInUi) {
      assert.strictEqual(
        uiSrc.includes(token),
        true,
        `scale-graph-ui.js içinde zorunlu özellik eksik: ${token}`,
      );
    }
  });

  test('PRESET_ANCHORS 5 standart referansı içerir', () => {
    assert.strictEqual(PRESET_ANCHORS.length, 5);
    const cms = PRESET_ANCHORS.map((p) => p.cm);
    assert.ok(cms.includes(2.615));
    assert.ok(cms.includes(8.56));
    assert.ok(cms.includes(21.0));
    assert.ok(cms.includes(90.0));
    assert.ok(cms.includes(204.0));
  });

  test('computeDepthCorrectedRatio temel ve açı düzeltmeli oranları doğru hesaplar', () => {
    const r1 = computeDepthCorrectedRatio({ pxA: 300, depthA: 2.0, pxB: 150, depthB: 2.0 });
    assert.ok(Math.abs(r1.ratio - 2.0) < 1e-9);

    const r2 = computeDepthCorrectedRatio({ pxA: 200, depthA: 3.0, pxB: 100, depthB: 1.5 });
    assert.ok(Math.abs(r2.ratio - 4.0) < 1e-9);

    const r3 = computeDepthCorrectedRatio({
      pxA: 200,
      depthA: 2.0,
      pxB: 200,
      depthB: 2.0,
      angleADeg: 60,
      angleBDeg: 0,
    });
    // cos(0) / cos(60°) = 1 / 0.5 = 2.0
    assert.ok(Math.abs(r3.ratio - 2.0) < 1e-6);

    assert.throws(() =>
      computeDepthCorrectedRatio({ pxA: 0, depthA: 2, pxB: 100, depthB: 2 }),
    );
    assert.throws(() =>
      computeDepthCorrectedRatio({ pxA: 100, depthA: 2, pxB: 100, depthB: 2, angleADeg: 88 }),
    );
  });

  test('DEMO_SCENARIOS.oda: referans olmadan tüm düğümler belirsiz (?) kalır, aykırı kare yakalanır', () => {
    const oda = DEMO_SCENARIOS.oda;
    assert.strictEqual(oda.nodes.length, 5);
    assert.strictEqual(oda.observations.length, 8);

    const unsolved = solveMeasurementGraph({
      nodes: oda.nodes,
      observations: oda.observations,
      anchors: [],
    });

    assert.strictEqual(unsolved.summary.nodeCount, 5);
    assert.strictEqual(unsolved.summary.resolvedCount, 0);
    assert.strictEqual(unsolved.summary.fullyResolved, false);
    for (const n of unsolved.nodes) {
      assert.strictEqual(n.resolved, false);
      assert.strictEqual(n.lengthCm, null);
    }
    const outlier = unsolved.observations.find((o) => o.id === 'oda_f8');
    assert.ok(outlier && outlier.isOutlier, 'oda_f8 aykırı kare olarak işaretlenmeli');
  });

  test('DEMO_SCENARIOS.oda: tek 1 TL referansıyla 5 nesne zincirleme ve doğru çözülür', () => {
    const oda = DEMO_SCENARIOS.oda;
    const solved = solveMeasurementGraph({
      nodes: oda.nodes,
      observations: oda.observations,
      anchors: [oda.defaultAnchor],
    });

    assert.strictEqual(solved.summary.fullyResolved, true);
    assert.strictEqual(solved.summary.resolvedCount, 5);
    assert.strictEqual(solved.summary.outlierCount, 1);
    assert.ok(solved.summary.consistencyPct >= 80, `Tutarlılık beklenenden düşük: ${solved.summary.consistencyPct}`);

    const byId = Object.fromEntries(solved.nodes.map((n) => [n.id, n]));
    assert.ok(Math.abs(byId.coin_01.lengthCm - 2.62) < 0.05, `coin_01=${byId.coin_01.lengthCm}`);
    assert.ok(Math.abs(byId.chair_01.lengthCm - 46) < 4, `chair_01=${byId.chair_01.lengthCm}`);
    assert.ok(Math.abs(byId.table_01.lengthCm - 120) < 8, `table_01=${byId.table_01.lengthCm}`);
    assert.ok(Math.abs(byId.door_01.lengthCm - 204) < 12, `door_01=${byId.door_01.lengthCm}`);
    assert.ok(Math.abs(byId.wall_01.lengthCm - 360) < 22, `wall_01=${byId.wall_01.lengthCm}`);

    const outlier = solved.observations.find((o) => o.id === 'oda_f8');
    assert.strictEqual(outlier.isOutlier, true);
    const inliers = solved.observations.filter((o) => o.id !== 'oda_f8');
    for (const obs of inliers) {
      assert.strictEqual(obs.isOutlier, false, `${obs.id} aykırı olmamalı (hata: ${obs.errorPct.toFixed(1)}%)`);
    }
  });

  test('DEMO_SCENARIOS.saha: kredi kartı referansıyla tüm cephe nesneleri çözülür', () => {
    const saha = DEMO_SCENARIOS.saha;
    assert.strictEqual(saha.nodes.length, 5);
    assert.strictEqual(saha.observations.length, 7);

    const unsolved = solveMeasurementGraph({
      nodes: saha.nodes,
      observations: saha.observations,
      anchors: [],
    });
    assert.strictEqual(unsolved.summary.resolvedCount, 0);

    const solved = solveMeasurementGraph({
      nodes: saha.nodes,
      observations: saha.observations,
      anchors: [saha.defaultAnchor],
    });
    assert.strictEqual(solved.summary.fullyResolved, true);
    assert.strictEqual(solved.summary.outlierCount, 1);

    const byId = Object.fromEntries(solved.nodes.map((n) => [n.id, n]));
    assert.ok(Math.abs(byId.card_01.lengthCm - 8.56) < 0.05, `card_01=${byId.card_01.lengthCm}`);
    assert.ok(Math.abs(byId.brick_01.lengthCm - 39) < 4, `brick_01=${byId.brick_01.lengthCm}`);
    assert.ok(Math.abs(byId.window_01.lengthCm - 140) < 10, `window_01=${byId.window_01.lengthCm}`);
    assert.ok(Math.abs(byId.door_02.lengthCm - 210) < 14, `door_02=${byId.door_02.lengthCm}`);
    assert.ok(Math.abs(byId.facade_01.lengthCm - 780) < 45, `facade_01=${byId.facade_01.lengthCm}`);

    const outlier = solved.observations.find((o) => o.id === 'saha_f7');
    assert.strictEqual(outlier.isOutlier, true);
  });

  test('Döngü tutarlılığı (exact cycle) ve kopuk bileşen davranışı', () => {
    const res = solveMeasurementGraph({
      nodes: [
        { id: 'a', label: 'A' },
        { id: 'b', label: 'B' },
        { id: 'c', label: 'C' },
        { id: 'd', label: 'D' },
        { id: 'e', label: 'E' },
      ],
      observations: [
        { from: 'a', to: 'b', ratio: 2.0 },
        { from: 'b', to: 'c', ratio: 3.0 },
        { from: 'a', to: 'c', ratio: 6.0 },
        { from: 'd', to: 'e', ratio: 4.0 },
      ],
      anchors: [{ nodeId: 'c', cm: 10 }],
    });

    assert.strictEqual(res.summary.componentCount, 2);
    assert.strictEqual(res.summary.resolvedCount, 3);
    assert.strictEqual(res.summary.unresolvedCount, 2);
    assert.strictEqual(res.summary.consistencyPct, 100);

    const byId = Object.fromEntries(res.nodes.map((n) => [n.id, n]));
    assert.ok(Math.abs(byId.c.lengthCm - 10) < 1e-2);
    assert.ok(Math.abs(byId.b.lengthCm - 30) < 1e-2);
    assert.ok(Math.abs(byId.a.lengthCm - 60) < 1e-2);
    assert.strictEqual(byId.d.resolved, false);
    assert.strictEqual(byId.e.resolved, false);
  });

  test('Çoklu referans (multi-anchor) uyumlu biçimde birleşir', () => {
    // A/B = 2, B/C = 5 -> C=10 ise A=100; A=104 olarak ikinci referans verilirse arada dengelenir
    const res = solveMeasurementGraph({
      nodes: [
        { id: 'a', label: 'A' },
        { id: 'b', label: 'B' },
        { id: 'c', label: 'C' },
      ],
      observations: [
        { from: 'a', to: 'b', ratio: 2.0, confidence: 1.0 },
        { from: 'b', to: 'c', ratio: 5.0, confidence: 1.0 },
      ],
      anchors: [
        { nodeId: 'c', cm: 10.0, weight: 50 },
        { nodeId: 'a', cm: 104.0, weight: 50 },
      ],
    });

    assert.strictEqual(res.summary.fullyResolved, true);
    assert.strictEqual(res.summary.anchorCount, 2);
    const byId = Object.fromEntries(res.nodes.map((n) => [n.id, n]));
    // Güçlü referanslarda a≈104, c≈10 korunurken aradaki b düğümü geometrik ortalamaya (~50.99 cm) oturur
    assert.ok(byId.a.lengthCm >= 103.5 && byId.a.lengthCm <= 104.0, `a=${byId.a.lengthCm}`);
    assert.ok(byId.c.lengthCm >= 10.0 && byId.c.lengthCm <= 10.1, `c=${byId.c.lengthCm}`);
    assert.ok(byId.b.lengthCm > 50.5 && byId.b.lengthCm < 51.5, `b=${byId.b.lengthCm}`);
  });

  console.log(`\nTüm testler başarılı (${passed}/${passed}).`);
}

run().catch((err) => {
  console.error('Test başarısız:', err);
  process.exit(1);
});
