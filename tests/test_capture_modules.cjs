// Unit tests for pure math functions in site/capture ESM modules.
// Uses Node.js built-in assert and dynamic ESM import.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');

const CAPTURE_DIR = path.resolve(__dirname, '../site/capture');

/**
 * Dynamically import an ESM .js file. Falls back to a data: URL if Node runs
 * without "type": "module" in package.json (resolving local relative imports).
 */
async function importEsm(filePath, cache = new Map()) {
  const abs = path.resolve(filePath);
  if (cache.has(abs)) return cache.get(abs);
  try {
    const mod = await import(pathToFileURL(abs).href);
    cache.set(abs, mod);
    return mod;
  } catch (err) {
    if (!(err instanceof SyntaxError)) throw err;
    const src = await inlineRelativeImports(abs);
    const dataUrl = `data:text/javascript;base64,${Buffer.from(src, 'utf8').toString('base64')}`;
    const mod = await import(dataUrl);
    cache.set(abs, mod);
    return mod;
  }
}

async function inlineRelativeImports(filePath) {
  const dir = path.dirname(filePath);
  const code = fs.readFileSync(filePath, 'utf8');
  const importRe = /(from\s+['"])(\.\.?\/[^'"]+)(['"])/g;
  let result = '';
  let lastIndex = 0;
  for (const match of code.matchAll(importRe)) {
    const [full, prefix, rel, suffix] = match;
    result += code.slice(lastIndex, match.index);
    const target = path.resolve(dir, rel);
    const nested = await inlineRelativeImports(target);
    const nestedUrl = `data:text/javascript;base64,${Buffer.from(nested, 'utf8').toString('base64')}`;
    result += `${prefix}${nestedUrl}${suffix}`;
    lastIndex = match.index + full.length;
  }
  result += code.slice(lastIndex);
  return result;
}

function approxEqual(actual, expected, tol, msg) {
  assert.ok(
    Number.isFinite(actual) && Math.abs(actual - expected) <= tol,
    `${msg || 'approxEqual'}: expected ${expected} ± ${tol}, got ${actual}`
  );
}

function extractScale(res) {
  if (typeof res === 'number') return res;
  if (res && typeof res === 'object') {
    for (const k of ['scale', 'scale_m_per_unit', 'fusedScale', 's']) {
      if (typeof res[k] === 'number') return res[k];
    }
  }
  assert.fail(`Could not extract numeric scale from ${JSON.stringify(res)}`);
}

function makeLoopPoints(n = 48) {
  const pts = [];
  for (let i = 0; i < n; i++) {
    const t = (2 * Math.PI * i) / n;
    pts.push({
      x: 5 * Math.cos(t) + 0.3 * Math.cos(3 * t),
      y: 1.5 + 0.3 * Math.sin(2 * t),
      z: 3.5 * Math.sin(t),
    });
  }
  return pts;
}

function transformPoints(pts, scale, yawRad, offset) {
  const c = Math.cos(yawRad);
  const s = Math.sin(yawRad);
  return pts.map((p) => ({
    x: scale * (c * p.x + s * p.z) + offset.x,
    y: scale * p.y + offset.y,
    z: scale * (-s * p.x + c * p.z) + offset.z,
  }));
}

async function run() {
  const webxr = await importEsm(path.join(CAPTURE_DIR, 'webxr-scale.js'));
  const gps = await importEsm(path.join(CAPTURE_DIR, 'sensors-gps.js'));
  const engine = await importEsm(path.join(CAPTURE_DIR, 'scale-engine.js'));

  // ---------------------------------------------------------------------------
  // 1. webxr-scale.js: computePathLength, computeTrajectoryBBox, alignScaleFromTrajectories
  // ---------------------------------------------------------------------------
  assert.equal(typeof webxr.computePathLength, 'function', 'computePathLength must be exported');
  assert.equal(typeof webxr.computeTrajectoryBBox, 'function', 'computeTrajectoryBBox must be exported');
  assert.equal(typeof webxr.alignScaleFromTrajectories, 'function', 'alignScaleFromTrajectories must be exported');

  // computePathLength
  assert.equal(webxr.computePathLength([]), 0, 'Empty path length must be 0');
  assert.equal(webxr.computePathLength([{ x: 1, y: 2, z: 3 }]), 0, 'Single-point path length must be 0');
  const poly = [
    { x: 0, y: 0, z: 0 },
    { x: 3, y: 4, z: 0 },   // +5
    { x: 3, y: 4, z: 12 },  // +12 => 17
  ];
  approxEqual(webxr.computePathLength(poly), 17, 1e-9, '3D polyline path length');

  // computeTrajectoryBBox
  const bbox = webxr.computeTrajectoryBBox([
    { x: -2, y: 1, z: 0 },
    { x: 4, y: 5, z: -3 },
    { x: 1, y: 2, z: 6 },
  ]);
  assert.ok(bbox && typeof bbox === 'object', 'computeTrajectoryBBox must return an object');
  const min = bbox.min;
  const max = bbox.max;
  const size = bbox.size || bbox.extents || {
    x: (max.x ?? max[0]) - (min.x ?? min[0]),
    y: (max.y ?? max[1]) - (min.y ?? min[1]),
    z: (max.z ?? max[2]) - (min.z ?? min[2]),
  };
  approxEqual(size.x ?? size[0], 6, 1e-9, 'bbox size x');
  approxEqual(size.y ?? size[1], 4, 1e-9, 'bbox size y');
  approxEqual(size.z ?? size[2], 9, 1e-9, 'bbox size z');

  // alignScaleFromTrajectories
  const sfmLoop = makeLoopPoints(50);
  const sTrue = 2.8;
  const xrLoop = transformPoints(sfmLoop, sTrue, 0.7, { x: 1.5, y: -0.4, z: 2.2 });
  const alignRes = webxr.alignScaleFromTrajectories(sfmLoop, xrLoop);
  const recovered = extractScale(alignRes);
  const relErr = Math.min(Math.abs(recovered - sTrue) / sTrue, Math.abs(1 / recovered - sTrue) / sTrue);
  assert.ok(relErr < 0.01, `alignScaleFromTrajectories clean scale error too high: ${relErr}`);
  console.log('PASS: webxr-scale.js (computePathLength, computeTrajectoryBBox, alignScaleFromTrajectories)');

  // ---------------------------------------------------------------------------
  // 2. sensors-gps.js: latLonToLocalMeters, polygonMetrics, parseOverpassBuildings
  // ---------------------------------------------------------------------------
  assert.equal(typeof gps.latLonToLocalMeters, 'function', 'latLonToLocalMeters must be exported');
  assert.equal(typeof gps.polygonMetrics, 'function', 'polygonMetrics must be exported');
  assert.equal(typeof gps.parseOverpassBuildings, 'function', 'parseOverpassBuildings must be exported');

  // latLonToLocalMeters
  const lat0 = 38.4237;
  const lon0 = 27.1428;
  const originLocal = gps.latLonToLocalMeters(lat0, lon0, lat0, lon0);
  approxEqual(originLocal.x ?? originLocal.east ?? originLocal[0], 0, 1e-6, 'origin east/x');
  approxEqual(originLocal.y ?? originLocal.north ?? originLocal[1], 0, 1e-6, 'origin north/y');

  const northStep = gps.latLonToLocalMeters(lat0 + 0.001, lon0, lat0, lon0);
  approxEqual(northStep.x ?? northStep.east ?? northStep[0], 0, 0.5, 'pure north step has ~0 east');
  approxEqual(northStep.y ?? northStep.north ?? northStep[1], 111.1, 1.5, '0.001 deg lat ~ 111.1 m');

  const eastStep = gps.latLonToLocalMeters(lat0, lon0 + 0.001, lat0, lon0);
  const expectedEast = 111320 * 0.001 * Math.cos((lat0 * Math.PI) / 180);
  approxEqual(eastStep.x ?? eastStep.east ?? eastStep[0], expectedEast, 1.5, '0.001 deg lon at Izmir lat');
  approxEqual(eastStep.y ?? eastStep.north ?? eastStep[1], 0, 0.5, 'pure east step has ~0 north');

  // polygonMetrics
  const rect = [
    [0, 0],
    [12, 0],
    [12, 8],
    [0, 8],
  ];
  const metrics = gps.polygonMetrics(rect);
  assert.ok(metrics && typeof metrics === 'object', 'polygonMetrics must return an object');
  approxEqual(metrics.areaM2 ?? metrics.area ?? metrics.area_m2, 96, 1e-6, 'rectangle area');
  approxEqual(metrics.perimeterM ?? metrics.perimeter ?? metrics.perimeter_m, 40, 1e-6, 'rectangle perimeter');
  const rectLen = metrics.lengthM ?? metrics.length ?? metrics.length_m ?? metrics.longSide;
  const rectWid = metrics.widthM ?? metrics.width ?? metrics.width_m ?? metrics.shortSide;
  if (rectLen !== undefined && rectWid !== undefined) {
    approxEqual(Math.max(rectLen, rectWid), 12, 0.2, 'rectangle length');
    approxEqual(Math.min(rectLen, rectWid), 8, 0.2, 'rectangle width');
  }

  // parseOverpassBuildings
  const overpassMock = {
    elements: [
      { type: 'node', id: 1, lat: lat0, lon: lon0 },
      { type: 'node', id: 2, lat: lat0, lon: lon0 + 0.0002 },
      { type: 'node', id: 3, lat: lat0 + 0.0001, lon: lon0 + 0.0002 },
      { type: 'node', id: 4, lat: lat0 + 0.0001, lon: lon0 },
      {
        type: 'way',
        id: 101,
        nodes: [1, 2, 3, 4, 1],
        geometry: [
          { lat: lat0, lon: lon0 },
          { lat: lat0, lon: lon0 + 0.0002 },
          { lat: lat0 + 0.0001, lon: lon0 + 0.0002 },
          { lat: lat0 + 0.0001, lon: lon0 },
          { lat: lat0, lon: lon0 },
        ],
        tags: { building: 'yes', name: 'Test Trafo', 'building:levels': '2' },
      },
      {
        type: 'way',
        id: 102,
        nodes: [1, 2],
        tags: { highway: 'residential' },
      },
    ],
  };
  const buildings = gps.parseOverpassBuildings(overpassMock, lat0, lon0);
  assert.ok(Array.isArray(buildings), 'parseOverpassBuildings must return an array');
  assert.equal(buildings.length, 1, 'Only valid building way should be parsed');
  console.log('PASS: sensors-gps.js (latLonToLocalMeters, polygonMetrics, parseOverpassBuildings)');

  // ---------------------------------------------------------------------------
  // 3. scale-engine.js: scaleFromOsmFootprint, scaleFromWebXR, fuseScaleEstimates, estimateBuildingDimensions
  // ---------------------------------------------------------------------------
  assert.equal(typeof engine.scaleFromOsmFootprint, 'function', 'scaleFromOsmFootprint must be exported');
  assert.equal(typeof engine.scaleFromWebXR, 'function', 'scaleFromWebXR must be exported');
  assert.equal(typeof engine.fuseScaleEstimates, 'function', 'fuseScaleEstimates must be exported');
  assert.equal(typeof engine.estimateBuildingDimensions, 'function', 'estimateBuildingDimensions must be exported');

  // scaleFromOsmFootprint
  const osmScaleRes = engine.scaleFromOsmFootprint(
    { length: 3.0, width: 2.0, area: 6.0, perimeter: 10.0 },
    { length_m: 12.0, width_m: 8.0, length: 12.0, width: 8.0, area: 96.0, area_m2: 96.0, perimeter: 40.0, perimeter_m: 40.0 }
  );
  approxEqual(extractScale(osmScaleRes), 4.0, 0.15, 'scaleFromOsmFootprint recovers 4.0');

  // scaleFromWebXR
  const xrScaleRes = engine.scaleFromWebXR(sfmLoop, xrLoop);
  const xrScale = extractScale(xrScaleRes);
  const xrErr = Math.min(Math.abs(xrScale - sTrue) / sTrue, Math.abs(1 / xrScale - sTrue) / sTrue);
  assert.ok(xrErr < 0.02, `scaleFromWebXR error too high: ${xrErr}`);

  // fuseScaleEstimates
  const fused = engine.fuseScaleEstimates([
    { source: 'webxr', scale: 2.50, confidence: 0.9 },
    { source: 'osm', scale: 2.58, confidence: 0.6 },
  ]);
  const fusedScale = extractScale(fused);
  assert.ok(fusedScale >= 2.50 && fusedScale <= 2.58, `Fused scale ${fusedScale} must lie between 2.50 and 2.58`);

  const singleFused = engine.fuseScaleEstimates([
    { source: 'osm', scale: 3.1, confidence: 0.7 },
  ]);
  approxEqual(extractScale(singleFused), 3.1, 1e-6, 'Single estimate fusion returns same scale');

  // estimateBuildingDimensions
  const dims = engine.estimateBuildingDimensions(
    { width: 2.5, height: 1.8, depth: 1.5, length: 2.5, thickness: 1.5 },
    4.0
  );
  assert.ok(dims && typeof dims === 'object', 'estimateBuildingDimensions must return an object');
  const dimW = dims.width ?? dims.width_m ?? dims.length ?? dims.length_m;
  const dimH = dims.height ?? dims.height_m;
  approxEqual(dimW, 10.0, 1e-6, 'scaled width/length');
  approxEqual(dimH, 7.2, 1e-6, 'scaled height');

  console.log('PASS: scale-engine.js (scaleFromOsmFootprint, scaleFromWebXR, fuseScaleEstimates, estimateBuildingDimensions)');
}

run().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
