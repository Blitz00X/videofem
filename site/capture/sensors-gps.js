/**
 * sensors-gps.js — GPS, IMU and OpenStreetMap building footprints.
 *
 * Dependency-free ES module. The pure math functions run unchanged in Node.js;
 * browser-only APIs are touched lazily, inside the async helpers and the class.
 *
 * Local frame: x = east (metres), y = north (metres), z = up. Polygon points
 * are [x, y] pairs in that frame. Angles are in degrees unless the name ends
 * in "Rad".
 */

const EARTH_RADIUS_M = 6371008.8; // WGS84 mean radius
const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;
const OVERPASS_ENDPOINT = 'https://overpass-api.de/api/interpreter';

/* -------------------------------------------------------------------------- */
/* small helpers                                                              */
/* -------------------------------------------------------------------------- */

const isNum = (value) => typeof value === 'number' && Number.isFinite(value);
const clamp = (value, lo, hi) => Math.min(hi, Math.max(lo, value));
const wrap360 = (deg) => ((deg % 360) + 360) % 360;

function errorWithCode(message, code, cause) {
  const error = new Error(message);
  if (code) error.code = code;
  if (cause !== undefined) error.cause = cause;
  return error;
}

function positiveOr(value, fallback) {
  return isNum(value) && value > 0 ? value : fallback;
}

function nonNegativeOr(value, fallback) {
  return isNum(value) && value >= 0 ? value : fallback;
}

/* -------------------------------------------------------------------------- */
/* geodesy                                                                    */
/* -------------------------------------------------------------------------- */

/**
 * Convert a WGS84 coordinate to local equirectangular ENU metres relative to
 * an origin. Accurate enough for the tens-of-metres scale of a building scan.
 *
 * @param {number} lat
 * @param {number} lon
 * @param {number} originLat
 * @param {number} originLon
 * @returns {[number, number]} [east, north] in metres
 */
export function latLonToLocalMeters(lat, lon, originLat, originLon) {
  if (![lat, lon, originLat, originLon].every(isNum)) {
    throw new TypeError('latLonToLocalMeters: dört koordinat da sonlu sayı olmalı.');
  }

  let dLon = lon - originLon;
  if (dLon > 180) dLon -= 360;
  else if (dLon < -180) dLon += 360;

  const x = dLon * DEG_TO_RAD * EARTH_RADIUS_M * Math.cos(originLat * DEG_TO_RAD);
  const y = (lat - originLat) * DEG_TO_RAD * EARTH_RADIUS_M;
  return [x, y];
}

/* -------------------------------------------------------------------------- */
/* polygon metrics                                                            */
/* -------------------------------------------------------------------------- */

/**
 * Drop invalid points and a duplicated closing vertex. The returned ring is
 * open; closure is implicit for area/perimeter/OBB calculations.
 */
function normalizeRing(points) {
  if (!Array.isArray(points)) {
    throw new TypeError('polygonMetrics: noktalar bir dizi olmalı.');
  }

  const ring = [];
  for (const point of points) {
    if (!Array.isArray(point) || point.length < 2) continue;
    const x = Number(point[0]);
    const y = Number(point[1]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    const prev = ring[ring.length - 1];
    if (!prev || Math.abs(prev[0] - x) > 1e-9 || Math.abs(prev[1] - y) > 1e-9) {
      ring.push([x, y]);
    }
  }

  if (ring.length > 1) {
    const first = ring[0];
    const last = ring[ring.length - 1];
    if (Math.abs(first[0] - last[0]) <= 1e-9 && Math.abs(first[1] - last[1]) <= 1e-9) {
      ring.pop();
    }
  }
  return ring;
}

function ringArea(points) {
  let twiceArea = 0;
  for (let i = 0; i < points.length; i += 1) {
    const [x1, y1] = points[i];
    const [x2, y2] = points[(i + 1) % points.length];
    twiceArea += x1 * y2 - x2 * y1;
  }
  return twiceArea / 2;
}

function ringCentroid(points, signedArea) {
  if (points.length === 0) return [0, 0];

  if (points.length < 3 || Math.abs(signedArea) < 1e-9) {
    let sx = 0;
    let sy = 0;
    for (const [x, y] of points) {
      sx += x;
      sy += y;
    }
    return [sx / points.length, sy / points.length];
  }

  let cx = 0;
  let cy = 0;
  for (let i = 0; i < points.length; i += 1) {
    const [x1, y1] = points[i];
    const [x2, y2] = points[(i + 1) % points.length];
    const cross = x1 * y2 - x2 * y1;
    cx += (x1 + x2) * cross;
    cy += (y1 + y2) * cross;
  }

  const denominator = 6 * signedArea;
  return [cx / denominator, cy / denominator];
}

function ringEdgeLengths(points) {
  if (points.length < 2) return [];

  const lengths = [];
  const n = points.length;
  // A two-point "polygon" is a segment: one edge, no artificial closing edge.
  const edgeCount = n >= 3 ? n : n - 1;
  for (let i = 0; i < edgeCount; i += 1) {
    const a = points[i];
    const b = points[(i + 1) % n];
    lengths.push(Math.hypot(b[0] - a[0], b[1] - a[1]));
  }
  return lengths;
}

function convexHull(points) {
  const sorted = points
    .slice()
    .sort((a, b) => a[0] - b[0] || a[1] - b[1]);

  const unique = [];
  for (const point of sorted) {
    const last = unique[unique.length - 1];
    if (!last || last[0] !== point[0] || last[1] !== point[1]) unique.push(point);
  }
  if (unique.length <= 2) return unique;

  const cross = (o, a, b) =>
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);

  const lower = [];
  for (const point of unique) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], point) <= 0) {
      lower.pop();
    }
    lower.push(point);
  }

  const upper = [];
  for (let i = unique.length - 1; i >= 0; i -= 1) {
    const point = unique[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], point) <= 0) {
      upper.pop();
    }
    upper.push(point);
  }

  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

function angleToHalfTurn(rad) {
  let angle = rad % Math.PI;
  if (angle < 0) angle += Math.PI;
  return angle;
}

/**
 * Minimum-area enclosing rectangle (rotating calipers over the convex hull).
 * The long side is lengthM, the short side is widthM.
 */
function orientedBounds(hull) {
  if (hull.length === 0) return null;

  if (hull.length === 1) {
    const [x, y] = hull[0];
    return {
      center: [x, y],
      corners: [[x, y], [x, y], [x, y], [x, y]],
      lengthM: 0,
      widthM: 0,
      angleRad: 0,
    };
  }

  if (hull.length === 2) {
    const [ax, ay] = hull[0];
    const [bx, by] = hull[1];
    const dx = bx - ax;
    const dy = by - ay;
    const lengthM = Math.hypot(dx, dy);
    return {
      center: [(ax + bx) / 2, (ay + by) / 2],
      corners: [hull[0], hull[1], hull[1], hull[0]],
      lengthM,
      widthM: 0,
      angleRad: angleToHalfTurn(Math.atan2(dy, dx)),
    };
  }

  let best = null;

  for (let i = 0; i < hull.length; i += 1) {
    const a = hull[i];
    const b = hull[(i + 1) % hull.length];
    const edgeX = b[0] - a[0];
    const edgeY = b[1] - a[1];
    const edgeLength = Math.hypot(edgeX, edgeY);
    if (edgeLength < 1e-12) continue;

    const ux = edgeX / edgeLength;
    const uy = edgeY / edgeLength;
    const vx = -uy;
    const vy = ux;

    let minU = Infinity;
    let maxU = -Infinity;
    let minV = Infinity;
    let maxV = -Infinity;

    for (const [px, py] of hull) {
      const pu = px * ux + py * uy;
      const pv = px * vx + py * vy;
      if (pu < minU) minU = pu;
      if (pu > maxU) maxU = pu;
      if (pv < minV) minV = pv;
      if (pv > maxV) maxV = pv;
    }

    const spanU = maxU - minU;
    const spanV = maxV - minV;
    const area = spanU * spanV;

    if (!best || area < best.area - 1e-12) {
      best = { ux, uy, vx, vy, minU, maxU, minV, maxV, spanU, spanV, area };
    }
  }

  if (!best) {
    // Fully degenerate hull; treat it as its first point.
    const [x, y] = hull[0];
    return {
      center: [x, y],
      corners: [[x, y], [x, y], [x, y], [x, y]],
      lengthM: 0,
      widthM: 0,
      angleRad: 0,
    };
  }

  const { ux, uy, vx, vy, minU, maxU, minV, maxV, spanU, spanV } = best;
  const lengthM = Math.max(spanU, spanV);
  const widthM = Math.min(spanU, spanV);
  const center = [
    ux * ((minU + maxU) / 2) + vx * ((minV + maxV) / 2),
    uy * ((minU + maxU) / 2) + vy * ((minV + maxV) / 2),
  ];

  const halfU = spanU / 2;
  const halfV = spanV / 2;
  const corners = [
    [center[0] - ux * halfU - vx * halfV, center[1] - uy * halfU - vy * halfV],
    [center[0] + ux * halfU - vx * halfV, center[1] + uy * halfU - vy * halfV],
    [center[0] + ux * halfU + vx * halfV, center[1] + uy * halfU + vy * halfV],
    [center[0] - ux * halfU + vx * halfV, center[1] - uy * halfU + vy * halfV],
  ];

  const longAxis = spanU >= spanV ? [ux, uy] : [vx, vy];
  const angleRad = angleToHalfTurn(Math.atan2(longAxis[1], longAxis[0]));

  return { center, corners, lengthM, widthM, angleRad };
}

/**
 * Metric summary of a polygon footprint.
 *
 * Length/width come from the minimum-area oriented bounding box (rotating
 * calipers on the convex hull), so lengthM >= widthM. The ring may be open or
 * explicitly closed; a repeated final point is ignored.
 *
 * @param {Array<[number, number]>} xyPoints local [east, north] points
 * @returns {{
 *   lengthM: number, widthM: number, areaM2: number, perimeterM: number,
 *   edgeLengths: number[], centroid: [number, number],
 *   angleRad: number, angleDeg: number,
 *   obb: null | { center: [number, number], corners: Array<[number, number]>, lengthM: number, widthM: number, angleRad: number },
 *   pointCount: number
 * }}
 */
export function polygonMetrics(xyPoints) {
  const ring = normalizeRing(xyPoints);
  const edgeLengths = ringEdgeLengths(ring);
  const signedArea = ring.length >= 3 ? ringArea(ring) : 0;
  const obb = orientedBounds(convexHull(ring));

  return {
    lengthM: obb ? obb.lengthM : 0,
    widthM: obb ? obb.widthM : 0,
    areaM2: Math.abs(signedArea),
    perimeterM: edgeLengths.reduce((sum, value) => sum + value, 0),
    edgeLengths,
    centroid: ringCentroid(ring, signedArea),
    angleRad: obb ? obb.angleRad : 0,
    angleDeg: obb ? obb.angleRad * RAD_TO_DEG : 0,
    obb,
    pointCount: ring.length,
  };
}

/* -------------------------------------------------------------------------- */
/* distances                                                                  */
/* -------------------------------------------------------------------------- */

function pointSegmentDistance(px, py, ax, ay, bx, by) {
  const dx = bx - ax;
  const dy = by - ay;
  const lengthSq = dx * dx + dy * dy;
  if (lengthSq < 1e-18) return Math.hypot(px - ax, py - ay);

  let t = ((px - ax) * dx + (py - ay) * dy) / lengthSq;
  t = clamp(t, 0, 1);
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

function pointInRing(px, py, ring) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i, i += 1) {
    const [xi, yi] = ring[i];
    const [xj, yj] = ring[j];
    const intersects = (yi > py) !== (yj > py) &&
      px < ((xj - xi) * (py - yi)) / (yj - yi) + xi;
    if (intersects) inside = !inside;
  }
  return inside;
}

/**
 * Shortest distance from a point to a polygon footprint. Returns 0 when the
 * point is inside the ring.
 */
function pointToRingDistance(px, py, ring) {
  if (ring.length === 0) return Infinity;
  if (ring.length === 1) return Math.hypot(px - ring[0][0], py - ring[0][1]);
  if (ring.length >= 3 && pointInRing(px, py, ring)) return 0;

  let best = Infinity;
  const n = ring.length;
  const edgeCount = n >= 3 ? n : n - 1;
  for (let i = 0; i < edgeCount; i += 1) {
    const a = ring[i];
    const b = ring[(i + 1) % n];
    const distance = pointSegmentDistance(px, py, a[0], a[1], b[0], b[1]);
    if (distance < best) best = distance;
  }
  return best;
}

/* -------------------------------------------------------------------------- */
/* OSM tags                                                                   */
/* -------------------------------------------------------------------------- */

const OSM_TAG_KEYS = ['name', 'building', 'height', 'building:levels'];

function pickOsmTags(tags) {
  const picked = {};
  for (const key of OSM_TAG_KEYS) {
    if (tags[key] !== undefined && tags[key] !== null && String(tags[key]).trim() !== '') {
      picked[key] = String(tags[key]);
    }
  }
  return picked;
}

function parseLevels(raw) {
  if (isNum(raw)) return raw > 0 ? raw : null;
  if (raw === undefined || raw === null) return null;
  const match = String(raw).match(/\d+(?:[.,]\d+)?/);
  if (!match) return null;
  const levels = Number(match[0].replace(',', '.'));
  return Number.isFinite(levels) && levels > 0 ? levels : null;
}

function parseHeightMeters(raw) {
  if (isNum(raw)) return raw > 0 ? raw : null;
  if (raw === undefined || raw === null) return null;

  const text = String(raw).trim().toLowerCase().replace(',', '.');
  if (!text) return null;

  // Feet/inches, e.g. 12'6".
  const feetInches = text.match(/^(\d+(?:\.\d+)?)\s*'\s*(\d+(?:\.\d+)?)?\s*"?$/);
  if (feetInches) {
    const metres = Number(feetInches[1]) * 0.3048 + (Number(feetInches[2]) || 0) * 0.0254;
    return metres > 0 ? metres : null;
  }

  const number = text.match(/-?\d+(?:\.\d+)?/);
  if (!number) return null;
  let metres = Number(number[0]);

  if (/(^|\d)\s*(ft|feet|foot|')/.test(text)) metres *= 0.3048;
  else if (/\bkm\b/.test(text)) metres *= 1000;
  else if (/\bcm\b/.test(text)) metres /= 100;
  else if (/\bmm\b/.test(text)) metres /= 1000;

  return Number.isFinite(metres) && metres > 0 ? metres : null;
}

/* -------------------------------------------------------------------------- */
/* Overpass parsing                                                           */
/* -------------------------------------------------------------------------- */

/**
 * Parse an Overpass JSON response (query shape: way["building"] + recurse
 * nodes) into local metric building polygons.
 *
 * Each result contains an open ring of local [east, north] points, its metric
 * size (length/width from the minimum-area OBB, shoelace area), the shortest
 * distance from the user/origin to the footprint, and a small tag subset.
 *
 * @param {object|string} overpassJson
 * @param {number} originLat user latitude, local (0, 0)
 * @param {number} originLon user longitude
 * @returns {Array<object>}
 */
export function parseOverpassBuildings(overpassJson, originLat, originLon) {
  const data = typeof overpassJson === 'string' ? JSON.parse(overpassJson) : overpassJson;

  if (!data || !Array.isArray(data.elements)) {
    throw new TypeError('parseOverpassBuildings: Overpass yanıtında elements dizisi yok.');
  }
  if (!isNum(originLat) || !isNum(originLon)) {
    throw new TypeError('parseOverpassBuildings: originLat ve originLon sonlu sayı olmalı.');
  }

  const nodes = new Map();
  for (const element of data.elements) {
    if (element && element.type === 'node' && isNum(element.lat) && isNum(element.lon)) {
      nodes.set(element.id, element);
    }
  }

  const buildings = [];

  for (const element of data.elements) {
    if (!element || element.type !== 'way' || !Array.isArray(element.nodes)) continue;
    const tags = element.tags && typeof element.tags === 'object' ? element.tags : null;
    if (!tags || tags.building === undefined || tags.building === null || String(tags.building).trim() === '') {
      continue;
    }

    const points = [];
    for (const nodeId of element.nodes) {
      const node = nodes.get(nodeId);
      if (!node) continue;

      const xy = latLonToLocalMeters(node.lat, node.lon, originLat, originLon);
      const prev = points[points.length - 1];
      if (!prev || Math.hypot(xy[0] - prev[0], xy[1] - prev[1]) > 1e-6) {
        points.push(xy);
      }
    }

    // OSM ways are normally closed (first node === last node); drop the repeat.
    if (points.length > 1) {
      const first = points[0];
      const last = points[points.length - 1];
      if (Math.hypot(first[0] - last[0], first[1] - last[1]) < 1e-6) points.pop();
    }

    if (points.length < 3) continue;

    const metrics = polygonMetrics(points);
    if (!(metrics.areaM2 > 0.01)) continue;

    const levels = parseLevels(tags['building:levels']);
    const taggedHeight = parseHeightMeters(tags.height);
    const name = tags.name !== undefined ? String(tags.name).trim() : '';

    buildings.push({
      id: element.id,
      name: name || null,
      building: String(tags.building),
      heightM: taggedHeight !== null ? taggedHeight : (levels !== null ? levels * 3 : null),
      levels,
      tags: pickOsmTags(tags),
      points,
      centroid: metrics.centroid,
      distanceM: pointToRingDistance(0, 0, points),
      widthM: metrics.widthM,
      lengthM: metrics.lengthM,
      areaM2: metrics.areaM2,
      perimeterM: metrics.perimeterM,
      edgeLengths: metrics.edgeLengths,
      angleRad: metrics.angleRad,
      angleDeg: metrics.angleDeg,
    });
  }

  return buildings;
}

/* -------------------------------------------------------------------------- */
/* geolocation                                                                */
/* -------------------------------------------------------------------------- */

function geolocationError(original, timeoutMs) {
  const code = original && original.code;
  let error;

  if (code === 1) {
    error = errorWithCode(
      'Konum izni verilmedi. Tarayıcı adres çubuğundan bu site için konum iznini açıp yeniden deneyin.',
      'permission-denied',
      original,
    );
  } else if (code === 2) {
    error = errorWithCode(
      'Konum belirlenemedi. GPS sinyali zayıf olabilir; açık alanda yeniden deneyin.',
      'position-unavailable',
      original,
    );
  } else if (code === 3) {
    error = errorWithCode(
      `Konum ${Math.max(1, Math.round(timeoutMs / 1000))} saniye içinde alınamadı. GPS'in açık olduğundan emin olup yeniden deneyin.`,
      'timeout',
      original,
    );
  } else {
    error = errorWithCode(
      original && original.message ? `Konum alınamadı: ${original.message}` : 'Konum alınamadı.',
      'unknown',
      original,
    );
  }

  if (code !== undefined) error.geolocationCode = code;
  return error;
}

function toLocation(position) {
  const coords = position.coords;
  return {
    lat: coords.latitude,
    lon: coords.longitude,
    accuracyM: coords.accuracy,
    altitudeM: isNum(coords.altitude) ? coords.altitude : null,
    headingDeg: isNum(coords.heading) ? coords.heading : null,
    speedMps: isNum(coords.speed) ? coords.speed : null,
    timestamp: position.timestamp,
    coords: {
      latitude: coords.latitude,
      longitude: coords.longitude,
      accuracy: coords.accuracy,
      altitude: isNum(coords.altitude) ? coords.altitude : null,
      altitudeAccuracy: isNum(coords.altitudeAccuracy) ? coords.altitudeAccuracy : null,
      heading: isNum(coords.heading) ? coords.heading : null,
      speed: isNum(coords.speed) ? coords.speed : null,
    },
  };
}

/**
 * Promise wrapper around navigator.geolocation.getCurrentPosition.
 * Rejects with a Turkish Error; error.code is one of
 * 'unsupported' | 'permission-denied' | 'position-unavailable' | 'timeout' | 'unknown'.
 *
 * @param {number} [timeoutMs=8000]
 * @returns {Promise<{lat:number, lon:number, accuracyM:number, altitudeM:number|null,
 *   headingDeg:number|null, speedMps:number|null, timestamp:number, coords:object}>}
 */
export async function getCurrentLocation(timeoutMs = 8000) {
  const timeout = positiveOr(timeoutMs, 8000);
  const geolocation = typeof navigator !== 'undefined' && navigator
    ? navigator.geolocation
    : null;

  if (!geolocation || typeof geolocation.getCurrentPosition !== 'function') {
    throw errorWithCode(
      'Bu tarayıcı konum servisini desteklemiyor. Konum için HTTPS (veya localhost) üzerinden açın ve izin verin.',
      'unsupported',
    );
  }

  return new Promise((resolve, reject) => {
    let settled = false;

    const finish = (callback, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(guard);
      callback(value);
    };

    // Some browsers ignore the geolocation timeout; this is a hard backstop.
    const guard = setTimeout(() => {
      finish(reject, errorWithCode(
        `Konum ${Math.max(1, Math.round(timeout / 1000))} saniye içinde alınamadı. GPS açık mı? Açık alanda yeniden deneyin.`,
        'timeout',
      ));
    }, timeout + 250);

    try {
      geolocation.getCurrentPosition(
        (position) => {
          try {
            finish(resolve, toLocation(position));
          } catch (error) {
            finish(reject, errorWithCode('Konum verisi okunamadı.', 'unknown', error));
          }
        },
        (error) => finish(reject, geolocationError(error, timeout)),
        { enableHighAccuracy: true, timeout, maximumAge: 0 },
      );
    } catch (error) {
      finish(reject, errorWithCode('Konum isteği başlatılamadı.', 'unknown', error));
    }
  });
}

/* -------------------------------------------------------------------------- */
/* Overpass fetching                                                          */
/* -------------------------------------------------------------------------- */

function readLocationObject(value) {
  if (!value || typeof value !== 'object') return null;
  const coords = value.coords && typeof value.coords === 'object' ? value.coords : {};
  const lat = isNum(value.lat)
    ? value.lat
    : (isNum(value.latitude) ? value.latitude : coords.latitude);
  const lon = isNum(value.lon)
    ? value.lon
    : (isNum(value.lng)
      ? value.lng
      : (isNum(value.longitude) ? value.longitude : coords.longitude));
  return isNum(lat) && isNum(lon) ? { lat, lon } : null;
}

function readRadiusOption(opts, fallback) {
  if (!opts) return fallback;
  if (isNum(opts.radiusM)) return opts.radiusM;
  if (isNum(opts.radius)) return opts.radius;
  return fallback;
}

/**
 * Fetch OSM building footprints within radiusM of a coordinate, nearest first.
 *
 * Uses the public Overpass API. Network, HTTP, timeout and JSON failures reject
 * with Turkish Errors carrying error.code ('network' | 'http' | 'timeout' |
 * 'parse' | 'overpass' | 'aborted' | 'unsupported').
 *
 * Also accepts a location object as the first argument, which is convenient
 * after getCurrentLocation():
 *
 *   const gps = await getCurrentLocation();
 *   const list = await fetchNearbyOsmBuildings(gps, { radius: 120 });
 *
 * @param {number|object} lat latitude or a location object
 * @param {number|object} [lon] longitude, or an options object in object form
 * @param {number|object} [radiusM=45]
 * @param {{ timeoutMs?: number, endpoint?: string, fetchImpl?: Function, signal?: AbortSignal }} [options]
 * @returns {Promise<Array<object>>}
 */
export async function fetchNearbyOsmBuildings(lat, lon, radiusM = 45, options = {}) {
  let opts = options && typeof options === 'object' ? options : {};
  let radiusArg = radiusM;

  if (lat && typeof lat === 'object') {
    const location = readLocationObject(lat);
    if (!location) {
      throw new TypeError('fetchNearbyOsmBuildings: konum nesnesinde lat/lon bulunamadı.');
    }
    const second = lon;
    lat = location.lat;
    lon = location.lon;

    if (second && typeof second === 'object') {
      opts = second;
      radiusArg = readRadiusOption(opts, 45);
    } else if (isNum(second)) {
      radiusArg = second;
    } else {
      radiusArg = isNum(radiusM) ? radiusM : readRadiusOption(opts, 45);
    }
  } else if (radiusM && typeof radiusM === 'object') {
    opts = radiusM;
    radiusArg = readRadiusOption(opts, 45);
  }

  if (!isNum(lat) || lat < -90 || lat > 90) {
    throw new TypeError('fetchNearbyOsmBuildings: lat -90 ile 90 arasında olmalı.');
  }
  if (!isNum(lon) || lon < -180 || lon > 180) {
    throw new TypeError('fetchNearbyOsmBuildings: lon -180 ile 180 arasında olmalı.');
  }

  const radius = clamp(positiveOr(radiusArg, 45), 1, 2000);
  const timeoutMs = Math.min(120000, positiveOr(opts.timeoutMs, 20000));
  const endpoint = typeof opts.endpoint === 'string' && opts.endpoint
    ? opts.endpoint
    : OVERPASS_ENDPOINT;
  const fetchImpl = typeof opts.fetchImpl === 'function'
    ? opts.fetchImpl
    : (typeof fetch === 'function' ? fetch : null);

  if (!fetchImpl) {
    throw errorWithCode('Bu ortamda fetch bulunmuyor; Overpass sorgusu yapılamıyor.', 'unsupported');
  }

  const query = [
    `[out:json][timeout:${Math.max(5, Math.ceil(timeoutMs / 1000))}];`,
    `way["building"](around:${radius.toFixed(1)},${lat.toFixed(7)},${lon.toFixed(7)});`,
    'out body;',
    '>;',
    'out skel qt;',
  ].join('\n');

  const controller = new AbortController();
  let timedOut = false;

  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  const externalSignal = opts.signal;
  const onExternalAbort = () => controller.abort();
  if (externalSignal && typeof externalSignal.addEventListener === 'function') {
    if (externalSignal.aborted) controller.abort();
    else externalSignal.addEventListener('abort', onExternalAbort, { once: true });
  }

  const timeoutError = (cause) => errorWithCode(
    `OpenStreetMap (Overpass) sunucusu ${Math.max(1, Math.round(timeoutMs / 1000))} saniye içinde yanıt vermedi. İnterneti kontrol edip yeniden deneyin.`,
    'timeout',
    cause,
  );

  const abortedError = (cause) => {
    const aborted = errorWithCode('Overpass isteği iptal edildi.', 'aborted', cause);
    aborted.name = 'AbortError';
    return aborted;
  };

  // Hard timeout: do not rely on fetch implementations honouring AbortSignal.
  const abortPromise = new Promise((_, reject) => {
    const fail = () => reject(timedOut ? timeoutError() : abortedError());
    if (controller.signal.aborted) fail();
    else controller.signal.addEventListener('abort', fail, { once: true });
  });

  try {
    let response;
    try {
      response = await Promise.race([
        fetchImpl(endpoint, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/x-www-form-urlencoded;charset=UTF-8',
            Accept: 'application/json',
          },
          body: new URLSearchParams({ data: query }).toString(),
          signal: controller.signal,
        }),
        abortPromise,
      ]);
    } catch (error) {
      if (timedOut) throw timeoutError(error);
      if (externalSignal && externalSignal.aborted) throw abortedError(error);
      throw errorWithCode(
        'OpenStreetMap sunucusuna ulaşılamadı. İnternet bağlantınızı kontrol edip yeniden deneyin.',
        'network',
        error,
      );
    }

    if (response && response.ok === false) {
      const status = response.status || 0;
      let hint = '';
      if (status === 429) {
        hint = ' Çok fazla istek gönderildi; birkaç saniye bekleyip yeniden deneyin.';
      } else if (status === 502 || status === 503 || status === 504) {
        hint = ' Sunucu şu anda yoğun; birkaç saniye sonra yeniden deneyin.';
      }
      const httpError = errorWithCode(
        `OpenStreetMap (Overpass) ${status || 'HTTP'} hatası döndürdü.${hint}`,
        'http',
      );
      httpError.status = status;
      throw httpError;
    }

    let json;
    let responseText = null;
    try {
      if (response && typeof response.text === 'function') responseText = await response.text();

      if (responseText !== null) {
        try {
          json = JSON.parse(responseText);
        } catch (parseFailure) {
          if (timedOut) throw timeoutError(parseFailure);
          if (externalSignal && externalSignal.aborted) throw abortedError(parseFailure);

          const errorBlock = responseText.match(/Error<\/strong>\s*:\s*([\s\S]*?)<\/p>/i);
          const plain = (errorBlock ? errorBlock[1] : responseText)
            .replace(/<[^>]*>/g, ' ')
            .replace(/\s+/g, ' ')
            .trim()
            .slice(0, 240);
          if (plain && /(<html|error|busy|timeout|capacity)/i.test(responseText)) {
            throw errorWithCode(`Overpass sunucusu hata döndürdü: ${plain}`, 'parse', parseFailure);
          }
          throw errorWithCode('Overpass yanıtı okunamadı (geçersiz JSON).', 'parse', parseFailure);
        }
      } else if (response && typeof response.json === 'function') {
        json = await response.json();
      } else {
        json = response;
      }
    } catch (error) {
      if (timedOut) throw timeoutError(error);
      if (externalSignal && externalSignal.aborted) throw abortedError(error);
      if (error.code) throw error;
      throw errorWithCode('Overpass yanıtı okunamadı (geçersiz JSON).', 'parse', error);
    }

    if (json && typeof json.remark === 'string' &&
        (!Array.isArray(json.elements) || json.elements.length === 0)) {
      throw errorWithCode(
        `Overpass sorgusu tamamlanamadı: ${String(json.remark).slice(0, 300)}`,
        'overpass',
      );
    }

    let buildings;
    try {
      buildings = parseOverpassBuildings(json, lat, lon);
    } catch (error) {
      throw errorWithCode('Overpass yanıtı beklenen bina biçiminde değil.', 'parse', error);
    }

    return buildings.sort((a, b) => a.distanceM - b.distanceM || a.id - b.id);
  } catch (error) {
    if (timedOut && error.code !== 'timeout') throw timeoutError(error);
    throw error;
  } finally {
    clearTimeout(timer);
    if (externalSignal && typeof externalSignal.removeEventListener === 'function') {
      externalSignal.removeEventListener('abort', onExternalAbort);
    }
  }
}

/* -------------------------------------------------------------------------- */
/* IMU                                                                        */
/* -------------------------------------------------------------------------- */

/**
 * Rotation matrix for W3C device orientation (intrinsic Z-X'-Y''), returning
 * the device axes expressed in world ENU coordinates.
 */
function deviceBasis(alphaDeg, betaDeg, gammaDeg) {
  const a = alphaDeg * DEG_TO_RAD;
  const b = betaDeg * DEG_TO_RAD;
  const g = gammaDeg * DEG_TO_RAD;
  const cA = Math.cos(a);
  const sA = Math.sin(a);
  const cB = Math.cos(b);
  const sB = Math.sin(b);
  const cG = Math.cos(g);
  const sG = Math.sin(g);

  return {
    // Columns of R = Rz(alpha) * Rx(beta) * Ry(gamma).
    right: [cA * cG - sA * sB * sG, cG * sA + cA * sB * sG, -cB * sG],
    up: [-cB * sA, cA * cB, sB],
    back: [cA * sG + cG * sA * sB, sA * sG - cA * cG * sB, cB * cG],
  };
}

/**
 * Camera pose from the device basis. Heading is compass-style (0 north,
 * 90 east). Pitch is positive when looking up. Roll is positive when the
 * device's right side is banked downward.
 */
function cameraPose(alphaDeg, betaDeg, gammaDeg) {
  const { right, up, back } = deviceBasis(alphaDeg, betaDeg, gammaDeg);

  // The rear camera looks along -Z (device coordinates).
  const forward = [-back[0], -back[1], -back[2]];
  const pitchDeg = Math.asin(clamp(forward[2], -1, 1)) * RAD_TO_DEG;

  let headingDeg = null;
  const forwardHorizontal = Math.hypot(forward[0], forward[1]);
  if (forwardHorizontal > 1e-3) {
    headingDeg = wrap360(Math.atan2(forward[0], forward[1]) * RAD_TO_DEG);
  } else {
    const topHorizontal = Math.hypot(up[0], up[1]);
    if (topHorizontal > 1e-3) {
      headingDeg = wrap360(Math.atan2(up[0], up[1]) * RAD_TO_DEG);
    }
  }

  const rollDeg = Math.atan2(-right[2], up[2]) * RAD_TO_DEG;
  return { pitchDeg, rollDeg, headingDeg };
}

function smoothScalar(previous, next, dtMs, tauMs) {
  if (!isNum(previous) || tauMs <= 0 || dtMs <= 0) return next;
  const alpha = 1 - Math.exp(-dtMs / tauMs);
  return previous + (next - previous) * alpha;
}

function smoothAngle(previous, next, dtMs, tauMs) {
  if (!isNum(previous) || tauMs <= 0 || dtMs <= 0) return wrap360(next);
  const delta = ((next - previous + 540) % 360) - 180;
  const alpha = 1 - Math.exp(-dtMs / tauMs);
  return wrap360(previous + delta * alpha);
}

/**
 * Device orientation + motion tracker.
 *
 * Estimates camera pitch/roll/heading and a rough walking distance from step
 * peaks (step count * stepLengthM). It never touches sensor APIs until start()
 * is called, so importing this module in Node.js is safe.
 *
 * iOS requires a user gesture for sensor permission. Call start() directly
 * from a tap handler (do not await something else first):
 *
 *   const imu = new ImuTracker({ onUpdate: (state) => render(state) });
 *   button.addEventListener('click', () => imu.start());
 *
 * `headingSource` is 'webkit-compass' (absolute), 'absolute', 'relative'
 * (alpha is relative to the initial pose, not north) or 'none'.
 */
export class ImuTracker {
  constructor(options = {}) {
    const opts = options || {};

    this.stepLengthM = positiveOr(opts.stepLengthM, 0.72);
    this.smoothingMs = nonNegativeOr(opts.smoothingMs, 120);
    this.notifyIntervalMs = nonNegativeOr(opts.notifyIntervalMs, 100);
    this.stepThresholdMps2 = positiveOr(opts.stepThresholdMps2, 1.25);
    this.stepReleaseMps2 = clamp(
      positiveOr(opts.stepReleaseMps2, 0.5),
      0,
      this.stepThresholdMps2 * 0.9,
    );
    this.minStepIntervalMs = positiveOr(opts.minStepIntervalMs, 280);
    this.maxStepIntervalMs = positiveOr(opts.maxStepIntervalMs, 2000);
    this.onUpdate = typeof opts.onUpdate === 'function' ? opts.onUpdate : null;

    this._onOrientation = this._onOrientation.bind(this);
    this._onMotion = this._onMotion.bind(this);

    this._active = false;
    this._listeners = [];
    this._permission = null;

    this._orientationAvailable = false;
    this._motionAvailable = false;
    this._lastAbsoluteAt = 0;
    this._lastOrientationAt = 0;

    this._alphaDeg = null;
    this._betaDeg = null;
    this._gammaDeg = null;
    this._pitchDeg = null;
    this._rollDeg = null;
    this._headingDeg = null;
    this._headingSource = 'none';
    this._compassAccuracyDeg = null;
    this._hasPose = false;

    this._steps = 0;
    this._lastStepAt = null;
    this._previousStepAt = null;
    this._stepIntervals = [];
    this._cadenceSpm = 0;
    this._stepArmed = true;
    this._gravity = null;
    this._lastMotionAt = 0;

    this._lastEmitAt = 0;
  }

  /** True when the browser exposes device orientation events. */
  static isOrientationSupported() {
    return typeof window !== 'undefined' &&
      ('DeviceOrientationEvent' in window || 'ondeviceorientation' in window);
  }

  /** True when the browser exposes device motion events. */
  static isMotionSupported() {
    return typeof window !== 'undefined' &&
      ('DeviceMotionEvent' in window || 'ondevicemotion' in window);
  }

  static isSupported() {
    return ImuTracker.isOrientationSupported() || ImuTracker.isMotionSupported();
  }

  /** Instance alias, convenient for UI feature probes. */
  isSupported() {
    return ImuTracker.isSupported();
  }

  /**
   * iOS 13+ permission helper. Requests orientation and motion permission in
   * the same user gesture and resolves with their statuses; it does not throw
   * on denial so callers can decide what to do.
   *
   * @returns {Promise<{ orientation: 'granted'|'denied'|'unsupported',
   *   motion: 'granted'|'denied'|'unsupported', required: boolean }>}
   */
  static async requestPermission() {
    const result = {
      orientation: ImuTracker.isOrientationSupported() ? 'granted' : 'unsupported',
      motion: ImuTracker.isMotionSupported() ? 'granted' : 'unsupported',
      required: false,
    };

    if (typeof window === 'undefined') return result;

    const jobs = [];
    const schedule = (key, Constructor) => {
      if (Constructor && typeof Constructor.requestPermission === 'function') {
        result.required = true;
        try {
          // Start both requests synchronously, before awaiting either one, so
          // iOS still sees the original user gesture.
          jobs.push([key, Constructor.requestPermission()]);
        } catch (error) {
          result[key] = 'denied';
        }
      }
    };

    schedule('orientation', window.DeviceOrientationEvent);
    schedule('motion', window.DeviceMotionEvent);

    for (const [key, promise] of jobs) {
      try {
        const status = await promise;
        if (status !== 'granted') result[key] = 'denied';
      } catch (error) {
        result[key] = 'denied';
      }
    }

    return result;
  }

  /** Instance alias for ImuTracker.requestPermission(). */
  requestPermission() {
    return ImuTracker.requestPermission();
  }

  /**
   * Request permissions (when needed) and attach sensor listeners.
   * Resolves with a state snapshot.
   */
  async start() {
    if (this._active) return this.getState();

    if (typeof window === 'undefined') {
      throw errorWithCode('Sensörler yalnızca tarayıcıda çalışır.', 'unsupported');
    }
    if (!ImuTracker.isSupported()) {
      throw errorWithCode(
        'Bu tarayıcı veya cihaz hareket/yön sensörlerini desteklemiyor.',
        'unsupported',
      );
    }

    this._permission = await ImuTracker.requestPermission();

    const orientationAllowed = ImuTracker.isOrientationSupported() &&
      this._permission.orientation !== 'denied';
    const motionAllowed = ImuTracker.isMotionSupported() &&
      this._permission.motion !== 'denied';

    if (!orientationAllowed && !motionAllowed) {
      throw errorWithCode(
        'Sensör izni verilmedi. Tarayıcı ayarlarından hareket ve yön erişimine izin verin.',
        'permission-denied',
      );
    }

    const add = (type, handler) => {
      window.addEventListener(type, handler);
      this._listeners.push([type, handler]);
    };

    if (orientationAllowed) {
      add('deviceorientation', this._onOrientation);
      // Android Chrome exposes absolute compass alpha here; the handler lets
      // absolute events win over relative ones while both listeners exist.
      if ('ondeviceorientationabsolute' in window) {
        add('deviceorientationabsolute', this._onOrientation);
      }
    }
    if (motionAllowed) add('devicemotion', this._onMotion);

    this._active = true;
    this._lastEmitAt = 0;
    this._emit(Date.now(), true);
    return this.getState();
  }

  /** Detach all listeners. Accumulated distance is kept; call reset() to clear. */
  stop() {
    if (typeof window !== 'undefined') {
      for (const [type, handler] of this._listeners) {
        window.removeEventListener(type, handler);
      }
    }
    this._listeners = [];
    this._active = false;
    return this.getState();
  }

  /** Clear pose, step count, cadence and gravity estimate. */
  reset() {
    this._orientationAvailable = false;
    this._motionAvailable = false;
    this._lastAbsoluteAt = 0;
    this._lastOrientationAt = 0;

    this._alphaDeg = null;
    this._betaDeg = null;
    this._gammaDeg = null;
    this._pitchDeg = null;
    this._rollDeg = null;
    this._headingDeg = null;
    this._headingSource = 'none';
    this._compassAccuracyDeg = null;
    this._hasPose = false;

    this._steps = 0;
    this._lastStepAt = null;
    this._previousStepAt = null;
    this._stepIntervals = [];
    this._cadenceSpm = 0;
    this._stepArmed = true;
    this._gravity = null;
    this._lastMotionAt = 0;

    this._lastEmitAt = 0;
    this._emit(Date.now(), true);
    return this.getState();
  }

  /** Reset only the step counter/distance, keeping orientation tracking. */
  resetDistance() {
    this._steps = 0;
    this._lastStepAt = null;
    this._previousStepAt = null;
    this._stepIntervals = [];
    this._cadenceSpm = 0;
    this._stepArmed = true;
    this._emit(Date.now(), true);
    return this.getState();
  }

  get active() {
    return this._active;
  }

  get pitchDeg() {
    return this._pitchDeg;
  }

  get rollDeg() {
    return this._rollDeg;
  }

  get headingDeg() {
    return this._headingDeg;
  }

  get headingSource() {
    return this._headingSource;
  }

  get steps() {
    return this._steps;
  }

  get walkingDistanceM() {
    return this._steps * this.stepLengthM;
  }

  /** Alias used in state snapshots. */
  get distanceM() {
    return this.walkingDistanceM;
  }

  /** Immutable snapshot suitable for UI rendering. */
  getState() {
    return {
      active: this._active,
      orientationAvailable: this._orientationAvailable,
      motionAvailable: this._motionAvailable,
      permission: this._permission ? { ...this._permission } : null,

      pitchDeg: this._pitchDeg,
      rollDeg: this._rollDeg,
      headingDeg: this._headingDeg,
      headingSource: this._headingSource,
      compassAccuracyDeg: this._compassAccuracyDeg,
      alphaDeg: this._alphaDeg,
      betaDeg: this._betaDeg,
      gammaDeg: this._gammaDeg,

      steps: this._steps,
      distanceM: this.walkingDistanceM,
      cadenceSpm: this._cadenceSpm,
      lastStepAt: this._lastStepAt,
    };
  }

  _emit(now, force = false) {
    if (typeof this.onUpdate !== 'function') return;
    if (!force && this._lastEmitAt && now - this._lastEmitAt < this.notifyIntervalMs) return;
    this._lastEmitAt = now;
    try {
      this.onUpdate(this.getState());
    } catch (error) {
      // A failing UI callback must not stop the sensor listeners.
    }
  }

  _onOrientation(event) {
    const now = Date.now();

    if (event.type === 'deviceorientationabsolute') {
      if (isNum(event.alpha)) this._lastAbsoluteAt = now;
    } else if (this._lastAbsoluteAt && now - this._lastAbsoluteAt < 1000) {
      // A relative event should not overwrite the absolute compass pose.
      return;
    }

    this._orientationAvailable = true;

    const alpha = isNum(event.alpha) ? event.alpha : null;
    const beta = isNum(event.beta) ? event.beta : null;
    const gamma = isNum(event.gamma) ? event.gamma : null;
    this._alphaDeg = alpha;
    this._betaDeg = beta;
    this._gammaDeg = gamma;

    const pose = alpha !== null && beta !== null && gamma !== null
      ? cameraPose(alpha, beta, gamma)
      : null;

    const compassHeading = isNum(event.webkitCompassHeading) && event.webkitCompassHeading >= 0
      ? wrap360(event.webkitCompassHeading)
      : null;
    this._compassAccuracyDeg = isNum(event.webkitCompassAccuracy) && event.webkitCompassAccuracy >= 0
      ? event.webkitCompassAccuracy
      : null;

    let heading = compassHeading;
    let headingSource = compassHeading !== null ? 'webkit-compass' : null;
    if (heading === null && pose && pose.headingDeg !== null) {
      heading = pose.headingDeg;
      headingSource = event.absolute === true ? 'absolute' : 'relative';
    }

    const dt = this._lastOrientationAt ? Math.max(0, now - this._lastOrientationAt) : 0;
    const gap = !this._lastOrientationAt || dt > 2000;

    if (pose) {
      if (!this._hasPose || gap) {
        this._pitchDeg = pose.pitchDeg;
        this._rollDeg = pose.rollDeg;
        this._hasPose = true;
      } else {
        this._pitchDeg = smoothScalar(this._pitchDeg, pose.pitchDeg, dt, this.smoothingMs);
        this._rollDeg = smoothScalar(this._rollDeg, pose.rollDeg, dt, this.smoothingMs);
      }
    }

    if (heading !== null) {
      const sourceChanged = this._headingSource !== headingSource;
      if (this._headingDeg === null || gap || sourceChanged) {
        this._headingDeg = wrap360(heading);
      } else {
        this._headingDeg = smoothAngle(this._headingDeg, heading, dt, this.smoothingMs);
      }
      this._headingSource = headingSource;
    }

    this._lastOrientationAt = now;
    this._emit(now);
  }

  _onMotion(event) {
    this._motionAvailable = true;

    const now = Date.now();
    const dt = this._lastMotionAt ? Math.max(0.001, (now - this._lastMotionAt) / 1000) : 0.016;
    this._lastMotionAt = now;

    let linear = null;
    const acceleration = event.acceleration;
    const hasLinearAcceleration = acceleration &&
      isNum(acceleration.x) && isNum(acceleration.y) && isNum(acceleration.z) &&
      (Math.abs(acceleration.x) + Math.abs(acceleration.y) + Math.abs(acceleration.z) > 1e-9);

    if (hasLinearAcceleration) {
      linear = [acceleration.x, acceleration.y, acceleration.z];
    } else {
      const sample = event.accelerationIncludingGravity;
      if (sample && isNum(sample.x) && isNum(sample.y) && isNum(sample.z)) {
        const values = [sample.x, sample.y, sample.z];
        if (!this._gravity) {
          this._gravity = values.slice();
          return; // first sample only initialises the gravity estimate
        }

        const lowPass = 1 - Math.exp(-dt / 0.35);
        for (let i = 0; i < 3; i += 1) {
          this._gravity[i] += (values[i] - this._gravity[i]) * lowPass;
        }
        linear = [
          values[0] - this._gravity[0],
          values[1] - this._gravity[1],
          values[2] - this._gravity[2],
        ];
      } else if (acceleration &&
          isNum(acceleration.x) && isNum(acceleration.y) && isNum(acceleration.z)) {
        linear = [acceleration.x, acceleration.y, acceleration.z];
      } else {
        return;
      }
    }

    const magnitude = Math.hypot(linear[0], linear[1], linear[2]);

    if (magnitude >= this.stepThresholdMps2) {
      if (this._stepArmed) {
        this._stepArmed = false;

        const sinceLast = this._lastStepAt === null ? Infinity : now - this._lastStepAt;
        if (sinceLast >= this.minStepIntervalMs) {
          this._steps += 1;
          this._lastStepAt = now;

          if (this._previousStepAt !== null && sinceLast <= this.maxStepIntervalMs) {
            this._stepIntervals.push(sinceLast);
            if (this._stepIntervals.length > 8) this._stepIntervals.shift();
            const mean = this._stepIntervals.reduce((sum, value) => sum + value, 0) /
              this._stepIntervals.length;
            this._cadenceSpm = mean > 0 ? 60000 / mean : 0;
          } else {
            this._stepIntervals = [];
            this._cadenceSpm = 0;
          }
          this._previousStepAt = now;

          this._emit(now, true);
        }
      }
    } else if (magnitude <= this.stepReleaseMps2) {
      this._stepArmed = true;
    }
  }
}
