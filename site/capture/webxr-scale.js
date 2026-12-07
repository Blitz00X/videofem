// webxr-scale.js — WebXR immersive-ar trajectory tracker & scale alignment (browser + Node.js ESM)

/**
 * Normalize a point or pose-like input into [x, y, z], or null if invalid.
 * Supports { x, y, z }, [x, y, z], { pos: ... }, and { position: ... }.
 *
 * @param {unknown} item
 * @returns {[number, number, number] | null}
 */
function extractPoint3(item) {
  if (!item || typeof item !== 'object') return null;

  const src = item.pos ?? item.position ?? item;
  let x;
  let y;
  let z;

  if (Array.isArray(src) || ArrayBuffer.isView(src)) {
    if (src.length < 3) return null;
    x = Number(src[0]);
    y = Number(src[1]);
    z = Number(src[2]);
  } else if (typeof src === 'object') {
    x = Number(src.x);
    y = Number(src.y);
    z = Number(src.z);
  } else {
    return null;
  }

  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
    return null;
  }
  return [x, y, z];
}

/**
 * Extract finite numeric timestamp if present on an item.
 *
 * @param {unknown} item
 * @returns {number | null}
 */
function extractTime(item) {
  if (!item || typeof item !== 'object' || Array.isArray(item)) return null;
  const t = item.t ?? item.time ?? item.timestamp;
  return typeof t === 'number' && Number.isFinite(t) ? t : null;
}

/**
 * Compute median of a non-empty numeric array (does not mutate input).
 *
 * @param {number[]} values
 * @returns {number}
 */
function median(values) {
  if (!values.length) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1
    ? sorted[mid]
    : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

/**
 * Check whether WebXR 'immersive-ar' sessions are supported in this environment.
 * Safe to call in Node.js or browsers without navigator.xr.
 *
 * @returns {Promise<boolean>}
 */
export async function checkWebXRSupport() {
  try {
    if (typeof navigator === 'undefined' || !navigator?.xr?.isSessionSupported) {
      return false;
    }
    return Boolean(await navigator.xr.isSessionSupported('immersive-ar'));
  } catch {
    return false;
  }
}

/**
 * Compute total 3D polyline path length in meters from poses or 3D points.
 *
 * @param {Array<{pos?: number[]|object, position?: number[]|object, x?: number, y?: number, z?: number}|number[]>} poses
 * @returns {number}
 */
export function computePathLength(poses) {
  if (!Array.isArray(poses) || poses.length < 2) return 0;

  let total = 0;
  let prev = null;

  for (let i = 0; i < poses.length; i++) {
    const pt = extractPoint3(poses[i]);
    if (!pt) continue;
    if (prev) {
      total += Math.hypot(pt[0] - prev[0], pt[1] - prev[1], pt[2] - prev[2]);
    }
    prev = pt;
  }

  return total;
}

/**
 * Compute axis-aligned 3D bounding box of a trajectory.
 *
 * @param {Array<{pos?: number[]|object, position?: number[]|object, x?: number, y?: number, z?: number}|number[]>} poses
 * @returns {{
 *   min: { x: number, y: number, z: number },
 *   max: { x: number, y: number, z: number },
 *   size: { x: number, y: number, z: number },
 *   extents: [number, number, number],
 *   diagonal: number
 * }}
 */
export function computeTrajectoryBBox(poses) {
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;
  let count = 0;

  if (Array.isArray(poses)) {
    for (let i = 0; i < poses.length; i++) {
      const pt = extractPoint3(poses[i]);
      if (!pt) continue;
      count++;
      if (pt[0] < minX) minX = pt[0];
      if (pt[1] < minY) minY = pt[1];
      if (pt[2] < minZ) minZ = pt[2];
      if (pt[0] > maxX) maxX = pt[0];
      if (pt[1] > maxY) maxY = pt[1];
      if (pt[2] > maxZ) maxZ = pt[2];
    }
  }

  if (count === 0) {
    return {
      min: { x: 0, y: 0, z: 0 },
      max: { x: 0, y: 0, z: 0 },
      size: { x: 0, y: 0, z: 0 },
      extents: [0, 0, 0],
      diagonal: 0,
    };
  }

  const dx = maxX - minX;
  const dy = maxY - minY;
  const dz = maxZ - minZ;

  return {
    min: { x: minX, y: minY, z: minZ },
    max: { x: maxX, y: maxY, z: maxZ },
    size: { x: dx, y: dy, z: dz },
    extents: [dx, dy, dz],
    diagonal: Math.hypot(dx, dy, dz),
  };
}

/**
 * Pair SfM and WebXR trajectories into corresponding [p, q] 3D points.
 * Uses direct index pairing when lengths match, timestamp interpolation when
 * both trajectories carry timestamps with differing lengths, or min-length truncation.
 *
 * @param {Array} sfmPoints
 * @param {Array} xrPoints
 * @returns {Array<[[number, number, number], [number, number, number]]>}
 */
function pairTrajectories(sfmPoints, xrPoints) {
  if (!Array.isArray(sfmPoints) || !Array.isArray(xrPoints)) return [];
  if (sfmPoints.length === 0 || xrPoints.length === 0) return [];

  if (sfmPoints.length === xrPoints.length) {
    const pairs = [];
    for (let i = 0; i < sfmPoints.length; i++) {
      const p = extractPoint3(sfmPoints[i]);
      const q = extractPoint3(xrPoints[i]);
      if (p && q) pairs.push([p, q]);
    }
    return pairs;
  }

  const sfmTimed = [];
  for (let i = 0; i < sfmPoints.length; i++) {
    const p = extractPoint3(sfmPoints[i]);
    const t = extractTime(sfmPoints[i]);
    if (p && t !== null) sfmTimed.push({ p, t });
  }

  const xrTimed = [];
  for (let i = 0; i < xrPoints.length; i++) {
    const q = extractPoint3(xrPoints[i]);
    const t = extractTime(xrPoints[i]);
    if (q && t !== null) xrTimed.push({ q, t });
  }

  if (sfmTimed.length >= 2 && xrTimed.length >= 2 &&
      sfmTimed.length === sfmPoints.length && xrTimed.length === xrPoints.length) {
    xrTimed.sort((a, b) => a.t - b.t);
    const pairs = [];
    let j = 0;
    for (let i = 0; i < sfmTimed.length; i++) {
      const { p, t } = sfmTimed[i];
      if (t < xrTimed[0].t || t > xrTimed[xrTimed.length - 1].t) continue;
      while (j + 1 < xrTimed.length && xrTimed[j + 1].t < t) j++;
      const a = xrTimed[j];
      const b = xrTimed[Math.min(j + 1, xrTimed.length - 1)];
      const dt = b.t - a.t;
      const alpha = dt > 1e-12 ? (t - a.t) / dt : 0;
      const q = [
        a.q[0] + alpha * (b.q[0] - a.q[0]),
        a.q[1] + alpha * (b.q[1] - a.q[1]),
        a.q[2] + alpha * (b.q[2] - a.q[2]),
      ];
      pairs.push([p, q]);
    }
    if (pairs.length >= 2) return pairs;
  }

  const n = Math.min(sfmPoints.length, xrPoints.length);
  const pairs = [];
  for (let i = 0; i < n; i++) {
    const p = extractPoint3(sfmPoints[i]);
    const q = extractPoint3(xrPoints[i]);
    if (p && q) pairs.push([p, q]);
  }
  return pairs;
}

/**
 * Largest eigenvector of a 4x4 symmetric matrix via Jacobi rotations.
 * Used for Horn's unit-quaternion SO(3) alignment without external deps.
 *
 * @param {number[][]} mat 4x4 symmetric matrix (will be cloned)
 * @returns {[number, number, number, number]} unit eigenvector [w, x, y, z]
 */
function maxEigenvector4(mat) {
  const a = mat.map((row) => row.slice());
  const v = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ];

  for (let sweep = 0; sweep < 25; sweep++) {
    let maxOff = 0;
    let p = 0;
    let q = 1;
    for (let i = 0; i < 4; i++) {
      for (let j = i + 1; j < 4; j++) {
        const val = Math.abs(a[i][j]);
        if (val > maxOff) {
          maxOff = val;
          p = i;
          q = j;
        }
      }
    }
    if (maxOff < 1e-15) break;

    const app = a[p][p];
    const aqq = a[q][q];
    const apq = a[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0
      ? 1 / (tau + Math.sqrt(1 + tau * tau))
      : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    a[p][p] = app - t * apq;
    a[q][q] = aqq + t * apq;
    a[p][q] = 0;
    a[q][p] = 0;

    for (let k = 0; k < 4; k++) {
      if (k === p || k === q) continue;
      const akp = a[k][p];
      const akq = a[k][q];
      a[k][p] = c * akp - s * akq;
      a[p][k] = a[k][p];
      a[k][q] = s * akp + c * akq;
      a[q][k] = a[k][q];
    }

    for (let k = 0; k < 4; k++) {
      const vkp = v[k][p];
      const vkq = v[k][q];
      v[k][p] = c * vkp - s * vkq;
      v[k][q] = s * vkp + c * vkq;
    }
  }

  let bestIdx = 0;
  for (let i = 1; i < 4; i++) {
    if (a[i][i] > a[bestIdx][bestIdx]) bestIdx = i;
  }
  const quat = [v[0][bestIdx], v[1][bestIdx], v[2][bestIdx], v[3][bestIdx]];
  const norm = Math.hypot(quat[0], quat[1], quat[2], quat[3]);
  return norm > 0 ? quat.map((c) => c / norm) : [1, 0, 0, 0];
}

/**
 * Convert unit quaternion [w, x, y, z] to 3x3 rotation matrix.
 *
 * @param {[number, number, number, number]} quat
 * @returns {number[][]}
 */
function quatToMatrix3([w, x, y, z]) {
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ];
}

/**
 * Fit Sim(3) transform (scale, R, t) mapping p -> q on the specified index subset.
 * Uses centered RMS scale + Horn's closed-form SO(3) rotation.
 *
 * @param {Array<[[number, number, number], [number, number, number]]>} pairs
 * @param {number[]} indices
 * @returns {{ scale: number, R: number[][], t: [number, number, number], rmsP: number } | null}
 */
function fitSim3Subset(pairs, indices) {
  const m = indices.length;
  if (m < 2) return null;

  let px = 0, py = 0, pz = 0;
  let qx = 0, qy = 0, qz = 0;
  for (let k = 0; k < m; k++) {
    const [p, q] = pairs[indices[k]];
    px += p[0]; py += p[1]; pz += p[2];
    qx += q[0]; qy += q[1]; qz += q[2];
  }
  px /= m; py /= m; pz /= m;
  qx /= m; qy /= m; qz /= m;

  let sumP2 = 0;
  let sumQ2 = 0;
  let sxx = 0, sxy = 0, sxz = 0;
  let syx = 0, syy = 0, syz = 0;
  let szx = 0, szy = 0, szz = 0;

  for (let k = 0; k < m; k++) {
    const [p, q] = pairs[indices[k]];
    const dpx = p[0] - px;
    const dpy = p[1] - py;
    const dpz = p[2] - pz;
    const dqx = q[0] - qx;
    const dqy = q[1] - qy;
    const dqz = q[2] - qz;

    sumP2 += dpx * dpx + dpy * dpy + dpz * dpz;
    sumQ2 += dqx * dqx + dqy * dqy + dqz * dqz;

    sxx += dpx * dqx; sxy += dpx * dqy; sxz += dpx * dqz;
    syx += dpy * dqx; syy += dpy * dqy; syz += dpy * dqz;
    szx += dpz * dqx; szy += dpz * dqy; szz += dpz * dqz;
  }

  if (sumP2 <= 1e-18 || sumQ2 <= 1e-18) return null;

  const hornN = [
    [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
    [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
    [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
    [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
  ];

  const quat = maxEigenvector4(hornN);
  const R = quatToMatrix3(quat);
  const scale = Math.sqrt(sumQ2 / sumP2);

  const rx = R[0][0] * px + R[0][1] * py + R[0][2] * pz;
  const ry = R[1][0] * px + R[1][1] * py + R[1][2] * pz;
  const rz = R[2][0] * px + R[2][1] * py + R[2][2] * pz;

  const t = [
    qx - scale * rx,
    qy - scale * ry,
    qz - scale * rz,
  ];

  return { scale, R, t, rmsP: Math.sqrt(sumP2 / m) };
}

/**
 * Compute per-pair Euclidean residuals ||q - (scale * R * p + t)|| in meters.
 *
 * @param {Array<[[number, number, number], [number, number, number]]>} pairs
 * @param {{ scale: number, R: number[][], t: [number, number, number] }} fit
 * @returns {number[]}
 */
function computeResiduals(pairs, { scale, R, t }) {
  const errs = new Array(pairs.length);
  for (let i = 0; i < pairs.length; i++) {
    const [p, q] = pairs[i];
    const ex = scale * (R[0][0] * p[0] + R[0][1] * p[1] + R[0][2] * p[2]) + t[0] - q[0];
    const ey = scale * (R[1][0] * p[0] + R[1][1] * p[1] + R[1][2] * p[2]) + t[1] - q[1];
    const ez = scale * (R[2][0] * p[0] + R[2][1] * p[1] + R[2][2] * p[2]) + t[2] - q[2];
    errs[i] = Math.hypot(ex, ey, ez);
  }
  return errs;
}

/**
 * Robustly estimate scale (meters per SfM unit) between an SfM trajectory and
 * a WebXR trajectory using 1D RANSAC/trimmed pairwise distance ratios followed
 * by iterative centered-RMS + Horn SO(3) outlier rejection.
 *
 * @param {Array} sfmPoints
 * @param {Array} xrPoints
 * @returns {{ scale: number | null, rmseM: number | null, inlierRatio: number, nPairs: number }}
 */
export function alignScaleFromTrajectories(sfmPoints, xrPoints) {
  const pairs = pairTrajectories(sfmPoints, xrPoints);
  const nPairs = pairs.length;

  if (nPairs < 2) {
    return { scale: null, rmseM: null, inlierRatio: 0, nPairs };
  }

  // Subsample deterministically for pairwise ratio consensus if trajectory is long.
  const maxSample = 140;
  const sampleIdx = [];
  if (nPairs <= maxSample) {
    for (let i = 0; i < nPairs; i++) sampleIdx.push(i);
  } else {
    for (let k = 0; k < maxSample; k++) {
      sampleIdx.push(Math.floor((k * (nPairs - 1)) / (maxSample - 1)));
    }
  }

  const ratios = [];
  const perPointRatios = new Map();
  for (const idx of sampleIdx) perPointRatios.set(idx, []);

  for (let a = 0; a < sampleIdx.length; a++) {
    const ia = sampleIdx[a];
    const [pa, qa] = pairs[ia];
    for (let b = a + 1; b < sampleIdx.length; b++) {
      const ib = sampleIdx[b];
      const [pb, qb] = pairs[ib];
      const dSfm = Math.hypot(pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]);
      const dXr = Math.hypot(qa[0] - qb[0], qa[1] - qb[1], qa[2] - qb[2]);
      if (dSfm > 1e-6 && dXr > 1e-9) {
        const r = dXr / dSfm;
        ratios.push(r);
        perPointRatios.get(ia).push(r);
        perPointRatios.get(ib).push(r);
      }
    }
  }

  if (ratios.length === 0) {
    return { scale: null, rmseM: null, inlierRatio: 0, nPairs };
  }

  // 1D RANSAC consensus in log-ratio space to resist heavy outlier contamination.
  const logRatios = ratios.map((r) => Math.log(r)).sort((a, b) => a - b);
  const logTol = Math.log(1.15); // +/- 15% ratio band
  const candidateStep = Math.max(1, Math.floor(logRatios.length / 80));

  let bestLogCenter = logRatios[logRatios.length >> 1];
  let bestCount = -1;
  let bestErrSum = Infinity;

  for (let k = 0; k < logRatios.length; k += candidateStep) {
    const center = logRatios[k];
    let count = 0;
    let errSum = 0;
    for (let m = 0; m < logRatios.length; m++) {
      const diff = Math.abs(logRatios[m] - center);
      if (diff <= logTol) {
        count++;
        errSum += diff;
      }
    }
    if (count > bestCount || (count === bestCount && errSum < bestErrSum)) {
      bestCount = count;
      bestErrSum = errSum;
      bestLogCenter = center;
    }
  }

  const consensusLogs = [];
  for (let m = 0; m < logRatios.length; m++) {
    if (Math.abs(logRatios[m] - bestLogCenter) <= logTol) {
      consensusLogs.push(logRatios[m]);
    }
  }
  const initialScale = Math.exp(median(consensusLogs.length ? consensusLogs : logRatios));

  // Initial point-level filter using consistency with initialScale.
  let activeIndices = [];
  if (nPairs > 3) {
    for (let i = 0; i < nPairs; i++) {
      const [pi, qi] = pairs[i];
      let hits = 0;
      let valid = 0;
      for (let a = 0; a < sampleIdx.length; a++) {
        const j = sampleIdx[a];
        if (j === i) continue;
        const [pj, qj] = pairs[j];
        const dSfm = Math.hypot(pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2]);
        const dXr = Math.hypot(qi[0] - qj[0], qi[1] - qj[1], qi[2] - qj[2]);
        if (dSfm > 1e-6 && dXr > 1e-9) {
          valid++;
          const rel = Math.abs(dXr / dSfm - initialScale) / initialScale;
          if (rel <= 0.25) hits++;
        }
      }
      if (valid === 0 || hits / valid >= 0.4) {
        activeIndices.push(i);
      }
    }
  }

  if (activeIndices.length < Math.min(3, nPairs)) {
    activeIndices = Array.from({ length: nPairs }, (_, i) => i);
  }

  // Iterative centered-RMS + Horn SO(3) refinement with MAD residual trimming.
  let fit = fitSim3Subset(pairs, activeIndices);
  if (!fit) {
    return { scale: initialScale, rmseM: null, inlierRatio: 0, nPairs };
  }

  for (let iter = 0; iter < 3; iter++) {
    const errs = computeResiduals(pairs, fit);
    const medErr = median(errs);
    const mad = medErr * 1.4826;
    const minBand = Math.max(0.02 * fit.scale * fit.rmsP, 0.02);
    const threshold = Math.max(3.5 * mad, minBand);

    const nextIndices = [];
    for (let i = 0; i < nPairs; i++) {
      if (errs[i] <= threshold) nextIndices.push(i);
    }

    if (nextIndices.length < Math.min(3, nPairs)) break;
    if (nextIndices.length === activeIndices.length &&
        nextIndices.every((idx, k) => idx === activeIndices[k])) {
      break;
    }

    const nextFit = fitSim3Subset(pairs, nextIndices);
    if (!nextFit) break;
    activeIndices = nextIndices;
    fit = nextFit;
  }

  const finalErrs = computeResiduals(pairs, fit);
  let sqSum = 0;
  for (let k = 0; k < activeIndices.length; k++) {
    const e = finalErrs[activeIndices[k]];
    sqSum += e * e;
  }
  const rmseM = activeIndices.length > 0 ? Math.sqrt(sqSum / activeIndices.length) : 0;
  const inlierRatio = activeIndices.length / nPairs;

  return {
    scale: fit.scale,
    rmseM,
    inlierRatio,
    nPairs,
  };
}

/**
 * Tracks device pose in meters via WebXR 'immersive-ar' sessions.
 */
export class WebXRTracker {
  /**
   * @param {{ onPose?: (pose: object, stats: object) => void }} [options]
   */
  constructor(options = {}) {
    this._onPose = typeof options?.onPose === 'function' ? options.onPose : null;
    this._session = null;
    this._refSpace = null;
    this._active = false;
    this._poses = [];
    this._pathLengthM = 0;
    this._startedAt = 0;
    this._rafId = null;
    this._gl = null;
    this._canvas = null;

    this._onXRFrame = this._onXRFrame.bind(this);
    this._onSessionEnd = this._onSessionEnd.bind(this);
  }

  /**
   * Start an 'immersive-ar' WebXR session and record viewer poses in meters.
   *
   * @param {HTMLElement | null} [overlayRootEl]
   * @returns {Promise<object>}
   */
  async start(overlayRootEl = null) {
    if (this._active) return this.getStats();

    if (typeof navigator === 'undefined' || !navigator?.xr?.requestSession) {
      throw new Error('WebXR immersive-ar is not supported in this environment');
    }

    const sessionInit = {
      optionalFeatures: ['local', 'hit-test', 'dom-overlay'],
    };
    if (overlayRootEl) {
      sessionInit.domOverlay = { root: overlayRootEl };
    }

    const session = await navigator.xr.requestSession('immersive-ar', sessionInit);

    // Bind a transparent WebGL baseLayer when running in a DOM-capable browser
    // so XRFrame callbacks fire reliably on mobile ARCore/ARKit runtimes.
    if (typeof document !== 'undefined' &&
        typeof XRWebGLLayer !== 'undefined' &&
        typeof session.updateRenderState === 'function') {
      try {
        const canvas = document.createElement('canvas');
        const gl =
          canvas.getContext('webgl2', { xrCompatible: true, alpha: true }) ||
          canvas.getContext('webgl', { xrCompatible: true, alpha: true });
        if (gl) {
          if (typeof gl.makeXRCompatible === 'function') {
            await gl.makeXRCompatible();
          }
          session.updateRenderState({ baseLayer: new XRWebGLLayer(session, gl) });
          this._canvas = canvas;
          this._gl = gl;
        }
      } catch {
        // Non-fatal in headless/mocked environments.
      }
    }

    let refSpace = null;
    try {
      refSpace = await session.requestReferenceSpace('local');
    } catch {
      refSpace = await session.requestReferenceSpace('viewer');
    }

    this._poses = [];
    this._pathLengthM = 0;
    this._startedAt = Date.now();
    this._session = session;
    this._refSpace = refSpace;
    this._active = true;

    session.addEventListener?.('end', this._onSessionEnd);
    if (typeof session.requestAnimationFrame === 'function') {
      this._rafId = session.requestAnimationFrame(this._onXRFrame);
    }

    return this.getStats();
  }

  _onXRFrame(_time, frame) {
    if (!this._active || !this._session) return;

    const viewerPose = frame?.getViewerPose?.(this._refSpace);
    if (viewerPose && viewerPose.transform) {
      const p = viewerPose.transform.position;
      const o = viewerPose.transform.orientation;
      const pos = [Number(p.x), Number(p.y), Number(p.z)];

      if (pos.every(Number.isFinite)) {
        const quat = [
          Number.isFinite(Number(o?.x)) ? Number(o.x) : 0,
          Number.isFinite(Number(o?.y)) ? Number(o.y) : 0,
          Number.isFinite(Number(o?.z)) ? Number(o.z) : 0,
          Number.isFinite(Number(o?.w)) ? Number(o.w) : 1,
        ];

        if (this._poses.length > 0) {
          const prev = this._poses[this._poses.length - 1].pos;
          this._pathLengthM += Math.hypot(
            pos[0] - prev[0],
            pos[1] - prev[1],
            pos[2] - prev[2],
          );
        }

        const entry = {
          t: Date.now() - this._startedAt,
          pos,
          quat,
          emulatedPosition: Boolean(viewerPose.emulatedPosition),
        };
        this._poses.push(entry);

        if (this._onPose) {
          try {
            this._onPose(entry, this.getStats());
          } catch {
            // Never allow user callback errors to break tracking.
          }
        }
      }
    }

    if (this._active && typeof this._session?.requestAnimationFrame === 'function') {
      this._rafId = this._session.requestAnimationFrame(this._onXRFrame);
    }
  }

  _onSessionEnd() {
    this._active = false;
    this._rafId = null;
    this._session = null;
    this._refSpace = null;
    this._gl = null;
    this._canvas = null;
  }

  /**
   * Return current tracking statistics.
   *
   * @returns {{
   *   active: boolean,
   *   poseCount: number,
   *   pathLengthM: number,
   *   bboxM: [number, number, number],
   *   lastPos: [number, number, number] | null
   * }}
   */
  getStats() {
    const bbox = computeTrajectoryBBox(this._poses);
    const last = this._poses.length > 0 ? this._poses[this._poses.length - 1] : null;
    return {
      active: this._active,
      poseCount: this._poses.length,
      pathLengthM: this._pathLengthM,
      bboxM: bbox.extents,
      lastPos: last ? last.pos.slice() : null,
    };
  }

  /**
   * Latest pose summary compatible with scan-ui.js distance polling.
   *
   * @returns {{
   *   t: number | null,
   *   pos: [number, number, number] | null,
   *   quat: [number, number, number, number] | null,
   *   emulatedPosition: boolean,
   *   distance: number,
   *   travel: number
   * }}
   */
  getPose() {
    const last = this._poses.length > 0 ? this._poses[this._poses.length - 1] : null;
    return {
      t: last ? last.t : null,
      pos: last ? last.pos.slice() : null,
      quat: last ? last.quat.slice() : null,
      emulatedPosition: last ? last.emulatedPosition : false,
      distance: this._pathLengthM,
      travel: this._pathLengthM,
    };
  }

  get pose() {
    return this.getPose();
  }

  /**
   * End the active XRSession cleanly and return recorded trajectory summary.
   *
   * @returns {Promise<{
   *   poses: Array<{ t: number, pos: [number, number, number], quat: [number, number, number, number], emulatedPosition: boolean }>,
   *   pathLengthM: number,
   *   bboxM: [number, number, number],
   *   durationMs: number
   * }>}
   */
  async stop() {
    const session = this._session;
    this._active = false;

    if (this._rafId !== null && typeof session?.cancelAnimationFrame === 'function') {
      try {
        session.cancelAnimationFrame(this._rafId);
      } catch {
        // Ignore cancel errors during teardown.
      }
    }
    this._rafId = null;

    if (session) {
      session.removeEventListener?.('end', this._onSessionEnd);
      if (typeof session.end === 'function') {
        try {
          await session.end();
        } catch {
          // Ignore errors if session already ended.
        }
      }
    }

    this._session = null;
    this._refSpace = null;
    this._gl = null;
    this._canvas = null;

    const bbox = computeTrajectoryBBox(this._poses);
    const durationMs = this._startedAt > 0 ? Math.max(0, Date.now() - this._startedAt) : 0;

    return {
      poses: this._poses.map((entry) => ({
        t: entry.t,
        pos: entry.pos.slice(),
        quat: entry.quat.slice(),
        emulatedPosition: entry.emulatedPosition,
      })),
      pathLengthM: this._pathLengthM,
      bboxM: bbox.extents,
      durationMs,
    };
  }
}
