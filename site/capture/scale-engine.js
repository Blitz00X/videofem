/**
 * scale-engine.js - automatic metric scale estimation and fusion.
 *
 * Every returned `scale` is metres per model unit (m/unit). The module is
 * dependency-free and runs unchanged in browsers and Node.js.
 *
 * Sources
 *   1. OSM building footprint matched to the model's horizontal bounding box.
 *   2. WebXR trajectory length matched to the SfM trajectory length.
 *   3. IMU / camera-height fallback when neither of the above is available.
 *
 * The numeric signatures are the primary API. Small object/array overloads are
 * accepted as a convenience for live capture pipelines.
 */

const OSM_BASE_UNCERTAINTY_PCT = 6;
const OSM_MAX_ASPECT_MISMATCH_PCT = 25;
const OSM_MAX_UNCERTAINTY_PCT = 30;

const WEBXR_PATH_UNCERTAINTY_PCT = 3;
const WEBXR_MIN_UNCERTAINTY_PCT = 2;
const WEBXR_MAX_UNCERTAINTY_PCT = 25;

const IMU_BASE_UNCERTAINTY_PCT = 22;
const IMU_MIN_UNCERTAINTY_PCT = 20;
const IMU_MAX_UNCERTAINTY_PCT = 35;
const IMU_STEP_UNCERTAINTY_PCT = 25;

// A walking step is roughly 41.5% of body height. Used only to sanity-check a
// supplied step length; it never creates a scale estimate by itself.
const STEP_LENGTH_TO_HEIGHT_RATIO = 0.415;

const FEM_READY_MAX_UNCERTAINTY_PCT = 5;
const MAX_FUSION_UNCERTAINTY_PCT = 60;

/* -------------------------------------------------------------------------- */
/* small helpers                                                              */
/* -------------------------------------------------------------------------- */

function isObject(value) {
  return value !== null && typeof value === 'object';
}

function numberOrNull(value) {
  if (typeof value === 'number') {
    return Number.isFinite(value) ? value : null;
  }
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function positiveNumber(value) {
  const parsed = numberOrNull(value);
  return parsed !== null && parsed > 0 ? parsed : null;
}

function firstPositive(...values) {
  for (const value of values) {
    const parsed = positiveNumber(value);
    if (parsed !== null) return parsed;
  }
  return null;
}

function firstNonNegative(...values) {
  for (const value of values) {
    const parsed = numberOrNull(value);
    if (parsed !== null && parsed >= 0) return parsed;
  }
  return null;
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function round(value, digits = 6) {
  if (!Number.isFinite(value)) return value;
  const factor = 10 ** digits;
  return Math.round((value + Number.EPSILON) * factor) / factor;
}

function median(values) {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[middle]
    : (sorted[middle - 1] + sorted[middle]) / 2;
}

function invalidEstimate(method, reason, detail = {}) {
  return {
    method,
    scale: null,
    uncertaintyPct: null,
    confidence: 'low',
    valid: false,
    reason,
    detail
  };
}

/* -------------------------------------------------------------------------- */
/* footprint / bbox parsing                                                   */
/* -------------------------------------------------------------------------- */

/**
 * Extract a [short, long] horizontal pair from an array or object.
 * Supports the field names used by this module, sensors-gps.js and common
 * OSM/GeoJSON summaries.
 */
function footprintPair(value, depth = 0) {
  if (depth > 2 || value == null) return null;

  if (Array.isArray(value)) {
    const a = positiveNumber(value[0]);
    const b = positiveNumber(value[1]);
    return a !== null && b !== null ? [a, b] : null;
  }

  if (!isObject(value)) return null;

  const wrapped = [
    value.dimensionsM,
    value.dimensions_m,
    value.dimensions,
    value.bboxUnits,
    value.bbox_units,
    value.modelBboxUnits,
    value.model_bbox_units,
    value.bbox,
    value.size,
    value.extent,
    value.footprintM,
    value.footprint_m,
    value.footprint
  ];
  for (const item of wrapped) {
    if (Array.isArray(item) || isObject(item)) {
      const pair = footprintPair(item, depth + 1);
      if (pair) return pair;
    }
  }

  const width = firstPositive(
    value.widthM,
    value.width_m,
    value.width,
    value.W,
    value.shortSide,
    value.short_side
  );
  const length = firstPositive(
    value.lengthM,
    value.length_m,
    value.length,
    value.L,
    value.depthM,
    value.depth_m,
    value.depth,
    value.D,
    value.longSide,
    value.long_side
  );

  if (width !== null && length !== null) return [width, length];
  return null;
}

/**
 * Resolve the numeric or object overloads of scaleFromOsmFootprint.
 * @returns {[number, number, number, number]|null}
 */
function resolveOsmArguments(a, b, c, d) {
  // (modelDimsObject, osmDimsObject)
  if (isObject(a) && isObject(b) && c === undefined && d === undefined) {
    const model = footprintPair(a);
    const osm = footprintPair(b);
    if (model && osm) return [model[0], model[1], osm[0], osm[1]];
  }

  // (modelDimsObject, osmWidthM, osmLengthM)
  if (isObject(a) && !isObject(b) && !isObject(c) &&
      positiveNumber(b) !== null && positiveNumber(c) !== null) {
    const model = footprintPair(a);
    if (model) return [model[0], model[1], b, c];
  }

  // (modelWidthUnits, modelLengthUnits, osmDimsObject)
  if (!isObject(a) && !isObject(b) && isObject(c) && d === undefined) {
    const osm = footprintPair(c);
    if (osm) return [a, b, osm[0], osm[1]];
  }

  // Single combined object.
  if (isObject(a) && b === undefined && c === undefined && d === undefined) {
    const modelWidth = firstPositive(
      a.modelWidthUnits,
      a.modelWidth,
      a.model_width_units,
      a.model_width
    );
    const modelLength = firstPositive(
      a.modelLengthUnits,
      a.modelLength,
      a.model_length_units,
      a.model_length
    );
    const osmWidth = firstPositive(a.osmWidthM, a.osmWidth_m, a.osm_width_m);
    const osmLength = firstPositive(a.osmLengthM, a.osmLength_m, a.osm_length_m);
    if (modelWidth !== null && modelLength !== null &&
        osmWidth !== null && osmLength !== null) {
      return [modelWidth, modelLength, osmWidth, osmLength];
    }
  }

  return [a, b, c, d];
}

/* -------------------------------------------------------------------------- */
/* 1. OSM footprint                                                           */
/* -------------------------------------------------------------------------- */

/**
 * Estimate metric scale from an OSM building footprint.
 *
 * The model width/length axes may be supplied in either order: both pairs are
 * sorted to short/long before matching. The scale is a length-weighted
 * geometric mean of the two axis scales, so the longer (usually better
 * surveyed) OSM edge gets slightly more influence.
 *
 * @param {number} modelWidthUnits Model horizontal extent, in model units.
 * @param {number} modelLengthUnits Model horizontal extent, in model units.
 * @param {number} osmWidthM First OSM footprint extent, in metres.
 * @param {number} osmLengthM Second OSM footprint extent, in metres.
 * @returns {{
 *   method: string,
 *   scale: number|null,
 *   uncertaintyPct: number|null,
 *   confidence: 'high'|'medium'|'low',
 *   valid: boolean,
 *   aspectMismatchPct: number|null,
 *   reason?: string,
 *   detail: object
 * }}
 */
export function scaleFromOsmFootprint(
  modelWidthUnits,
  modelLengthUnits,
  osmWidthM,
  osmLengthM
) {
  const resolved = resolveOsmArguments(
    modelWidthUnits,
    modelLengthUnits,
    osmWidthM,
    osmLengthM
  );

  const values = resolved ? resolved.map(positiveNumber) : [];
  const invalidIndex = values.findIndex((value) => value === null);
  if (resolved === null || invalidIndex !== -1) {
    return {
      ...invalidEstimate(
        'osm-footprint',
        'model and OSM extents must be four finite positive numbers'
      ),
      aspectMismatchPct: null
    };
  }

  const [mw, ml, ow, ol] = values;
  const modelShort = Math.min(mw, ml);
  const modelLong = Math.max(mw, ml);
  const osmShort = Math.min(ow, ol);
  const osmLong = Math.max(ow, ol);

  const modelAspect = modelLong / modelShort;
  const osmAspect = osmLong / osmShort;
  const signedAspectMismatchPct = ((modelAspect - osmAspect) / osmAspect) * 100;
  const aspectMismatchPct = Math.abs(signedAspectMismatchPct);

  const scaleShort = osmShort / modelShort;
  const scaleLong = osmLong / modelLong;

  const shortWeight = osmShort / (osmShort + osmLong);
  const longWeight = osmLong / (osmShort + osmLong);
  const scale = Math.exp(
    shortWeight * Math.log(scaleShort) + longWeight * Math.log(scaleLong)
  );

  // Internal disagreement between the two independent axis ratios. This is a
  // more stable uncertainty cue than the absolute aspect mismatch alone.
  const axisDisagreementPct =
    (Math.abs(scaleShort - scaleLong) / (2 * scale)) * 100;

  const valid = aspectMismatchPct <= OSM_MAX_ASPECT_MISMATCH_PCT;
  const uncertaintyPct = clamp(
    Math.hypot(OSM_BASE_UNCERTAINTY_PCT, axisDisagreementPct),
    OSM_BASE_UNCERTAINTY_PCT,
    OSM_MAX_UNCERTAINTY_PCT
  );

  let confidence = 'low';
  if (valid && uncertaintyPct <= 8 && aspectMismatchPct <= 10) {
    confidence = 'medium';
  }

  return {
    method: 'osm-footprint',
    scale: round(scale, 12),
    uncertaintyPct: round(uncertaintyPct, 4),
    confidence,
    valid,
    aspectMismatchPct: round(aspectMismatchPct, 4),
    ...(valid
      ? {}
      : {
          reason: `aspect mismatch ${round(aspectMismatchPct, 2)}% exceeds ` +
            `${OSM_MAX_ASPECT_MISMATCH_PCT}%`
        }),
    detail: {
      modelShortUnits: modelShort,
      modelLongUnits: modelLong,
      osmShortM: osmShort,
      osmLongM: osmLong,
      modelAspect: round(modelAspect, 6),
      osmAspect: round(osmAspect, 6),
      signedAspectMismatchPct: round(signedAspectMismatchPct, 4),
      axisDisagreementPct: round(axisDisagreementPct, 4),
      axisScales: {
        short: round(scaleShort, 9),
        long: round(scaleLong, 9)
      },
      axisWeights: {
        short: round(shortWeight, 6),
        long: round(longWeight, 6)
      },
      candidateScale: round(scale, 12)
    }
  };
}

/* -------------------------------------------------------------------------- */
/* 2. WebXR trajectory                                                        */
/* -------------------------------------------------------------------------- */

function pointToXyz(point) {
  if (Array.isArray(point)) {
    if (point.length === 16) {
      const x = numberOrNull(point[3]);
      const y = numberOrNull(point[7]);
      const z = numberOrNull(point[11]);
      return x !== null && y !== null && z !== null ? [x, y, z] : null;
    }
    if (point.length === 4 && Array.isArray(point[0])) {
      const x = numberOrNull(point[0][3]);
      const y = numberOrNull(point[1][3]);
      const z = numberOrNull(point[2][3]);
      return x !== null && y !== null && z !== null ? [x, y, z] : null;
    }
    const x = numberOrNull(point[0]);
    const y = numberOrNull(point[1]);
    const z = numberOrNull(point[2]);
    return x !== null && y !== null && z !== null ? [x, y, z] : null;
  }

  if (!isObject(point)) return null;

  const typedArray =
    typeof ArrayBuffer !== 'undefined' && ArrayBuffer.isView(point)
      ? point
      : null;
  if (typedArray && typedArray.length >= 3) {
    const x = numberOrNull(typedArray[0]);
    const y = numberOrNull(typedArray[1]);
    const z = numberOrNull(typedArray[2]);
    if (x !== null && y !== null && z !== null) return [x, y, z];
  }

  const vectorFields = [
    point.pos,
    point.position,
    point.xyz,
    point.translation,
    point.t
  ];
  for (const value of vectorFields) {
    if (
      (Array.isArray(value) ||
        (typeof ArrayBuffer !== 'undefined' && ArrayBuffer.isView(value))) &&
      value.length >= 3
    ) {
      const x = numberOrNull(value[0]);
      const y = numberOrNull(value[1]);
      const z = numberOrNull(value[2]);
      if (x !== null && y !== null && z !== null) return [x, y, z];
    }
    if (isObject(value)) {
      const x = numberOrNull(value.x);
      const y = numberOrNull(value.y);
      const z = numberOrNull(value.z);
      if (x !== null && y !== null && z !== null) return [x, y, z];
    }
  }

  const x = numberOrNull(point.x);
  const y = numberOrNull(point.y);
  const z = numberOrNull(point.z);
  return x !== null && y !== null && z !== null ? [x, y, z] : null;
}

function pathLengthFromPoints(points) {
  if (!Array.isArray(points) || points.length < 2) return null;

  let total = 0;
  let previous = null;
  for (const point of points) {
    const xyz = pointToXyz(point);
    if (!xyz) return null;
    if (previous) {
      total += Math.hypot(
        xyz[0] - previous[0],
        xyz[1] - previous[1],
        xyz[2] - previous[2]
      );
    }
    previous = xyz;
  }
  return total > 0 ? total : null;
}

function normalizePairwiseScale(input, depth = 0) {
  if (input == null || depth > 2) return null;

  const direct = positiveNumber(input);
  if (direct !== null) {
    return {
      scale: direct,
      uncertaintyPct: WEBXR_PATH_UNCERTAINTY_PCT,
      weight: 1,
      samples: 1
    };
  }

  if (Array.isArray(input)) {
    const items = input
      .map((item) => normalizePairwiseScale(item, depth + 1))
      .filter(Boolean);
    if (items.length === 0) return null;

    let precision = 0;
    let weightedScale = 0;
    let weightSum = 0;
    for (const item of items) {
      const sigma = Math.max(item.uncertaintyPct, 0.5) / 100;
      const precisionPart = item.weight / (sigma * sigma);
      precision += precisionPart;
      weightedScale += item.scale * precisionPart;
      weightSum += item.weight;
    }
    if (precision <= 0) return null;
    return {
      scale: weightedScale / precision,
      uncertaintyPct: clamp(
        100 / Math.sqrt(precision),
        WEBXR_MIN_UNCERTAINTY_PCT,
        WEBXR_MAX_UNCERTAINTY_PCT
      ),
      weight: weightSum / items.length,
      samples: items.reduce((sum, item) => sum + (item.samples || 1), 0)
    };
  }

  if (!isObject(input)) return null;

  // Unwrap common containers such as { alignment: {...} }.
  const hasDirectScale = firstPositive(
    input.scale,
    input.scale_m_per_unit,
    input.s,
    input.fusedScale,
    input.ratio,
    input.scaleRatio,
    input.pathLengthRatio,
    input.path_length_ratio
  ) !== null;
  if (!hasDirectScale) {
    for (const nested of [input.alignment, input.alignmentResult, input.result]) {
      if (isObject(nested)) {
        const parsed = normalizePairwiseScale(nested, depth + 1);
        if (parsed) return parsed;
      }
    }
  }

  const scale = firstPositive(
    input.scale,
    input.scale_m_per_unit,
    input.s,
    input.fusedScale,
    input.ratio,
    input.scaleRatio,
    input.pathLengthRatio,
    input.path_length_ratio
  );
  if (scale === null) return null;

  const uncertaintyPct = firstPositive(
    input.uncertaintyPct,
    input.uncertainty_pct,
    input.scaleUncertaintyPct,
    input.scale_uncertainty_pct
  ) ?? WEBXR_PATH_UNCERTAINTY_PCT;

  const numericConfidence = numberOrNull(input.confidence);
  const weight =
    positiveNumber(input.weight) ??
    (numericConfidence !== null ? clamp(numericConfidence, 0.05, 5) : 1);

  const samplesRaw = [
    input.samples,
    input.sampleCount,
    input.sample_count,
    input.pairs,
    input.nPairs,
    input.n_pairs,
    input.count
  ]
    .map(numberOrNull)
    .find((value) => value !== null && value > 0);

  return {
    scale,
    uncertaintyPct: clamp(uncertaintyPct, 1, 20),
    weight: clamp(weight, 0.05, 10),
    samples: samplesRaw ?? 1
  };
}

/**
 * Estimate metric scale by comparing the SfM and WebXR path lengths.
 *
 * Primary form:
 *   scaleFromWebXR(sfmPathLengthUnits, xrPathLengthM, pairwiseResult?)
 *
 * Convenience form:
 *   scaleFromWebXR(sfmTrajectoryPoints, xrTrajectoryPoints, pairwiseResult?)
 *
 * If a pairwise alignment result is supplied, it is fused with the path-length
 * estimate by inverse variance. The 2-5% range is expected when the two paths
 * agree; a disagreement inflates the uncertainty.
 *
 * @param {number|Array} sfmPathLenUnits SfM path length (or trajectory points).
 * @param {number|Array} xrPathLenM WebXR path length in metres (or points).
 * @param {number|object|Array|null} [pairwiseScaleResult] Optional scale result.
 * @returns {object} Scale estimate.
 */
export function scaleFromWebXR(
  sfmPathLenUnits,
  xrPathLenM,
  pairwiseScaleResult = null
) {
  let sfmInput = sfmPathLenUnits;
  let xrInput = xrPathLenM;
  let pairwiseInput = pairwiseScaleResult;
  let mode = 'path-lengths';
  let sfmPointCount = null;
  let xrPointCount = null;

  // Object form: { sfmPathUnits, xrDistance, pairwise }.
  if (isObject(sfmInput) && !Array.isArray(sfmInput) && xrInput === undefined) {
    const source = sfmInput;
    sfmInput = firstPositive(
      source.sfmPathLenUnits,
      source.sfmPathLengthUnits,
      source.sfmPathUnits,
      source.sfm_path_units,
      source.pathUnits,
      source.modelPathUnits,
      source.modelUnits
    );
    xrInput = firstPositive(
      source.xrPathLenM,
      source.xrPathLengthM,
      source.xrPath_m,
      source.xrPath,
      source.pathM,
      source.path_m,
      source.distanceM,
      source.distance_m,
      source.distance,
      source.travel
    );
    if (pairwiseInput == null) {
      pairwiseInput =
        source.pairwiseScaleResult ??
        source.pairwise ??
        source.alignment ??
        null;
    }
  }

  // Array form: trajectory points.
  if (Array.isArray(sfmInput)) {
    sfmPointCount = sfmInput.length;
    sfmInput = pathLengthFromPoints(sfmInput);
    mode = 'trajectory-paths';
  }
  if (Array.isArray(xrInput)) {
    xrPointCount = xrInput.length;
    xrInput = pathLengthFromPoints(xrInput);
    mode = 'trajectory-paths';
  }

  const sfmLength = positiveNumber(sfmInput);
  const xrLength = positiveNumber(xrInput);
  if (sfmLength === null || xrLength === null) {
    return invalidEstimate(
      'webxr-path',
      'SfM and WebXR path lengths must both be finite and greater than zero',
      { mode, sfmPointCount, xrPointCount }
    );
  }

  const pathScale = xrLength / sfmLength;
  let scale = pathScale;
  let uncertaintyPct = WEBXR_PATH_UNCERTAINTY_PCT;

  const pairwise = normalizePairwiseScale(pairwiseInput);
  let disagreementPct = null;

  if (pairwise) {
    const pathPrecision =
      1 / ((WEBXR_PATH_UNCERTAINTY_PCT / 100) ** 2);
    const pairwisePrecision =
      pairwise.weight / ((pairwise.uncertaintyPct / 100) ** 2);
    const totalPrecision = pathPrecision + pairwisePrecision;

    scale =
      (pathScale * pathPrecision + pairwise.scale * pairwisePrecision) /
      totalPrecision;
    uncertaintyPct = 100 / Math.sqrt(totalPrecision);

    disagreementPct =
      (Math.abs(pairwise.scale - pathScale) / pathScale) * 100;

    if (disagreementPct > WEBXR_MIN_UNCERTAINTY_PCT) {
      uncertaintyPct = Math.hypot(
        uncertaintyPct,
        disagreementPct - WEBXR_MIN_UNCERTAINTY_PCT
      );
    }
    uncertaintyPct = clamp(
      uncertaintyPct,
      WEBXR_MIN_UNCERTAINTY_PCT,
      WEBXR_MAX_UNCERTAINTY_PCT
    );
  }

  uncertaintyPct = clamp(
    uncertaintyPct,
    WEBXR_MIN_UNCERTAINTY_PCT,
    WEBXR_MAX_UNCERTAINTY_PCT
  );

  const confidence =
    uncertaintyPct <= 5 ? 'high' : uncertaintyPct <= 10 ? 'medium' : 'low';

  return {
    method: 'webxr-path',
    scale: round(scale, 12),
    uncertaintyPct: round(uncertaintyPct, 4),
    confidence,
    valid: true,
    detail: {
      mode,
      sfmPathLenUnits: sfmLength,
      xrPathLenM: xrLength,
      sfmPointCount,
      xrPointCount,
      pathScale: round(pathScale, 12),
      pairwiseUsed: pairwise !== null,
      pairwiseScale: pairwise ? round(pairwise.scale, 12) : null,
      pairwiseUncertaintyPct: pairwise
        ? round(pairwise.uncertaintyPct, 4)
        : null,
      pairwiseSamples: pairwise ? pairwise.samples : null,
      disagreementPct:
        disagreementPct === null ? null : round(disagreementPct, 4)
    }
  };
}

/* -------------------------------------------------------------------------- */
/* 3. IMU / camera-height fallback                                            */
/* -------------------------------------------------------------------------- */

function buildImuEstimate({
  scale,
  uncertaintyPct,
  mode,
  modelHeightUnits = null,
  cameraHeightM = null,
  stepDistanceM = null,
  pathUnits = null,
  expectedStepM = null,
  stepRatio = null,
  stepAssessed = false
}) {
  return {
    method: 'imu-fallback',
    scale: round(scale, 12),
    uncertaintyPct: round(
      clamp(uncertaintyPct, IMU_MIN_UNCERTAINTY_PCT, IMU_MAX_UNCERTAINTY_PCT),
      4
    ),
    confidence: 'low',
    valid: true,
    detail: {
      mode,
      modelHeightUnits,
      cameraHeightM,
      stepDistanceM,
      pathUnits,
      expectedStepM,
      stepRatio,
      stepAssessed,
      note:
        'Coarse human-scale fallback. Prefer WebXR or OSM when either is available.'
    }
  };
}

/**
 * Rough metric scale fallback from camera height and/or a walked step distance.
 *
 * Numeric form:
 *   scaleFromImuFallback(modelHeightUnits, stepDistanceM, cameraHeightM = 1.5)
 *
 * `modelHeightUnits` is interpreted as the model-space eye height above the
 * local floor. `stepDistanceM` is used as a human-proportion plausibility check;
 * it never replaces the camera-height scale.
 *
 * Object form also supports a stronger, Python-compatible cue:
 *   { stepDistanceM, sfmPathUnits }  ->  stepDistanceM / sfmPathUnits
 *
 * The result is always flagged low confidence with roughly 20-35% uncertainty.
 *
 * @param {number|object} modelHeightUnits Model-space camera height (units).
 * @param {number|object|null} stepDistanceM Step length or walked distance (m).
 * @param {number} [cameraHeightM=1.5] Physical camera height (m).
 * @returns {object} Scale estimate.
 */
export function scaleFromImuFallback(
  modelHeightUnits,
  stepDistanceM,
  cameraHeightM = 1.5
) {
  let modelHeight = positiveNumber(modelHeightUnits);
  let stepDistance = positiveNumber(stepDistanceM);
  let cameraHeight =
    cameraHeightM == null ? 1.5 : positiveNumber(cameraHeightM);

  // Object overload.
  if (isObject(modelHeightUnits) && !Array.isArray(modelHeightUnits)) {
    const source = modelHeightUnits;
    const options = isObject(stepDistanceM) ? stepDistanceM : {};

    const snapshot =
      (typeof source.getState === 'function' ? source.getState() : source) ||
      {};

    const cameraHeightUnits = firstPositive(
      source.modelHeightUnits,
      source.model_height_units,
      source.cameraHeightUnits,
      source.camera_height_units,
      source.sfmCameraHeightUnits,
      source.sfm_camera_height_units,
      options.modelHeightUnits,
      options.cameraHeightUnits
    );
    const pathUnits = firstPositive(
      source.sfmPathUnits,
      source.sfm_path_units,
      source.modelPathUnits,
      source.model_path_units,
      source.pathUnits,
      options.sfmPathUnits,
      options.pathUnits
    );
    const stepMetres = firstPositive(
      source.stepDistanceM,
      source.step_distance_m,
      source.distanceM,
      source.distance_m,
      source.walkingDistanceM,
      source.distance,
      source.travel,
      options.stepDistanceM,
      options.step_distance_m
    );
    const cameraMetres = firstPositive(
      source.cameraHeightM,
      source.camera_height_m,
      source.cameraHeight,
      options.cameraHeightM,
      options.camera_height_m
    );

    // Python-compatible step/path cue: a known walked distance divided by the
    // matching model-space path length is a genuine scale estimate.
    if (stepMetres !== null && pathUnits !== null) {
      return buildImuEstimate({
        scale: stepMetres / pathUnits,
        uncertaintyPct: IMU_STEP_UNCERTAINTY_PCT,
        mode: 'step-path-length',
        stepDistanceM: stepMetres,
        pathUnits
      });
    }

    modelHeight = cameraHeightUnits;
    stepDistance = stepMetres;
    cameraHeight = cameraMetres ?? (cameraHeightM == null ? 1.5 : cameraHeightM);

    // A few trackers expose only a state snapshot.
    if (modelHeight === null) {
      modelHeight = firstPositive(
        snapshot.modelHeightUnits,
        snapshot.cameraHeightUnits,
        snapshot.camera_height_units
      );
    }
    if (stepDistance === null) {
      stepDistance = firstPositive(
        snapshot.stepDistanceM,
        snapshot.distanceM,
        snapshot.distance,
        snapshot.travel
      );
    }
  }

  modelHeight = positiveNumber(modelHeight);
  cameraHeight = positiveNumber(cameraHeight);

  if (modelHeight === null || cameraHeight === null) {
    return invalidEstimate(
      'imu-fallback',
      'a positive model-space camera height and a positive camera height in metres are required',
      { modelHeightUnits, cameraHeightM }
    );
  }

  const scale = cameraHeight / modelHeight;
  let uncertaintyPct = IMU_BASE_UNCERTAINTY_PCT;
  let expectedStepM = null;
  let stepRatio = null;
  let stepAssessed = false;

  if (stepDistance !== null) {
    expectedStepM = STEP_LENGTH_TO_HEIGHT_RATIO * cameraHeight;
    stepRatio = stepDistance / expectedStepM;

    // Distinguish a single step/stride from a total walked distance. Only a
    // step-sized value can be checked against human proportions.
    if (stepDistance <= 3 * cameraHeight) {
      stepAssessed = true;
      if (stepRatio >= 0.5 && stepRatio <= 2) {
        uncertaintyPct += 2;
      } else if (stepRatio >= 0.3 && stepRatio <= 3) {
        uncertaintyPct += 6;
      } else {
        uncertaintyPct += 10;
      }
    } else {
      uncertaintyPct += 3;
    }
  } else {
    uncertaintyPct += 4;
  }

  return buildImuEstimate({
    scale,
    uncertaintyPct,
    mode: 'camera-height',
    modelHeightUnits: modelHeight,
    cameraHeightM: cameraHeight,
    stepDistanceM: stepDistance,
    expectedStepM: expectedStepM === null ? null : round(expectedStepM, 6),
    stepRatio: stepRatio === null ? null : round(stepRatio, 6),
    stepAssessed
  });
}

/* -------------------------------------------------------------------------- */
/* 4. Fusion                                                                  */
/* -------------------------------------------------------------------------- */

function canonicalMethod(method) {
  const text = String(method || 'unknown').toLowerCase();
  if (text.includes('webxr') || text.includes('xr')) return 'webxr';
  if (text.includes('osm') || text.includes('footprint') || text.includes('gps')) {
    return 'osm';
  }
  if (text.includes('imu') || text.includes('inertial') || text.includes('step')) {
    return 'imu';
  }
  if (text.includes('fused')) return 'fused';
  return text.replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '') || 'unknown';
}

function defaultUncertaintyFor(canonical) {
  switch (canonical) {
    case 'webxr':
      return WEBXR_PATH_UNCERTAINTY_PCT;
    case 'osm':
      return 7;
    case 'imu':
      return 28;
    case 'fused':
      return 10;
    default:
      return 20;
  }
}

function normalizeFusionEstimate(raw, index) {
  if (!isObject(raw) || Array.isArray(raw)) {
    return {
      ok: false,
      index,
      method: 'unknown',
      scale: null,
      reason: 'estimate is not an object'
    };
  }

  const scale = firstPositive(
    raw.scale,
    raw.scale_m_per_unit,
    raw.fusedScale,
    raw.s
  );
  if (scale === null) {
    return {
      ok: false,
      index,
      method: String(raw.method || raw.source || 'unknown'),
      scale: null,
      reason: 'scale must be a finite positive number'
    };
  }

  const method = String(raw.method || raw.source || raw.type || 'unknown').trim() ||
    'unknown';

  if (raw.valid === false) {
    return {
      ok: false,
      index,
      method,
      scale,
      reason: raw.reason || 'producer flagged the estimate as invalid'
    };
  }

  const canonical = canonicalMethod(method);

  let uncertaintyPct = null;

  if (raw.uncertaintyPct !== undefined && raw.uncertaintyPct !== null) {
    uncertaintyPct = numberOrNull(raw.uncertaintyPct);
    if (uncertaintyPct === null || uncertaintyPct < 0) {
      return {
        ok: false,
        index,
        method,
        scale,
        reason: 'uncertaintyPct must be a finite non-negative number'
      };
    }
  } else if (
    raw.uncertainty_pct !== undefined &&
    raw.uncertainty_pct !== null
  ) {
    uncertaintyPct = numberOrNull(raw.uncertainty_pct);
    if (uncertaintyPct === null || uncertaintyPct < 0) {
      return {
        ok: false,
        index,
        method,
        scale,
        reason: 'uncertainty_pct must be a finite non-negative number'
      };
    }
  } else if (raw.uncertainty !== undefined && raw.uncertainty !== null) {
    const value = numberOrNull(raw.uncertainty);
    if (value === null || value < 0) {
      return {
        ok: false,
        index,
        method,
        scale,
        reason: 'uncertainty must be a finite non-negative number'
      };
    }
    // Allow a fractional (0..1) uncertainty field.
    uncertaintyPct = value > 0 && value <= 1 ? value * 100 : value;
  }

  if (uncertaintyPct === null) {
    uncertaintyPct = defaultUncertaintyFor(canonical);
    const numericConfidence = numberOrNull(raw.confidence);
    if (numericConfidence !== null) {
      uncertaintyPct *= 1.25 - 0.4 * clamp(numericConfidence, 0, 1);
    }
  }
  uncertaintyPct = clamp(uncertaintyPct, 0.5, 100);

  let weight = null;
  if (raw.weight !== undefined && raw.weight !== null) {
    weight = numberOrNull(raw.weight);
    if (weight === null || weight <= 0) {
      return {
        ok: false,
        index,
        method,
        scale,
        reason: 'weight must be a finite positive number'
      };
    }
  } else {
    const numericConfidence = numberOrNull(raw.confidence);
    weight = numericConfidence !== null && numericConfidence > 0
      ? clamp(numericConfidence, 0.05, 5)
      : 1;
  }

  return {
    ok: true,
    value: {
      index,
      method,
      canonical,
      scale,
      uncertaintyPct,
      weight,
      detail: isObject(raw.detail) ? raw.detail : null,
      outlier: false
    }
  };
}

function flagOutliers(items) {
  if (items.length < 3) return;

  const medianScale = median(items.map((item) => item.scale));
  const logMedian = median(items.map((item) => Math.log(item.scale)));
  const mad = median(
    items.map((item) => Math.abs(Math.log(item.scale) - logMedian))
  );
  const robustSigma = 1.4826 * mad;
  const logThreshold = Math.max(3 * robustSigma, Math.log(1.3));

  for (const item of items) {
    const logDeviation = Math.abs(Math.log(item.scale) - logMedian);
    const relativeDeviation = Math.abs(item.scale / medianScale - 1);
    const uncertaintyBand = Math.max(
      0.3,
      2.5 * (item.uncertaintyPct / 100)
    );

    if (logDeviation > logThreshold && relativeDeviation > uncertaintyBand) {
      item.outlier = true;
    }
  }
}

function buildMethodGroups(items) {
  const groups = new Map();

  for (const item of items) {
    let group = groups.get(item.canonical);
    if (!group) {
      group = {
        method: item.method,
        canonical: item.canonical,
        count: 0,
        precision: 0,
        numerator: 0
      };
      groups.set(item.canonical, group);
    }

    const sigma = item.uncertaintyPct / 100;
    const precision =
      (item.sampleWeight ?? item.weight) / (sigma * sigma);
    group.count += 1;
    group.precision += precision;
    group.numerator += item.scale * precision;
  }

  const result = [];
  for (const group of groups.values()) {
    group.scale = group.numerator / group.precision;
    group.uncertaintyPct = 100 / Math.sqrt(group.precision);
    delete group.precision;
    delete group.numerator;
    result.push(group);
  }
  return result;
}

function compareMethodGroups(groups) {
  if (groups.length < 2) {
    return {
      status: groups.length === 1 ? 'single-method' : 'insufficient-data',
      agreement: null,
      conflict: false,
      methodCount: groups.length,
      maxDifferencePct: null,
      tolerancePct: null,
      pairs: []
    };
  }

  const pairs = [];
  let maxDifferencePct = 0;
  let maxTolerancePct = 0;
  let conflict = false;

  for (let i = 0; i < groups.length; i += 1) {
    for (let j = i + 1; j < groups.length; j += 1) {
      const a = groups[i];
      const b = groups[j];
      const meanScale = (a.scale + b.scale) / 2;
      const differencePct =
        (Math.abs(a.scale - b.scale) / Math.max(meanScale, 1e-12)) * 100;
      const combinedSigmaPct = Math.hypot(
        a.uncertaintyPct,
        b.uncertaintyPct
      );
      const tolerancePct = Math.max(8, 1.5 * combinedSigmaPct);
      const status = differencePct <= tolerancePct ? 'agreement' : 'conflict';

      if (differencePct > maxDifferencePct) {
        maxDifferencePct = differencePct;
      }
      if (tolerancePct > maxTolerancePct) {
        maxTolerancePct = tolerancePct;
      }
      if (status === 'conflict') conflict = true;

      pairs.push({
        methodA: a.method,
        methodB: b.method,
        differencePct: round(differencePct, 4),
        combinedSigmaPct: round(combinedSigmaPct, 4),
        tolerancePct: round(tolerancePct, 4),
        status
      });
    }
  }

  return {
    status: conflict ? 'conflict' : 'agreement',
    agreement: !conflict,
    conflict,
    methodCount: groups.length,
    maxDifferencePct: round(maxDifferencePct, 4),
    tolerancePct: round(maxTolerancePct, 4),
    pairs
  };
}

function invalidFusion(reason, breakdown) {
  return {
    method: 'fused',
    scale: null,
    uncertaintyPct: null,
    confidence: 'low',
    femReady: false,
    dimensionsM: null,
    valid: false,
    reason,
    breakdown
  };
}

/**
 * Fuse independent scale estimates by inverse-variance weighting.
 *
 * Each estimate may be:
 *   { method, scale, uncertaintyPct, weight?, detail? }
 * or the lighter capture-pipeline form:
 *   { source, scale, confidence? }
 *
 * Invalid entries and robust outliers are excluded. Cross-method disagreement
 * is reported in `breakdown.crossMethod` and inflates the fused uncertainty.
 * `dimensionsM` stays null until estimateBuildingDimensions() receives a bbox.
 *
 * @param {Array<object>} estimates Scale estimates.
 * @returns {{
 *   scale: number|null,
 *   method: string,
 *   uncertaintyPct: number|null,
 *   confidence: 'high'|'medium'|'low',
 *   femReady: boolean,
 *   dimensionsM: null,
 *   valid: boolean,
 *   breakdown: object
 * }}
 */
export function fuseScaleEstimates(estimates) {
  const breakdown = {
    inputCount: Array.isArray(estimates) ? estimates.length : 0,
    validCount: 0,
    usedCount: 0,
    rejected: [],
    estimates: [],
    outliers: [],
    methods: [],
    conflict: false,
    agreement: null,
    crossMethod: {
      status: 'insufficient-data',
      agreement: null,
      conflict: false,
      methodCount: 0,
      maxDifferencePct: null,
      tolerancePct: null,
      pairs: []
    },
    fusion: {
      nSources: 0,
      nEstimates: 0,
      nUsed: 0,
      chi2Reduced: 0,
      birgeRatio: 1,
      femReadyThresholdPct: FEM_READY_MAX_UNCERTAINTY_PCT
    }
  };

  if (!Array.isArray(estimates) || estimates.length === 0) {
    return invalidFusion('at least one scale estimate is required', breakdown);
  }

  const valid = [];

  estimates.forEach((raw, index) => {
    const normalized = normalizeFusionEstimate(raw, index);
    if (!normalized.ok) {
      breakdown.rejected.push({
        index,
        method: normalized.method,
        scale: normalized.scale,
        reason: normalized.reason
      });
      return;
    }
    valid.push(normalized.value);
  });

  breakdown.validCount = valid.length;
  if (valid.length === 0) {
    return invalidFusion('no valid scale estimates were supplied', breakdown);
  }

  flagOutliers(valid);

  breakdown.outliers = valid
    .filter((item) => item.outlier)
    .map((item) => ({
      index: item.index,
      method: item.method,
      scale: round(item.scale, 9),
      uncertaintyPct: round(item.uncertaintyPct, 4),
      reason: 'robust outlier'
    }));

  const used = valid.filter((item) => !item.outlier);
  if (used.length === 0) {
    return invalidFusion('all valid scale estimates were rejected as outliers', breakdown);
  }

  // Normalize the average trust weight to 1. This prevents an arbitrary
  // absolute weight scale from pretending to add extra independent samples.
  const meanWeight =
    used.reduce((sum, item) => sum + item.weight, 0) / used.length;

  let precisionSum = 0;
  let weightedScaleSum = 0;

  for (const item of used) {
    const sampleWeight = item.weight / meanWeight;
    const sigma = item.uncertaintyPct / 100;
    const precision = sampleWeight / (sigma * sigma);

    item.sampleWeight = sampleWeight;
    item.precision = precision;
    precisionSum += precision;
    weightedScaleSum += item.scale * precision;
  }

  if (!Number.isFinite(precisionSum) || precisionSum <= 0) {
    return invalidFusion('inverse-variance weights are not finite', breakdown);
  }

  const fusedScale = weightedScaleSum / precisionSum;
  const statisticalUncertaintyPct = 100 / Math.sqrt(precisionSum);

  // Birge ratio: inflate when the individual estimates disagree by more than
  // their stated one-sigma uncertainties.
  let chi2 = 0;
  if (used.length > 1) {
    for (const item of used) {
      const sigma = item.uncertaintyPct / 100;
      const residual = (item.scale - fusedScale) / (fusedScale * sigma);
      chi2 += item.sampleWeight * residual * residual;
    }
  }

  const dof = used.length - 1;
  const chi2Reduced = dof > 0 ? chi2 / dof : 0;
  const birgeRatio = Math.sqrt(Math.max(1, chi2Reduced));

  let uncertaintyPct = statisticalUncertaintyPct * birgeRatio;

  // Do not let many highly-correlated estimates collapse the uncertainty below
  // half of the best individual estimate.
  const bestIndividualUncertainty = Math.min(
    ...used.map((item) => item.uncertaintyPct)
  );
  uncertaintyPct = Math.max(
    uncertaintyPct,
    0.5 * bestIndividualUncertainty
  );

  const groups = buildMethodGroups(used);
  const crossMethod = compareMethodGroups(groups);

  if (crossMethod.status === 'conflict') {
    uncertaintyPct = Math.max(
      uncertaintyPct,
      0.6 * crossMethod.maxDifferencePct
    );
  }

  uncertaintyPct = clamp(
    uncertaintyPct,
    0.5,
    MAX_FUSION_UNCERTAINTY_PCT
  );

  let confidence = 'low';
  if (crossMethod.status !== 'conflict') {
    if (uncertaintyPct <= 5) {
      confidence = 'high';
    } else if (uncertaintyPct <= 12) {
      confidence = 'medium';
    }
  }

  const femReady =
    crossMethod.status !== 'conflict' &&
    uncertaintyPct <= FEM_READY_MAX_UNCERTAINTY_PCT &&
    confidence !== 'low';

  let method;
  if (used.length === 1) {
    method = used[0].method;
  } else if (groups.length === 1) {
    method = groups[0].method;
  } else {
    method = `fused:${groups.map((group) => group.method).join('+')}`;
  }

  breakdown.usedCount = used.length;
  breakdown.estimates = valid.map((item) => ({
    index: item.index,
    method: item.method,
    canonicalMethod: item.canonical,
    scale: round(item.scale, 9),
    uncertaintyPct: round(item.uncertaintyPct, 4),
    weight: round(item.weight, 6),
    detail: item.detail,
    outlier: item.outlier,
    accepted: !item.outlier,
    contributionPct: item.outlier
      ? 0
      : round((100 * item.precision) / precisionSum, 4),
    residualPct: item.outlier
      ? null
      : round(((item.scale - fusedScale) / fusedScale) * 100, 4)
  }));

  breakdown.methods = groups.map((group) => ({
    method: group.method,
    canonicalMethod: group.canonical,
    count: group.count,
    scale: round(group.scale, 9),
    uncertaintyPct: round(group.uncertaintyPct, 4)
  }));

  breakdown.crossMethod = crossMethod;
  breakdown.conflict = crossMethod.conflict;
  breakdown.agreement = crossMethod.agreement;
  breakdown.fusion = {
    nSources: groups.length,
    nEstimates: valid.length,
    nUsed: used.length,
    chi2Reduced: round(chi2Reduced, 6),
    birgeRatio: round(birgeRatio, 6),
    femReadyThresholdPct: FEM_READY_MAX_UNCERTAINTY_PCT
  };

  return {
    method,
    scale: round(fusedScale, 12),
    uncertaintyPct: round(uncertaintyPct, 4),
    confidence,
    femReady,
    dimensionsM: null,
    valid: true,
    breakdown
  };
}

/* -------------------------------------------------------------------------- */
/* 5. Apply scale to a building bbox                                          */
/* -------------------------------------------------------------------------- */

function normalizeBbox(value, depth = 0) {
  if (depth > 2 || value == null) return null;

  if (Array.isArray(value)) {
    if (value.length < 3) return null;
    const width = positiveNumber(value[0]);
    const length = positiveNumber(value[1]);
    const height = positiveNumber(value[2]);
    if (width !== null && length !== null && height !== null) {
      return { width, length, height };
    }
    return null;
  }

  if (!isObject(value)) return null;

  const wrapped = [
    value.dimensionsM,
    value.dimensions_m,
    value.dimensions,
    value.bboxUnits,
    value.bbox_units,
    value.bbox,
    value.size,
    value.extent
  ];
  for (const item of wrapped) {
    if (Array.isArray(item) || isObject(item)) {
      const bbox = normalizeBbox(item, depth + 1);
      if (bbox) return bbox;
    }
  }

  const width = firstPositive(
    value.widthM,
    value.width_m,
    value.width,
    value.W
  );
  const length = firstPositive(
    value.lengthM,
    value.length_m,
    value.length,
    value.L,
    value.depthM,
    value.depth_m,
    value.depth,
    value.D
  );
  const height = firstPositive(
    value.heightM,
    value.height_m,
    value.height,
    value.H
  );

  if (width !== null && length !== null && height !== null) {
    return { width, length, height };
  }
  return null;
}

function invalidDimensions(reason, input) {
  return {
    method: 'dimensions',
    scale: null,
    uncertaintyPct: null,
    confidence: 'low',
    femReady: false,
    dimensionsM: null,
    widthM: null,
    lengthM: null,
    heightM: null,
    width: null,
    length: null,
    height: null,
    W: null,
    L: null,
    H: null,
    bounds: null,
    valid: false,
    reason,
    detail: { input }
  };
}

/**
 * Apply a fused scale to a model bbox [W, L, H] and return metric dimensions
 * with one-sigma uncertainty bounds.
 *
 * `fusedResult` may be a fuseScaleEstimates() result, a plain numeric scale, or
 * omitted when the bbox is already metric (for example an OSM footprint
 * summary). Input bboxes may be arrays or objects with width/length/height.
 *
 * @param {Array<number>|object} modelBboxUnits Model bbox in model units.
 * @param {object|number|null} [fusedResult] Fused scale result or numeric scale.
 * @returns {object} Metric dimensions and bounds.
 */
export function estimateBuildingDimensions(modelBboxUnits, fusedResult) {
  const bbox = normalizeBbox(modelBboxUnits);
  if (!bbox) {
    return invalidDimensions(
      'model bbox must contain positive width, length and height values',
      modelBboxUnits
    );
  }

  let scale = null;
  let uncertaintyPct = 0;
  let confidence = 'medium';
  let femReady = false;
  let scaleMethod = 'identity';
  let hasUncertainty = false;

  if (fusedResult == null) {
    // Already-metric bbox, typically an OSM footprint summary. The unit
    // conversion is exact, but no measurement uncertainty was supplied, so
    // this is not by itself evidence that the model is FEM-ready.
    scale = 1;
    uncertaintyPct = 0;
    confidence = 'medium';
    scaleMethod = 'identity';
    femReady = false;
  } else if (typeof fusedResult === 'number' || typeof fusedResult === 'string') {
    scale = positiveNumber(fusedResult);
    if (scale === null) {
      return invalidDimensions(
        'numeric scale must be finite and greater than zero',
        modelBboxUnits
      );
    }
    uncertaintyPct = 0;
    confidence = 'high';
    scaleMethod = 'numeric';
    femReady = false;
  } else if (isObject(fusedResult)) {
    if (fusedResult.valid === false) {
      return invalidDimensions(
        fusedResult.reason || 'fused result is flagged invalid',
        modelBboxUnits
      );
    }

    scale = firstPositive(
      fusedResult.scale,
      fusedResult.scale_m_per_unit,
      fusedResult.fusedScale
    );
    if (scale === null) {
      return invalidDimensions(
        'fused result does not contain a finite positive scale',
        modelBboxUnits
      );
    }

    const providedUncertainty = firstNonNegative(
      fusedResult.uncertaintyPct,
      fusedResult.uncertainty_pct
    );
    hasUncertainty = providedUncertainty !== null;
    uncertaintyPct = providedUncertainty ?? 0;
    uncertaintyPct = clamp(uncertaintyPct, 0, 100);

    if (
      fusedResult.confidence === 'high' ||
      fusedResult.confidence === 'medium' ||
      fusedResult.confidence === 'low'
    ) {
      confidence = fusedResult.confidence;
    } else if (uncertaintyPct <= 5) {
      confidence = 'high';
    } else if (uncertaintyPct <= 12) {
      confidence = 'medium';
    } else {
      confidence = 'low';
    }

    const femValue =
      typeof fusedResult.femReady === 'boolean'
        ? fusedResult.femReady
        : typeof fusedResult.fem_ready === 'boolean'
          ? fusedResult.fem_ready
          : null;
    femReady =
      femValue ??
      (hasUncertainty &&
        uncertaintyPct <= FEM_READY_MAX_UNCERTAINTY_PCT &&
        confidence !== 'low');

    scaleMethod =
      typeof fusedResult.method === 'string' ? fusedResult.method : 'fused';
  } else {
    return invalidDimensions(
      'fused result must be a number or an object',
      modelBboxUnits
    );
  }

  const widthM = bbox.width * scale;
  const lengthM = bbox.length * scale;
  const heightM = bbox.height * scale;
  const relativeUncertainty = uncertaintyPct / 100;

  const lower = [
    Math.max(0, widthM * (1 - relativeUncertainty)),
    Math.max(0, lengthM * (1 - relativeUncertainty)),
    Math.max(0, heightM * (1 - relativeUncertainty))
  ];
  const upper = [
    widthM * (1 + relativeUncertainty),
    lengthM * (1 + relativeUncertainty),
    heightM * (1 + relativeUncertainty)
  ];

  const dimensionsM = [widthM, lengthM, heightM];

  return {
    method: 'dimensions',
    scale: round(scale, 12),
    uncertaintyPct: round(uncertaintyPct, 4),
    confidence,
    femReady,
    dimensionsM,
    widthM,
    lengthM,
    heightM,
    width: widthM,
    length: lengthM,
    height: heightM,
    W: widthM,
    L: lengthM,
    H: heightM,
    bounds: {
      coverage: '1-sigma',
      lower,
      upper,
      min: lower,
      max: upper,
      dimensionsM: { min: lower, max: upper },
      widthM: { min: lower[0], max: upper[0] },
      lengthM: { min: lower[1], max: upper[1] },
      heightM: { min: lower[2], max: upper[2] }
    },
    valid: true,
    detail: {
      modelBboxUnits: [bbox.width, bbox.length, bbox.height],
      scaleMethod,
      relativeUncertaintyPct: round(uncertaintyPct, 4)
    }
  };
}
