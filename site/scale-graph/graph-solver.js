/**
 * Birikimli Denklem Ağı (Temporal Measurement Graph) çözücüsü.
 * Sıfır dış bağımlılık: hem tarayıcıda hem Node.js ortamında doğrudan çalışır.
 *
 * Temel fikir:
 * Her karede aynı sahnede görünen iki nesne arasında derinlik düzeltmeli oran
 * denklemi kurulur:
 *   L_A / L_B = (p_A * d_A * cos(theta_B)) / (p_B * d_B * cos(theta_A))
 * Log-uzayında (x_i = ln L_i) bu denklem doğrusaldır:
 *   x_A - x_B = ln(r)
 * Tek bir referans nesnesinin gerçek boyutu (x_ref = ln L_ref) girildiğinde
 * tüm bağlı bileşen IRLS Huber ağırlıklı en küçük kareler ile zincirleme çözülür.
 */

export const PRESET_ANCHORS = [
  { id: 'coin_1tl', label: '1 TL Bozuk Para', cm: 2.615, hint: '2,615 cm' },
  { id: 'credit_card', label: 'Kredi Kartı', cm: 8.56, hint: '8,56 cm' },
  { id: 'a4_short', label: 'A4 Kısa Kenar', cm: 21.0, hint: '21,0 cm' },
  { id: 'door_width', label: 'Standart Kapı Genişliği', cm: 90.0, hint: '90,0 cm' },
  { id: 'door_height', label: 'Standart Kapı Yüksekliği', cm: 204.0, hint: '204,0 cm' },
];

/**
 * İki nesnenin piksel uzunluğu, göreli derinliği ve perspektif açısından
 * derinlik düzeltmeli gerçek uzunluk oranını (L_A / L_B) hesaplar.
 */
export function computeDepthCorrectedRatio({
  pxA,
  depthA,
  pxB,
  depthB,
  angleADeg = 0,
  angleBDeg = 0,
}) {
  const pA = Number(pxA);
  const dA = Number(depthA);
  const pB = Number(pxB);
  const dB = Number(depthB);
  const aA = Number(angleADeg) || 0;
  const aB = Number(angleBDeg) || 0;

  if (!Number.isFinite(pA) || pA <= 0) {
    throw new Error('pxA pozitif bir sayı olmalıdır.');
  }
  if (!Number.isFinite(pB) || pB <= 0) {
    throw new Error('pxB pozitif bir sayı olmalıdır.');
  }
  if (!Number.isFinite(dA) || dA <= 0) {
    throw new Error('depthA pozitif bir sayı olmalıdır.');
  }
  if (!Number.isFinite(dB) || dB <= 0) {
    throw new Error('depthB pozitif bir sayı olmalıdır.');
  }
  if (Math.abs(aA) >= 85 || Math.abs(aB) >= 85) {
    throw new Error('Perspektif açısı -85° ile +85° arasında olmalıdır.');
  }

  const radA = (aA * Math.PI) / 180;
  const radB = (aB * Math.PI) / 180;
  const cosA = Math.cos(radA);
  const cosB = Math.cos(radB);

  const rawPixelRatio = pA / pB;
  const depthFactor = dA / dB;
  const angleFactor = cosB / cosA;
  const ratio = rawPixelRatio * depthFactor * angleFactor;

  return {
    ratio,
    logRatio: Math.log(ratio),
    rawPixelRatio,
    depthFactor,
    angleFactor,
    cosA,
    cosB,
  };
}

/**
 * Kısmi pivotlu Gauss eliminasyonu ile A x = b çözer.
 */
function solveLinearSystem(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-12) {
      return null;
    }
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }
    const pivot = M[col][col];
    for (let c = col; c <= n; c++) {
      M[col][c] /= pivot;
    }
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      if (factor === 0) continue;
      for (let c = col; c <= n; c++) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }

  return M.map((row) => row[n]);
}

/**
 * Gauss-Jordan ile simetrik pozitif tanımlı matrisin tersini hesaplar (belirsizlik kestirimi için).
 */
function invertMatrix(A) {
  const n = A.length;
  const M = A.map((row, i) => {
    const aug = new Array(n).fill(0);
    aug[i] = 1;
    return [...row, ...aug];
  });

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-12) {
      return null;
    }
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }
    const pivot = M[col][col];
    for (let c = 0; c < 2 * n; c++) {
      M[col][c] /= pivot;
    }
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      if (factor === 0) continue;
      for (let c = 0; c < 2 * n; c++) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }

  return M.map((row) => row.slice(n));
}

/**
 * Log-uzayında IRLS Huber ağırlıklı en küçük kareler ile ölçüm ağını çözer.
 *
 * @param {Object} params
 * @param {Array<{id:string, label?:string}>} [params.nodes]
 * @param {Array<{id?:string, from?:string, to?:string, nodeA?:string, nodeB?:string, ratio:number, confidence?:number, frameId?:string, note?:string}>} params.observations
 * @param {Array<{nodeId:string, cm?:number, valueCm?:number, lengthCm?:number, label?:string, weight?:number, uncertaintyPct?:number}>} [params.anchors]
 * @param {number} [params.huberDelta=0.08]
 * @param {number} [params.maxIter=30]
 * @param {number} [params.outlierThreshold=0.12]
 */
export function solveMeasurementGraph({
  nodes = [],
  observations = [],
  anchors = [],
  huberDelta = 0.08,
  maxIter = 30,
  outlierThreshold = 0.12,
} = {}) {
  // 1. Düğüm sözlüğünü topla (hem nodes listesinden hem gözlem/referanslardan)
  const nodeMap = new Map();
  for (const n of nodes) {
    if (!n || !n.id) continue;
    nodeMap.set(n.id, {
      id: n.id,
      label: n.label || n.id,
    });
  }

  const normalizedObs = [];
  for (let i = 0; i < observations.length; i++) {
    const raw = observations[i];
    if (!raw) continue;
    const from = raw.from || raw.nodeA;
    const to = raw.to || raw.nodeB;
    const ratio = Number(raw.ratio);
    if (!from || !to || from === to || !Number.isFinite(ratio) || ratio <= 0) {
      continue;
    }
    if (!nodeMap.has(from)) nodeMap.set(from, { id: from, label: from });
    if (!nodeMap.has(to)) nodeMap.set(to, { id: to, label: to });

    const confidence = Number.isFinite(Number(raw.confidence))
      ? Math.max(0.05, Math.min(1.0, Number(raw.confidence)))
      : 1.0;

    normalizedObs.push({
      id: raw.id || `obs_${i + 1}`,
      from,
      to,
      ratio,
      logRatio: Math.log(ratio),
      confidence,
      frameId: raw.frameId || null,
      note: raw.note || '',
      pxA: raw.pxA ?? null,
      pxB: raw.pxB ?? null,
      depthA: raw.depthA ?? null,
      depthB: raw.depthB ?? null,
      angleADeg: raw.angleADeg ?? 0,
      angleBDeg: raw.angleBDeg ?? 0,
    });
  }

  const normalizedAnchors = [];
  const anchorByNode = new Map();
  for (const raw of anchors || []) {
    if (!raw || !raw.nodeId) continue;
    const cm = Number(raw.cm ?? raw.valueCm ?? raw.lengthCm);
    if (!Number.isFinite(cm) || cm <= 0) continue;
    if (!nodeMap.has(raw.nodeId)) {
      nodeMap.set(raw.nodeId, { id: raw.nodeId, label: raw.label || raw.nodeId });
    }
    const anchorWeight = Number.isFinite(Number(raw.weight)) && Number(raw.weight) > 0
      ? Number(raw.weight)
      : Number.isFinite(Number(raw.uncertaintyPct)) && Number(raw.uncertaintyPct) > 0
        ? 1 / Math.pow(Number(raw.uncertaintyPct) / 100, 2)
        : 1e4;
    const entry = {
      nodeId: raw.nodeId,
      cm,
      logCm: Math.log(cm),
      label: raw.label || 'Referans',
      weight: anchorWeight,
      uncertaintyPct: Number.isFinite(Number(raw.uncertaintyPct)) ? Number(raw.uncertaintyPct) : 0,
    };
    normalizedAnchors.push(entry);
    anchorByNode.set(raw.nodeId, entry);
  }

  const allNodeIds = Array.from(nodeMap.keys());

  // 2. Bağlı bileşenleri (connected components) bul
  const adj = new Map();
  for (const id of allNodeIds) adj.set(id, []);
  for (const obs of normalizedObs) {
    adj.get(obs.from).push(obs.to);
    adj.get(obs.to).push(obs.from);
  }

  const visited = new Set();
  const components = [];
  for (const id of allNodeIds) {
    if (visited.has(id)) continue;
    const comp = [];
    const queue = [id];
    visited.add(id);
    while (queue.length > 0) {
      const cur = queue.shift();
      comp.push(cur);
      for (const nxt of adj.get(cur)) {
        if (!visited.has(nxt)) {
          visited.add(nxt);
          queue.push(nxt);
        }
      }
    }
    components.push(comp);
  }

  // 3. Her bağlı bileşeni ayrı ayrı çöz
  const nodeResults = new Map();
  const obsDiagnostics = new Map();
  let totalInlierSqErr = 0;
  let totalInlierCount = 0;
  let totalOutlierCount = 0;

  for (let cIdx = 0; cIdx < components.length; cIdx++) {
    const compNodes = components[cIdx];
    const compSet = new Set(compNodes);
    const localIdx = new Map();
    compNodes.forEach((id, idx) => localIdx.set(id, idx));

    const compObs = normalizedObs.filter((o) => compSet.has(o.from) && compSet.has(o.to));
    const compAnchors = normalizedAnchors.filter((a) => compSet.has(a.nodeId));
    const hasAnchor = compAnchors.length > 0;
    const n = compNodes.length;

    // Gözlemi olmayan tekil düğüm
    if (n === 1 && compObs.length === 0) {
      const id = compNodes[0];
      const anchor = compAnchors[0] || null;
      nodeResults.set(id, {
        id,
        label: nodeMap.get(id).label,
        componentId: cIdx,
        resolved: Boolean(anchor),
        isAnchor: Boolean(anchor),
        anchorCm: anchor ? anchor.cm : null,
        lengthCm: anchor ? anchor.cm : null,
        lengthM: anchor ? anchor.cm / 100 : null,
        uncertaintyPct: anchor ? anchor.uncertaintyPct : null,
        source: anchor ? 'Referans' : 'Bağlantısız',
        degree: 0,
      });
      continue;
    }

    // IRLS Huber döngüsü (referans yoksa ilk düğümü x_0 = 0 sabitleyerek iç tutarlılık ölçülür)
    let x = new Array(n).fill(0);
    const huberWeights = new Array(compObs.length).fill(1.0);
    let lastH = null;

    for (let iter = 0; iter < maxIter; iter++) {
      const H = Array.from({ length: n }, () => new Array(n).fill(0));
      const g = new Array(n).fill(0);

      for (let oi = 0; oi < compObs.length; oi++) {
        const obs = compObs[oi];
        const i = localIdx.get(obs.from);
        const j = localIdx.get(obs.to);
        const w = obs.confidence * huberWeights[oi];

        H[i][i] += w;
        H[j][j] += w;
        H[i][j] -= w;
        H[j][i] -= w;

        g[i] += w * obs.logRatio;
        g[j] -= w * obs.logRatio;
      }

      if (hasAnchor) {
        for (const anc of compAnchors) {
          const k = localIdx.get(anc.nodeId);
          H[k][k] += anc.weight;
          g[k] += anc.weight * anc.logCm;
        }
      } else {
        // Göreli tutarlılık hesabı için geçici gauge sabitlemesi
        H[0][0] += 1e4;
      }

      const xNext = solveLinearSystem(H, g);
      if (!xNext) break;
      lastH = H;

      let maxDiff = 0;
      for (let k = 0; k < n; k++) {
        const d = Math.abs(xNext[k] - x[k]);
        if (d > maxDiff) maxDiff = d;
      }
      x = xNext;

      // Huber ağırlıklarını güncelle
      for (let oi = 0; oi < compObs.length; oi++) {
        const obs = compObs[oi];
        const i = localIdx.get(obs.from);
        const j = localIdx.get(obs.to);
        const resid = Math.abs((x[i] - x[j]) - obs.logRatio);
        huberWeights[oi] = resid <= huberDelta ? 1.0 : huberDelta / resid;
      }

      if (maxDiff < 1e-9 && iter >= 1) break;
    }

    // Gözlem artıkları ve aykırı kare tespiti
    let compWeightedSqErr = 0;
    for (let oi = 0; oi < compObs.length; oi++) {
      const obs = compObs[oi];
      const i = localIdx.get(obs.from);
      const j = localIdx.get(obs.to);
      const logPred = x[i] - x[j];
      const logResidual = logPred - obs.logRatio;
      const absLogErr = Math.abs(logResidual);
      const predictedRatio = Math.exp(logPred);
      const errorPct = Math.abs(obs.ratio / predictedRatio - 1) * 100;
      const isOutlier = absLogErr > outlierThreshold;

      const effW = obs.confidence * huberWeights[oi];
      compWeightedSqErr += effW * logResidual * logResidual;

      if (isOutlier) {
        totalOutlierCount += 1;
      } else {
        totalInlierSqErr += logResidual * logResidual;
        totalInlierCount += 1;
      }

      obsDiagnostics.set(obs.id, {
        ...obs,
        predictedRatio,
        logResidual,
        errorPct,
        huberWeight: huberWeights[oi],
        isOutlier,
        componentId: cIdx,
      });
    }

    // Kovaryans & belirsizlik kestirimi
    const invH = lastH ? invertMatrix(lastH) : null;
    const dof = Math.max(0, compObs.length + (hasAnchor ? compAnchors.length : 1) - n);
    const baseSigma = 0.015; // %1.5 tek-kare temel piksel/derinlik belirsizliği
    const empiricalVar = dof > 0 ? compWeightedSqErr / dof : 0;
    const sigmaSq = Math.max(baseSigma * baseSigma, empiricalVar);

    // Düğüm derecelerini hesapla
    const degreeCount = new Map();
    for (const id of compNodes) degreeCount.set(id, 0);
    for (const obs of compObs) {
      degreeCount.set(obs.from, (degreeCount.get(obs.from) || 0) + 1);
      degreeCount.set(obs.to, (degreeCount.get(obs.to) || 0) + 1);
    }

    for (let k = 0; k < n; k++) {
      const id = compNodes[k];
      const anchor = anchorByNode.get(id) || null;
      const lengthCm = hasAnchor ? Math.exp(x[k]) : null;
      let uncertaintyPct = null;

      if (hasAnchor) {
        if (anchor && compAnchors.length === 1) {
          uncertaintyPct = anchor.uncertaintyPct || 0;
        } else if (invH && Number.isFinite(invH[k][k]) && invH[k][k] >= 0) {
          const logStd = Math.sqrt(invH[k][k] * sigmaSq);
          uncertaintyPct = Number(((Math.exp(logStd) - 1) * 100).toFixed(2));
        } else {
          uncertaintyPct = Number((baseSigma * 100).toFixed(2));
        }
      }

      nodeResults.set(id, {
        id,
        label: nodeMap.get(id).label,
        componentId: cIdx,
        resolved: hasAnchor,
        isAnchor: Boolean(anchor),
        anchorCm: anchor ? anchor.cm : null,
        lengthCm: lengthCm !== null ? Number(lengthCm.toFixed(2)) : null,
        lengthM: lengthCm !== null ? Number((lengthCm / 100).toFixed(4)) : null,
        uncertaintyPct,
        source: anchor
          ? `Referans (${anchor.label})`
          : hasAnchor
            ? 'Zincirleme Çözüm'
            : 'Referans Bekliyor',
        degree: degreeCount.get(id) || 0,
      });
    }
  }

  const solvedNodes = allNodeIds.map((id) => nodeResults.get(id));
  const solvedObservations = normalizedObs.map((o) => obsDiagnostics.get(o.id));
  const resolvedCount = solvedNodes.filter((n) => n.resolved).length;

  // Ağ tutarlılık puanı (%)
  let consistencyPct = 100;
  if (solvedObservations.length === 0) {
    consistencyPct = 100;
  } else {
    const rmsInlier = totalInlierCount > 0
      ? Math.sqrt(totalInlierSqErr / totalInlierCount)
      : 0;
    const outlierPenalty = 1 - 0.18 * (totalOutlierCount / solvedObservations.length);
    consistencyPct = Math.max(
      0,
      Math.min(100, Math.round(100 * Math.exp(-rmsInlier * 4.5) * outlierPenalty * 10) / 10),
    );
  }

  return {
    nodes: solvedNodes,
    observations: solvedObservations,
    anchors: normalizedAnchors,
    summary: {
      nodeCount: solvedNodes.length,
      observationCount: solvedObservations.length,
      resolvedCount,
      unresolvedCount: solvedNodes.length - resolvedCount,
      anchorCount: normalizedAnchors.length,
      componentCount: components.length,
      outlierCount: totalOutlierCount,
      consistencyPct,
      fullyResolved: solvedNodes.length > 0 && resolvedCount === solvedNodes.length,
    },
  };
}

/**
 * Zengin Türkçe örnek senaryolar:
 * - oda: 5 nesne, 8 kare (döngü kontrolleri + 1 bulanık aykırı kare)
 * - saha: 5 nesne, 7 kare (derinlik farkları + döngü kontrolleri + 1 perspektif sapmalı kare)
 */
export const DEMO_SCENARIOS = {
  oda: {
    id: 'oda',
    title: 'Oda Taraması · Bozuk Para → Duvar',
    description:
      'Masa üzerindeki 1 TL bozuk paradan başlayarak sandalye, masa, kapı ve oda duvarını tek bir birikimli denklem ağıyla çözer.',
    nodes: [
      { id: 'coin_01', label: '1 TL Bozuk Para' },
      { id: 'chair_01', label: 'Sandalye Genişliği' },
      { id: 'table_01', label: 'Masa Uzunluğu' },
      { id: 'door_01', label: 'Kapı Yüksekliği' },
      { id: 'wall_01', label: 'Duvar Uzunluğu' },
    ],
    observations: [
      {
        id: 'oda_f1',
        frameId: 'Kare #01',
        from: 'chair_01',
        to: 'coin_01',
        pxA: 422,
        depthA: 1.8,
        pxB: 43.2,
        depthB: 1.0,
        angleADeg: 4,
        angleBDeg: 0,
        ratio: computeDepthCorrectedRatio({ pxA: 422, depthA: 1.8, pxB: 43.2, depthB: 1.0, angleADeg: 4, angleBDeg: 0 }).ratio,
        confidence: 0.92,
        note: 'Masa kenarında bozuk para ile sandalye birlikte göründü',
      },
      {
        id: 'oda_f2',
        frameId: 'Kare #02',
        from: 'table_01',
        to: 'chair_01',
        pxA: 512,
        depthA: 2.2,
        pxB: 240,
        depthB: 1.8,
        angleADeg: 5,
        angleBDeg: 3,
        ratio: computeDepthCorrectedRatio({ pxA: 512, depthA: 2.2, pxB: 240, depthB: 1.8, angleADeg: 5, angleBDeg: 3 }).ratio,
        confidence: 0.94,
        note: 'Masa ve sandalye ön açıdan çekildi',
      },
      {
        id: 'oda_f3',
        frameId: 'Kare #03',
        from: 'table_01',
        to: 'chair_01',
        pxA: 446,
        depthA: 2.5,
        pxB: 214,
        depthB: 2.0,
        angleADeg: 0,
        angleBDeg: 0,
        ratio: computeDepthCorrectedRatio({ pxA: 446, depthA: 2.5, pxB: 214, depthB: 2.0 }).ratio,
        confidence: 0.90,
        note: 'İkinci açıdan masa/sandalye çapraz teyidi',
      },
      {
        id: 'oda_f4',
        frameId: 'Kare #04',
        from: 'door_01',
        to: 'table_01',
        pxA: 495,
        depthA: 3.3,
        pxB: 384,
        depthB: 2.5,
        angleADeg: 0,
        angleBDeg: 4,
        ratio: computeDepthCorrectedRatio({ pxA: 495, depthA: 3.3, pxB: 384, depthB: 2.5, angleADeg: 0, angleBDeg: 4 }).ratio,
        confidence: 0.93,
        note: 'Masa ucu ile oda kapısı aynı karede',
      },
      {
        id: 'oda_f5',
        frameId: 'Kare #05',
        from: 'door_01',
        to: 'chair_01',
        pxA: 530,
        depthA: 3.6,
        pxB: 196,
        depthB: 2.2,
        angleADeg: 2,
        angleBDeg: 0,
        ratio: computeDepthCorrectedRatio({ pxA: 530, depthA: 3.6, pxB: 196, depthB: 2.2, angleADeg: 2, angleBDeg: 0 }).ratio,
        confidence: 0.88,
        note: 'Kapı–sandalye döngü kapama kontrolü',
      },
      {
        id: 'oda_f6',
        frameId: 'Kare #06',
        from: 'wall_01',
        to: 'door_01',
        pxA: 640,
        depthA: 4.5,
        pxB: 416,
        depthB: 3.9,
        angleADeg: 0,
        angleBDeg: 0,
        ratio: computeDepthCorrectedRatio({ pxA: 640, depthA: 4.5, pxB: 416, depthB: 3.9 }).ratio,
        confidence: 0.91,
        note: 'Kapı ile oda duvarı geniş açı taraması',
      },
      {
        id: 'oda_f7',
        frameId: 'Kare #07',
        from: 'wall_01',
        to: 'table_01',
        pxA: 620,
        depthA: 4.6,
        pxB: 317,
        depthB: 3.0,
        angleADeg: 0,
        angleBDeg: 0,
        ratio: computeDepthCorrectedRatio({ pxA: 620, depthA: 4.6, pxB: 317, depthB: 3.0 }).ratio,
        confidence: 0.89,
        note: 'Duvar–masa ikinci döngü kontrolü',
      },
      {
        id: 'oda_f8',
        frameId: 'Kare #08',
        from: 'table_01',
        to: 'chair_01',
        pxA: 615,
        depthA: 2.5,
        pxB: 210,
        depthB: 1.9,
        angleADeg: 0,
        angleBDeg: 0,
        ratio: computeDepthCorrectedRatio({ pxA: 615, depthA: 2.5, pxB: 210, depthB: 1.9 }).ratio,
        confidence: 0.65,
        note: 'Hızlı dönüşte hareket bulanıklığı olan aykırı kare (IRLS bastırır)',
      },
    ],
    defaultAnchor: { nodeId: 'coin_01', cm: 2.615, label: '1 TL Bozuk Para' },
    quickAnchors: [
      { nodeId: 'coin_01', cm: 2.615, label: '1 TL (2,615 cm)' },
      { nodeId: 'door_01', cm: 204.0, label: 'Kapı (204 cm)' },
      { nodeId: 'table_01', cm: 120.0, label: 'Masa (120 cm)' },
    ],
  },

  saha: {
    id: 'saha',
    title: 'Saha / Cephe · Kredi Kartı → Kolon',
    description:
      'Cephedeki bir tuğla yanına tutulan banka kartından başlayarak pencere, giriş kapısı ve tüm bina cephesini ölçeklendirir.',
    nodes: [
      { id: 'card_01', label: 'Banka Kartı' },
      { id: 'brick_01', label: 'Tuğla / Blok' },
      { id: 'window_01', label: 'Pencere Genişliği' },
      { id: 'door_02', label: 'Giriş Kapısı' },
      { id: 'facade_01', label: 'Cephe Uzunluğu' },
    ],
    observations: [
      {
        id: 'saha_f1',
        frameId: 'Kare #01',
        from: 'brick_01',
        to: 'card_01',
        pxA: 365,
        depthA: 1.2,
        pxB: 96,
        depthB: 1.0,
        angleADeg: 0,
        angleBDeg: 0,
        ratio: computeDepthCorrectedRatio({ pxA: 365, depthA: 1.2, pxB: 96, depthB: 1.0 }).ratio,
        confidence: 0.95,
        note: 'Kart tuğla bloğun hemen yanında yakından çekildi',
      },
      {
        id: 'saha_f2',
        frameId: 'Kare #02',
        from: 'window_01',
        to: 'brick_01',
        pxA: 488,
        depthA: 3.1,
        pxB: 196,
        depthB: 2.15,
        angleADeg: 4,
        angleBDeg: 0,
        ratio: computeDepthCorrectedRatio({ pxA: 488, depthA: 3.1, pxB: 196, depthB: 2.15, angleADeg: 4, angleBDeg: 0 }).ratio,
        confidence: 0.91,
        note: 'Zemin kat penceresi ve tuğla sırası',
      },
      {
        id: 'saha_f3',
        frameId: 'Kare #03',
        from: 'door_02',
        to: 'window_01',
        pxA: 450,
        depthA: 4.2,
        pxB: 325,
        depthB: 3.88,
        angleADeg: 0,
        angleBDeg: 0,
        ratio: computeDepthCorrectedRatio({ pxA: 450, depthA: 4.2, pxB: 325, depthB: 3.88 }).ratio,
        confidence: 0.93,
        note: 'Giriş kapısı ile yan pencere birlikte',
      },
      {
        id: 'saha_f4',
        frameId: 'Kare #04',
        from: 'door_02',
        to: 'brick_01',
        pxA: 510,
        depthA: 4.5,
        pxB: 158,
        depthB: 2.7,
        angleADeg: 3,
        angleBDeg: 0,
        ratio: computeDepthCorrectedRatio({ pxA: 510, depthA: 4.5, pxB: 158, depthB: 2.7, angleADeg: 3, angleBDeg: 0 }).ratio,
        confidence: 0.87,
        note: 'Giriş kapısı–tuğla döngü teyidi',
      },
      {
        id: 'saha_f5',
        frameId: 'Kare #05',
        from: 'facade_01',
        to: 'door_02',
        pxA: 720,
        depthA: 9.2,
        pxB: 232,
        depthB: 7.7,
        angleADeg: 5,
        angleBDeg: 5,
        ratio: computeDepthCorrectedRatio({ pxA: 720, depthA: 9.2, pxB: 232, depthB: 7.7, angleADeg: 5, angleBDeg: 5 }).ratio,
        confidence: 0.92,
        note: 'Karşı kaldırımdan tüm cephe ve giriş kapısı',
      },
      {
        id: 'saha_f6',
        frameId: 'Kare #06',
        from: 'facade_01',
        to: 'window_01',
        pxA: 710,
        depthA: 9.5,
        pxB: 158,
        depthB: 7.65,
        angleADeg: 4,
        angleBDeg: 2,
        ratio: computeDepthCorrectedRatio({ pxA: 710, depthA: 9.5, pxB: 158, depthB: 7.65, angleADeg: 4, angleBDeg: 2 }).ratio,
        confidence: 0.90,
        note: 'Cephe–pencere döngü kontrolü',
      },
      {
        id: 'saha_f7',
        frameId: 'Kare #07',
        from: 'window_01',
        to: 'brick_01',
        pxA: 540,
        depthA: 3.6,
        pxB: 140,
        depthB: 2.8,
        angleADeg: 0,
        angleBDeg: 0,
        ratio: computeDepthCorrectedRatio({ pxA: 540, depthA: 3.6, pxB: 140, depthB: 2.8 }).ratio,
        confidence: 0.60,
        note: 'Eğik açıdan çekilen hatalı derinlikli aykırı kare',
      },
    ],
    defaultAnchor: { nodeId: 'card_01', cm: 8.56, label: 'Kredi Kartı' },
    quickAnchors: [
      { nodeId: 'card_01', cm: 8.56, label: 'Kredi Kartı (8,56 cm)' },
      { nodeId: 'door_02', cm: 210.0, label: 'Giriş Kapısı (210 cm)' },
      { nodeId: 'window_01', cm: 140.0, label: 'Pencere (140 cm)' },
    ],
  },
};
