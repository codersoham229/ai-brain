import * as THREE from 'three';
import {
  DendriteSegmentData,
  DendriteTerminal,
  LayerRole,
  NeuralNetworkData,
  NeuronData,
  NeuronMorphology,
  SynapseConnection,
} from '../types/neural';
import {
  createRng,
  organicNoise3D,
  randomInCone,
  randomRange,
  randomUnitVector,
} from '../utils/math';

interface LayerSpec {
  role: LayerRole;
  prefix: string;
  count: number;
  xCenter: number;
  xSpread: number;
  radiusY: number;
  radiusZ: number;
}

const LAYER_SPECS: LayerSpec[] = [
  { role: 'input', prefix: 'IN', count: 18, xCenter: -58, xSpread: 6.5, radiusY: 26, radiusZ: 28 },
  { role: 'hidden-1', prefix: 'H1', count: 26, xCenter: -29, xSpread: 7.5, radiusY: 32, radiusZ: 34 },
  { role: 'hidden-2', prefix: 'H2', count: 30, xCenter: 0, xSpread: 8.5, radiusY: 35, radiusZ: 36 },
  { role: 'hidden-3', prefix: 'H3', count: 24, xCenter: 29, xSpread: 7.5, radiusY: 30, radiusZ: 32 },
  { role: 'output', prefix: 'OUT', count: 12, xCenter: 58, xSpread: 6.0, radiusY: 21, radiusZ: 23 },
];

const MORPHOLOGIES: NeuronMorphology[] = ['pyramidal', 'multipolar', 'stellate', 'purkinje'];

function buildCurvedBranchPoints(
  start: THREE.Vector3,
  initialDir: THREE.Vector3,
  length: number,
  segments: number,
  curvature: number,
  seed: number,
  rng: () => number
): { points: THREE.Vector3[]; endDir: THREE.Vector3 } {
  const points: THREE.Vector3[] = [start.clone()];
  const stepLen = length / segments;
  const dir = initialDir.clone().normalize();
  const pos = start.clone();

  for (let i = 1; i <= segments; i++) {
    const noise = organicNoise3D(pos, seed + i * 0.37);
    const jitter = new THREE.Vector3(
      randomRange(rng, -0.18, 0.18),
      randomRange(rng, -0.18, 0.18),
      randomRange(rng, -0.18, 0.18)
    );
    dir.addScaledVector(noise, curvature).addScaledVector(jitter, curvature * 0.5).normalize();
    pos.addScaledVector(dir, stepLen);
    points.push(pos.clone());
  }

  return { points, endDir: dir };
}

function generateDendritesForNeuron(
  neuronId: number,
  somaPos: THREE.Vector3,
  somaRadius: number,
  layerIndex: number,
  morphology: NeuronMorphology,
  rng: () => number
): { dendrites: DendriteSegmentData[]; terminals: DendriteTerminal[] } {
  const dendrites: DendriteSegmentData[] = [];
  const terminals: DendriteTerminal[] = [];

  // Primary dendrites tend to face slightly backward (-X) toward incoming signals,
  // while still radiating organically in 3D.
  const primaryCount =
    morphology === 'purkinje' ? 7 : morphology === 'pyramidal' ? 6 : 5 + Math.floor(rng() * 3);

  const primaryRadius = somaRadius * 0.22;

  for (let p = 0; p < primaryCount; p++) {
    let dir = randomUnitVector(rng);
    // Bias dendrites slightly toward -X (upstream) except input layer which fans out
    if (layerIndex > 0 && rng() < 0.72) {
      dir.x = -Math.abs(dir.x) * 0.85 - 0.25;
      dir.normalize();
    }

    const startPos = somaPos.clone().addScaledVector(dir, somaRadius * 0.82);
    const primaryLen = randomRange(rng, 3.8, 6.4);
    const primaryBranch = buildCurvedBranchPoints(
      startPos,
      dir,
      primaryLen,
      4,
      0.26,
      neuronId * 17.3 + p * 5.1,
      rng
    );

    const pRadiusEnd = primaryRadius * 0.52;
    dendrites.push({
      points: primaryBranch.points,
      radiusStart: primaryRadius,
      radiusEnd: pRadiusEnd,
      depth: 0,
      neuronId,
      progressStart: 0,
      progressEnd: 0.45,
      seed: neuronId * 13 + p,
    });

    // Secondary branches
    const secCount = 2 + (rng() < 0.55 ? 1 : 0);
    for (let s = 0; s < secCount; s++) {
      const attachIdx = s === 0 ? primaryBranch.points.length - 1 : Math.max(2, primaryBranch.points.length - 2);
      const secStart = primaryBranch.points[attachIdx].clone();
      const secDir = randomInCone(primaryBranch.endDir, 0.35, 0.95, rng);
      const secLen = randomRange(rng, 2.4, 4.2);

      const secBranch = buildCurvedBranchPoints(
        secStart,
        secDir,
        secLen,
        3,
        0.32,
        neuronId * 31.7 + p * 11 + s * 3,
        rng
      );

      const sRadiusStart = pRadiusEnd * 0.88;
      const sRadiusEnd = sRadiusStart * 0.46;
      dendrites.push({
        points: secBranch.points,
        radiusStart: sRadiusStart,
        radiusEnd: sRadiusEnd,
        depth: 1,
        neuronId,
        progressStart: 0.45,
        progressEnd: 0.78,
        seed: neuronId * 29 + p * 7 + s,
      });

      // Tertiary fine branches
      const tertCount = 2;
      for (let t = 0; t < tertCount; t++) {
        const tAttachIdx = t === 0 ? secBranch.points.length - 1 : Math.max(1, secBranch.points.length - 2);
        const tertStart = secBranch.points[tAttachIdx].clone();
        const tertDir = randomInCone(secBranch.endDir, 0.35, 1.05, rng);
        const tertLen = randomRange(rng, 1.3, 2.5);

        const tertBranch = buildCurvedBranchPoints(
          tertStart,
          tertDir,
          tertLen,
          2,
          0.36,
          neuronId * 47.1 + p * 13 + s * 5 + t,
          rng
        );

        const tRadiusStart = sRadiusEnd * 0.85;
        const tRadiusEnd = Math.max(0.032, tRadiusStart * 0.35);

        dendrites.push({
          points: tertBranch.points,
          radiusStart: tRadiusStart,
          radiusEnd: tRadiusEnd,
          depth: 2,
          neuronId,
          progressStart: 0.78,
          progressEnd: 1.0,
          seed: neuronId * 53 + p * 11 + s * 3 + t,
        });

        const tip = tertBranch.points[tertBranch.points.length - 1].clone();
        terminals.push({
          position: tip,
          direction: tertBranch.endDir.clone(),
          neuronId,
        });
      }
    }
  }

  return { dendrites, terminals };
}

function buildOrganicAxonCurve(
  start: THREE.Vector3,
  end: THREE.Vector3,
  seed: number,
  steps: number,
  arcAmplitude: number
): THREE.Vector3[] {
  const pts: THREE.Vector3[] = [];
  const delta = new THREE.Vector3().subVectors(end, start);
  const dist = delta.length();
  const dir = delta.clone().normalize();

  // Orthogonal basis for smooth organic meandering
  const up = Math.abs(dir.y) < 0.85 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
  const ortho1 = new THREE.Vector3().crossVectors(dir, up).normalize();
  const ortho2 = new THREE.Vector3().crossVectors(dir, ortho1).normalize();

  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const p = new THREE.Vector3().lerpVectors(start, end, t);

    // Envelope tapers to 0 at start and end so endpoints match exact anatomy
    const env = Math.sin(t * Math.PI);
    const wave1 = Math.sin(t * Math.PI * 2.0 + seed * 1.7) * arcAmplitude * env;
    const wave2 = Math.cos(t * Math.PI * 1.5 + seed * 2.9) * arcAmplitude * 0.75 * env;

    // Slight forward S-curve projection
    p.addScaledVector(ortho1, wave1 * Math.min(1.0, dist * 0.04));
    p.addScaledVector(ortho2, wave2 * Math.min(1.0, dist * 0.04));
    pts.push(p);
  }

  return pts;
}

export function generateNeuralNetwork(seed = 42026): NeuralNetworkData {
  const rng = createRng(seed);
  const neurons: NeuronData[] = [];
  const layerNeuronIds: number[][] = [];

  let nextId = 0;

  // 1. Place neurons in 5 distinct 3D layers with organic spacing & collision relaxation
  for (let lIdx = 0; lIdx < LAYER_SPECS.length; lIdx++) {
    const spec = LAYER_SPECS[lIdx];
    const idsInLayer: number[] = [];
    const layerPositions: THREE.Vector3[] = [];

    for (let i = 0; i < spec.count; i++) {
      let candidate = new THREE.Vector3();
      for (let attempt = 0; attempt < 25; attempt++) {
        // Organic distribution inside an ellipsoidal disc with spiral/golden-angle hint + jitter
        const angle = (i / spec.count) * Math.PI * 2 + randomRange(rng, -0.35, 0.35);
        const radial = Math.pow(rng(), 0.55);
        const y = Math.sin(angle) * spec.radiusY * radial + randomRange(rng, -3.5, 3.5);
        const z = Math.cos(angle) * spec.radiusZ * radial + randomRange(rng, -3.5, 3.5);
        const x = spec.xCenter + randomRange(rng, -spec.xSpread, spec.xSpread);
        candidate.set(x, y, z);

        const tooClose = layerPositions.some((p) => p.distanceTo(candidate) < 9.5);
        if (!tooClose) break;
      }

      layerPositions.push(candidate.clone());

      const somaRadius = randomRange(rng, 1.05, 1.65);
      const morphology = MORPHOLOGIES[Math.floor(rng() * MORPHOLOGIES.length)];
      const { dendrites, terminals } = generateDendritesForNeuron(
        nextId,
        candidate,
        somaRadius,
        lIdx,
        morphology,
        rng
      );

      // Subtle color shift across layers: input leans cyan-indigo, middle deep violet, output cyan-violet
      const baseHue =
        lIdx === 0
          ? randomRange(rng, 0.52, 0.62)
          : lIdx === 4
          ? randomRange(rng, 0.54, 0.68)
          : randomRange(rng, 0.64, 0.78);

      neurons.push({
        id: nextId,
        label: `NC-${spec.prefix}-${String(i + 1).padStart(2, '0')}`,
        layerIndex: lIdx,
        layerRole: spec.role,
        morphology,
        position: candidate,
        somaRadius,
        seed: rng() * 100,
        phase: rng() * Math.PI * 2,
        intensity: randomRange(rng, 0.65, 1.35),
        firingRate: Number(randomRange(rng, 4.2, 38.5).toFixed(1)),
        colorHue: baseHue,
        dendrites,
        dendriteTerminals: terminals,
        axonTrunkPoints: [],
        incomingIds: [],
        outgoingIds: [],
        incomingSynapseIds: [],
        outgoingSynapseIds: [],
      });

      idsInLayer.push(nextId);
      nextId++;
    }

    layerNeuronIds.push(idsInLayer);
  }

  // 2. Wire axons from each layer to the next layer's dendritic terminals
  const synapses: SynapseConnection[] = [];
  let nextSynapseId = 0;

  for (let lIdx = 0; lIdx < LAYER_SPECS.length - 1; lIdx++) {
    const srcIds = layerNeuronIds[lIdx];
    const dstIds = layerNeuronIds[lIdx + 1];

    // Track how many incoming connections each destination neuron has so none are isolated
    const incomingCounts = new Map<number, number>();
    dstIds.forEach((id) => incomingCounts.set(id, 0));

    for (const srcId of srcIds) {
      const src = neurons[srcId];

      // Rank destination neurons by spatial proximity (favoring local 3D neighborhoods + occasional long-range)
      const rankedTargets = dstIds
        .map((dstId) => ({
          dstId,
          dist: src.position.distanceTo(neurons[dstId].position),
        }))
        .sort((a, b) => a.dist - b.dist);

      // Each neuron projects to 2 or 3 target neurons
      const targetCount = rng() < 0.45 ? 3 : 2;
      const chosenTargets: number[] = [];

      // Pick 1-2 nearest, plus 1 slightly farther or under-connected target
      for (let k = 0; k < targetCount; k++) {
        if (k < targetCount - 1) {
          const poolIdx = Math.min(rankedTargets.length - 1, k + Math.floor(rng() * 3));
          const candidateId = rankedTargets[poolIdx].dstId;
          if (!chosenTargets.includes(candidateId)) {
            chosenTargets.push(candidateId);
          }
        } else {
          // Favor an under-connected nearby neuron
          const pool = rankedTargets.slice(0, Math.min(8, rankedTargets.length));
          pool.sort(
            (a, b) => (incomingCounts.get(a.dstId) ?? 0) - (incomingCounts.get(b.dstId) ?? 0)
          );
          const candidateId = pool[0].dstId;
          if (!chosenTargets.includes(candidateId)) {
            chosenTargets.push(candidateId);
          }
        }
      }

      if (chosenTargets.length === 0) {
        chosenTargets.push(rankedTargets[0].dstId);
      }

      // Compute centroid of chosen targets to form the neuron's primary axon trunk
      const centroid = new THREE.Vector3();
      chosenTargets.forEach((tId) => centroid.add(neurons[tId].position));
      centroid.divideScalar(chosenTargets.length);

      // Bifurcation point ~68% of the way toward the target cluster
      const axonStart = src.position
        .clone()
        .add(new THREE.Vector3(src.somaRadius * 0.85, 0, 0));
      const bifurcationPoint = new THREE.Vector3().lerpVectors(axonStart, centroid, 0.66);
      bifurcationPoint.y += randomRange(rng, -2.2, 2.2);
      bifurcationPoint.z += randomRange(rng, -2.2, 2.2);

      const trunkPoints = buildOrganicAxonCurve(
        axonStart,
        bifurcationPoint,
        src.seed + 1.1,
        8,
        randomRange(rng, 2.2, 4.4)
      );
      src.axonTrunkPoints = trunkPoints;

      // Branch from bifurcation point to each target neuron's closest dendritic terminal
      for (let tIdx = 0; tIdx < chosenTargets.length; tIdx++) {
        const dstId = chosenTargets[tIdx];
        const dst = neurons[dstId];
        incomingCounts.set(dstId, (incomingCounts.get(dstId) ?? 0) + 1);

        // Find a dendritic terminal on `dst` facing toward the bifurcation point
        let bestTerminal = dst.dendriteTerminals[0];
        let bestDist = Infinity;
        for (const term of dst.dendriteTerminals) {
          const d = term.position.distanceTo(bifurcationPoint);
          if (d < bestDist) {
            bestDist = d;
            bestTerminal = term;
          }
        }

        const terminalPos = bestTerminal ? bestTerminal.position.clone() : dst.position.clone();
        const branchPoints = buildOrganicAxonCurve(
          bifurcationPoint,
          terminalPos,
          src.seed * 3.1 + tIdx * 7.7,
          5,
          randomRange(rng, 1.0, 2.2)
        );

        // Decorative fine terminal twigs near the synapse
        const sideTwigs: THREE.Vector3[][] = [];
        const twigAnchor = branchPoints[Math.max(1, branchPoints.length - 2)];
        const mainDir = new THREE.Vector3()
          .subVectors(terminalPos, twigAnchor)
          .normalize();
        const twigCount = 1 + (rng() < 0.6 ? 1 : 0);
        for (let tw = 0; tw < twigCount; tw++) {
          const twigDir = randomInCone(mainDir, 0.35, 0.9, rng);
          const twigLen = randomRange(rng, 0.9, 1.8);
          const twigBranch = buildCurvedBranchPoints(
            twigAnchor,
            twigDir,
            twigLen,
            2,
            0.25,
            nextSynapseId * 13 + tw,
            rng
          );
          sideTwigs.push(twigBranch.points);
        }

        const fullPathPoints = [...trunkPoints, ...branchPoints.slice(1)];

        const synId = nextSynapseId++;
        synapses.push({
          id: synId,
          sourceId: srcId,
          targetId: dstId,
          fullPathPoints,
          terminalBranchPoints: branchPoints,
          sideTwigs,
          targetTerminalPos: terminalPos,
          speed: randomRange(rng, 0.22, 0.44),
          phase: rng(),
          strength: randomRange(rng, 0.6, 1.25),
        });

        src.outgoingIds.push(dstId);
        src.outgoingSynapseIds.push(synId);
        dst.incomingIds.push(srcId);
        dst.incomingSynapseIds.push(synId);
      }
    }

    // Ensure every neuron in dstIds has at least 1 incoming connection
    for (const dstId of dstIds) {
      if ((incomingCounts.get(dstId) ?? 0) === 0) {
        const dst = neurons[dstId];
        let nearestSrc = neurons[srcIds[0]];
        let minDist = Infinity;
        for (const sId of srcIds) {
          const d = neurons[sId].position.distanceTo(dst.position);
          if (d < minDist) {
            minDist = d;
            nearestSrc = neurons[sId];
          }
        }
        const trunkEnd =
          nearestSrc.axonTrunkPoints[nearestSrc.axonTrunkPoints.length - 1] ?? nearestSrc.position;
        const term = dst.dendriteTerminals[0]?.position.clone() ?? dst.position.clone();
        const branchPoints = buildOrganicAxonCurve(trunkEnd, term, dstId * 9.3, 5, 1.5);
        const fullPathPoints = [...nearestSrc.axonTrunkPoints, ...branchPoints.slice(1)];
        const synId = nextSynapseId++;

        synapses.push({
          id: synId,
          sourceId: nearestSrc.id,
          targetId: dstId,
          fullPathPoints,
          terminalBranchPoints: branchPoints,
          sideTwigs: [],
          targetTerminalPos: term,
          speed: randomRange(rng, 0.24, 0.42),
          phase: rng(),
          strength: randomRange(rng, 0.7, 1.1),
        });
        nearestSrc.outgoingIds.push(dstId);
        nearestSrc.outgoingSynapseIds.push(synId);
        dst.incomingIds.push(nearestSrc.id);
        dst.incomingSynapseIds.push(synId);
      }
    }
  }

  // 3. Give output layer neurons graceful efferent axons projecting outward into cosmic space
  const outputIds = layerNeuronIds[LAYER_SPECS.length - 1];
  for (const outId of outputIds) {
    const outNeuron = neurons[outId];
    const start = outNeuron.position
      .clone()
      .add(new THREE.Vector3(outNeuron.somaRadius * 0.85, 0, 0));
    const end = start
      .clone()
      .add(new THREE.Vector3(randomRange(rng, 14, 21), randomRange(rng, -5, 5), randomRange(rng, -5, 5)));
    outNeuron.axonTrunkPoints = buildOrganicAxonCurve(
      start,
      end,
      outNeuron.seed + 5.5,
      8,
      randomRange(rng, 1.8, 3.4)
    );
  }

  return {
    neurons,
    synapses,
    layerCounts: LAYER_SPECS.map((s) => s.count),
  };
}
