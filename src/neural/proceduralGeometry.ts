import * as THREE from 'three';
import { NeuralNetworkData } from '../types/neural';

interface TubeMergeBuffers {
  positions: number[];
  normals: number[];
  indices: number[];
  aSourceIndex: number[];
  aTargetIndex: number[];
  aProgress: number[];
  aDepth: number[];
  aSeed: number[];
}

function createEmptyBuffers(): TubeMergeBuffers {
  return {
    positions: [],
    normals: [],
    indices: [],
    aSourceIndex: [],
    aTargetIndex: [],
    aProgress: [],
    aDepth: [],
    aSeed: [],
  };
}

/**
 * Appends a smooth, tapered procedural tube along `points` into `buf`
 * using parallel transport frames to avoid Frenet twisting.
 */
function appendTaperedTube(
  buf: TubeMergeBuffers,
  points: THREE.Vector3[],
  radiusStart: number,
  radiusEnd: number,
  tubularSegments: number,
  radialSegments: number,
  sourceIndex: number,
  targetIndex: number,
  progressStart: number,
  progressEnd: number,
  depth: number,
  seed: number
): void {
  if (points.length < 2) return;

  const curve = new THREE.CatmullRomCurve3(points, false, 'centripetal', 0.5);
  const baseVertexIndex = buf.positions.length / 3;

  const tangents: THREE.Vector3[] = [];
  const curvePts: THREE.Vector3[] = [];

  for (let i = 0; i <= tubularSegments; i++) {
    const t = i / tubularSegments;
    curvePts.push(curve.getPointAt(t));
    tangents.push(curve.getTangentAt(t).normalize());
  }

  // Initial normal frame
  const up =
    Math.abs(tangents[0].y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
  let normal = new THREE.Vector3().crossVectors(tangents[0], up).normalize();
  let binormal = new THREE.Vector3().crossVectors(tangents[0], normal).normalize();

  const vertexNormal = new THREE.Vector3();
  const vertexPos = new THREE.Vector3();

  for (let i = 0; i <= tubularSegments; i++) {
    const t = i / tubularSegments;
    const tangent = tangents[i];

    if (i > 0) {
      // Parallel transport rotation from previous tangent to current tangent
      const rotAxis = new THREE.Vector3().crossVectors(tangents[i - 1], tangent);
      const sinAngle = rotAxis.length();
      if (sinAngle > 1e-5) {
        rotAxis.divideScalar(sinAngle);
        const angle = Math.asin(Math.min(1, sinAngle));
        normal.applyAxisAngle(rotAxis, angle).normalize();
        binormal.crossVectors(tangent, normal).normalize();
      }
    }

    const radius = THREE.MathUtils.lerp(radiusStart, radiusEnd, t);
    const progress = THREE.MathUtils.lerp(progressStart, progressEnd, t);
    const center = curvePts[i];

    for (let j = 0; j <= radialSegments; j++) {
      const v = (j / radialSegments) * Math.PI * 2;
      const cosV = Math.cos(v);
      const sinV = Math.sin(v);

      vertexNormal
        .set(0, 0, 0)
        .addScaledVector(normal, cosV)
        .addScaledVector(binormal, sinV)
        .normalize();

      vertexPos.copy(center).addScaledVector(vertexNormal, radius);

      buf.positions.push(vertexPos.x, vertexPos.y, vertexPos.z);
      buf.normals.push(vertexNormal.x, vertexNormal.y, vertexNormal.z);
      buf.aSourceIndex.push(sourceIndex);
      buf.aTargetIndex.push(targetIndex);
      buf.aProgress.push(progress);
      buf.aDepth.push(depth);
      buf.aSeed.push(seed);
    }
  }

  const stride = radialSegments + 1;
  for (let i = 0; i < tubularSegments; i++) {
    for (let j = 0; j < radialSegments; j++) {
      const a = baseVertexIndex + i * stride + j;
      const b = baseVertexIndex + (i + 1) * stride + j;
      const c = baseVertexIndex + (i + 1) * stride + (j + 1);
      const d = baseVertexIndex + i * stride + (j + 1);

      buf.indices.push(a, b, d);
      buf.indices.push(b, c, d);
    }
  }
}

function finalizeGeometry(buf: TubeMergeBuffers): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(buf.positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(buf.normals, 3));
  geo.setAttribute('aSourceIndex', new THREE.Float32BufferAttribute(buf.aSourceIndex, 1));
  geo.setAttribute('aTargetIndex', new THREE.Float32BufferAttribute(buf.aTargetIndex, 1));
  geo.setAttribute('aProgress', new THREE.Float32BufferAttribute(buf.aProgress, 1));
  geo.setAttribute('aDepth', new THREE.Float32BufferAttribute(buf.aDepth, 1));
  geo.setAttribute('aSeed', new THREE.Float32BufferAttribute(buf.aSeed, 1));
  geo.setIndex(buf.indices);
  geo.computeBoundingSphere();
  return geo;
}

export function buildMergedDendritesGeometry(network: NeuralNetworkData): THREE.BufferGeometry {
  const buf = createEmptyBuffers();

  for (const neuron of network.neurons) {
    for (const seg of neuron.dendrites) {
      const tubularSegs = seg.depth === 0 ? 5 : seg.depth === 1 ? 4 : 3;
      const radialSegs = seg.depth === 0 ? 5 : 4;

      appendTaperedTube(
        buf,
        seg.points,
        seg.radiusStart,
        seg.radiusEnd,
        tubularSegs,
        radialSegs,
        neuron.id,
        -1,
        seg.progressStart,
        seg.progressEnd,
        seg.depth,
        seg.seed
      );
    }
  }

  return finalizeGeometry(buf);
}

export function buildMergedAxonsGeometry(network: NeuralNetworkData): THREE.BufferGeometry {
  const buf = createEmptyBuffers();

  // Synaptic axon pathways (source soma -> axon trunk -> terminal branch -> target dendritic terminal)
  for (const syn of network.synapses) {
    appendTaperedTube(
      buf,
      syn.fullPathPoints,
      0.16,
      0.045,
      14,
      5,
      syn.sourceId,
      syn.targetId,
      0.0,
      1.0,
      0,
      syn.id * 0.73
    );

    // Fine terminal twigs (telodendria) near the synapse
    for (let t = 0; t < syn.sideTwigs.length; t++) {
      appendTaperedTube(
        buf,
        syn.sideTwigs[t],
        0.048,
        0.018,
        3,
        4,
        syn.sourceId,
        syn.targetId,
        0.85,
        1.0,
        1,
        syn.id * 1.13 + t
      );
    }
  }

  // Output layer efferent axons projecting into deep cosmic space
  for (const neuron of network.neurons) {
    if (neuron.layerRole === 'output' && neuron.axonTrunkPoints.length >= 2) {
      appendTaperedTube(
        buf,
        neuron.axonTrunkPoints,
        0.18,
        0.035,
        10,
        5,
        neuron.id,
        -1,
        0.0,
        1.0,
        0,
        neuron.seed
      );
    }
  }

  return finalizeGeometry(buf);
}
