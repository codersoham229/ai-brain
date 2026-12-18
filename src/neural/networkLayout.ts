import * as THREE from 'three';
import { NeuralNetworkEngine } from '../math/neuralEngine';
import { PromptInferenceTrace } from '../math/transformerEngine';
import { StructuredEdge, StructuredNode } from '../components/StructuredNetwork3D';

export interface SceneGraphData {
  nodes: StructuredNode[];
  edges: StructuredEdge[];
  layerTitles: { x: number; title: string; stageActive: boolean }[];
}

const LAYER_X_INFERENCE = [-44, -22, 0, 22, 44];

function verticalY(index: number, count: number, spacing: number): number {
  return ((count - 1) / 2 - index) * spacing;
}

/**
 * Builds an organized 5-stage 3D Cosmic Timeline graph from a PromptInferenceTrace.
 * In Unknown Timeline mode, hidden layers branch into 3 distinct 3D timeline tracks
 * (purple/emerald) that converge into the selected gold-emerald output timeline.
 */
export function buildInferenceSceneGraph(
  trace: PromptInferenceTrace,
  activeStageIndex: number,
  selectedBranchId = 0
): SceneGraphData {
  const nodes: StructuredNode[] = [];
  const edges: StructuredEdge[] = [];

  const tokenCount = trace.tokens.length;
  const isUnknown = trace.scenario === 'unknown';

  // Stage 1: Token Input Layer (x = -44)
  const inputNodes: StructuredNode[] = trace.tokens.map((tok, i) => ({
    id: `in-${i}`,
    layerIndex: 0,
    neuronIndex: i,
    position: new THREE.Vector3(LAYER_X_INFERENCE[0], verticalY(i, tokenCount, 2.9), 0),
    activation: 0.78,
    rawActivation: tok.tokenId,
    label: tok.text,
    sublabel: `#${tok.tokenId}`,
    branchId: 0,
  }));
  nodes.push(...inputNodes);

  // Stage 2: Embedding & Attention Layer (x = -22)
  const embedNodes: StructuredNode[] = trace.tokens.map((tok, i) => {
    const norm = Math.min(1, Math.sqrt(tok.embedding.reduce((s, v) => s + v * v, 0)) / 2.2);
    return {
      id: `emb-${i}`,
      layerIndex: 1,
      neuronIndex: i,
      position: new THREE.Vector3(LAYER_X_INFERENCE[1], verticalY(i, tokenCount, 2.9), 0),
      activation: norm,
      rawActivation: Number(norm.toFixed(3)),
      branchId: 0,
    };
  });
  nodes.push(...embedNodes);

  for (let i = 0; i < tokenCount; i++) {
    edges.push({
      id: `tok-emb-${i}`,
      fromLayer: 0,
      fromIdx: i,
      toLayer: 1,
      toIdx: i,
      start: inputNodes[i].position,
      end: embedNodes[i].position,
      weight: 0.9,
      branchId: 0,
    });
  }

  // Attention arcs within Layer 1
  for (let i = 0; i < tokenCount; i++) {
    const row = trace.attention.weights[i];
    const ranked = row
      .map((w, j) => ({ j, w }))
      .sort((a, b) => b.w - a.w)
      .slice(0, 3);

    for (const { j, w } of ranked) {
      if (w > 0.14) {
        edges.push({
          id: `attn-${i}-${j}`,
          fromLayer: 1,
          fromIdx: j,
          toLayer: 1,
          toIdx: i,
          start: embedNodes[j].position,
          end: embedNodes[i].position,
          weight: w,
          isAttention: true,
          branchId: 0,
        });
      }
    }
  }

  // Stage 3 & 4: Pattern Layers (x = 0, x = 22)
  // In Unknown Timeline mode, group the 6 neurons into 3 distinct 3D branching timelines (2 neurons per branch)
  const ffn1 = trace.ffnLayers[0];
  const ffn2 = trace.ffnLayers[1];

  const branchOffsetsY = [7.5, 0, -7.5];
  const branchOffsetsZ = [0, 5.5, -5.5];

  const h1Nodes: StructuredNode[] = ffn1.activations.map((act, i) => {
    const bId = isUnknown ? Math.floor(i / 2) : 0;
    const localIdx = isUnknown ? i % 2 : i;
    const y = isUnknown
      ? branchOffsetsY[bId] + (localIdx === 0 ? 1.4 : -1.4)
      : verticalY(i, ffn1.activations.length, 3.5);
    const z = isUnknown ? branchOffsetsZ[bId] : 0;

    return {
      id: `h1-${i}`,
      layerIndex: 2,
      neuronIndex: i,
      position: new THREE.Vector3(LAYER_X_INFERENCE[2], y, z),
      activation: Math.min(1, Math.max(0.12, act * 1.4)),
      rawActivation: act,
      branchId: bId,
    };
  });
  nodes.push(...h1Nodes);

  for (let i = 0; i < embedNodes.length; i++) {
    for (let j = 0; j < h1Nodes.length; j++) {
      if ((i + j) % 2 === 0 || i === embedNodes.length - 1) {
        const w = ffn1.weights[j]?.[i % ffn1.weights[j].length] ?? 0.3;
        edges.push({
          id: `emb-h1-${i}-${j}`,
          fromLayer: 1,
          fromIdx: i,
          toLayer: 2,
          toIdx: j,
          start: embedNodes[i].position,
          end: h1Nodes[j].position,
          weight: w,
          branchId: h1Nodes[j].branchId,
        });
      }
    }
  }

  const h2Nodes: StructuredNode[] = ffn2.activations.map((act, i) => {
    const bId = isUnknown ? Math.floor(i / 2) : 0;
    const localIdx = isUnknown ? i % 2 : i;
    const y = isUnknown
      ? branchOffsetsY[bId] * 0.72 + (localIdx === 0 ? 1.3 : -1.3)
      : verticalY(i, ffn2.activations.length, 3.5);
    const z = isUnknown ? branchOffsetsZ[bId] * 0.72 : 0;

    return {
      id: `h2-${i}`,
      layerIndex: 3,
      neuronIndex: i,
      position: new THREE.Vector3(LAYER_X_INFERENCE[3], y, z),
      activation: Math.min(1, Math.max(0.12, act * 1.4)),
      rawActivation: act,
      branchId: bId,
    };
  });
  nodes.push(...h2Nodes);

  for (let i = 0; i < h1Nodes.length; i++) {
    for (let j = 0; j < h2Nodes.length; j++) {
      const sameBranch = h1Nodes[i].branchId === h2Nodes[j].branchId;
      const w = ffn2.weights[j]?.[i] ?? 0.2;
      // In Unknown mode, connect within branches + selected cross-branch convergence in step 4+
      if (isUnknown) {
        if (!sameBranch && !(activeStageIndex >= 3 && (i + j) % 5 === 0)) continue;
      } else if (Math.abs(w) <= 0.14) {
        continue;
      }
      edges.push({
        id: `h1-h2-${i}-${j}`,
        fromLayer: 2,
        fromIdx: i,
        toLayer: 3,
        toIdx: j,
        start: h1Nodes[i].position,
        end: h2Nodes[j].position,
        weight: w,
        branchId: h2Nodes[j].branchId,
      });
    }
  }

  // Stage 5 & 6: Output Timeline Layer (x = 44)
  const outLayer = trace.ffnLayers[2];
  const outNodes: StructuredNode[] = trace.predictions.map((pred, i) => ({
    id: `out-${i}`,
    layerIndex: 4,
    neuronIndex: i,
    position: new THREE.Vector3(LAYER_X_INFERENCE[4], verticalY(i, trace.predictions.length, 3.5), 0),
    activation: Math.min(1, Math.max(0.14, pred.probability * 2.0)),
    rawActivation: pred.probability,
    label: pred.token,
    sublabel: `${(pred.probability * 100).toFixed(1)}%`,
    branchId: i === 0 ? selectedBranchId : 0,
  }));
  nodes.push(...outNodes);

  for (let i = 0; i < h2Nodes.length; i++) {
    for (let j = 0; j < outNodes.length; j++) {
      const w = outLayer.weights[j]?.[i] ?? 0.25;
      if (Math.abs(w) > 0.14 || h2Nodes[i].branchId === selectedBranchId) {
        edges.push({
          id: `h2-out-${i}-${j}`,
          fromLayer: 3,
          fromIdx: i,
          toLayer: 4,
          toIdx: j,
          start: h2Nodes[i].position,
          end: outNodes[j].position,
          weight: w,
          branchId: h2Nodes[i].branchId,
          isSelectedTimeline: j === 0 && (!isUnknown || h2Nodes[i].branchId === selectedBranchId),
        });
      }
    }
  }

  const layerTitles = [
    { x: LAYER_X_INFERENCE[0], title: 'Input Tokens', stageActive: activeStageIndex >= 1 },
    { x: LAYER_X_INFERENCE[1], title: 'Pattern & Attention', stageActive: activeStageIndex >= 3 },
    {
      x: LAYER_X_INFERENCE[2],
      title: isUnknown ? 'Branching Possibilities' : 'Neural Layer 1',
      stageActive: activeStageIndex >= 2,
    },
    {
      x: LAYER_X_INFERENCE[3],
      title: isUnknown ? 'Converging Patterns' : 'Neural Layer 2',
      stageActive: activeStageIndex >= 3,
    },
    {
      x: LAYER_X_INFERENCE[4],
      title: isUnknown ? 'New Timeline' : 'Established Timeline',
      stageActive: activeStageIndex >= 4,
    },
  ];

  return { nodes, edges, layerTitles };
}

/**
 * Builds an organized 3D MLP graph from a live NeuralNetworkEngine (Learning Laboratory).
 */
export function buildTrainingSceneGraph(
  engine: NeuralNetworkEngine,
  classLabels: string[],
  activeLayerIndex: number
): SceneGraphData {
  const nodes: StructuredNode[] = [];
  const edges: StructuredEdge[] = [];
  const layerNodes: StructuredNode[][] = [];

  const numLayers = engine.layerSizes.length;
  const spanX = numLayers === 3 ? 52 : 64;
  const startX = -spanX / 2;
  const stepX = spanX / Math.max(1, numLayers - 1);

  const layerTitles: { x: number; title: string; stageActive: boolean }[] = [];

  for (let l = 0; l < numLayers; l++) {
    const count = engine.layerSizes[l];
    const x = startX + l * stepX;
    const acts = engine.activations[l] ?? new Array(count).fill(0);
    const currentLayerNodes: StructuredNode[] = [];

    const is5x5Grid = l === 0 && count === 25;

    for (let i = 0; i < count; i++) {
      let pos: THREE.Vector3;
      if (is5x5Grid) {
        const row = Math.floor(i / 5);
        const col = i % 5;
        pos = new THREE.Vector3(x, (2 - row) * 2.5, (col - 2) * 2.5);
      } else {
        const spacing = count > 8 ? 2.4 : 3.4;
        pos = new THREE.Vector3(x, verticalY(i, count, spacing), 0);
      }

      const rawAct = acts[i] ?? 0;
      const normAct = Math.min(1, Math.max(0, Math.abs(rawAct)));
      const isOutput = l === numLayers - 1;

      const node: StructuredNode = {
        id: `train-${l}-${i}`,
        layerIndex: l,
        neuronIndex: i,
        position: pos,
        activation: normAct,
        rawActivation: Number(rawAct.toFixed(4)),
        isGridInput: is5x5Grid,
        label: isOutput ? classLabels[i] ?? `Out ${i}` : undefined,
        sublabel: isOutput ? `${(rawAct * 100).toFixed(1)}%` : undefined,
        branchId: 0,
      };

      nodes.push(node);
      currentLayerNodes.push(node);
    }

    layerNodes.push(currentLayerNodes);
    layerTitles.push({
      x,
      title: l === 0 ? 'Input Layer' : l === numLayers - 1 ? 'Output Layer' : `Hidden ${l}`,
      stageActive: activeLayerIndex >= l,
    });
  }

  for (let l = 0; l < numLayers - 1; l++) {
    const srcLayer = layerNodes[l];
    const dstLayer = layerNodes[l + 1];
    const wMat = engine.weights[l];

    for (let j = 0; j < dstLayer.length; j++) {
      for (let i = 0; i < srcLayer.length; i++) {
        const w = wMat[j]?.[i] ?? 0;
        if (srcLayer.length === 25 && Math.abs(w) < 0.08 && (i + j) % 2 !== 0) {
          continue;
        }
        edges.push({
          id: `w-${l}-${i}-${j}`,
          fromLayer: l,
          fromIdx: i,
          toLayer: l + 1,
          toIdx: j,
          start: srcLayer[i].position,
          end: dstLayer[j].position,
          weight: w,
          branchId: 0,
        });
      }
    }
  }

  return { nodes, edges, layerTitles };
}
