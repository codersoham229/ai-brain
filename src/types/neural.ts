import * as THREE from 'three';

export type LayerRole = 'input' | 'hidden-1' | 'hidden-2' | 'hidden-3' | 'output';

export type NeuronMorphology = 'pyramidal' | 'multipolar' | 'stellate' | 'purkinje';

export interface DendriteTerminal {
  position: THREE.Vector3;
  direction: THREE.Vector3;
  neuronId: number;
}

export interface DendriteSegmentData {
  points: THREE.Vector3[];
  radiusStart: number;
  radiusEnd: number;
  depth: 0 | 1 | 2; // 0 = primary, 1 = secondary, 2 = tertiary
  neuronId: number;
  progressStart: number;
  progressEnd: number;
  seed: number;
}

export interface NeuronData {
  id: number;
  label: string;
  layerIndex: number;
  layerRole: LayerRole;
  morphology: NeuronMorphology;
  position: THREE.Vector3;
  somaRadius: number;
  seed: number;
  phase: number;
  intensity: number;
  firingRate: number;
  colorHue: number;
  dendrites: DendriteSegmentData[];
  dendriteTerminals: DendriteTerminal[];
  axonTrunkPoints: THREE.Vector3[];
  incomingIds: number[];
  outgoingIds: number[];
  incomingSynapseIds: number[];
  outgoingSynapseIds: number[];
}

export interface SynapseConnection {
  id: number;
  sourceId: number;
  targetId: number;
  /** Full path from source soma -> axon trunk -> terminal branch -> target dendritic terminal */
  fullPathPoints: THREE.Vector3[];
  /** Just the terminal branch points (from axon bifurcation to target dendritic terminal) */
  terminalBranchPoints: THREE.Vector3[];
  /** Small decorative telodendria twigs near the synapse */
  sideTwigs: THREE.Vector3[][];
  targetTerminalPos: THREE.Vector3;
  speed: number;
  phase: number;
  strength: number;
}

export interface NeuralNetworkData {
  neurons: NeuronData[];
  synapses: SynapseConnection[];
  layerCounts: number[];
}
