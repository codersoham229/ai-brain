import { HiddenActivation, OutputMode, Sample } from './neuralEngine';

export type DatasetId = 'digits' | 'xor' | 'rings';

export interface DatasetConfig {
  id: DatasetId;
  name: string;
  subtitle: string;
  architectures: number[][];
  defaultArch: number[];
  hiddenActivation: HiddenActivation;
  outputMode: OutputMode;
  classLabels: string[];
  trainSamples: Sample[];
  testSamples: Sample[];
}

// Helper to convert a 5-row string pattern ('#' = 1, '.' = 0) into a 25-element vector
function gridToVec(rows: string[]): number[] {
  const vec: number[] = [];
  for (const r of rows) {
    for (const ch of r) {
      vec.push(ch === '#' ? 1 : 0);
    }
  }
  return vec;
}

function oneHot(idx: number, size: number): number[] {
  const arr = new Array(size).fill(0);
  arr[idx] = 1;
  return arr;
}

// 5x5 Handwritten Digits (0..4): 2 training variants per digit + unseen test variants for Generalization
const DIGIT_TRAIN: Sample[] = [
  // Digit 0
  {
    label: 'Digit 0 (Train A)',
    inputs: gridToVec(['.###.', '#...#', '#...#', '#...#', '.###.']),
    targets: oneHot(0, 5),
  },
  {
    label: 'Digit 0 (Train B)',
    inputs: gridToVec(['.###.', '#..##', '#.#.#', '##..#', '.###.']),
    targets: oneHot(0, 5),
  },
  // Digit 1
  {
    label: 'Digit 1 (Train A)',
    inputs: gridToVec(['..#..', '.##..', '..#..', '..#..', '.###.']),
    targets: oneHot(1, 5),
  },
  {
    label: 'Digit 1 (Train B)',
    inputs: gridToVec(['...#.', '..##.', '...#.', '...#.', '..###']),
    targets: oneHot(1, 5),
  },
  // Digit 2
  {
    label: 'Digit 2 (Train A)',
    inputs: gridToVec(['.###.', '#...#', '..##.', '.#...', '#####']),
    targets: oneHot(2, 5),
  },
  {
    label: 'Digit 2 (Train B)',
    inputs: gridToVec(['####.', '....#', '.###.', '#....', '#####']),
    targets: oneHot(2, 5),
  },
  // Digit 3
  {
    label: 'Digit 3 (Train A)',
    inputs: gridToVec(['####.', '....#', '.###.', '....#', '####.']),
    targets: oneHot(3, 5),
  },
  {
    label: 'Digit 3 (Train B)',
    inputs: gridToVec(['.###.', '....#', '..##.', '....#', '.###.']),
    targets: oneHot(3, 5),
  },
  // Digit 4
  {
    label: 'Digit 4 (Train A)',
    inputs: gridToVec(['#...#', '#...#', '#####', '....#', '....#']),
    targets: oneHot(4, 5),
  },
  {
    label: 'Digit 4 (Train B)',
    inputs: gridToVec(['#..#.', '#..#.', '#####', '...#.', '...#.']),
    targets: oneHot(4, 5),
  },
];

const DIGIT_UNSEEN_TEST: Sample[] = [
  {
    label: 'Unseen 0 (Broken top-right)',
    inputs: gridToVec(['.##..', '#...#', '#...#', '#...#', '.###.']),
    targets: oneHot(0, 5),
  },
  {
    label: 'Unseen 1 (No base serif)',
    inputs: gridToVec(['..#..', '.##..', '..#..', '..#..', '..#..']),
    targets: oneHot(1, 5),
  },
  {
    label: 'Unseen 2 (Soft curve)',
    inputs: gridToVec(['.###.', '....#', '..#..', '.#...', '#####']),
    targets: oneHot(2, 5),
  },
  {
    label: 'Unseen 3 (Open middle)',
    inputs: gridToVec(['####.', '....#', '..##.', '....#', '####.']),
    targets: oneHot(3, 5),
  },
  {
    label: 'Unseen 4 (Asymmetric)',
    inputs: gridToVec(['.#..#', '#...#', '#####', '....#', '....#']),
    targets: oneHot(4, 5),
  },
];

const XOR_TRAIN: Sample[] = [
  { label: '(0, 0) → 0', inputs: [0, 0], targets: [0] },
  { label: '(0, 1) → 1', inputs: [0, 1], targets: [1] },
  { label: '(1, 0) → 1', inputs: [1, 0], targets: [1] },
  { label: '(1, 1) → 0', inputs: [1, 1], targets: [0] },
];

const XOR_TEST: Sample[] = [
  { label: 'Noisy (0.08, 0.92) → ~1', inputs: [0.08, 0.92], targets: [1] },
  { label: 'Noisy (0.91, 0.89) → ~0', inputs: [0.91, 0.89], targets: [0] },
];

const RINGS_TRAIN: Sample[] = [
  // Inner ring (class 0)
  { label: 'Inner (0.2, 0.1)', inputs: [0.2, 0.1], targets: [1, 0] },
  { label: 'Inner (-0.2, 0.2)', inputs: [-0.2, 0.2], targets: [1, 0] },
  { label: 'Inner (-0.1, -0.2)', inputs: [-0.1, -0.2], targets: [1, 0] },
  { label: 'Inner (0.25, -0.15)', inputs: [0.25, -0.15], targets: [1, 0] },
  // Outer ring (class 1)
  { label: 'Outer (0.9, 0.2)', inputs: [0.9, 0.2], targets: [0, 1] },
  { label: 'Outer (-0.85, 0.4)', inputs: [-0.85, 0.4], targets: [0, 1] },
  { label: 'Outer (-0.2, -0.92)', inputs: [-0.2, -0.92], targets: [0, 1] },
  { label: 'Outer (0.35, -0.88)', inputs: [0.35, -0.88], targets: [0, 1] },
];

const RINGS_TEST: Sample[] = [
  { label: 'Unseen Inner (0.05, -0.05)', inputs: [0.05, -0.05], targets: [1, 0] },
  { label: 'Unseen Outer (-0.7, -0.65)', inputs: [-0.7, -0.65], targets: [0, 1] },
];

export const DATASETS: Record<DatasetId, DatasetConfig> = {
  digits: {
    id: 'digits',
    name: 'Handwritten Digits (5×5)',
    subtitle: 'Classify 25-pixel digit patterns (0–4) and test generalization on unseen strokes.',
    architectures: [
      [25, 8, 5],
      [25, 10, 6, 5],
      [25, 6, 5],
    ],
    defaultArch: [25, 8, 5],
    hiddenActivation: 'sigmoid',
    outputMode: 'softmax',
    classLabels: ['Digit 0', 'Digit 1', 'Digit 2', 'Digit 3', 'Digit 4'],
    trainSamples: DIGIT_TRAIN,
    testSamples: DIGIT_UNSEEN_TEST,
  },
  xor: {
    id: 'xor',
    name: 'XOR Non-Linear Logic',
    subtitle: 'Classic non-linearly separable problem requiring hidden-layer representations.',
    architectures: [
      [2, 4, 1],
      [2, 4, 4, 1],
      [2, 6, 1],
    ],
    defaultArch: [2, 4, 1],
    hiddenActivation: 'sigmoid',
    outputMode: 'sigmoid',
    classLabels: ['Output (0/1)'],
    trainSamples: XOR_TRAIN,
    testSamples: XOR_TEST,
  },
  rings: {
    id: 'rings',
    name: 'Concentric Rings',
    subtitle: 'Separate inner vs outer 2D radial clusters through nonlinear transformations.',
    architectures: [
      [2, 6, 2],
      [2, 6, 4, 2],
    ],
    defaultArch: [2, 6, 2],
    hiddenActivation: 'sigmoid',
    outputMode: 'softmax',
    classLabels: ['Inner Ring', 'Outer Ring'],
    trainSamples: RINGS_TRAIN,
    testSamples: RINGS_TEST,
  },
};
