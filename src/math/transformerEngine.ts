import { createRng } from '../utils/math';

export type TimelineScenario = 'established' | 'unknown';

export interface TokenInfo {
  index: number;
  text: string;
  tokenId: number;
  embedding: number[]; // length 6
}

export interface AttentionHeadData {
  queries: number[][];
  keys: number[][];
  values: number[][];
  weights: number[][];
  contextVectors: number[][];
}

export interface FfnLayerTrace {
  name: string;
  weights: number[][];
  biases: number[];
  preActivations: number[];
  activations: number[];
}

export interface CandidatePrediction {
  token: string;
  logit: number;
  probability: number;
}

export interface TimelineBranch {
  id: number;
  title: string;
  combinedPatterns: string[];
  confidence: number;
  summary: string;
  isSelected: boolean;
}

export interface PromptInferenceTrace {
  scenario: TimelineScenario;
  prompt: string;
  tokens: TokenInfo[];
  attention: AttentionHeadData;
  ffnLayers: FfnLayerTrace[];
  predictions: CandidatePrediction[];
  branches: TimelineBranch[];
  uncertainty: number; // 0.05..0.55
  selectedToken: string;
  generatedResponse: string;
}

const EMBED_DIM = 6;
const HEAD_DIM = 4;

export const ESTABLISHED_PROMPTS = [
  'Explain how photosynthesis works.',
  'Why do seasons change on Earth?',
  'How does a neural network classify an image?',
];

export const UNKNOWN_PROMPTS = [
  'Design a fictional ecosystem where plants communicate through underground electrical signals and explain how it might survive.',
  'Imagine an ocean planet where bioluminescent reefs store weather memories in crystal lattices.',
  'Invent a city powered by sound vibrations from wind and explain how it stays stable.',
];

function hashTokenId(word: string): number {
  let h = 2166136261;
  for (let i = 0; i < word.length; i++) {
    h ^= word.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return Math.abs(h) % 50257;
}

function tokenizePrompt(prompt: string): string[] {
  const raw = prompt
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  if (raw.length === 0) return ['<empty>'];
  return raw.slice(0, 9);
}

function buildMatrix(rows: number, cols: number, seed: number): number[][] {
  const rng = createRng(seed);
  const mat: number[][] = [];
  const scale = Math.sqrt(1 / cols);
  for (let r = 0; r < rows; r++) {
    const row: number[] = [];
    for (let c = 0; c < cols; c++) {
      row.push(Number(((rng() * 2 - 1) * scale).toFixed(3)));
    }
    mat.push(row);
  }
  return mat;
}

function matVec(mat: number[][], vec: number[]): number[] {
  return mat.map((row) => row.reduce((acc, w, i) => acc + w * vec[i], 0));
}

function softmaxVec(logits: number[]): number[] {
  const maxV = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxV));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((v) => v / sum);
}

function buildEstablishedOutputs(prompt: string): {
  candidates: string[];
  response: string;
} {
  const lower = prompt.toLowerCase();
  if (lower.includes('photosynthesis')) {
    return {
      candidates: ['chlorophyll', 'sunlight', 'glucose', 'oxygen', 'carbon', 'chloroplasts'],
      response:
        'Photosynthesis is how green plants convert sunlight into chemical energy. Inside chloroplasts, chlorophyll absorbs light energy and uses it to combine water (H₂O) from the roots with carbon dioxide (CO₂) from the air, producing glucose for growth and releasing oxygen as a vital byproduct.',
    };
  }
  if (lower.includes('season')) {
    return {
      candidates: ['axial', 'tilt', 'sunlight', 'orbit', 'hemisphere', 'equinox'],
      response:
        'Earth’s seasons happen because our planet’s spin axis is tilted by 23.5 degrees as it orbits the Sun. When a hemisphere tilts toward the Sun, it receives more direct sunlight and longer days (summer); when tilted away, sunlight spreads out over a wider angle (winter).',
    };
  }
  return {
    candidates: ['patterns', 'features', 'layers', 'weights', 'prediction', 'output'],
    response:
      'Following its established learned pathways, the system breaks the request into tokens, matches them against familiar concepts seen during training, and follows the strongest high-confidence route to assemble a clear, direct answer.',
  };
}

function buildUnknownOutputs(
  prompt: string,
  branchScores: number[]
): {
  candidates: string[];
  branches: TimelineBranch[];
  response: string;
} {
  const lower = prompt.toLowerCase();
  const s0 = branchScores[0] ?? 0.44;
  const s1 = branchScores[1] ?? 0.34;
  const s2 = branchScores[2] ?? 0.22;

  if (lower.includes('ecosystem') || lower.includes('plant') || lower.includes('electrical')) {
    const branches: TimelineBranch[] = [
      {
        id: 0,
        title: 'Root-Bioelectric Symbiosis',
        combinedPatterns: ['Mycorrhizal Fungi', 'Plant Action Potentials', 'Nutrient Sharing'],
        confidence: s0,
        summary:
          'Combines real plant electrophysiology with fungal root networks to route low-voltage warning & resource pulses.',
        isSelected: true,
      },
      {
        id: 1,
        title: 'Mineral-Conductive Soil Mesh',
        combinedPatterns: ['Soil Moisture Ions', 'Bio-Batteries', 'Drought Defense'],
        confidence: s1,
        summary:
          'Emphasizes ion-rich damp soil acting as a natural wire between deep-rooted anchor trees.',
        isSelected: false,
      },
      {
        id: 2,
        title: 'Predator-Triggered Pulse Storm',
        combinedPatterns: ['Touch-Sensitive Flora', 'Chemical-Electrical Hybrid'],
        confidence: s2,
        summary:
          'Focuses on rapid electrical defense cascades that trigger bitter sap or thorn deployment across neighbors.',
        isSelected: false,
      },
    ];

    return {
      candidates: ['mycorrhizal', 'bioelectric', 'symbiosis', 'root-mesh', 'resilience', 'signal'],
      branches,
      response:
        'In this fictional "Voltaic Forest," plants survive by weaving a shared underground bioelectric web. Root tips generate weak ion pulses (similar to real plant action potentials) that travel through conductive fungal threads in damp soil. When one plant detects drought or grazing, it sends a pulse that prompts neighboring plants to conserve water, share stored sugars, and release defensive compounds—turning individual plants into a cooperative survival network.',
    };
  }

  const branches: TimelineBranch[] = [
    {
      id: 0,
      title: 'Primary Cross-Domain Synthesis',
      combinedPatterns: ['Physical Principles', 'Biological Analogies', 'System Stability'],
      confidence: s0,
      summary: 'Combines known physics and biology rules into a plausible speculative mechanism.',
      isSelected: true,
    },
    {
      id: 1,
      title: 'Alternative Structural Route',
      combinedPatterns: ['Energy Conservation', 'Feedback Loops'],
      confidence: s1,
      summary: 'Explores a secondary interpretation focused on self-regulating feedback.',
      isSelected: false,
    },
    {
      id: 2,
      title: 'Speculative Edge Branch',
      combinedPatterns: ['Rare Edge Cases', 'Creative Metaphor'],
      confidence: s2,
      summary: 'Lower-confidence branch exploring unusual combinations of distant concepts.',
      isSelected: false,
    },
  ];

  return {
    candidates: ['synthesis', 'feedback', 'adaptation', 'equilibrium', 'network', 'structure'],
    branches,
    response:
      'Because this request describes an unfamiliar scenario, no single memorized route fits. Instead, the model blends familiar patterns—energy balance, feedback loops, and real-world biological analogies—to construct a coherent new explanation. Because this relies on pattern combination rather than verified facts, the output carries higher uncertainty.',
  };
}

export function runTransformerInference(
  prompt: string,
  scenario: TimelineScenario
): PromptInferenceTrace {
  const tokenStrings = tokenizePrompt(prompt);

  const tokens: TokenInfo[] = tokenStrings.map((text, pos) => {
    const tokenId = hashTokenId(text.toLowerCase());
    const rng = createRng(tokenId + 17);
    const embedding: number[] = [];
    for (let d = 0; d < EMBED_DIM; d++) {
      const semantic = (rng() * 2 - 1) * 0.85;
      const pe =
        d % 2 === 0
          ? Math.sin(pos / Math.pow(100, d / EMBED_DIM)) * 0.25
          : Math.cos(pos / Math.pow(100, (d - 1) / EMBED_DIM)) * 0.25;
      embedding.push(Number((semantic + pe).toFixed(3)));
    }
    return { index: pos, text, tokenId, embedding };
  });

  const Wq = buildMatrix(HEAD_DIM, EMBED_DIM, scenario === 'established' ? 101 : 707);
  const Wk = buildMatrix(HEAD_DIM, EMBED_DIM, scenario === 'established' ? 202 : 808);
  const Wv = buildMatrix(HEAD_DIM, EMBED_DIM, scenario === 'established' ? 303 : 909);

  const queries = tokens.map((t) => matVec(Wq, t.embedding));
  const keys = tokens.map((t) => matVec(Wk, t.embedding));
  const values = tokens.map((t) => matVec(Wv, t.embedding));

  const scale = 1 / Math.sqrt(HEAD_DIM);
  const weights: number[][] = queries.map((q) => {
    const scores = keys.map((k) => {
      let dot = 0;
      for (let d = 0; d < HEAD_DIM; d++) dot += q[d] * k[d];
      return dot * scale;
    });
    return softmaxVec(scores);
  });

  const contextVectors: number[][] = weights.map((attnRow) => {
    const ctx = new Array(HEAD_DIM).fill(0);
    for (let j = 0; j < tokens.length; j++) {
      for (let d = 0; d < HEAD_DIM; d++) {
        ctx[d] += attnRow[j] * values[j][d];
      }
    }
    return ctx;
  });

  const lastCtx = contextVectors[contextVectors.length - 1] ?? [0.2, -0.1, 0.4, 0.3];

  const ffnSpecs = [
    { name: 'Pattern Layer 1 (ReLU)', inDim: 4, outDim: 6, seed: 404 },
    { name: 'Pattern Layer 2 (ReLU)', inDim: 6, outDim: 6, seed: 505 },
    { name: 'Timeline Output Layer', inDim: 6, outDim: 6, seed: 606 },
  ];

  const ffnLayers: FfnLayerTrace[] = [];
  let currentVec = lastCtx;

  for (let l = 0; l < ffnSpecs.length; l++) {
    const spec = ffnSpecs[l];
    const wMat = buildMatrix(spec.outDim, spec.inDim, spec.seed);
    const rngB = createRng(spec.seed + 99);
    const biases = Array.from({ length: spec.outDim }, () =>
      Number(((rngB() * 2 - 1) * 0.15).toFixed(3))
    );

    const preActivations = wMat.map((row, j) => {
      const sum = row.reduce((acc, w, i) => acc + w * currentVec[i], biases[j]);
      return Number(sum.toFixed(4));
    });

    const isLast = l === ffnSpecs.length - 1;
    const activations = preActivations.map((z) =>
      Number((isLast ? z : Math.max(0, z)).toFixed(4))
    );

    ffnLayers.push({
      name: spec.name,
      weights: wMat,
      biases,
      preActivations,
      activations,
    });

    currentVec = activations;
  }

  // Branch scores for Unknown Timeline
  const branchProbs = softmaxVec([
    1.15 + Math.abs(currentVec[0] ?? 0.3),
    0.72 + Math.abs(currentVec[1] ?? 0.2),
    0.25 + Math.abs(currentVec[2] ?? 0.1),
  ]);

  if (scenario === 'established') {
    const { candidates, response } = buildEstablishedOutputs(prompt);
    const logits = currentVec.map((v, idx) => v * 1.2 + (idx === 0 ? 1.85 : 0.2 - idx * 0.12));
    const probs = softmaxVec(logits);
    const predictions: CandidatePrediction[] = candidates
      .map((token, idx) => ({
        token,
        logit: Number(logits[idx].toFixed(3)),
        probability: Number(probs[idx].toFixed(4)),
      }))
      .sort((a, b) => b.probability - a.probability);

    return {
      scenario,
      prompt,
      tokens,
      attention: { queries, keys, values, weights, contextVectors },
      ffnLayers,
      predictions,
      branches: [
        {
          id: 0,
          title: 'Established Timeline',
          combinedPatterns: ['Direct Training Match', 'High-Confidence Sequence'],
          confidence: 0.92,
          summary: 'Follows a well-trodden pathway learned directly from training examples.',
          isSelected: true,
        },
      ],
      uncertainty: 0.08,
      selectedToken: predictions[0].token,
      generatedResponse: response,
    };
  }

  const { candidates, branches, response } = buildUnknownOutputs(prompt, branchProbs);
  const logits = currentVec.map((v, idx) => v * 0.9 + (idx === 0 ? 0.95 : 0.45 - idx * 0.08));
  const probs = softmaxVec(logits);
  const predictions: CandidatePrediction[] = candidates
    .map((token, idx) => ({
      token,
      logit: Number(logits[idx].toFixed(3)),
      probability: Number(probs[idx].toFixed(4)),
    }))
    .sort((a, b) => b.probability - a.probability);

  return {
    scenario,
    prompt,
    tokens,
    attention: { queries, keys, values, weights, contextVectors },
    ffnLayers,
    predictions,
    branches,
    uncertainty: Number((1 - branchProbs[0]).toFixed(2)),
    selectedToken: predictions[0].token,
    generatedResponse: response,
  };
}
