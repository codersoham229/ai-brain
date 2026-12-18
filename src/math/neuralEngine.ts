import { createRng } from '../utils/math';

export type HiddenActivation = 'relu' | 'sigmoid';
export type OutputMode = 'sigmoid' | 'softmax';

export interface Sample {
  inputs: number[];
  targets: number[];
  label?: string;
}

export interface NeuronMathDetails {
  layerIndex: number;
  neuronIndex: number;
  inputs: number[];
  weights: number[];
  bias: number;
  preActivationZ: number;
  activationA: number;
  delta: number;
  activationFn: string;
}

export interface TrainStepMetrics {
  epoch: number;
  loss: number;
  accuracy: number;
  meanAbsGrad: number;
}

function sigmoid(x: number): number {
  const clamped = Math.max(-15, Math.min(15, x));
  return 1 / (1 + Math.exp(-clamped));
}

function relu(x: number): number {
  return x > 0 ? x : 0;
}

function softmax(logits: number[]): number[] {
  const maxLogit = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(Math.max(-20, Math.min(20, v - maxLogit))));
  const sum = exps.reduce((acc, v) => acc + v, 0) || 1;
  return exps.map((v) => v / sum);
}

/**
 * Pure TypeScript Multi-Layer Perceptron with exact analytical forward & backward propagation.
 * Every weight, bias, pre-activation z, activation a, and gradient delta is directly inspectable.
 */
export class NeuralNetworkEngine {
  public readonly layerSizes: number[];
  public readonly hiddenActivation: HiddenActivation;
  public readonly outputMode: OutputMode;

  /** weights[l][j][i] connects neuron i in layer l to neuron j in layer l+1 */
  public weights: number[][][] = [];
  /** biases[l][j] for neuron j in layer l+1 */
  public biases: number[][] = [];

  /** Latest forward pass state: activations[layer][neuron] (includes input layer at index 0) */
  public activations: number[][] = [];
  /** Latest pre-activations z for layers 1..L */
  public preActivations: number[][] = [];
  /** Latest backprop error signals delta for layers 1..L */
  public deltas: number[][] = [];
  /** Latest weight gradients dL/dw for layers 0..L-1 */
  public weightGradients: number[][][] = [];

  public epoch = 0;

  constructor(
    layerSizes: number[],
    hiddenActivation: HiddenActivation = 'relu',
    outputMode: OutputMode = 'softmax',
    seed = 1337
  ) {
    this.layerSizes = [...layerSizes];
    this.hiddenActivation = hiddenActivation;
    this.outputMode = outputMode;
    this.resetWeights(seed);
  }

  public resetWeights(seed = 1337): void {
    const rng = createRng(seed);
    this.weights = [];
    this.biases = [];
    this.weightGradients = [];
    this.epoch = 0;

    for (let l = 0; l < this.layerSizes.length - 1; l++) {
      const fanIn = this.layerSizes[l];
      const fanOut = this.layerSizes[l + 1];
      // He/Xavier-inspired scale for stable convergence
      const scale =
        this.hiddenActivation === 'relu' && l < this.layerSizes.length - 2
          ? Math.sqrt(2 / fanIn)
          : Math.sqrt(1 / fanIn);

      const wLayer: number[][] = [];
      const gLayer: number[][] = [];
      const bLayer: number[] = [];

      for (let j = 0; j < fanOut; j++) {
        const row: number[] = [];
        const gRow: number[] = [];
        for (let i = 0; i < fanIn; i++) {
          row.push((rng() * 2 - 1) * scale);
          gRow.push(0);
        }
        wLayer.push(row);
        gLayer.push(gRow);
        bLayer.push((rng() * 2 - 1) * 0.1);
      }

      this.weights.push(wLayer);
      this.weightGradients.push(gLayer);
      this.biases.push(bLayer);
    }

    // Initialize zeroed activations
    this.activations = this.layerSizes.map((sz) => new Array(sz).fill(0));
    this.preActivations = this.layerSizes.slice(1).map((sz) => new Array(sz).fill(0));
    this.deltas = this.layerSizes.slice(1).map((sz) => new Array(sz).fill(0));
  }

  public forward(inputs: number[]): number[] {
    this.activations[0] = [...inputs];

    for (let l = 0; l < this.weights.length; l++) {
      const prevA = this.activations[l];
      const wMat = this.weights[l];
      const bVec = this.biases[l];
      const isOutput = l === this.weights.length - 1;

      const zVec = new Array(wMat.length);
      for (let j = 0; j < wMat.length; j++) {
        let sum = bVec[j];
        const wRow = wMat[j];
        for (let i = 0; i < wRow.length; i++) {
          sum += wRow[i] * prevA[i];
        }
        zVec[j] = sum;
      }

      this.preActivations[l] = zVec;

      if (isOutput) {
        this.activations[l + 1] =
          this.outputMode === 'softmax' ? softmax(zVec) : zVec.map((z) => sigmoid(z));
      } else {
        this.activations[l + 1] = zVec.map((z) =>
          this.hiddenActivation === 'relu' ? relu(z) : sigmoid(z)
        );
      }
    }

    return this.activations[this.activations.length - 1];
  }

  public trainEpoch(samples: Sample[], learningRate: number): TrainStepMetrics {
    const numLayers = this.weights.length;

    // Accumulate gradients over the mini-batch (full dataset)
    const gradW: number[][][] = this.weights.map((wMat) =>
      wMat.map((row) => new Array(row.length).fill(0))
    );
    const gradB: number[][] = this.biases.map((bVec) => new Array(bVec.length).fill(0));

    let totalLoss = 0;
    let correctCount = 0;

    for (const sample of samples) {
      const preds = this.forward(sample.inputs);

      // Compute loss & accuracy
      if (this.outputMode === 'softmax') {
        let sampleLoss = 0;
        let predIdx = 0;
        let targetIdx = 0;
        for (let k = 0; k < preds.length; k++) {
          const p = Math.max(1e-7, Math.min(1 - 1e-7, preds[k]));
          sampleLoss -= sample.targets[k] * Math.log(p);
          if (preds[k] > preds[predIdx]) predIdx = k;
          if (sample.targets[k] > sample.targets[targetIdx]) targetIdx = k;
        }
        totalLoss += sampleLoss;
        if (predIdx === targetIdx) correctCount++;
      } else {
        let sampleLoss = 0;
        let allMatch = true;
        for (let k = 0; k < preds.length; k++) {
          const p = Math.max(1e-7, Math.min(1 - 1e-7, preds[k]));
          const y = sample.targets[k];
          sampleLoss -= y * Math.log(p) + (1 - y) * Math.log(1 - p);
          if ((p >= 0.5 ? 1 : 0) !== (y >= 0.5 ? 1 : 0)) allMatch = false;
        }
        totalLoss += sampleLoss / preds.length;
        if (allMatch) correctCount++;
      }

      // Output layer delta: dL/dz = a - y (for both softmax+CE and sigmoid+BCE!)
      const outLayerIdx = numLayers - 1;
      const outDelta = new Array(preds.length);
      for (let k = 0; k < preds.length; k++) {
        outDelta[k] = preds[k] - sample.targets[k];
      }
      this.deltas[outLayerIdx] = outDelta;

      // Backpropagate deltas to hidden layers
      for (let l = numLayers - 2; l >= 0; l--) {
        const nextW = this.weights[l + 1];
        const nextDelta = this.deltas[l + 1];
        const zVec = this.preActivations[l];
        const aVec = this.activations[l + 1];
        const curDelta = new Array(zVec.length);

        for (let i = 0; i < zVec.length; i++) {
          let errSum = 0;
          for (let j = 0; j < nextW.length; j++) {
            errSum += nextW[j][i] * nextDelta[j];
          }
          const deriv =
            this.hiddenActivation === 'relu'
              ? zVec[i] > 0
                ? 1
                : 0
              : aVec[i] * (1 - aVec[i]);
          curDelta[i] = errSum * deriv;
        }
        this.deltas[l] = curDelta;
      }

      // Accumulate dL/dW and dL/db
      for (let l = 0; l < numLayers; l++) {
        const prevA = this.activations[l];
        const delta = this.deltas[l];
        for (let j = 0; j < delta.length; j++) {
          gradB[l][j] += delta[j];
          for (let i = 0; i < prevA.length; i++) {
            gradW[l][j][i] += delta[j] * prevA[i];
          }
        }
      }
    }

    // Apply gradient descent step
    const invN = 1 / Math.max(1, samples.length);
    let absGradSum = 0;
    let gradCount = 0;

    for (let l = 0; l < numLayers; l++) {
      for (let j = 0; j < this.weights[l].length; j++) {
        const db = gradB[l][j] * invN;
        this.biases[l][j] -= learningRate * db;
        for (let i = 0; i < this.weights[l][j].length; i++) {
          const dw = gradW[l][j][i] * invN;
          this.weightGradients[l][j][i] = dw;
          this.weights[l][j][i] -= learningRate * dw;
          absGradSum += Math.abs(dw);
          gradCount++;
        }
      }
    }

    // Run one clean forward pass on the last sample so activations reflect updated weights
    if (samples.length > 0) {
      this.forward(samples[samples.length - 1].inputs);
    }

    this.epoch += 1;

    return {
      epoch: this.epoch,
      loss: totalLoss * invN,
      accuracy: correctCount * invN,
      meanAbsGrad: gradCount > 0 ? absGradSum / gradCount : 0,
    };
  }

  public getNeuronDetails(layerIndex: number, neuronIndex: number): NeuronMathDetails | null {
    if (layerIndex < 0 || layerIndex >= this.layerSizes.length) return null;
    if (neuronIndex < 0 || neuronIndex >= this.layerSizes[layerIndex]) return null;

    if (layerIndex === 0) {
      const val = this.activations[0]?.[neuronIndex] ?? 0;
      return {
        layerIndex,
        neuronIndex,
        inputs: [val],
        weights: [1],
        bias: 0,
        preActivationZ: val,
        activationA: val,
        delta: 0,
        activationFn: 'Input (Identity)',
      };
    }

    const wIdx = layerIndex - 1;
    const isOutput = layerIndex === this.layerSizes.length - 1;
    const fnName = isOutput
      ? this.outputMode === 'softmax'
        ? 'Softmax'
        : 'Sigmoid σ(z)'
      : this.hiddenActivation === 'relu'
      ? 'ReLU max(0, z)'
      : 'Sigmoid σ(z)';

    return {
      layerIndex,
      neuronIndex,
      inputs: [...(this.activations[layerIndex - 1] ?? [])],
      weights: [...(this.weights[wIdx]?.[neuronIndex] ?? [])],
      bias: this.biases[wIdx]?.[neuronIndex] ?? 0,
      preActivationZ: this.preActivations[wIdx]?.[neuronIndex] ?? 0,
      activationA: this.activations[layerIndex]?.[neuronIndex] ?? 0,
      delta: this.deltas[wIdx]?.[neuronIndex] ?? 0,
      activationFn: fnName,
    };
  }
}
