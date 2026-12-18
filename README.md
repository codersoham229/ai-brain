# NEURAL COSMOS — The Timeline Intelligence Experience

An interactive 3D AI intelligence visualization and learning laboratory built with React Three Fiber, Three.js, TypeScript, and Framer Motion.

NEURAL COSMOS lets you explore how an AI system processes a request, routes information through structured neural layers, handles unfamiliar prompts by combining learned patterns, and actually trains a small neural network in real time.

## Features

### 1. Cosmic Timeline 3D Environment
- Structured 3D neural layers with glowing somas, illuminated nuclei, outer membranes, and biological-inspired dendrites floating in front of a cosmic branching-timeline backdrop.
- Interactive camera controls: rotate, zoom, pan, **Follow Path**, **Overview**, and **Reset**.
- Click any 3D neuron to highlight its incoming/outgoing pathways and inspect its activation and connections.

### 2. Scenario 01 — The Established Timeline
- Demonstrates how an AI handles a familiar request (e.g., *"Explain how photosynthesis works."*).
- Walks through 6 plain-English stages:
  1. **The Request Arrives**
  2. **Breaking Down the Input** (tokenization)
  3. **Activating the Network** (embeddings & neuron layers)
  4. **Pattern Relationships** (attention connections)
  5. **Output Generation** (next-token prediction)
  6. **The Established Timeline** (final emerald-and-gold pathway & progressive response)

### 3. Scenario 02 — The Unknown Timeline
- Demonstrates how an AI handles an unfamiliar, creative request (e.g., *"Design a fictional ecosystem where plants communicate through underground electrical signals and explain how it might survive."*).
- Splits into **3 branching 3D pathways** with different confidence levels that converge into a new gold-and-emerald timeline, complete with an **Uncertainty Indicator**.
- Clearly distinguishes **inference-time generalization** (combining existing patterns without updating weights) from **training**.

### 4. Learning Laboratory & Generalization Experiment
- Powered by a pure-TypeScript Multi-Layer Perceptron (`src/math/neuralEngine.ts`) with real forward propagation, cross-entropy/BCE loss, analytical backpropagation, and gradient descent weight updates.
- **Train Tab:** Choose a dataset (*Handwritten Digits 5×5*, *XOR Non-Linear Logic*, or *Concentric Rings*), adjust architecture, learning rate, and epochs, and watch live **Loss** and **Accuracy** curves alongside forward/backward 3D signal pulses.
- **New Examples Tab:** Supply a correct answer as feedback to see real loss reduction and weight updates (`|Δw|`) from a single correction.
- **Test Unseen Tab:** Evaluate unseen test digits or draw your own 5×5 digit to observe generalization.

### 5. Loki’s Timeline Guide & Mathematics Explorer
- **Loki’s Guide:** Built-in 6-page plain-language walkthrough explaining every feature, what to click, and what to expect.
- **Mathematics Explorer:** Optional expandable view revealing the underlying equations ($z = \Sigma w_i x_i + b$, ReLU/Sigmoid, $\text{Attention}(Q,K,V) = \text{softmax}(QK^T/\sqrt{d_k})V$, and $w_i \leftarrow w_i - \eta \partial L/\partial w_i$) and live numerical values.

> **Scientific Transparency Note:** The Learning Laboratory runs genuine gradient-descent backpropagation on a small trainable network. The Established & Unknown Timeline language-model visualizations use a simplified deterministic mathematical simulation paired with curated responses so every internal value can be inspected in real time.

## Tech Stack

- **React 18** + **TypeScript** + **Vite**
- **Three.js** + **React Three Fiber** + **@react-three/drei** + **@react-three/postprocessing**
- **Framer Motion**

## Getting Started

```bash
# Install dependencies
npm install

# Start development server
npm run dev

# Type-check and build for production
npm run build
```

## Project Structure

```text
src/
├── components/
│   ├── CosmicEnvironment.tsx     # Stars and floating emerald/gold/purple particles
│   ├── LearningLabPanel.tsx      # Training, New Examples feedback, & Test Unseen UI
│   ├── MathEquationBox.tsx       # Expandable mathematical formulas
│   ├── NeuralLabScene.tsx        # Three.js Canvas, camera controller, & Bloom
│   ├── NeuronInspector.tsx       # Interactive per-neuron math & connection inspector
│   ├── PromptJourneyPanel.tsx    # Prompt input, Stage 1–6 controls, & branch selector
│   ├── StructuredNetwork3D.tsx   # Instanced neurons, dendrites, & timeline pathways
│   └── TimelineGuideModal.tsx    # Loki's plain-English interactive guide
├── math/
│   ├── datasets.ts               # 5x5 Handwritten Digits, XOR, & Concentric Rings
│   ├── neuralEngine.ts           # Pure-TS MLP with analytical backpropagation
│   └── transformerEngine.ts      # Tokenization, embeddings, Q/K/V attention, & FFN
├── neural/
│   └── networkLayout.ts          # 3D layout builder for timelines & training networks
└── App.tsx                       # Main application state & mode orchestration
```
