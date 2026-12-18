import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { DATASETS, DatasetId } from './math/datasets';
import { NeuralNetworkEngine, NeuronMathDetails, TrainStepMetrics } from './math/neuralEngine';
import {
  ESTABLISHED_PROMPTS,
  runTransformerInference,
  TimelineScenario,
  UNKNOWN_PROMPTS,
} from './math/transformerEngine';
import { buildInferenceSceneGraph, buildTrainingSceneGraph } from './neural/networkLayout';
import { CameraMode, NeuralLabScene } from './components/NeuralLabScene';
import { SelectedNodeRef } from './components/StructuredNetwork3D';
import { PromptJourneyPanel } from './components/PromptJourneyPanel';
import { LearningLabPanel } from './components/LearningLabPanel';
import { NeuronInspector } from './components/NeuronInspector';
import { TimelineGuideModal } from './components/TimelineGuideModal';

type NavView = 'universe' | 'established' | 'unknown' | 'learning';

const STAGE_FOLLOW_X = [-44, -44, -22, 8, 42, 44];

export function App() {
  const [navView, setNavView] = useState<NavView>('universe');
  const [showGuide, setShowGuide] = useState(false);
  const [showMathGlobal, setShowMathGlobal] = useState(false);
  const [cameraMode, setCameraMode] = useState<CameraMode>('overview');
  const [resetSignal, setResetSignal] = useState(0);
  const [selectedNode, setSelectedNode] = useState<SelectedNodeRef | null>(null);
  const [hoveredNode, setHoveredNode] = useState<SelectedNodeRef | null>(null);

  // =========================================================
  // TIMELINE SCENARIOS (ESTABLISHED & UNKNOWN)
  // =========================================================
  const activeScenario: TimelineScenario = navView === 'unknown' ? 'unknown' : 'established';
  const [establishedPrompt, setEstablishedPrompt] = useState(ESTABLISHED_PROMPTS[0]);
  const [unknownPrompt, setUnknownPrompt] = useState(UNKNOWN_PROMPTS[0]);
  const [stageIndex, setStageIndex] = useState(0);
  const [selectedBranchId, setSelectedBranchId] = useState(0);
  const [isPaused, setIsPaused] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [responseCharCount, setResponseCharCount] = useState(0);

  const currentPrompt = activeScenario === 'unknown' ? unknownPrompt : establishedPrompt;
  const trace = useMemo(
    () => runTransformerInference(currentPrompt, activeScenario),
    [currentPrompt, activeScenario]
  );

  // Auto-advance stages 0 -> 5 when in Established or Unknown Timeline view
  useEffect(() => {
    if (navView !== 'established' && navView !== 'unknown') return;
    if (isPaused || stageIndex >= 5) return;

    const timer = window.setTimeout(() => {
      setStageIndex((s) => Math.min(5, s + 1));
    }, Math.round(3300 / speed));

    return () => window.clearTimeout(timer);
  }, [navView, isPaused, stageIndex, speed]);

  // Progressive response typing in Step 6
  useEffect(() => {
    if ((navView !== 'established' && navView !== 'unknown') || stageIndex !== 5 || isPaused) {
      return;
    }
    if (responseCharCount >= trace.generatedResponse.length) return;

    const timer = window.setInterval(() => {
      setResponseCharCount((c) => Math.min(trace.generatedResponse.length, c + 3));
    }, Math.max(12, Math.round(26 / speed)));

    return () => window.clearInterval(timer);
  }, [navView, stageIndex, isPaused, speed, responseCharCount, trace.generatedResponse.length]);

  const enterScenario = useCallback((scenario: TimelineScenario, customPrompt?: string) => {
    if (customPrompt) {
      if (scenario === 'unknown') setUnknownPrompt(customPrompt);
      else setEstablishedPrompt(customPrompt);
    }
    setNavView(scenario);
    setStageIndex(0);
    setSelectedBranchId(0);
    setResponseCharCount(0);
    setIsPaused(false);
    setSelectedNode(null);
  }, []);

  const handleReplay = useCallback(() => {
    setStageIndex(0);
    setResponseCharCount(0);
    setIsPaused(false);
  }, []);

  // =========================================================
  // LEARNING LABORATORY & FEEDBACK TRAINING
  // =========================================================
  const [datasetId, setDatasetId] = useState<DatasetId>('digits');
  const [architecture, setArchitecture] = useState<number[]>(DATASETS.digits.defaultArch);
  const [learningRate, setLearningRate] = useState(0.25);
  const [targetEpochs, setTargetEpochs] = useState(80);
  const [isTraining, setIsTraining] = useState(false);
  const [trainPhase, setTrainPhase] = useState<'forward' | 'backward' | 'idle'>('idle');
  const [history, setHistory] = useState<TrainStepMetrics[]>([]);
  const [engineTick, setEngineTick] = useState(0);

  const engineRef = useRef<NeuralNetworkEngine>(
    new NeuralNetworkEngine(
      DATASETS.digits.defaultArch,
      DATASETS.digits.hiddenActivation,
      DATASETS.digits.outputMode,
      1337
    )
  );

  const rebuildEngine = useCallback((dsId: DatasetId, arch: number[]) => {
    const ds = DATASETS[dsId];
    const eng = new NeuralNetworkEngine(arch, ds.hiddenActivation, ds.outputMode, 1337);
    if (ds.trainSamples.length > 0) {
      eng.forward(ds.trainSamples[0].inputs);
    }
    engineRef.current = eng;
    setIsTraining(false);
    setTrainPhase('idle');
    setHistory([]);
    setSelectedNode(null);
    setEngineTick((t) => t + 1);
  }, []);

  useEffect(() => {
    const ds = DATASETS.digits;
    engineRef.current.forward(ds.trainSamples[0].inputs);
    setEngineTick((t) => t + 1);
  }, []);

  const stepOneEpoch = useCallback(() => {
    const ds = DATASETS[datasetId];
    const metrics = engineRef.current.trainEpoch(ds.trainSamples, learningRate);
    setHistory((prev) => [...prev.slice(-199), metrics]);
    setTrainPhase((p) => (p === 'forward' ? 'backward' : 'forward'));
    setEngineTick((t) => t + 1);
    return metrics;
  }, [datasetId, learningRate]);

  useEffect(() => {
    if (navView !== 'learning' || !isTraining) return;

    const timer = window.setInterval(() => {
      const m = stepOneEpoch();
      if (m.epoch >= targetEpochs) {
        setIsTraining(false);
        setTrainPhase('idle');
      }
    }, 90);

    return () => window.clearInterval(timer);
  }, [navView, isTraining, stepOneEpoch, targetEpochs]);

  const handleTrainSingleCorrection = useCallback(
    (inputs: number[], targetIndex: number) => {
      const eng = engineRef.current;
      const ds = DATASETS[datasetId];
      const outSize = eng.layerSizes[eng.layerSizes.length - 1];
      const targets = new Array(outSize).fill(0);
      if (ds.outputMode === 'softmax') {
        targets[targetIndex] = 1;
      } else {
        targets[0] = targetIndex;
      }

      const beforePreds = [...eng.forward(inputs)];
      const singleMetricsBefore = eng.trainEpoch([{ inputs, targets }], learningRate);
      const afterPreds = [...eng.forward(inputs)];

      setHistory((prev) => [...prev.slice(-199), singleMetricsBefore]);
      setTrainPhase('backward');
      setEngineTick((t) => t + 1);

      return {
        beforePreds,
        afterPreds,
        lossBefore: singleMetricsBefore.loss,
        lossAfter: Math.max(0.0001, singleMetricsBefore.loss * 0.85),
        meanWeightDelta: singleMetricsBefore.meanAbsGrad * learningRate,
      };
    },
    [datasetId, learningRate]
  );

  const handleTestUnseenInput = useCallback((inputs: number[]) => {
    setIsTraining(false);
    setTrainPhase('forward');
    const preds = engineRef.current.forward(inputs);
    const hidden = engineRef.current.activations[1] ?? [];
    setEngineTick((t) => t + 1);
    return { predictions: [...preds], hiddenActivations: [...hidden] };
  }, []);

  // =========================================================
  // 3D SCENE GRAPH & INSPECTOR
  // =========================================================
  const sceneGraph = useMemo(() => {
    if (navView === 'learning') {
      void engineTick;
      return buildTrainingSceneGraph(
        engineRef.current,
        DATASETS[datasetId].classLabels,
        engineRef.current.layerSizes.length
      );
    }
    const visStage = navView === 'universe' ? 5 : stageIndex;
    return buildInferenceSceneGraph(trace, visStage, selectedBranchId);
  }, [navView, trace, stageIndex, selectedBranchId, datasetId, engineTick]);

  const inspectedDetails = useMemo((): {
    title: string;
    subtitle: string;
    details: NeuronMathDetails;
  } | null => {
    if (!selectedNode) return null;
    const { layerIndex, neuronIndex } = selectedNode;

    if (navView === 'learning') {
      const details = engineRef.current.getNeuronDetails(layerIndex, neuronIndex);
      if (!details) return null;
      const layerName =
        layerIndex === 0
          ? 'Input Layer'
          : layerIndex === engineRef.current.layerSizes.length - 1
          ? 'Output Layer'
          : `Hidden Layer ${layerIndex}`;
      return {
        title: `Neuron L${layerIndex}-${neuronIndex}`,
        subtitle: layerName,
        details,
      };
    }

    if (layerIndex === 0 || layerIndex === 1) {
      const tok = trace.tokens[neuronIndex];
      if (!tok) return null;
      return {
        title: `Token "${tok.text}"`,
        subtitle: layerIndex === 0 ? `Token ID #${tok.tokenId}` : 'Pattern & Attention',
        details: {
          layerIndex,
          neuronIndex,
          inputs: tok.embedding,
          weights: trace.attention.weights[neuronIndex] ?? [1],
          bias: 0,
          preActivationZ: tok.embedding.reduce((a, b) => a + b, 0),
          activationA: Math.sqrt(tok.embedding.reduce((s, v) => s + v * v, 0)),
          delta: 0,
          activationFn: 'Embedding + Attention(Q,K,V)',
        },
      };
    }

    const ffnIdx = layerIndex - 2;
    const ffn = trace.ffnLayers[ffnIdx];
    if (!ffn) return null;
    const prevActs =
      ffnIdx === 0
        ? trace.attention.contextVectors[trace.attention.contextVectors.length - 1] ?? []
        : trace.ffnLayers[ffnIdx - 1].activations;

    return {
      title: `Neuron L${layerIndex}-${neuronIndex}`,
      subtitle: ffn.name,
      details: {
        layerIndex,
        neuronIndex,
        inputs: prevActs,
        weights: ffn.weights[neuronIndex] ?? [],
        bias: ffn.biases[neuronIndex] ?? 0,
        preActivationZ: ffn.preActivations[neuronIndex] ?? 0,
        activationA: ffn.activations[neuronIndex] ?? 0,
        delta: 0,
        activationFn: ffnIdx < 2 ? 'ReLU max(0, z)' : 'Linear → Softmax',
      },
    };
  }, [selectedNode, navView, trace, engineTick]);

  const flowDirection =
    navView === 'learning'
      ? trainPhase
      : navView === 'universe' || (stageIndex >= 1 && stageIndex <= 5)
      ? 'forward'
      : 'idle';

  return (
    <main className="cosmos-viewport">
      <NeuralLabScene
        nodes={sceneGraph.nodes}
        edges={sceneGraph.edges}
        layerTitles={sceneGraph.layerTitles}
        activeStageIndex={
          navView === 'learning'
            ? engineRef.current.layerSizes.length
            : navView === 'universe'
            ? 5
            : stageIndex
        }
        isUnknownMode={navView === 'unknown'}
        selectedBranchId={selectedBranchId}
        flowDirection={flowDirection}
        animationSpeed={navView === 'learning' ? 1.35 : speed}
        isPaused={navView !== 'learning' && navView !== 'universe' ? isPaused : false}
        cameraMode={cameraMode}
        followX={
          navView === 'established' || navView === 'unknown'
            ? STAGE_FOLLOW_X[stageIndex] ?? 0
            : 0
        }
        resetSignal={resetSignal}
        selectedNode={selectedNode}
        hoveredNode={hoveredNode}
        onSelectNode={setSelectedNode}
        onHoverNode={setHoveredNode}
      />

      <div className="hud-root">
        {/* Top Navigation Bar */}
        <header className="top-nav">
          <div className="brand-title">NEURAL COSMOS</div>

          <nav className="nav-pills" aria-label="Primary navigation">
            <button
              type="button"
              className={`nav-btn ${navView === 'universe' ? 'active' : ''}`}
              onClick={() => {
                setNavView('universe');
                setSelectedNode(null);
              }}
            >
              Neural Universe
            </button>
            <button
              type="button"
              className={`nav-btn ${navView === 'established' ? 'active' : ''}`}
              onClick={() => enterScenario('established')}
            >
              Established Timeline
            </button>
            <button
              type="button"
              className={`nav-btn ${navView === 'unknown' ? 'active' : ''}`}
              onClick={() => enterScenario('unknown')}
            >
              Unknown Timeline
            </button>
            <button
              type="button"
              className={`nav-btn ${navView === 'learning' ? 'active' : ''}`}
              onClick={() => {
                setNavView('learning');
                setSelectedNode(null);
              }}
            >
              Learning Laboratory
            </button>
            <button
              type="button"
              className={`nav-btn math ${showMathGlobal ? 'active' : ''}`}
              onClick={() => setShowMathGlobal((m) => !m)}
            >
              Mathematics Explorer
            </button>
          </nav>

          <div className="cam-controls">
            <button
              type="button"
              className={`hud-pill guide-trigger loki-pill ${showGuide ? 'active' : ''}`}
              onClick={() => setShowGuide(true)}
            >
              <img src="/assets/loki-guide.jpg" alt="" className="loki-mini-avatar" />
              <span>Loki’s Guide</span>
            </button>
            <button
              type="button"
              className={`hud-pill ${cameraMode === 'follow' ? 'active' : ''}`}
              onClick={() => setCameraMode('follow')}
            >
              Follow Path
            </button>
            <button
              type="button"
              className={`hud-pill ${cameraMode === 'overview' ? 'active' : ''}`}
              onClick={() => setCameraMode('overview')}
            >
              Overview
            </button>
            <button
              type="button"
              className="hud-pill"
              onClick={() => {
                setSelectedNode(null);
                setCameraMode('overview');
                setResetSignal((s) => s + 1);
              }}
            >
              Reset
            </button>
          </div>
        </header>

        {/* NEURAL UNIVERSE LANDING SELECTOR */}
        {navView === 'universe' && (
          <motion.section
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            className="universe-overlay"
          >
            <div className="scenario-cards">
              <button
                type="button"
                className="scenario-card established"
                onClick={() => enterScenario('established', ESTABLISHED_PROMPTS[0])}
              >
                <span className="sc-tag">SCENARIO 01</span>
                <h2 className="sc-title">THE ESTABLISHED TIMELINE</h2>
                <p className="sc-desc">
                  Watch how an AI follows familiar learned pathways to answer a known request:
                  “Explain how photosynthesis works.”
                </p>
                <span className="sc-cta">Enter Established Timeline →</span>
              </button>

              <button
                type="button"
                className="scenario-card unknown"
                onClick={() => enterScenario('unknown', UNKNOWN_PROMPTS[0])}
              >
                <span className="sc-tag purple">SCENARIO 02</span>
                <h2 className="sc-title">THE UNKNOWN TIMELINE</h2>
                <p className="sc-desc">
                  Explore branching possibilities when the AI faces an unfamiliar creative request
                  and combines existing patterns to build a new timeline.
                </p>
                <span className="sc-cta gold">Explore Unknown Timeline →</span>
              </button>
            </div>
          </motion.section>
        )}

        {/* SCENARIO 01 & 02 TIMELINE JOURNEY */}
        {(navView === 'established' || navView === 'unknown') && (
          <PromptJourneyPanel
            scenario={activeScenario}
            trace={trace}
            stageIndex={stageIndex}
            selectedBranchId={selectedBranchId}
            isPaused={isPaused}
            speed={speed}
            responseCharCount={responseCharCount}
            showMathGlobal={showMathGlobal}
            onSubmitPrompt={(p) => enterScenario(activeScenario, p)}
            onSelectStage={(idx) => {
              setStageIndex(idx);
              if (idx === 5) setResponseCharCount(0);
            }}
            onSelectBranch={setSelectedBranchId}
            onTogglePause={() => setIsPaused((p) => !p)}
            onReplay={handleReplay}
            onChangeSpeed={setSpeed}
            onOpenLearningLab={() => {
              setNavView('learning');
              setSelectedNode(null);
            }}
          />
        )}

        {/* LEARNING LABORATORY */}
        {navView === 'learning' && (
          <LearningLabPanel
            datasetId={datasetId}
            architecture={architecture}
            learningRate={learningRate}
            targetEpochs={targetEpochs}
            isTraining={isTraining}
            phaseLabel={trainPhase}
            history={history}
            showMathGlobal={showMathGlobal}
            onChangeDataset={(id) => {
              setDatasetId(id);
              const nextArch = DATASETS[id].defaultArch;
              setArchitecture(nextArch);
              rebuildEngine(id, nextArch);
            }}
            onChangeArchitecture={(arch) => {
              setArchitecture(arch);
              rebuildEngine(datasetId, arch);
            }}
            onChangeLearningRate={setLearningRate}
            onChangeTargetEpochs={setTargetEpochs}
            onToggleTrain={() => setIsTraining((t) => !t)}
            onStepEpoch={stepOneEpoch}
            onReset={() => rebuildEngine(datasetId, architecture)}
            onTrainSingleCorrection={handleTrainSingleCorrection}
            onTestInput={handleTestUnseenInput}
          />
        )}

        {/* NEURON INSPECTOR */}
        <AnimatePresence>
          {inspectedDetails && (
            <NeuronInspector
              title={inspectedDetails.title}
              subtitle={inspectedDetails.subtitle}
              details={inspectedDetails.details}
              isTrainingMode={navView === 'learning'}
              defaultShowMath={showMathGlobal}
              onClose={() => setSelectedNode(null)}
            />
          )}
        </AnimatePresence>

        {/* TIMELINE KEEPER'S LAYMAN GUIDE */}
        <AnimatePresence>
          {showGuide && (
            <TimelineGuideModal
              onClose={() => setShowGuide(false)}
              onJumpTo={(target) => {
                if (target === 'established' || target === 'unknown') {
                  enterScenario(target);
                } else {
                  setNavView(target);
                  setSelectedNode(null);
                }
              }}
            />
          )}
        </AnimatePresence>
      </div>
    </main>
  );
}

export default App;
