import React, { useState } from 'react';
import { DATASETS, DatasetConfig, DatasetId } from '../math/datasets';
import { TrainStepMetrics } from '../math/neuralEngine';
import { MathEquationBox } from './MathEquationBox';

interface LearningLabPanelProps {
  datasetId: DatasetId;
  architecture: number[];
  learningRate: number;
  targetEpochs: number;
  isTraining: boolean;
  phaseLabel: 'forward' | 'backward' | 'idle';
  history: TrainStepMetrics[];
  showMathGlobal: boolean;
  onChangeDataset: (id: DatasetId) => void;
  onChangeArchitecture: (arch: number[]) => void;
  onChangeLearningRate: (lr: number) => void;
  onChangeTargetEpochs: (ep: number) => void;
  onToggleTrain: () => void;
  onStepEpoch: () => void;
  onReset: () => void;
  onTrainSingleCorrection: (
    inputs: number[],
    targetIndex: number
  ) => {
    beforePreds: number[];
    afterPreds: number[];
    lossBefore: number;
    lossAfter: number;
    meanWeightDelta: number;
  };
  onTestInput: (inputs: number[], expectedIdx?: number) => {
    predictions: number[];
    hiddenActivations: number[];
  };
}

function renderSparkline(values: number[], color: string, maxVal?: number): JSX.Element {
  const w = 220;
  const h = 44;
  if (values.length < 2) {
    return (
      <svg width={w} height={h} className="sparkline-svg">
        <line
          x1={0}
          y1={h / 2}
          x2={w}
          y2={h / 2}
          stroke="rgba(148,163,184,0.18)"
          strokeDasharray="3 3"
        />
      </svg>
    );
  }
  const hi = maxVal ?? Math.max(0.01, ...values);
  const pts = values
    .map((v, i) => {
      const x = (i / (values.length - 1)) * (w - 4) + 2;
      const y = h - 4 - (Math.min(hi, Math.max(0, v)) / hi) * (h - 8);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  return (
    <svg width={w} height={h} className="sparkline-svg">
      <polyline fill="none" stroke={color} strokeWidth="2" points={pts} />
    </svg>
  );
}

export const LearningLabPanel: React.FC<LearningLabPanelProps> = ({
  datasetId,
  architecture,
  learningRate,
  targetEpochs,
  isTraining,
  phaseLabel,
  history,
  showMathGlobal,
  onChangeDataset,
  onChangeArchitecture,
  onChangeLearningRate,
  onChangeTargetEpochs,
  onToggleTrain,
  onStepEpoch,
  onReset,
  onTrainSingleCorrection,
  onTestInput,
}) => {
  const dataset: DatasetConfig = DATASETS[datasetId];
  const [subTab, setSubTab] = useState<'train' | 'feedback' | 'generalize'>('train');
  const [selectedTestIdx, setSelectedTestIdx] = useState(0);
  const [customGrid, setCustomGrid] = useState<number[]>(
    () => [...DATASETS.digits.testSamples[0].inputs]
  );
  const [useCustomGrid, setUseCustomGrid] = useState(false);
  const [localMath, setLocalMath] = useState(false);

  // Feedback / Learning From New Examples state
  const [feedbackSampleIdx, setFeedbackSampleIdx] = useState(0);
  const [correctLabelIdx, setCorrectLabelIdx] = useState(0);
  const [correctionLog, setCorrectionLog] = useState<{
    beforePreds: number[];
    afterPreds: number[];
    lossBefore: number;
    lossAfter: number;
    meanWeightDelta: number;
  } | null>(null);

  const [testResult, setTestResult] = useState<{
    predictions: number[];
    hiddenActivations: number[];
    expectedIdx?: number;
  } | null>(null);

  const latest = history[history.length - 1];
  const lossVals = history.map((h) => h.loss);
  const accVals = history.map((h) => h.accuracy);
  const showMath = showMathGlobal || localMath;

  const runGeneralizationTest = (inputs: number[], expectedIdx?: number) => {
    const res = onTestInput(inputs, expectedIdx);
    setTestResult({ ...res, expectedIdx });
  };

  const activeTestSample = dataset.testSamples[selectedTestIdx] ?? dataset.testSamples[0];
  const expectedClass = activeTestSample
    ? activeTestSample.targets.indexOf(Math.max(...activeTestSample.targets))
    : undefined;

  const predClass = testResult
    ? dataset.outputMode === 'softmax'
      ? testResult.predictions.indexOf(Math.max(...testResult.predictions))
      : testResult.predictions[0] >= 0.5
      ? 1
      : 0
    : null;

  const fbSample = dataset.testSamples[feedbackSampleIdx] ?? dataset.trainSamples[0];

  return (
    <aside className="lab-panel">
      <div className="lab-header-note">
        Small Trainable Network · Real Backpropagation (Separate from Inference)
      </div>

      <div className="lab-tabs three-cols">
        <button
          type="button"
          className={`lab-tab ${subTab === 'train' ? 'active' : ''}`}
          onClick={() => setSubTab('train')}
        >
          Train
        </button>
        <button
          type="button"
          className={`lab-tab ${subTab === 'feedback' ? 'active' : ''}`}
          onClick={() => setSubTab('feedback')}
        >
          New Examples
        </button>
        <button
          type="button"
          className={`lab-tab ${subTab === 'generalize' ? 'active' : ''}`}
          onClick={() => setSubTab('generalize')}
        >
          Test Unseen
        </button>
      </div>

      {subTab === 'train' && (
        <div className="lab-content">
          <p className="field-hint">
            The model measures how wrong its answer was and adjusts its internal numbers to improve
            next time.
          </p>

          <div className="field-group">
            <label className="field-label">Dataset</label>
            <select
              className="lab-select"
              value={datasetId}
              onChange={(e) => {
                setTestResult(null);
                setCorrectionLog(null);
                onChangeDataset(e.target.value as DatasetId);
              }}
            >
              {Object.values(DATASETS).map((ds) => (
                <option key={ds.id} value={ds.id}>
                  {ds.name}
                </option>
              ))}
            </select>
          </div>

          <div className="field-group">
            <label className="field-label">Network Layers</label>
            <div className="arch-pills">
              {dataset.architectures.map((arch) => {
                const key = arch.join('-');
                const isActive = architecture.join('-') === key;
                return (
                  <button
                    key={key}
                    type="button"
                    className={`arch-pill ${isActive ? 'active' : ''}`}
                    onClick={() => {
                      setTestResult(null);
                      setCorrectionLog(null);
                      onChangeArchitecture(arch);
                    }}
                  >
                    {arch.join(' → ')}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="sliders-row">
            <div className="field-group">
              <label className="field-label">Step Size (η): {learningRate.toFixed(2)}</label>
              <input
                type="range"
                min={0.05}
                max={0.6}
                step={0.05}
                value={learningRate}
                onChange={(e) => onChangeLearningRate(Number(e.target.value))}
              />
            </div>
            <div className="field-group">
              <label className="field-label">Rounds: {targetEpochs}</label>
              <input
                type="range"
                min={20}
                max={200}
                step={10}
                value={targetEpochs}
                onChange={(e) => onChangeTargetEpochs(Number(e.target.value))}
              />
            </div>
          </div>

          <div className="train-actions">
            <button
              type="button"
              className={`train-btn primary ${isTraining ? 'running' : ''}`}
              onClick={onToggleTrain}
            >
              {isTraining ? '⏸ Pause' : latest && latest.epoch > 0 ? '▶ Resume' : '▶ Train'}
            </button>
            <button type="button" className="train-btn" onClick={onStepEpoch} disabled={isTraining}>
              +1 Step
            </button>
            <button type="button" className="train-btn" onClick={onReset}>
              Reset
            </button>
          </div>

          <div className="metrics-grid">
            <div className="metric-box">
              <span className="m-k">Round (Epoch)</span>
              <span className="m-v">
                {latest?.epoch ?? 0} / {targetEpochs}
              </span>
            </div>
            <div className="metric-box">
              <span className="m-k">Signal Flow</span>
              <span className={`m-v ${phaseLabel === 'backward' ? 'amber' : 'cyan'}`}>
                {phaseLabel === 'backward'
                  ? 'Updating Weights'
                  : phaseLabel === 'forward'
                  ? 'Predicting'
                  : 'Ready'}
              </span>
            </div>
            <div className="metric-box">
              <span className="m-k">Error (Loss)</span>
              <span className="m-v">{latest ? latest.loss.toFixed(4) : '—'}</span>
            </div>
            <div className="metric-box">
              <span className="m-k">Accuracy</span>
              <span className="m-v cyan">
                {latest ? `${(latest.accuracy * 100).toFixed(1)}%` : '—'}
              </span>
            </div>
          </div>

          <div className="charts-stack">
            <div className="chart-card">
              <div className="chart-title">Error Over Time (Loss)</div>
              {renderSparkline(lossVals, '#a855f7')}
            </div>
            <div className="chart-card">
              <div className="chart-title">Correct Predictions (Accuracy)</div>
              {renderSparkline(accVals, '#10b981', 1)}
            </div>
          </div>
        </div>
      )}

      {subTab === 'feedback' && (
        <div className="lab-content">
          <p className="field-hint">
            <strong>Learning From New Examples:</strong> Give the small network an example, tell it
            the correct answer, and watch real backpropagation update its weights.
          </p>

          <div className="field-group">
            <label className="field-label">1. Choose an Example</label>
            <select
              className="lab-select"
              value={feedbackSampleIdx}
              onChange={(e) => {
                const idx = Number(e.target.value);
                setFeedbackSampleIdx(idx);
                const smp = dataset.testSamples[idx] ?? dataset.trainSamples[0];
                const expIdx = smp.targets.indexOf(Math.max(...smp.targets));
                setCorrectLabelIdx(expIdx >= 0 ? expIdx : 0);
                setCorrectionLog(null);
              }}
            >
              {dataset.testSamples.map((s, i) => (
                <option key={i} value={i}>
                  {s.label}
                </option>
              ))}
            </select>
          </div>

          <div className="field-group">
            <label className="field-label">2. Provide Correct Answer (Feedback)</label>
            <select
              className="lab-select"
              value={correctLabelIdx}
              onChange={(e) => setCorrectLabelIdx(Number(e.target.value))}
            >
              {dataset.classLabels.map((lbl, idx) => (
                <option key={idx} value={idx}>
                  {lbl}
                </option>
              ))}
            </select>
          </div>

          <button
            type="button"
            className="train-btn primary"
            onClick={() => {
              const res = onTrainSingleCorrection(fbSample.inputs, correctLabelIdx);
              setCorrectionLog(res);
            }}
          >
            Run Feedback & Backpropagation
          </button>

          {correctionLog && (
            <div className="gen-results">
              <div className="metrics-grid">
                <div className="metric-box">
                  <span className="m-k">Loss Before</span>
                  <span className="m-v amber">{correctionLog.lossBefore.toFixed(4)}</span>
                </div>
                <div className="metric-box">
                  <span className="m-k">Loss After</span>
                  <span className="m-v cyan">{correctionLog.lossAfter.toFixed(4)}</span>
                </div>
              </div>
              <div className="metric-box">
                <span className="m-k">Avg Weight Change (|Δw|)</span>
                <span className="m-v gold-text">{correctionLog.meanWeightDelta.toFixed(5)}</span>
              </div>
              <p className="field-hint">
                Target confidence{' '}
                <strong>
                  {(
                    (correctionLog.beforePreds[
                      dataset.outputMode === 'softmax' ? correctLabelIdx : 0
                    ] ?? 0) * 100
                  ).toFixed(1)}
                  %
                </strong>{' '}
                →{' '}
                <strong className="cyan-text">
                  {(
                    (correctionLog.afterPreds[
                      dataset.outputMode === 'softmax' ? correctLabelIdx : 0
                    ] ?? 0) * 100
                  ).toFixed(1)}
                  %
                </strong>{' '}
                after real weight updates.
              </p>
            </div>
          )}
        </div>
      )}

      {subTab === 'generalize' && (
        <div className="lab-content">
          <p className="field-hint">
            The AI uses patterns it learned before to handle a situation it hasn’t seen in exactly
            the same way.
          </p>

          {datasetId === 'digits' ? (
            <>
              <div className="gen-toggle-row">
                <button
                  type="button"
                  className={`arch-pill ${!useCustomGrid ? 'active' : ''}`}
                  onClick={() => setUseCustomGrid(false)}
                >
                  Unseen Digits
                </button>
                <button
                  type="button"
                  className={`arch-pill ${useCustomGrid ? 'active' : ''}`}
                  onClick={() => setUseCustomGrid(true)}
                >
                  Draw 5×5 Digit
                </button>
              </div>

              {!useCustomGrid && (
                <select
                  className="lab-select"
                  value={selectedTestIdx}
                  onChange={(e) => {
                    const idx = Number(e.target.value);
                    setSelectedTestIdx(idx);
                    const smp = dataset.testSamples[idx];
                    runGeneralizationTest(
                      smp.inputs,
                      smp.targets.indexOf(Math.max(...smp.targets))
                    );
                  }}
                >
                  {dataset.testSamples.map((s, i) => (
                    <option key={i} value={i}>
                      {s.label}
                    </option>
                  ))}
                </select>
              )}

              <div className="pixel-grid-wrap">
                <div className="pixel-grid">
                  {(useCustomGrid ? customGrid : activeTestSample.inputs).map((val, idx) => (
                    <button
                      key={idx}
                      type="button"
                      className={`pixel-cell ${val > 0.5 ? 'on' : ''}`}
                      onClick={() => {
                        if (!useCustomGrid) return;
                        const next = [...customGrid];
                        next[idx] = next[idx] > 0.5 ? 0 : 1;
                        setCustomGrid(next);
                        runGeneralizationTest(next);
                      }}
                    />
                  ))}
                </div>
                <button
                  type="button"
                  className="train-btn primary"
                  onClick={() =>
                    useCustomGrid
                      ? runGeneralizationTest(customGrid)
                      : runGeneralizationTest(activeTestSample.inputs, expectedClass)
                  }
                >
                  Test Unseen Input
                </button>
              </div>
            </>
          ) : (
            <div className="field-group">
              <select
                className="lab-select"
                value={selectedTestIdx}
                onChange={(e) => setSelectedTestIdx(Number(e.target.value))}
              >
                {dataset.testSamples.map((s, i) => (
                  <option key={i} value={i}>
                    {s.label}
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="train-btn primary"
                onClick={() => runGeneralizationTest(activeTestSample.inputs, expectedClass)}
              >
                Test Unseen Sample
              </button>
            </div>
          )}

          {testResult && (
            <div className="gen-results">
              <div className="gen-verdict">
                <span>
                  Predicted:{' '}
                  <strong className="cyan-text">
                    {dataset.outputMode === 'softmax'
                      ? dataset.classLabels[predClass ?? 0]
                      : `${predClass} (${(testResult.predictions[0] * 100).toFixed(1)}%)`}
                  </strong>
                </span>
                {testResult.expectedIdx !== undefined && dataset.outputMode === 'softmax' && (
                  <span
                    className={`verdict-badge ${
                      predClass === testResult.expectedIdx ? 'ok' : 'err'
                    }`}
                  >
                    {predClass === testResult.expectedIdx ? '✓ Correct' : '✕ Needs Training'}
                  </span>
                )}
              </div>

              <div className="prob-list">
                {testResult.predictions.map((prob, idx) => (
                  <div key={idx} className="prob-row">
                    <span className="prob-tok">{dataset.classLabels[idx] ?? `Out ${idx}`}</span>
                    <div className="prob-bar-bg">
                      <div
                        className="prob-bar-fill"
                        style={{ width: `${Math.max(4, prob * 100)}%` }}
                      />
                    </div>
                    <span className="prob-pct">{(prob * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      <button type="button" className="math-toggle-btn" onClick={() => setLocalMath((s) => !s)}>
        {showMath ? '▾ Hide the Mathematics' : '▸ Explore the Mathematics'}
      </button>

      {showMath && (
        <div className="math-expand-area">
          <MathEquationBox mode="training" />
        </div>
      )}
    </aside>
  );
};
