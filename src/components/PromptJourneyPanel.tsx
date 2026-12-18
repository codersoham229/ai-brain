import React, { useState } from 'react';
import { motion } from 'framer-motion';
import {
  ESTABLISHED_PROMPTS,
  PromptInferenceTrace,
  TimelineScenario,
  UNKNOWN_PROMPTS,
} from '../math/transformerEngine';
import { MathEquationBox } from './MathEquationBox';

interface StepCopy {
  title: string;
  simpleText: string;
}

const ESTABLISHED_STEPS: StepCopy[] = [
  {
    title: 'Step 1 — The Request Arrives',
    simpleText:
      'The AI has received your request. It needs to process the information before generating an answer.',
  },
  {
    title: 'Step 2 — Breaking Down the Input',
    simpleText:
      'The AI breaks your text into smaller pieces so its mathematical system can process them.',
  },
  {
    title: 'Step 3 — Activating the Network',
    simpleText:
      'Each neuron multiplies incoming information by connection values, adds a small adjustment, and decides how strongly to activate.',
  },
  {
    title: 'Step 4 — Pattern Relationships',
    simpleText:
      'The model uses patterns it learned during training to work out which parts of your request are important.',
  },
  {
    title: 'Step 5 — Output Generation',
    simpleText:
      'The model predicts what text should come next, one token at a time, until the response is complete.',
  },
  {
    title: 'Step 6 — The Established Timeline',
    simpleText:
      'The final pathway illuminates in emerald green and gold—following an established route learned from familiar training examples.',
  },
];

const UNKNOWN_STEPS: StepCopy[] = [
  {
    title: 'Step 1 — An Unknown Request',
    simpleText:
      'This request is unfamiliar. The AI does not have a ready-made answer stored for this exact situation.',
  },
  {
    title: 'Step 2 — Uncertain Activation',
    simpleText:
      'The network is comparing this request with patterns it has learned before. Some patterns appear relevant, while others are less useful.',
  },
  {
    title: 'Step 3 — Exploring Possibilities',
    simpleText:
      'The AI considers different possibilities. It uses existing knowledge to estimate which patterns are most relevant.',
  },
  {
    title: 'Step 4 — Combining Patterns',
    simpleText:
      'Even when a situation is new, familiar patterns can sometimes be combined to handle it.',
  },
  {
    title: 'Step 5 — Evaluating the Result',
    simpleText:
      'The AI has produced a possible answer. However, unfamiliar situations can lead to mistakes, so the result may need checking.',
  },
  {
    title: 'Step 6 — The New Timeline',
    simpleText:
      'The AI uses patterns it learned before to handle a situation it hasn’t seen in exactly the same way—without updating its internal weights.',
  },
];

interface PromptJourneyPanelProps {
  scenario: TimelineScenario;
  trace: PromptInferenceTrace;
  stageIndex: number;
  selectedBranchId: number;
  isPaused: boolean;
  speed: number;
  responseCharCount: number;
  showMathGlobal: boolean;
  onSubmitPrompt: (prompt: string) => void;
  onSelectStage: (idx: number) => void;
  onSelectBranch: (branchId: number) => void;
  onTogglePause: () => void;
  onReplay: () => void;
  onChangeSpeed: (s: number) => void;
  onOpenLearningLab: () => void;
}

export const PromptJourneyPanel: React.FC<PromptJourneyPanelProps> = ({
  scenario,
  trace,
  stageIndex,
  selectedBranchId,
  isPaused,
  speed,
  responseCharCount,
  showMathGlobal,
  onSubmitPrompt,
  onSelectStage,
  onSelectBranch,
  onTogglePause,
  onReplay,
  onChangeSpeed,
  onOpenLearningLab,
}) => {
  const [draft, setDraft] = useState(trace.prompt);
  const [localMathOpen, setLocalMathOpen] = useState(false);

  const steps = scenario === 'established' ? ESTABLISHED_STEPS : UNKNOWN_STEPS;
  const currentStep = steps[stageIndex] ?? steps[0];
  const examples = scenario === 'established' ? ESTABLISHED_PROMPTS : UNKNOWN_PROMPTS;
  const showMath = showMathGlobal || localMathOpen;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (draft.trim()) {
      onSubmitPrompt(draft.trim());
    }
  };

  return (
    <>
      {/* Top-Center Prompt Input & Stage Timeline */}
      <div className="prompt-bar-wrap">
        <form onSubmit={handleSubmit} className="prompt-form">
          <input
            type="text"
            className="prompt-input"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            placeholder="What would you like the AI to explore?"
          />
          <button type="submit" className="prompt-submit">
            Explore Timeline
          </button>
        </form>

        <div className="example-chips">
          {examples.map((ex, i) => (
            <button
              key={i}
              type="button"
              className="chip-btn"
              onClick={() => {
                setDraft(ex);
                onSubmitPrompt(ex);
              }}
            >
              {ex.length > 48 ? `${ex.slice(0, 46)}…` : ex}
            </button>
          ))}
        </div>

        <div className="stage-timeline">
          <div className="stage-pills">
            {steps.map((_, idx) => (
              <button
                key={idx}
                type="button"
                className={`stage-pill ${idx === stageIndex ? 'current' : ''} ${
                  idx < stageIndex ? 'done' : ''
                }`}
                onClick={() => onSelectStage(idx)}
              >
                <span className="st-id">{idx + 1}</span>
                <span>{['Arrive', 'Tokens', 'Activate', 'Patterns', 'Predict', 'Timeline'][idx]}</span>
              </button>
            ))}
          </div>

          <div className="playback-controls">
            <button type="button" className="mini-btn" onClick={onTogglePause}>
              {isPaused ? '▶ Resume' : '⏸ Pause'}
            </button>
            <button type="button" className="mini-btn" onClick={onReplay}>
              ↺ Replay
            </button>
            <select
              className="speed-select"
              value={speed}
              onChange={(e) => onChangeSpeed(Number(e.target.value))}
              aria-label="Animation speed"
            >
              <option value={0.5}>0.5×</option>
              <option value={1}>1×</option>
              <option value={2}>2×</option>
            </select>
          </div>
        </div>
      </div>

      {/* Bottom-Left Simple Explanation Card */}
      <motion.section
        key={`${scenario}-${stageIndex}`}
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.25 }}
        className={`stage-card ${scenario === 'unknown' ? 'unknown-theme' : ''}`}
      >
        <div className="stage-card-head">
          <span className="stage-badge">{currentStep.title}</span>
          <span className="inference-tag">
            {scenario === 'established' ? 'Established · Simulation' : 'Unknown · Generalization'}
          </span>
        </div>

        <p className="stage-desc">{currentStep.simpleText}</p>

        {/* Stage-specific visual evidence */}
        {stageIndex === 0 && <div className="quote-box">“{trace.prompt}”</div>}

        {stageIndex === 1 && (
          <div className="token-grid">
            {trace.tokens.map((t) => (
              <div key={t.index} className="token-chip">
                <span className="tok-txt">{t.text}</span>
                <span className="tok-id">#{t.tokenId}</span>
              </div>
            ))}
          </div>
        )}

        {stageIndex === 2 && scenario === 'unknown' && (
          <div className="branch-list">
            {trace.branches.map((br) => (
              <button
                key={br.id}
                type="button"
                className={`branch-item ${selectedBranchId === br.id ? 'selected' : ''}`}
                onClick={() => onSelectBranch(br.id)}
              >
                <div className="branch-top">
                  <span>{br.title}</span>
                  <span className="gold-text">{(br.confidence * 100).toFixed(0)}% match</span>
                </div>
                <div className="branch-sub">{br.combinedPatterns.join(' + ')}</div>
              </button>
            ))}
          </div>
        )}

        {stageIndex === 2 && scenario === 'established' && (
          <div className="embed-list">
            {trace.tokens.slice(0, 4).map((t) => (
              <div key={t.index} className="embed-row">
                <span className="embed-tok">{t.text}</span>
                <div className="embed-bars">
                  {t.embedding.map((val, d) => (
                    <span
                      key={d}
                      className="embed-cell"
                      style={{
                        backgroundColor:
                          val >= 0
                            ? `rgba(16, 185, 129, ${Math.min(1, Math.abs(val) + 0.2)})`
                            : `rgba(251, 191, 36, ${Math.min(1, Math.abs(val) + 0.2)})`,
                      }}
                    />
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}

        {stageIndex === 3 && scenario === 'unknown' && (
          <div className="branch-list">
            {trace.branches.map((br) => (
              <button
                key={br.id}
                type="button"
                className={`branch-item ${selectedBranchId === br.id ? 'selected' : ''}`}
                onClick={() => onSelectBranch(br.id)}
              >
                <div className="branch-top">
                  <span>{br.title}</span>
                  <span className="gold-text">{(br.confidence * 100).toFixed(0)}%</span>
                </div>
                <div className="branch-sub">{br.summary}</div>
              </button>
            ))}
          </div>
        )}

        {stageIndex === 4 && (
          <div className="prob-list">
            {scenario === 'unknown' && (
              <div className="uncertainty-banner">
                Uncertainty Indicator: <strong>{(trace.uncertainty * 100).toFixed(0)}%</strong>{' '}
                (unfamiliar combination — verify output)
              </div>
            )}
            {trace.predictions.slice(0, 4).map((p, idx) => (
              <div key={p.token} className="prob-row">
                <span className={`prob-tok ${idx === 0 ? 'top' : ''}`}>{p.token}</span>
                <div className="prob-bar-bg">
                  <div
                    className="prob-bar-fill"
                    style={{ width: `${Math.max(4, p.probability * 100)}%` }}
                  />
                </div>
                <span className="prob-pct">{(p.probability * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>
        )}

        {stageIndex === 5 && (
          <div className="stage-body">
            <div className="response-box">
              {trace.generatedResponse.slice(0, responseCharCount)}
              {responseCharCount < trace.generatedResponse.length && (
                <span className="cursor-blink">|</span>
              )}
            </div>
            {scenario === 'unknown' && (
              <button type="button" className="lab-cta-btn" onClick={onOpenLearningLab}>
                Try “Learning From New Examples” in Learning Lab →
              </button>
            )}
          </div>
        )}

        {/* Optional Expandable Mathematics Section */}
        <button
          type="button"
          className="math-toggle-btn"
          onClick={() => setLocalMathOpen((s) => !s)}
        >
          {showMath ? '▾ Hide the Mathematics' : '▸ Explore the Mathematics'}
        </button>

        {showMath && (
          <div className="math-expand-area">
            <MathEquationBox mode="attention" />
            <div className="ffn-summary">
              <span>
                Simplified deterministic simulation · Active neurons:{' '}
                {trace.ffnLayers[0].activations.filter((a) => a > 0).length}/
                {trace.ffnLayers[0].activations.length}
              </span>
            </div>
          </div>
        )}
      </motion.section>
    </>
  );
};
