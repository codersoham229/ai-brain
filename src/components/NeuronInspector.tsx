import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { NeuronMathDetails } from '../math/neuralEngine';
import { MathEquationBox } from './MathEquationBox';

interface NeuronInspectorProps {
  title: string;
  subtitle: string;
  details: NeuronMathDetails;
  isTrainingMode: boolean;
  defaultShowMath?: boolean;
  onClose: () => void;
}

export const NeuronInspector: React.FC<NeuronInspectorProps> = ({
  title,
  subtitle,
  details,
  isTrainingMode,
  defaultShowMath = false,
  onClose,
}) => {
  const [showMath, setShowMath] = useState(defaultShowMath);

  const pairs = details.inputs
    .map((x, idx) => ({
      idx,
      x,
      w: details.weights[idx] ?? 0,
      prod: x * (details.weights[idx] ?? 0),
    }))
    .sort((a, b) => Math.abs(b.prod) - Math.abs(a.prod))
    .slice(0, 5);

  const strengthPercent = Math.min(100, Math.round(Math.abs(details.activationA) * 100));

  return (
    <motion.aside
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: 14 }}
      className="inspector-card"
    >
      <div className="inspector-head">
        <div>
          <div className="inspector-label">{title}</div>
          <div className="inspector-sub">{subtitle}</div>
        </div>
        <button type="button" className="close-btn" onClick={onClose} aria-label="Close">
          ✕
        </button>
      </div>

      <p className="simple-explain">
        Each neuron multiplies incoming information by connection values, adds a small adjustment,
        and decides how strongly to activate.
      </p>

      <div className="inspector-stats">
        <div className="stat-item">
          <span className="stat-k">Activation Strength</span>
          <span className="stat-v emerald">{strengthPercent}%</span>
        </div>
        <div className="stat-item">
          <span className="stat-k">Connected Inputs</span>
          <span className="stat-v gold">{details.inputs.length} signals</span>
        </div>
      </div>

      <button
        type="button"
        className="math-toggle-btn"
        onClick={() => setShowMath((s) => !s)}
      >
        {showMath ? '▾ Hide the Mathematics' : '▸ Explore the Mathematics'}
      </button>

      {showMath && (
        <div className="math-expand-area">
          <MathEquationBox mode="neuron" />

          <div className="inspector-stats">
            <div className="stat-item">
              <span className="stat-k">Pre-activation (z)</span>
              <span className="stat-v">{details.preActivationZ.toFixed(4)}</span>
            </div>
            <div className="stat-item">
              <span className="stat-k">Activation (a)</span>
              <span className="stat-v emerald">{details.activationA.toFixed(4)}</span>
            </div>
            <div className="stat-item">
              <span className="stat-k">Bias (b)</span>
              <span className="stat-v">{details.bias.toFixed(4)}</span>
            </div>
            <div className="stat-item">
              <span className="stat-k">{isTrainingMode ? 'Error δ' : 'Function'}</span>
              <span className="stat-v gold">
                {isTrainingMode ? details.delta.toFixed(4) : details.activationFn}
              </span>
            </div>
          </div>

          <div className="weights-list">
            <div className="weights-header">Top Incoming Terms (wᵢ · xᵢ)</div>
            {pairs.map((p) => (
              <div key={p.idx} className="weight-row">
                <span className="w-idx">x{p.idx}</span>
                <span className="w-val">
                  {p.w.toFixed(3)} × {p.x.toFixed(3)}
                </span>
                <span className={`w-prod ${p.prod >= 0 ? 'pos' : 'neg'}`}>
                  {p.prod >= 0 ? '+' : ''}
                  {p.prod.toFixed(3)}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </motion.aside>
  );
};
