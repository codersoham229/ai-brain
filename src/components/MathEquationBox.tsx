import React from 'react';

interface MathEquationBoxProps {
  mode: 'neuron' | 'attention' | 'training';
}

export const MathEquationBox: React.FC<MathEquationBoxProps> = ({ mode }) => {
  return (
    <div className="eq-box">
      {mode === 'attention' && (
        <>
          <div className="eq-row">
            <span className="eq-name">Attention</span>
            <code className="eq-formula">Attention(Q, K, V) = softmax(QKᵀ / √dₖ) V</code>
          </div>
          <div className="eq-row">
            <span className="eq-name">Neuron</span>
            <code className="eq-formula">z = Σ(wᵢxᵢ) + b , a = max(0, z)</code>
          </div>
        </>
      )}

      {mode === 'neuron' && (
        <>
          <div className="eq-row">
            <span className="eq-name">Pre-activation</span>
            <code className="eq-formula">z = Σ(wᵢxᵢ) + b</code>
          </div>
          <div className="eq-row">
            <span className="eq-name">ReLU / Sigmoid</span>
            <code className="eq-formula">f(x) = max(0, x) | σ(x) = 1 / (1 + e⁻ˣ)</code>
          </div>
        </>
      )}

      {mode === 'training' && (
        <>
          <div className="eq-row">
            <span className="eq-name">Forward</span>
            <code className="eq-formula">z = Σ(wᵢxᵢ) + b , a = σ(z) = 1/(1+e⁻ᶻ)</code>
          </div>
          <div className="eq-row">
            <span className="eq-name">Gradient Update</span>
            <code className="eq-formula">wᵢ ← wᵢ − η · (∂L / ∂wᵢ)</code>
          </div>
        </>
      )}
    </div>
  );
};
