import React from 'react';
import { LayerRole, NeuralNetworkData, NeuronData } from '../types/neural';

interface HudOverlayProps {
  network: NeuralNetworkData;
  selectedNeuron: NeuronData | null;
  hoveredNeuron: NeuronData | null;
  isolateMode: boolean;
  autoRotate: boolean;
  onToggleIsolate: () => void;
  onToggleAutoRotate: () => void;
  onResetView: () => void;
  onClearSelection: () => void;
}

const LAYER_NAMES: Record<LayerRole, string> = {
  input: 'Input Layer',
  'hidden-1': 'Hidden Layer I',
  'hidden-2': 'Hidden Layer II',
  'hidden-3': 'Hidden Layer III',
  output: 'Output Layer',
};

export const HudOverlay: React.FC<HudOverlayProps> = ({
  network,
  selectedNeuron,
  hoveredNeuron,
  isolateMode,
  autoRotate,
  onToggleIsolate,
  onToggleAutoRotate,
  onResetView,
  onClearSelection,
}) => {
  return (
    <div className="hud-root">
      {/* Top-Left Brand & Telemetry */}
      <header className="hud-header">
        <div className="brand-title">NEURAL COSMOS</div>
        <div className="brand-subtitle">
          {network.neurons.length} Neurons · {network.synapses.length} Synapses · 5 Layers
        </div>
      </header>

      {/* Top-Right View Controls */}
      <div className="hud-controls">
        <button
          type="button"
          className={`hud-pill ${autoRotate ? 'active' : ''}`}
          onClick={onToggleAutoRotate}
        >
          {autoRotate ? 'Auto-Orbit: On' : 'Auto-Orbit: Off'}
        </button>
        <button type="button" className="hud-pill" onClick={onResetView}>
          Reset View
        </button>
      </div>

      {/* Bottom-Left Subtle Hover Pill / Navigation Hint */}
      <div className="hud-bottom-left">
        {hoveredNeuron && hoveredNeuron.id !== selectedNeuron?.id ? (
          <div className="hover-badge">
            <span className="dot-cyan" />
            <strong>{hoveredNeuron.label}</strong>
            <span className="muted">
              {LAYER_NAMES[hoveredNeuron.layerRole]} · {hoveredNeuron.morphology}
            </span>
          </div>
        ) : (
          <div className="nav-hint">
            Drag to orbit · Scroll to zoom · Right-drag to pan · Click a neuron to inspect
          </div>
        )}
      </div>

      {/* Bottom-Right Compact Neuron Inspector */}
      {selectedNeuron && (
        <aside className="inspector-card">
          <div className="inspector-head">
            <div>
              <div className="inspector-label">{selectedNeuron.label}</div>
              <div className="inspector-sub">
                {LAYER_NAMES[selectedNeuron.layerRole]} ·{' '}
                <span className="capitalize">{selectedNeuron.morphology}</span>
              </div>
            </div>
            <button
              type="button"
              className="close-btn"
              onClick={onClearSelection}
              aria-label="Close inspector"
            >
              ✕
            </button>
          </div>

          <div className="inspector-stats">
            <div className="stat-item">
              <span className="stat-k">Incoming</span>
              <span className="stat-v cyan">{selectedNeuron.incomingIds.length} axons</span>
            </div>
            <div className="stat-item">
              <span className="stat-k">Outgoing</span>
              <span className="stat-v violet">{selectedNeuron.outgoingIds.length} axons</span>
            </div>
            <div className="stat-item">
              <span className="stat-k">Firing Rate</span>
              <span className="stat-v">{selectedNeuron.firingRate} Hz</span>
            </div>
            <div className="stat-item">
              <span className="stat-k">Dendrite Tips</span>
              <span className="stat-v">{selectedNeuron.dendriteTerminals.length}</span>
            </div>
          </div>

          <div className="inspector-actions">
            <button
              type="button"
              className={`action-btn ${isolateMode ? 'active' : ''}`}
              onClick={onToggleIsolate}
            >
              {isolateMode ? 'Exit Isolation' : 'Isolate Neuron'}
            </button>
          </div>
        </aside>
      )}
    </div>
  );
};
