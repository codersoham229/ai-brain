import React, { useState } from 'react';
import { motion } from 'framer-motion';

interface GuideSection {
  id: string;
  badge: string;
  title: string;
  summary: string;
  whatToClick: string[];
  whatToExpect: string;
  jumpLabel?: string;
  jumpTarget?: 'universe' | 'established' | 'unknown' | 'learning';
}

const GUIDE_SECTIONS: GuideSection[] = [
  {
    id: 'welcome',
    badge: '1 of 6 · The Big Picture',
    title: 'Welcome to the Neural Cosmos',
    summary:
      'Think of an AI like a vast universe of glowing pathways. When you ask it a question, your words travel through layers of tiny calculators (neurons) to find the best answer. This website lets you watch that journey happen in 3D.',
    whatToClick: [
      'Click and drag anywhere in space to rotate the 3D universe.',
      'Scroll your mouse wheel (or pinch) to zoom in and out.',
      'Right-click and drag to slide the camera sideways.',
      'Use "Follow Path" (top right) to make the camera glide along automatically, or "Overview" to see everything at once.',
    ],
    whatToExpect:
      'You will see glowing emerald and gold pathways floating in deep space. Nothing breaks if you click around—feel free to explore!',
    jumpLabel: 'Go to Neural Universe',
    jumpTarget: 'universe',
  },
  {
    id: 'established',
    badge: '2 of 6 · Scenario 01',
    title: 'The Established Timeline (Familiar Questions)',
    summary:
      'Imagine asking a question the AI has seen many times before—like "Explain how photosynthesis works." Because it already knows this topic well, it follows a single, bright, confident path from start to finish.',
    whatToClick: [
      'Click "Established Timeline" in the top bar (or the left card on the home screen).',
      'Type your own question in the top box—or click one of the example buttons below it.',
      'Click "Explore Timeline" to start the 6-step journey.',
      'Use "Pause", "Replay", or the "1× / 2×" speed menu to control the pace, or click steps 1–6 directly.',
    ],
    whatToExpect:
      'Watch your sentence break into word pieces (tokens), travel through glowing neuron layers, and light up a golden-emerald pathway as the final answer types out at the bottom left.',
    jumpLabel: 'Try Established Timeline',
    jumpTarget: 'established',
  },
  {
    id: 'unknown',
    badge: '3 of 6 · Scenario 02',
    title: 'The Unknown Timeline (Creative & Unfamiliar)',
    summary:
      'What happens if you ask something the AI has never seen before—like designing a fictional plant ecosystem that talks with underground electricity? It has no memorized answer, so it splits into multiple branching possibilities and blends old patterns together.',
    whatToClick: [
      'Click "Unknown Timeline" in the top bar.',
      'Wait for Step 3 & Step 4—you will see 3 purple/emerald branches appear in 3D space.',
      'Click any of the branch buttons in the bottom-left card to switch between possibilities and compare their confidence %.',
    ],
    whatToExpect:
      'The space turns darker with purple energy. You will see an Uncertainty Indicator reminding you that new combinations can make mistakes. Importantly, the AI does NOT rewrite its brain just from your question—it only combines what it already knows.',
    jumpLabel: 'Try Unknown Timeline',
    jumpTarget: 'unknown',
  },
  {
    id: 'neurons',
    badge: '4 of 6 · Inspecting Neurons',
    title: 'Clicking Any Glowing Neuron',
    summary:
      'Every glowing sphere in 3D is a tiny decision-maker. Each neuron takes incoming numbers, multiplies them by connection strengths, adds a small adjustment, and decides how brightly to glow.',
    whatToClick: [
      'Click directly on any glowing neuron sphere in the 3D scene.',
      'Click empty black space (or the ✕ button) to close the inspector.',
    ],
    whatToExpect:
      'The camera zooms in smoothly, unrelated wires dim, and a small card appears in the bottom-right showing how strongly that neuron fired and how many signals fed into it.',
  },
  {
    id: 'learning',
    badge: '5 of 6 · Learning Laboratory',
    title: 'Actually Teaching a Small AI (3 Tabs)',
    summary:
      'Earlier, the AI was only answering questions—not learning. In the Learning Laboratory, you control a real, small trainable neural network and watch it learn from mistakes.',
    whatToClick: [
      'Click "Learning Laboratory" in the top bar.',
      'TRAIN tab: Pick a dataset (like Handwritten Digits), click "▶ Train", and watch the Error (Loss) line go down while Accuracy goes up!',
      'NEW EXAMPLES tab: Pick an example, tell the AI the correct answer, and click "Run Feedback & Backpropagation" to see its weights update in real time.',
      'TEST UNSEEN tab: Pick an unseen digit—or click "Draw 5×5 Digit" to draw your own number—and test if the AI recognizes it!',
    ],
    whatToExpect:
      'During training, emerald signals move forward to make a guess, and golden pulses travel backward to fix mistakes. You are watching real math update the network.',
    jumpLabel: 'Open Learning Laboratory',
    jumpTarget: 'learning',
  },
  {
    id: 'math',
    badge: '6 of 6 · Optional Deep Dive',
    title: 'Mathematics Explorer (Optional)',
    summary:
      'By default, we keep all explanations in plain English so nobody gets lost in jargon. Whenever you feel curious about the actual equations powering the AI, you can reveal them.',
    whatToClick: [
      'Click "Mathematics Explorer" in the top bar to turn equations on everywhere.',
      'Or click "▸ Explore the Mathematics" at the bottom of any stage or neuron card.',
    ],
    whatToExpect:
      'You will see the real formulas (like weighted sums, ReLU, Attention, and weight updates) alongside live numbers from the network.',
  },
];

interface TimelineGuideModalProps {
  onClose: () => void;
  onJumpTo: (target: 'universe' | 'established' | 'unknown' | 'learning') => void;
}

export const TimelineGuideModal: React.FC<TimelineGuideModalProps> = ({
  onClose,
  onJumpTo,
}) => {
  const [pageIdx, setPageIdx] = useState(0);
  const current = GUIDE_SECTIONS[pageIdx];

  return (
    <div className="guide-backdrop" onClick={onClose}>
      <motion.div
        initial={{ opacity: 0, scale: 0.96, y: 10 }}
        animate={{ opacity: 1, scale: 1, y: 0 }}
        exit={{ opacity: 0, scale: 0.96, y: 10 }}
        className="guide-modal"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="guide-head">
          <div className="loki-header-left">
            <img
              src="/assets/loki-guide.jpg"
              alt="Loki Timeline Guide"
              className="loki-portrait"
            />
            <div>
              <div className="guide-eyebrow">LOKI’S TIMELINE GUIDE</div>
              <h2 className="guide-title">{current.title}</h2>
            </div>
          </div>
          <button type="button" className="close-btn" onClick={onClose} aria-label="Close guide">
            ✕
          </button>
        </div>

        <div className="guide-dots">
          {GUIDE_SECTIONS.map((sec, idx) => (
            <button
              key={sec.id}
              type="button"
              className={`guide-dot-btn ${idx === pageIdx ? 'active' : ''}`}
              onClick={() => setPageIdx(idx)}
            >
              {idx + 1}
            </button>
          ))}
          <span className="guide-badge-label">{current.badge}</span>
        </div>

        <div className="guide-body">
          <p className="guide-summary">{current.summary}</p>

          <div className="guide-box">
            <div className="guide-box-title">What to Click</div>
            <ul className="guide-list">
              {current.whatToClick.map((item, i) => (
                <li key={i}>{item}</li>
              ))}
            </ul>
          </div>

          <div className="guide-box expect">
            <div className="guide-box-title gold">What to Expect</div>
            <p className="guide-expect-text">{current.whatToExpect}</p>
          </div>
        </div>

        <div className="guide-footer">
          <button
            type="button"
            className="mini-btn"
            disabled={pageIdx === 0}
            onClick={() => setPageIdx((p) => Math.max(0, p - 1))}
          >
            ← Back
          </button>

          <div className="guide-footer-right">
            {current.jumpTarget && (
              <button
                type="button"
                className="guide-jump-btn"
                onClick={() => {
                  onJumpTo(current.jumpTarget!);
                  onClose();
                }}
              >
                {current.jumpLabel} →
              </button>
            )}
            {pageIdx < GUIDE_SECTIONS.length - 1 ? (
              <button
                type="button"
                className="prompt-submit"
                onClick={() => setPageIdx((p) => Math.min(GUIDE_SECTIONS.length - 1, p + 1))}
              >
                Next →
              </button>
            ) : (
              <button type="button" className="prompt-submit" onClick={onClose}>
                Start Exploring
              </button>
            )}
          </div>
        </div>
      </motion.div>
    </div>
  );
};
