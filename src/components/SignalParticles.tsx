import React, { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { useFrame } from '@react-three/fiber';
import { NeuralNetworkData } from '../types/neural';

interface SignalParticlesProps {
  network: NeuralNetworkData;
  selectedId: number | null;
  hoveredId: number | null;
  isolateMode: boolean;
}

const SAMPLES_PER_SYNAPSE = 28;
const PARTICLES_PER_SYNAPSE = 2;

export const SignalParticles: React.FC<SignalParticlesProps> = ({
  network,
  selectedId,
  hoveredId,
  isolateMode,
}) => {
  const pointsRef = useRef<THREE.Points>(null);
  const focusId = selectedId !== null ? selectedId : hoveredId;

  // Pre-sample every synapse curve for ultra-fast O(1) lookup per particle
  const { sampledPaths, particleMeta, totalParticles } = useMemo(() => {
    const synCount = network.synapses.length;
    const sampled = new Float32Array(synCount * SAMPLES_PER_SYNAPSE * 3);

    for (let s = 0; s < synCount; s++) {
      const syn = network.synapses[s];
      const curve = new THREE.CatmullRomCurve3(syn.fullPathPoints, false, 'centripetal', 0.5);
      for (let k = 0; k < SAMPLES_PER_SYNAPSE; k++) {
        const pt = curve.getPointAt(k / (SAMPLES_PER_SYNAPSE - 1));
        const base = (s * SAMPLES_PER_SYNAPSE + k) * 3;
        sampled[base] = pt.x;
        sampled[base + 1] = pt.y;
        sampled[base + 2] = pt.z;
      }
    }

    const total = synCount * PARTICLES_PER_SYNAPSE;
    const meta = new Array<{
      synIndex: number;
      sourceId: number;
      targetId: number;
      offset: number;
      speed: number;
    }>(total);

    for (let s = 0; s < synCount; s++) {
      const syn = network.synapses[s];
      for (let p = 0; p < PARTICLES_PER_SYNAPSE; p++) {
        meta[s * PARTICLES_PER_SYNAPSE + p] = {
          synIndex: s,
          sourceId: syn.sourceId,
          targetId: syn.targetId,
          offset: (syn.phase + p / PARTICLES_PER_SYNAPSE) % 1.0,
          speed: syn.speed,
        };
      }
    }

    return { sampledPaths: sampled, particleMeta: meta, totalParticles: total };
  }, [network]);

  const { geometry, material } = useMemo(() => {
    const geo = new THREE.BufferGeometry();
    const positions = new Float32Array(totalParticles * 3);
    const colors = new Float32Array(totalParticles * 3);
    const sizes = new Float32Array(totalParticles);

    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));
    geo.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));

    const mat = new THREE.ShaderMaterial({
      uniforms: {
        uPixelRatio: { value: Math.min(window.devicePixelRatio, 2) },
      },
      vertexShader: /* glsl */ `
        attribute vec3 aColor;
        attribute float aSize;
        uniform float uPixelRatio;
        varying vec3 vColor;

        void main() {
          vColor = aColor;
          vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
          gl_PointSize = aSize * uPixelRatio * (180.0 / max(-mvPosition.z, 1.0));
          gl_Position = projectionMatrix * mvPosition;
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec3 vColor;

        void main() {
          float d = length(gl_PointCoord - vec2(0.5));
          if (d > 0.5) discard;
          float glow = pow(1.0 - d * 2.0, 2.2);
          gl_FragColor = vec4(vColor * (1.2 + glow * 0.8), glow);
        }
      `,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    return { geometry: geo, material: mat };
  }, [totalParticles]);

  const clockRef = useRef(0);

  useFrame((_, delta) => {
    clockRef.current += Math.min(delta, 0.05);
    const tNow = clockRef.current;

    const posAttr = geometry.getAttribute('position') as THREE.BufferAttribute;
    const colAttr = geometry.getAttribute('aColor') as THREE.BufferAttribute;
    const sizeAttr = geometry.getAttribute('aSize') as THREE.BufferAttribute;

    const posArr = posAttr.array as Float32Array;
    const colArr = colAttr.array as Float32Array;
    const sizeArr = sizeAttr.array as Float32Array;

    const hasFocus = focusId !== null;
    const isIso = isolateMode && selectedId !== null;

    for (let i = 0; i < totalParticles; i++) {
      const m = particleMeta[i];
      const u = (m.offset + tNow * m.speed) % 1.0;

      // Interpolate along pre-sampled curve
      const fIdx = u * (SAMPLES_PER_SYNAPSE - 1);
      const idx0 = Math.floor(fIdx);
      const idx1 = Math.min(SAMPLES_PER_SYNAPSE - 1, idx0 + 1);
      const frac = fIdx - idx0;

      const base0 = (m.synIndex * SAMPLES_PER_SYNAPSE + idx0) * 3;
      const base1 = (m.synIndex * SAMPLES_PER_SYNAPSE + idx1) * 3;

      const pIdx = i * 3;
      posArr[pIdx] = sampledPaths[base0] + (sampledPaths[base1] - sampledPaths[base0]) * frac;
      posArr[pIdx + 1] =
        sampledPaths[base0 + 1] + (sampledPaths[base1 + 1] - sampledPaths[base0 + 1]) * frac;
      posArr[pIdx + 2] =
        sampledPaths[base0 + 2] + (sampledPaths[base1 + 2] - sampledPaths[base0 + 2]) * frac;

      if (!hasFocus) {
        // Cyan-electric to violet-white gradient along axon
        colArr[pIdx] = 0.35 + u * 0.45;
        colArr[pIdx + 1] = 0.85 - u * 0.25;
        colArr[pIdx + 2] = 1.0;
        sizeArr[i] = 1.45;
      } else if (m.sourceId === focusId) {
        // Outgoing action potential (bright electric magenta-violet)
        colArr[pIdx] = 0.95;
        colArr[pIdx + 1] = 0.45;
        colArr[pIdx + 2] = 1.0;
        sizeArr[i] = 2.25;
      } else if (m.targetId === focusId) {
        // Incoming action potential (bright electric cyan)
        colArr[pIdx] = 0.15;
        colArr[pIdx + 1] = 0.96;
        colArr[pIdx + 2] = 1.0;
        sizeArr[i] = 2.25;
      } else {
        const dim = isIso ? 0.04 : 0.22;
        colArr[pIdx] = 0.3 * dim;
        colArr[pIdx + 1] = 0.6 * dim;
        colArr[pIdx + 2] = 0.9 * dim;
        sizeArr[i] = isIso ? 0.4 : 0.95;
      }
    }

    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;
    sizeAttr.needsUpdate = true;
  });

  useEffect(() => {
    return () => {
      geometry.dispose();
      material.dispose();
    };
  }, [geometry, material]);

  return <points ref={pointsRef} geometry={geometry} material={material} frustumCulled={false} />;
};
