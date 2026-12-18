import React, { useEffect, useMemo } from 'react';
import * as THREE from 'three';
import { useFrame } from '@react-three/fiber';
import { createRng, randomRange } from '../utils/math';

interface CosmicEnvironmentProps {
  isUnknownMode?: boolean;
}

export const CosmicEnvironment: React.FC<CosmicEnvironmentProps> = ({ isUnknownMode = false }) => {
  const { dustGeo, dustMat, domeMat, starGeo, starMat } = useMemo(() => {
    const rng = createRng(9911);

    // Floating golden & emerald energy particles
    const count = 2400;
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const sizes = new Float32Array(count);
    const phases = new Float32Array(count);

    const palette = [
      new THREE.Color('#10b981'),
      new THREE.Color('#34d399'),
      new THREE.Color('#fbbf24'),
      new THREE.Color('#f59e0b'),
      new THREE.Color('#a855f7'),
    ];

    for (let i = 0; i < count; i++) {
      const i3 = i * 3;
      positions[i3] = randomRange(rng, -165, 165);
      positions[i3 + 1] = randomRange(rng, -95, 95);
      positions[i3 + 2] = randomRange(rng, -115, 115);

      const c = palette[Math.floor(rng() * palette.length)];
      colors[i3] = c.r;
      colors[i3 + 1] = c.g;
      colors[i3 + 2] = c.b;

      sizes[i] = randomRange(rng, 0.5, 2.3);
      phases[i] = rng() * Math.PI * 2;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));
    geo.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));
    geo.setAttribute('aPhase', new THREE.BufferAttribute(phases, 1));

    const mat = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uPixelRatio: { value: Math.min(window.devicePixelRatio, 2) },
      },
      vertexShader: /* glsl */ `
        attribute vec3 aColor;
        attribute float aSize;
        attribute float aPhase;
        uniform float uTime;
        uniform float uPixelRatio;

        varying vec3 vColor;
        varying float vAlpha;

        void main() {
          vColor = aColor;
          vec3 pos = position;
          pos.y += sin(uTime * 0.18 + aPhase) * 1.4;
          pos.x += cos(uTime * 0.13 + aPhase * 1.2) * 1.1;

          vAlpha = 0.25 + 0.4 * sin(uTime * 0.55 + aPhase);

          vec4 mvPosition = modelViewMatrix * vec4(pos, 1.0);
          gl_PointSize = aSize * uPixelRatio * (145.0 / max(-mvPosition.z, 1.0));
          gl_Position = projectionMatrix * mvPosition;
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec3 vColor;
        varying float vAlpha;

        void main() {
          float d = length(gl_PointCoord - vec2(0.5));
          if (d > 0.5) discard;
          float soft = pow(1.0 - d * 2.0, 2.3);
          gl_FragColor = vec4(vColor, soft * vAlpha);
        }
      `,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    const starCount = 1200;
    const starPos = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      const i3 = i * 3;
      const r = randomRange(rng, 180, 300);
      const theta = rng() * Math.PI * 2;
      const phi = Math.acos(2 * rng() - 1);
      starPos[i3] = r * Math.sin(phi) * Math.cos(theta);
      starPos[i3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      starPos[i3 + 2] = r * Math.cos(phi);
    }
    const sGeo = new THREE.BufferGeometry();
    sGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
    const sMat = new THREE.PointsMaterial({
      color: '#a7f3d0',
      size: 0.65,
      transparent: true,
      opacity: 0.45,
      depthWrite: false,
    });

    const skyMat = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uUnknown: { value: 0 },
      },
      vertexShader: /* glsl */ `
        varying vec3 vWorldDir;
        void main() {
          vWorldDir = normalize(position);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec3 vWorldDir;
        uniform float uTime;
        uniform float uUnknown;

        void main() {
          vec3 d = normalize(vWorldDir);
          float band = exp(-abs(d.y * 2.3 + sin(d.x * 2.0) * 0.25));
          float nebula = 0.5 + 0.5 * sin(d.x * 2.8 + d.z * 2.2 + uTime * 0.03);

          vec3 deepVoid = mix(vec3(0.008, 0.022, 0.016), vec3(0.006, 0.008, 0.018), uUnknown);
          vec3 emeraldGlow = vec3(0.018, 0.095, 0.068);
          vec3 goldHint = vec3(0.085, 0.06, 0.015);
          vec3 purpleMist = vec3(0.09, 0.028, 0.14);

          vec3 col = deepVoid;
          col += mix(emeraldGlow, purpleMist, uUnknown * 0.65) * band * 0.55;
          col += goldHint * band * nebula * (1.0 - uUnknown * 0.4) * 0.38;

          gl_FragColor = vec4(col, 1.0);
        }
      `,
      side: THREE.BackSide,
      depthWrite: false,
    });

    return { dustGeo: geo, dustMat: mat, domeMat: skyMat, starGeo: sGeo, starMat: sMat };
  }, []);

  useEffect(() => {
    domeMat.uniforms.uUnknown.value = isUnknownMode ? 1.0 : 0.0;
  }, [isUnknownMode, domeMat]);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    dustMat.uniforms.uTime.value += dt;
    domeMat.uniforms.uTime.value += dt;
  });

  useEffect(() => {
    return () => {
      dustGeo.dispose();
      dustMat.dispose();
      domeMat.dispose();
      starGeo.dispose();
      starMat.dispose();
    };
  }, [dustGeo, dustMat, domeMat, starGeo, starMat]);

  const bgColor = isUnknownMode ? '#03040a' : '#020806';
  const fogColor = isUnknownMode ? '#060512' : '#030f0b';
  void bgColor;
  void domeMat;

  return (
    <>
      <fogExp2 attach="fog" args={[fogColor, 0.0038]} />

      <points geometry={starGeo} material={starMat} frustumCulled={false} />
      <points geometry={dustGeo} material={dustMat} frustumCulled={false} />
    </>
  );
};
