import * as THREE from 'three';

const STATE_TEX_LOOKUP = /* glsl */ `
  uniform sampler2D uNeuronStateTex;
  uniform float uTexWidth;
  uniform float uFocusId;
  uniform float uIsolate;

  // Returns vec4(relation, intensity, phase, hue)
  // relation: 0.0 = normal, 0.33 = focused, 0.66 = incoming, 1.0 = outgoing
  vec4 getNeuronState(float idx) {
    if (idx < 0.0) return vec4(0.0, 1.0, 0.0, 0.65);
    float u = (idx + 0.5) / uTexWidth;
    return texture2D(uNeuronStateTex, vec2(u, 0.5));
  }
`;

export function createSomaMaterial(stateTex: THREE.DataTexture, texWidth: number): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uNeuronStateTex: { value: stateTex },
      uTexWidth: { value: texWidth },
      uFocusId: { value: -1 },
      uIsolate: { value: 0 },
    },
    vertexShader: /* glsl */ `
      attribute float aNeuronId;
      attribute float aSeed;
      attribute float aPhase;
      attribute float aIntensity;
      attribute float aHue;

      varying vec3 vNormal;
      varying vec3 vViewDir;
      varying float vNeuronId;
      varying float vPhase;
      varying float vIntensity;
      varying float vHue;
      varying float vDisp;

      void main() {
        vNeuronId = aNeuronId;
        vPhase = aPhase;
        vIntensity = aIntensity;
        vHue = aHue;

        // Organic 3D irregularity per neuron using trigonometric displacement
        vec3 p = position;
        float n1 = sin(p.x * 3.1 + aSeed) * cos(p.y * 2.7 + aSeed * 1.3) * sin(p.z * 3.4 + aSeed * 0.7);
        float n2 = sin(p.y * 5.2 - aSeed * 1.9) * cos(p.z * 4.8 + aSeed * 2.1);
        float pulse = 1.0 + 0.045 * sin(uTime * 1.6 + aPhase);
        float disp = (n1 * 0.14 + n2 * 0.05) * pulse;
        vDisp = disp;

        vec3 displaced = position * (1.0 + disp) * pulse;

        vec4 worldPos = modelMatrix * instanceMatrix * vec4(displaced, 1.0);
        vec4 mvPosition = viewMatrix * worldPos;
        gl_Position = projectionMatrix * mvPosition;

        mat3 instNormalMat = mat3(modelMatrix) * mat3(instanceMatrix);
        vNormal = normalize(normalMatrix * mat3(instanceMatrix) * normal);
        vViewDir = normalize(-mvPosition.xyz);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      ${STATE_TEX_LOOKUP}

      varying vec3 vNormal;
      varying vec3 vViewDir;
      varying float vNeuronId;
      varying float vPhase;
      varying float vIntensity;
      varying float vHue;
      varying float vDisp;

      vec3 paletteColor(float hue) {
        vec3 cyan = vec3(0.08, 0.78, 0.98);
        vec3 indigo = vec3(0.36, 0.24, 0.96);
        vec3 violet = vec3(0.66, 0.22, 0.98);
        if (hue < 0.6) {
          return mix(cyan, indigo, smoothstep(0.5, 0.6, hue));
        }
        return mix(indigo, violet, smoothstep(0.6, 0.8, hue));
      }

      void main() {
        vec4 state = getNeuronState(vNeuronId);
        float relation = state.r; // 0 = normal, ~0.33 = focused, ~0.66 = incoming, 1.0 = outgoing

        vec3 N = normalize(vNormal);
        vec3 V = normalize(vViewDir);
        float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.2);
        float core = pow(max(dot(N, V), 0.0), 1.4);

        // Occasional organic synaptic flash
        float flash = pow(max(0.0, sin(uTime * 1.15 + vPhase * 2.7)), 18.0);
        float breathe = 0.82 + 0.18 * sin(uTime * 1.6 + vPhase);

        vec3 baseCol = paletteColor(vHue);
        vec3 rimCol = mix(vec3(0.25, 0.88, 1.0), vec3(0.76, 0.42, 1.0), vHue);

        vec3 color = baseCol * (0.35 + core * 0.55) + rimCol * fresnel * 1.25;
        color *= vIntensity * breathe;
        color += vec3(0.55, 0.85, 1.0) * flash * 0.85;
        color += baseCol * vDisp * 0.6;

        float alpha = 0.74 + fresnel * 0.24;

        if (uFocusId >= 0.0) {
          if (relation > 0.2 && relation < 0.48) {
            // Focused neuron
            color = mix(color, vec3(0.65, 0.92, 1.0), 0.32) * 1.45;
            alpha = 0.92;
          } else if (relation >= 0.48 && relation < 0.82) {
            // Incoming presynaptic neuron
            color = mix(color, vec3(0.05, 0.88, 1.0), 0.55) * 1.25;
            alpha = 0.88;
          } else if (relation >= 0.82) {
            // Outgoing postsynaptic neuron
            color = mix(color, vec3(0.82, 0.35, 1.0), 0.55) * 1.25;
            alpha = 0.88;
          } else {
            // Unrelated neuron
            float dimFactor = uIsolate > 0.5 ? 0.08 : 0.28;
            color *= dimFactor;
            alpha *= (uIsolate > 0.5 ? 0.10 : 0.42);
          }
        }

        gl_FragColor = vec4(color, alpha);
      }
    `,
    transparent: true,
    depthWrite: true,
  });
}

export function createNucleusMaterial(stateTex: THREE.DataTexture, texWidth: number): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uNeuronStateTex: { value: stateTex },
      uTexWidth: { value: texWidth },
      uFocusId: { value: -1 },
      uIsolate: { value: 0 },
    },
    vertexShader: /* glsl */ `
      attribute float aNeuronId;
      attribute float aPhase;
      attribute float aIntensity;

      varying vec3 vNormal;
      varying vec3 vViewDir;
      varying float vNeuronId;
      varying float vPhase;
      varying float vIntensity;

      void main() {
        vNeuronId = aNeuronId;
        vPhase = aPhase;
        vIntensity = aIntensity;

        float pulse = 1.0 + 0.09 * sin(uTime * 1.9 + aPhase + 0.6);
        vec4 mvPosition = viewMatrix * modelMatrix * instanceMatrix * vec4(position * pulse, 1.0);
        gl_Position = projectionMatrix * mvPosition;
        vNormal = normalize(normalMatrix * mat3(instanceMatrix) * normal);
        vViewDir = normalize(-mvPosition.xyz);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      ${STATE_TEX_LOOKUP}

      varying vec3 vNormal;
      varying vec3 vViewDir;
      varying float vNeuronId;
      varying float vPhase;
      varying float vIntensity;

      void main() {
        vec4 state = getNeuronState(vNeuronId);
        float relation = state.r;

        float facing = max(dot(normalize(vNormal), normalize(vViewDir)), 0.0);
        float glow = pow(facing, 1.2);
        float flash = pow(max(0.0, sin(uTime * 1.15 + vPhase * 2.7)), 18.0);

        vec3 innerCol = mix(vec3(0.55, 0.45, 1.0), vec3(0.85, 0.96, 1.0), glow);
        vec3 color = innerCol * (0.95 + glow * 0.85) * vIntensity + vec3(0.9, 0.95, 1.0) * flash;

        float alpha = 0.85;
        if (uFocusId >= 0.0 && relation < 0.2) {
          color *= (uIsolate > 0.5 ? 0.05 : 0.25);
          alpha *= (uIsolate > 0.5 ? 0.08 : 0.35);
        }

        gl_FragColor = vec4(color, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
}

export function createMembraneMaterial(stateTex: THREE.DataTexture, texWidth: number): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uNeuronStateTex: { value: stateTex },
      uTexWidth: { value: texWidth },
      uFocusId: { value: -1 },
      uIsolate: { value: 0 },
    },
    vertexShader: /* glsl */ `
      attribute float aNeuronId;
      attribute float aSeed;
      attribute float aPhase;
      attribute float aIntensity;

      varying vec3 vNormal;
      varying vec3 vViewDir;
      varying float vNeuronId;
      varying float vPhase;
      varying float vIntensity;

      void main() {
        vNeuronId = aNeuronId;
        vPhase = aPhase;
        vIntensity = aIntensity;

        vec3 p = position;
        float n1 = sin(p.x * 3.1 + aSeed) * cos(p.y * 2.7 + aSeed * 1.3) * sin(p.z * 3.4 + aSeed * 0.7);
        float pulse = 1.0 + 0.055 * sin(uTime * 1.6 + aPhase);
        vec3 displaced = position * (1.0 + n1 * 0.13) * pulse;

        vec4 mvPosition = viewMatrix * modelMatrix * instanceMatrix * vec4(displaced, 1.0);
        gl_Position = projectionMatrix * mvPosition;
        vNormal = normalize(normalMatrix * mat3(instanceMatrix) * normal);
        vViewDir = normalize(-mvPosition.xyz);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      ${STATE_TEX_LOOKUP}

      varying vec3 vNormal;
      varying vec3 vViewDir;
      varying float vNeuronId;
      varying float vPhase;
      varying float vIntensity;

      void main() {
        vec4 state = getNeuronState(vNeuronId);
        float relation = state.r;

        float rim = pow(1.0 - abs(dot(normalize(vNormal), normalize(vViewDir))), 2.8);
        vec3 col = mix(vec3(0.42, 0.25, 0.98), vec3(0.15, 0.85, 1.0), rim);
        float alpha = rim * 0.42 * vIntensity;

        if (uFocusId >= 0.0) {
          if (relation > 0.2) {
            alpha *= 1.6;
            col = mix(col, vec3(0.4, 0.95, 1.0), 0.35);
          } else {
            alpha *= (uIsolate > 0.5 ? 0.03 : 0.2);
          }
        }

        gl_FragColor = vec4(col, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.FrontSide,
  });
}

export function createDendriteMaterial(stateTex: THREE.DataTexture, texWidth: number): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uNeuronStateTex: { value: stateTex },
      uTexWidth: { value: texWidth },
      uFocusId: { value: -1 },
      uIsolate: { value: 0 },
    },
    vertexShader: /* glsl */ `
      attribute float aSourceIndex;
      attribute float aProgress;
      attribute float aDepth;
      attribute float aSeed;

      varying float vSourceIndex;
      varying float vProgress;
      varying float vDepth;
      varying float vSeed;
      varying vec3 vNormal;
      varying vec3 vViewDir;

      void main() {
        vSourceIndex = aSourceIndex;
        vProgress = aProgress;
        vDepth = aDepth;
        vSeed = aSeed;

        // Subtle organic ambient sway on fine branches
        float swayAmt = aProgress * 0.08;
        vec3 offset = vec3(
          sin(uTime * 0.7 + aSeed) * swayAmt,
          cos(uTime * 0.6 + aSeed * 1.3) * swayAmt,
          sin(uTime * 0.5 + aSeed * 0.8) * swayAmt
        );

        vec4 mvPosition = modelViewMatrix * vec4(position + offset, 1.0);
        gl_Position = projectionMatrix * mvPosition;
        vNormal = normalize(normalMatrix * normal);
        vViewDir = normalize(-mvPosition.xyz);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      ${STATE_TEX_LOOKUP}

      varying float vSourceIndex;
      varying float vProgress;
      varying float vDepth;
      varying float vSeed;
      varying vec3 vNormal;
      varying vec3 vViewDir;

      void main() {
        vec4 state = getNeuronState(vSourceIndex);
        float relation = state.r;
        float intensity = state.g;
        float phase = state.b;

        float rim = pow(1.0 - abs(dot(normalize(vNormal), normalize(vViewDir))), 1.5);

        // Dendritic energy wave flowing inward (from tip 1.0 -> soma 0.0)
        float flow = sin((vProgress * 5.0 + uTime * 1.4) + phase * 6.2831);
        float energyPulse = smoothstep(0.45, 1.0, flow) * 0.55;

        vec3 baseCol = mix(vec3(0.48, 0.24, 0.96), vec3(0.14, 0.76, 0.98), vProgress * 0.75 + rim * 0.25);
        vec3 color = baseCol * (0.45 + rim * 0.55 + energyPulse) * (0.65 + intensity * 0.4);

        // Slightly softer alpha on tertiary twigs
        float alpha = (0.72 - vDepth * 0.12) + energyPulse * 0.2;

        if (uFocusId >= 0.0) {
          if (relation > 0.2 && relation < 0.48) {
            // Focused neuron's own dendritic arbor
            color = mix(color, vec3(0.35, 0.92, 1.0), 0.35) * 1.35;
            alpha = 0.92;
          } else if (relation >= 0.48) {
            // Connected neuron's dendrites
            color *= 1.05;
            alpha = 0.75;
          } else {
            float dim = uIsolate > 0.5 ? 0.05 : 0.22;
            color *= dim;
            alpha *= (uIsolate > 0.5 ? 0.06 : 0.32);
          }
        }

        gl_FragColor = vec4(color, alpha);
      }
    `,
    transparent: true,
    depthWrite: true,
  });
}

export function createAxonMaterial(stateTex: THREE.DataTexture, texWidth: number): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uNeuronStateTex: { value: stateTex },
      uTexWidth: { value: texWidth },
      uFocusId: { value: -1 },
      uIsolate: { value: 0 },
    },
    vertexShader: /* glsl */ `
      attribute float aSourceIndex;
      attribute float aTargetIndex;
      attribute float aProgress;
      attribute float aDepth;
      attribute float aSeed;

      varying float vSourceIndex;
      varying float vTargetIndex;
      varying float vProgress;
      varying float vDepth;
      varying float vSeed;
      varying vec3 vNormal;
      varying vec3 vViewDir;

      void main() {
        vSourceIndex = aSourceIndex;
        vTargetIndex = aTargetIndex;
        vProgress = aProgress;
        vDepth = aDepth;
        vSeed = aSeed;

        vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mvPosition;
        vNormal = normalize(normalMatrix * normal);
        vViewDir = normalize(-mvPosition.xyz);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      ${STATE_TEX_LOOKUP}

      varying float vSourceIndex;
      varying float vTargetIndex;
      varying float vProgress;
      varying float vDepth;
      varying float vSeed;
      varying vec3 vNormal;
      varying vec3 vViewDir;

      void main() {
        float rim = pow(1.0 - abs(dot(normalize(vNormal), normalize(vViewDir))), 1.4);

        // Action potential wave traveling along axon (0.0 -> 1.0)
        float wavePos = fract(uTime * 0.28 + vSeed * 0.37);
        float distToWave = abs(vProgress - wavePos);
        float pulse = exp(-distToWave * distToWave * 55.0);

        vec3 baseCol = mix(vec3(0.42, 0.22, 0.92), vec3(0.12, 0.82, 1.0), vProgress);
        vec3 color = baseCol * (0.38 + rim * 0.45) + vec3(0.55, 0.95, 1.0) * pulse * 1.1;
        float alpha = (0.42 + pulse * 0.48) * (vDepth > 0.5 ? 0.7 : 1.0);

        if (uFocusId >= 0.0) {
          bool isOutgoing = abs(vSourceIndex - uFocusId) < 0.25;
          bool isIncoming = vTargetIndex >= 0.0 && abs(vTargetIndex - uFocusId) < 0.25;

          if (isOutgoing) {
            color = mix(vec3(0.76, 0.28, 1.0), vec3(1.0, 0.58, 0.95), pulse);
            color *= (1.15 + pulse * 0.9);
            alpha = 0.88;
          } else if (isIncoming) {
            color = mix(vec3(0.05, 0.78, 1.0), vec3(0.68, 0.98, 1.0), pulse);
            color *= (1.15 + pulse * 0.9);
            alpha = 0.88;
          } else {
            color *= (uIsolate > 0.5 ? 0.03 : 0.16);
            alpha *= (uIsolate > 0.5 ? 0.04 : 0.22);
          }
        }

        gl_FragColor = vec4(color, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
}
