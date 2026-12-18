import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { Bloom, EffectComposer } from '@react-three/postprocessing';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import { NeuralNetworkData } from '../types/neural';
import { CosmicEnvironment } from './CosmicEnvironment';
import { NeuralUniverse } from './NeuralUniverse';
import { SignalParticles } from './SignalParticles';

interface CameraRigProps {
  network: NeuralNetworkData;
  selectedId: number | null;
  autoRotate: boolean;
  resetSignal: number;
}

const DEFAULT_CAM_POS = new THREE.Vector3(0, 18, 115);
const DEFAULT_TARGET = new THREE.Vector3(0, 0, 0);

const CameraRig: React.FC<CameraRigProps> = ({
  network,
  selectedId,
  autoRotate,
  resetSignal,
}) => {
  const controlsRef = useRef<OrbitControlsImpl>(null);
  const { camera } = useThree();

  const desiredTarget = useRef(new THREE.Vector3(0, 0, 0));
  const desiredCamPos = useRef<THREE.Vector3 | null>(null);
  const isTransitioning = useRef(false);

  // Trigger smooth camera glide when a neuron is selected
  useEffect(() => {
    if (selectedId !== null && network.neurons[selectedId]) {
      const targetPos = network.neurons[selectedId].position;
      desiredTarget.current.copy(targetPos);

      // Position camera at a comfortable inspection distance from the neuron
      const offsetDir = camera.position.clone().sub(targetPos).normalize();
      if (offsetDir.lengthSq() < 0.001) offsetDir.set(0, 0.25, 1).normalize();
      desiredCamPos.current = targetPos.clone().addScaledVector(offsetDir, 22);
      isTransitioning.current = true;
    }
  }, [selectedId, network, camera]);

  // Trigger smooth reset to full cosmic view
  useEffect(() => {
    if (resetSignal > 0) {
      desiredTarget.current.copy(DEFAULT_TARGET);
      desiredCamPos.current = DEFAULT_CAM_POS.clone();
      isTransitioning.current = true;
    }
  }, [resetSignal]);

  useFrame((_, delta) => {
    const controls = controlsRef.current;
    if (!controls) return;

    if (isTransitioning.current) {
      const alpha = 1 - Math.exp(-Math.min(delta, 0.05) * 4.5);
      controls.target.lerp(desiredTarget.current, alpha);

      if (desiredCamPos.current) {
        camera.position.lerp(desiredCamPos.current, alpha);
        if (
          camera.position.distanceTo(desiredCamPos.current) < 0.25 &&
          controls.target.distanceTo(desiredTarget.current) < 0.1
        ) {
          isTransitioning.current = false;
          desiredCamPos.current = null;
        }
      }
      controls.update();
    }
  });

  // Cancel automatic glide if the user manually grabs the controls
  const handleUserStart = () => {
    isTransitioning.current = false;
    desiredCamPos.current = null;
  };

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.055}
      rotateSpeed={0.65}
      zoomSpeed={0.9}
      panSpeed={0.75}
      minDistance={5.5}
      maxDistance={230}
      autoRotate={autoRotate && selectedId === null}
      autoRotateSpeed={0.35}
      onStart={handleUserStart}
    />
  );
};

interface NeuralSceneProps {
  network: NeuralNetworkData;
  selectedId: number | null;
  hoveredId: number | null;
  isolateMode: boolean;
  autoRotate: boolean;
  resetSignal: number;
  onSelectNeuron: (id: number | null) => void;
  onHoverNeuron: (id: number | null) => void;
}

export const NeuralScene: React.FC<NeuralSceneProps> = ({
  network,
  selectedId,
  hoveredId,
  isolateMode,
  autoRotate,
  resetSignal,
  onSelectNeuron,
  onHoverNeuron,
}) => {
  return (
    <Canvas
      dpr={[1, 2]}
      camera={{ position: [0, 18, 115], fov: 46, near: 0.5, far: 650 }}
      gl={{ antialias: true, powerPreference: 'high-performance', toneMapping: THREE.ACESFilmicToneMapping }}
      onPointerMissed={() => onSelectNeuron(null)}
    >
      <CosmicEnvironment />

      <NeuralUniverse
        network={network}
        selectedId={selectedId}
        hoveredId={hoveredId}
        isolateMode={isolateMode}
        onSelectNeuron={onSelectNeuron}
        onHoverNeuron={onHoverNeuron}
      />

      <SignalParticles
        network={network}
        selectedId={selectedId}
        hoveredId={hoveredId}
        isolateMode={isolateMode}
      />

      <CameraRig
        network={network}
        selectedId={selectedId}
        autoRotate={autoRotate}
        resetSignal={resetSignal}
      />

      <EffectComposer multisampling={0}>
        <Bloom
          mipmapBlur
          luminanceThreshold={0.42}
          luminanceSmoothing={0.25}
          intensity={0.65}
          radius={0.64}
        />
      </EffectComposer>
    </Canvas>
  );
};
