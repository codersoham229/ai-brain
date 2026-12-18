import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { Bloom, EffectComposer } from '@react-three/postprocessing';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import { CosmicEnvironment } from './CosmicEnvironment';
import {
  SelectedNodeRef,
  StructuredEdge,
  StructuredNetwork3D,
  StructuredNode,
} from './StructuredNetwork3D';

export type CameraMode = 'follow' | 'overview' | 'free';

interface CameraRigProps {
  cameraMode: CameraMode;
  followX: number;
  selectedPosition: THREE.Vector3 | null;
  resetSignal: number;
}

const OVERVIEW_POS = new THREE.Vector3(0, 10, 76);
const OVERVIEW_TARGET = new THREE.Vector3(0, 0, 0);

const CameraController: React.FC<CameraRigProps> = ({
  cameraMode,
  followX,
  selectedPosition,
  resetSignal,
}) => {
  const controlsRef = useRef<OrbitControlsImpl>(null);
  const { camera } = useThree();
  const desiredTarget = useRef(new THREE.Vector3(0, 0, 0));
  const desiredCamPos = useRef<THREE.Vector3 | null>(null);
  const userInteracting = useRef(false);

  useEffect(() => {
    if (selectedPosition) {
      desiredTarget.current.copy(selectedPosition);
      desiredCamPos.current = selectedPosition.clone().add(new THREE.Vector3(0, 3.5, 18));
      userInteracting.current = false;
    } else if (cameraMode === 'overview') {
      desiredTarget.current.copy(OVERVIEW_TARGET);
      desiredCamPos.current = OVERVIEW_POS.clone();
      userInteracting.current = false;
    } else if (cameraMode === 'follow') {
      desiredTarget.current.set(followX, 0, 0);
      desiredCamPos.current = new THREE.Vector3(followX, 7.5, 44);
      userInteracting.current = false;
    }
  }, [cameraMode, followX, selectedPosition, resetSignal]);

  useFrame((_, delta) => {
    const controls = controlsRef.current;
    if (!controls) return;

    if (!userInteracting.current && desiredCamPos.current) {
      const alpha = 1 - Math.exp(-Math.min(delta, 0.05) * 3.8);
      controls.target.lerp(desiredTarget.current, alpha);
      camera.position.lerp(desiredCamPos.current, alpha);
      controls.update();
    }
  });

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.055}
      rotateSpeed={0.65}
      zoomSpeed={0.9}
      panSpeed={0.75}
      minDistance={6}
      maxDistance={155}
      onStart={() => {
        userInteracting.current = true;
      }}
    />
  );
};

interface NeuralLabSceneProps {
  nodes: StructuredNode[];
  edges: StructuredEdge[];
  layerTitles: { x: number; title: string; stageActive: boolean }[];
  activeStageIndex: number;
  isUnknownMode: boolean;
  selectedBranchId: number;
  flowDirection: 'forward' | 'backward' | 'idle';
  animationSpeed: number;
  isPaused: boolean;
  cameraMode: CameraMode;
  followX: number;
  resetSignal: number;
  selectedNode: SelectedNodeRef | null;
  hoveredNode: SelectedNodeRef | null;
  onSelectNode: (node: SelectedNodeRef | null) => void;
  onHoverNode: (node: SelectedNodeRef | null) => void;
}

export const NeuralLabScene: React.FC<NeuralLabSceneProps> = ({
  nodes,
  edges,
  layerTitles,
  activeStageIndex,
  isUnknownMode,
  selectedBranchId,
  flowDirection,
  animationSpeed,
  isPaused,
  cameraMode,
  followX,
  resetSignal,
  selectedNode,
  hoveredNode,
  onSelectNode,
  onHoverNode,
}) => {
  const selectedObj = selectedNode
    ? nodes.find(
        (n) => n.layerIndex === selectedNode.layerIndex && n.neuronIndex === selectedNode.neuronIndex
      ) ?? null
    : null;

  return (
    <Canvas
      dpr={[1, 2]}
      camera={{ position: [0, 10, 76], fov: 45, near: 0.5, far: 600 }}
      gl={{
        alpha: true,
        antialias: true,
        powerPreference: 'high-performance',
        toneMapping: THREE.ACESFilmicToneMapping,
      }}
      onPointerMissed={() => onSelectNode(null)}
    >
      <CosmicEnvironment isUnknownMode={isUnknownMode} />
      <ambientLight intensity={0.45} />
      <pointLight position={[0, 24, 30]} intensity={1.8} color="#10b981" />
      <pointLight position={[-35, -15, 20]} intensity={1.3} color="#fbbf24" />
      <pointLight
        position={[35, -15, 20]}
        intensity={1.2}
        color={isUnknownMode ? '#a855f7' : '#34d399'}
      />

      <StructuredNetwork3D
        nodes={nodes}
        edges={edges}
        layerTitles={layerTitles}
        activeStageIndex={activeStageIndex}
        isUnknownMode={isUnknownMode}
        selectedBranchId={selectedBranchId}
        flowDirection={flowDirection}
        animationSpeed={animationSpeed}
        isPaused={isPaused}
        selectedNode={selectedNode}
        hoveredNode={hoveredNode}
        onSelectNode={onSelectNode}
        onHoverNode={onHoverNode}
      />

      <CameraController
        cameraMode={cameraMode}
        followX={followX}
        selectedPosition={selectedObj?.position ?? null}
        resetSignal={resetSignal}
      />

      <EffectComposer multisampling={0}>
        <Bloom
          mipmapBlur
          luminanceThreshold={0.45}
          luminanceSmoothing={0.25}
          intensity={0.62}
          radius={0.62}
        />
      </EffectComposer>
    </Canvas>
  );
};
