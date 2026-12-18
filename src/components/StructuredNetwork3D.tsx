import React, { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { ThreeEvent, useFrame } from '@react-three/fiber';
import { Text } from '@react-three/drei';
import { createRng } from '../utils/math';

export interface StructuredNode {
  id: string;
  layerIndex: number;
  neuronIndex: number;
  position: THREE.Vector3;
  activation: number;
  rawActivation: number;
  label?: string;
  sublabel?: string;
  isGridInput?: boolean;
  branchId?: number;
}

export interface StructuredEdge {
  id: string;
  fromLayer: number;
  fromIdx: number;
  toLayer: number;
  toIdx: number;
  start: THREE.Vector3;
  end: THREE.Vector3;
  weight: number;
  isAttention?: boolean;
  branchId?: number;
  isSelectedTimeline?: boolean;
}

export interface SelectedNodeRef {
  layerIndex: number;
  neuronIndex: number;
}

interface StructuredNetwork3DProps {
  nodes: StructuredNode[];
  edges: StructuredEdge[];
  layerTitles: { x: number; title: string; stageActive: boolean }[];
  activeStageIndex: number;
  isUnknownMode: boolean;
  selectedBranchId: number;
  flowDirection: 'forward' | 'backward' | 'idle';
  animationSpeed: number;
  isPaused: boolean;
  selectedNode: SelectedNodeRef | null;
  hoveredNode: SelectedNodeRef | null;
  onSelectNode: (node: SelectedNodeRef | null) => void;
  onHoverNode: (node: SelectedNodeRef | null) => void;
}

function buildNeuronDendriteCrownGeo(): THREE.BufferGeometry {
  const rng = createRng(7741);
  const positions: number[] = [];
  const branches = 7;

  for (let b = 0; b < branches; b++) {
    const theta = (b / branches) * Math.PI * 2 + (rng() - 0.5) * 0.4;
    const phi = Math.acos(2 * rng() - 1);
    const dir = new THREE.Vector3(
      Math.sin(phi) * Math.cos(theta),
      Math.sin(phi) * Math.sin(theta),
      Math.cos(phi)
    ).normalize();

    const p0 = dir.clone().multiplyScalar(0.55);
    const p1 = dir
      .clone()
      .multiplyScalar(1.25)
      .add(new THREE.Vector3((rng() - 0.5) * 0.35, (rng() - 0.5) * 0.35, (rng() - 0.5) * 0.35));

    positions.push(p0.x, p0.y, p0.z, p1.x, p1.y, p1.z);

    for (let s = 0; s < 2; s++) {
      const twigDir = dir
        .clone()
        .add(new THREE.Vector3((rng() - 0.5) * 0.9, (rng() - 0.5) * 0.9, (rng() - 0.5) * 0.9))
        .normalize();
      const p2 = p1.clone().addScaledVector(twigDir, 0.55 + rng() * 0.35);
      positions.push(p1.x, p1.y, p1.z, p2.x, p2.y, p2.z);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  return geo;
}

export const StructuredNetwork3D: React.FC<StructuredNetwork3DProps> = ({
  nodes,
  edges,
  layerTitles,
  activeStageIndex,
  isUnknownMode,
  selectedBranchId,
  flowDirection,
  animationSpeed,
  isPaused,
  selectedNode,
  hoveredNode,
  onSelectNode,
  onHoverNode,
}) => {
  const somaRef = useRef<THREE.InstancedMesh>(null);
  const nucleusRef = useRef<THREE.InstancedMesh>(null);
  const haloRef = useRef<THREE.InstancedMesh>(null);
  const dendriteRef = useRef<THREE.InstancedMesh>(null);
  const particlesRef = useRef<THREE.Points>(null);

  const focusNode = selectedNode ?? hoveredNode;

  const { somaGeo, nucleusGeo, haloGeo, dendriteGeo } = useMemo(() => {
    return {
      somaGeo: new THREE.IcosahedronGeometry(0.62, 3),
      nucleusGeo: new THREE.IcosahedronGeometry(0.28, 2),
      haloGeo: new THREE.IcosahedronGeometry(0.88, 2),
      dendriteGeo: buildNeuronDendriteCrownGeo(),
    };
  }, []);

  const materials = useMemo(() => {
    return {
      soma: new THREE.MeshStandardMaterial({
        color: new THREE.Color('#10b981'),
        emissive: new THREE.Color('#065f46'),
        emissiveIntensity: 0.95,
        roughness: 0.25,
        metalness: 0.12,
        transparent: true,
        opacity: 0.9,
      }),
      nucleus: new THREE.MeshBasicMaterial({
        color: new THREE.Color('#fef3c7'),
        transparent: true,
        opacity: 0.92,
      }),
      halo: new THREE.MeshBasicMaterial({
        color: new THREE.Color('#10b981'),
        transparent: true,
        opacity: 0.24,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
      dendrite: new THREE.LineBasicMaterial({
        color: new THREE.Color('#34d399'),
        transparent: true,
        opacity: 0.32,
        blending: THREE.AdditiveBlending,
      }),
    };
  }, []);

  // Build curved cosmic timeline connections with emerald, gold, and purple colors
  const { edgesGeo, edgeCurves } = useMemo(() => {
    const SEGMENTS = 14;
    const positions: number[] = [];
    const colors: number[] = [];
    const curves: THREE.QuadraticBezierCurve3[] = [];

    const colEmerald = new THREE.Color('#10b981');
    const colGold = new THREE.Color('#fbbf24');
    const colPurple = new THREE.Color('#a855f7');
    const colCyan = new THREE.Color('#22d3ee');
    const colDim = new THREE.Color('#06241b');

    for (const edge of edges) {
      const mid = new THREE.Vector3().lerpVectors(edge.start, edge.end, 0.5);
      const arcLift = edge.isAttention
        ? 3.8 + Math.abs(edge.fromIdx - edge.toIdx) * 0.75
        : ((edge.fromIdx + edge.toIdx) % 2 === 0 ? 1 : -1) * 0.9;
      mid.y += arcLift;
      mid.z += edge.isAttention ? 2.4 : (edge.fromIdx - edge.toIdx) * 0.22;

      const curve = new THREE.QuadraticBezierCurve3(edge.start, mid, edge.end);
      curves.push(curve);

      const isRelated =
        focusNode !== null &&
        ((edge.fromLayer === focusNode.layerIndex && edge.fromIdx === focusNode.neuronIndex) ||
          (edge.toLayer === focusNode.layerIndex && edge.toIdx === focusNode.neuronIndex));

      const isDimmed = focusNode !== null && !isRelated;
      const isActiveBranch = !isUnknownMode || edge.branchId === selectedBranchId;

      let baseColor = edge.weight >= 0 ? colEmerald : colPurple;
      if (edge.isAttention) baseColor = colCyan;
      if (activeStageIndex >= 4 && (edge.isSelectedTimeline || (isActiveBranch && edge.toLayer === 4))) {
        baseColor = colGold;
      } else if (isUnknownMode && !isActiveBranch) {
        baseColor = colPurple;
      }

      const strength = Math.min(1, Math.max(0.15, Math.abs(edge.weight)));
      const branchBoost = isActiveBranch ? 1.0 : 0.45;

      for (let s = 0; s < SEGMENTS; s++) {
        const p0 = curve.getPoint(s / SEGMENTS);
        const p1 = curve.getPoint((s + 1) / SEGMENTS);
        positions.push(p0.x, p0.y, p0.z, p1.x, p1.y, p1.z);

        const c = isDimmed
          ? colDim.clone().multiplyScalar(0.3)
          : baseColor
              .clone()
              .multiplyScalar((isRelated ? 1.5 : 0.24 + strength * 0.72) * branchBoost);

        colors.push(c.r, c.g, c.b, c.r, c.g, c.b);
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    return { edgesGeo: geo, edgeCurves: curves };
  }, [edges, focusNode, isUnknownMode, selectedBranchId, activeStageIndex]);

  const particleCount = Math.min(600, Math.max(1, edges.length * 2));
  const particleGeo = useMemo(() => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(particleCount * 3), 3));
    geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(particleCount * 3), 3));
    return geo;
  }, [particleCount]);

  useEffect(() => {
    const dummy = new THREE.Object3D();
    const color = new THREE.Color();
    const haloColor = new THREE.Color();

    nodes.forEach((n, idx) => {
      const isFocused =
        focusNode !== null &&
        focusNode.layerIndex === n.layerIndex &&
        focusNode.neuronIndex === n.neuronIndex;

      const isLayerActive = n.layerIndex <= activeStageIndex;
      const isActiveBranch = !isUnknownMode || n.branchId === selectedBranchId;
      const act = Math.max(0, Math.min(1, n.activation));
      const scale = (n.isGridInput ? 0.62 : 0.85) + act * 0.38 + (isFocused ? 0.26 : 0);

      dummy.position.copy(n.position);
      dummy.rotation.set(n.layerIndex * 0.4, n.neuronIndex * 0.7, 0);
      dummy.scale.setScalar(scale);
      dummy.updateMatrix();

      somaRef.current?.setMatrixAt(idx, dummy.matrix);
      nucleusRef.current?.setMatrixAt(idx, dummy.matrix);
      haloRef.current?.setMatrixAt(idx, dummy.matrix);

      if (n.isGridInput) {
        dummy.scale.setScalar(0.001);
        dummy.updateMatrix();
      }
      dendriteRef.current?.setMatrixAt(idx, dummy.matrix);

      if (isFocused) {
        color.set('#fbbf24').multiplyScalar(1.5);
        haloColor.set('#fbbf24');
      } else if (!isLayerActive) {
        color.set('#06241b').multiplyScalar(0.65);
        haloColor.set('#064e3b');
      } else if (isUnknownMode && !isActiveBranch) {
        color.set('#6b21a8').lerp(new THREE.Color('#a855f7'), act);
        haloColor.set('#a855f7');
      } else if (activeStageIndex >= 5 && n.layerIndex === 4 && n.neuronIndex === 0) {
        // Final established / selected timeline node in radiant gold
        color.set('#fbbf24').multiplyScalar(1.5);
        haloColor.set('#fbbf24');
      } else {
        // Emerald -> bright gold illumination based on activation
        color.set('#059669').lerp(new THREE.Color('#fbbf24'), act * 0.75);
        haloColor.set('#10b981').lerp(new THREE.Color('#fbbf24'), act * 0.6);
      }

      somaRef.current?.setColorAt(idx, color);
      haloRef.current?.setColorAt(idx, haloColor);
    });

    if (somaRef.current) {
      somaRef.current.instanceMatrix.needsUpdate = true;
      if (somaRef.current.instanceColor) somaRef.current.instanceColor.needsUpdate = true;
    }
    if (nucleusRef.current) nucleusRef.current.instanceMatrix.needsUpdate = true;
    if (haloRef.current) {
      haloRef.current.instanceMatrix.needsUpdate = true;
      if (haloRef.current.instanceColor) haloRef.current.instanceColor.needsUpdate = true;
    }
    if (dendriteRef.current) dendriteRef.current.instanceMatrix.needsUpdate = true;
  }, [nodes, focusNode, activeStageIndex, isUnknownMode, selectedBranchId]);

  const phaseRef = useRef(0);
  const tempVec = useMemo(() => new THREE.Vector3(), []);

  useFrame((_, delta) => {
    if (!isPaused) {
      phaseRef.current += Math.min(delta, 0.05) * 0.45 * animationSpeed;
    }

    const posAttr = particleGeo.getAttribute('position') as THREE.BufferAttribute;
    const colAttr = particleGeo.getAttribute('color') as THREE.BufferAttribute;
    const posArr = posAttr.array as Float32Array;
    const colArr = colAttr.array as Float32Array;

    if (edges.length === 0 || flowDirection === 'idle') {
      for (let i = 0; i < particleCount * 3; i++) {
        posArr[i] = 9999;
      }
      posAttr.needsUpdate = true;
      return;
    }

    const isBackward = flowDirection === 'backward';

    for (let i = 0; i < particleCount; i++) {
      const edgeIdx = i % edges.length;
      const edge = edges[edgeIdx];
      const curve = edgeCurves[edgeIdx];
      if (!curve) continue;

      const offset = (i * 0.37) % 1;
      let t = (phaseRef.current + offset) % 1;
      if (isBackward) t = 1 - t;

      curve.getPoint(t, tempVec);
      const p3 = i * 3;
      posArr[p3] = tempVec.x;
      posArr[p3 + 1] = tempVec.y;
      posArr[p3 + 2] = tempVec.z;

      const isRelated =
        focusNode !== null &&
        ((edge.fromLayer === focusNode.layerIndex && edge.fromIdx === focusNode.neuronIndex) ||
          (edge.toLayer === focusNode.layerIndex && edge.toIdx === focusNode.neuronIndex));

      const dim = focusNode !== null && !isRelated ? 0.12 : 1.0;

      if (isBackward) {
        // Backpropagation gradient pulse (golden amber)
        colArr[p3] = 1.0 * dim;
        colArr[p3 + 1] = 0.72 * dim;
        colArr[p3 + 2] = 0.15 * dim;
      } else if (isUnknownMode && edge.branchId !== selectedBranchId) {
        // Alternative unknown branch (mystic purple)
        colArr[p3] = 0.72 * dim;
        colArr[p3 + 1] = 0.34 * dim;
        colArr[p3 + 2] = 1.0 * dim;
      } else if (edge.isAttention) {
        // Attention pulse (cyan-emerald)
        colArr[p3] = 0.18 * dim;
        colArr[p3 + 1] = 0.92 * dim;
        colArr[p3 + 2] = 0.85 * dim;
      } else {
        // Emerald & Gold cosmic timeline flow
        colArr[p3] = (0.12 + t * 0.85) * dim;
        colArr[p3 + 1] = (0.88 - t * 0.12) * dim;
        colArr[p3 + 2] = (0.52 - t * 0.35) * dim;
      }
    }

    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;
  });

  useEffect(() => {
    return () => {
      somaGeo.dispose();
      nucleusGeo.dispose();
      haloGeo.dispose();
      dendriteGeo.dispose();
      edgesGeo.dispose();
      particleGeo.dispose();
      Object.values(materials).forEach((m) => m.dispose());
    };
  }, [somaGeo, nucleusGeo, haloGeo, dendriteGeo, edgesGeo, particleGeo, materials]);

  const handleOver = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    if (typeof e.instanceId === 'number' && nodes[e.instanceId]) {
      document.body.style.cursor = 'pointer';
      const n = nodes[e.instanceId];
      onHoverNode({ layerIndex: n.layerIndex, neuronIndex: n.neuronIndex });
    }
  };

  const handleOut = () => {
    document.body.style.cursor = 'auto';
    onHoverNode(null);
  };

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    if (typeof e.instanceId === 'number' && nodes[e.instanceId]) {
      const n = nodes[e.instanceId];
      if (
        selectedNode &&
        selectedNode.layerIndex === n.layerIndex &&
        selectedNode.neuronIndex === n.neuronIndex
      ) {
        onSelectNode(null);
      } else {
        onSelectNode({ layerIndex: n.layerIndex, neuronIndex: n.neuronIndex });
      }
    }
  };

  return (
    <group>
      <lineSegments geometry={edgesGeo}>
        <lineBasicMaterial
          vertexColors
          transparent
          opacity={0.68}
          blending={THREE.AdditiveBlending}
          depthWrite={false}
        />
      </lineSegments>

      <points ref={particlesRef} geometry={particleGeo} frustumCulled={false}>
        <pointsMaterial
          size={0.44}
          vertexColors
          transparent
          opacity={0.94}
          blending={THREE.AdditiveBlending}
          depthWrite={false}
          sizeAttenuation
        />
      </points>

      <instancedMesh
        ref={dendriteRef}
        args={[dendriteGeo, materials.dendrite, Math.max(1, nodes.length)]}
        frustumCulled={false}
      >
        <lineBasicMaterial color="#10b981" transparent opacity={0.28} blending={THREE.AdditiveBlending} />
      </instancedMesh>

      <instancedMesh
        ref={somaRef}
        args={[somaGeo, materials.soma, Math.max(1, nodes.length)]}
        onPointerOver={handleOver}
        onPointerOut={handleOut}
        onClick={handleClick}
        frustumCulled={false}
      />

      <instancedMesh
        ref={nucleusRef}
        args={[nucleusGeo, materials.nucleus, Math.max(1, nodes.length)]}
        frustumCulled={false}
      />

      <instancedMesh
        ref={haloRef}
        args={[haloGeo, materials.halo, Math.max(1, nodes.length)]}
        frustumCulled={false}
      />

      {layerTitles.map((lt, idx) => (
        <Text
          key={`${lt.title}-${idx}`}
          position={[lt.x, 15.8, 0]}
          fontSize={1.25}
          color={lt.stageActive ? '#fbbf24' : '#6ee7b7'}
          anchorX="center"
          anchorY="middle"
          letterSpacing={0.12}
        >
          {lt.title.toUpperCase()}
        </Text>
      ))}

      {nodes
        .filter((n) => Boolean(n.label))
        .map((n) => (
          <Text
            key={n.id}
            position={[
              n.position.x + (n.layerIndex === 0 ? -2.1 : 2.1),
              n.position.y,
              n.position.z,
            ]}
            fontSize={0.92}
            color="#ecfdf5"
            anchorX={n.layerIndex === 0 ? 'right' : 'left'}
            anchorY="middle"
          >
            {n.sublabel ? `${n.label}  ${n.sublabel}` : n.label}
          </Text>
        ))}
    </group>
  );
};
