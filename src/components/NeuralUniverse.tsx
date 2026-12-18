import React, { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { ThreeEvent, useFrame } from '@react-three/fiber';
import { NeuralNetworkData } from '../types/neural';
import {
  buildMergedAxonsGeometry,
  buildMergedDendritesGeometry,
} from '../neural/proceduralGeometry';
import {
  createAxonMaterial,
  createDendriteMaterial,
  createMembraneMaterial,
  createNucleusMaterial,
  createSomaMaterial,
} from '../shaders/neuralShaders';

interface NeuralUniverseProps {
  network: NeuralNetworkData;
  selectedId: number | null;
  hoveredId: number | null;
  isolateMode: boolean;
  onSelectNeuron: (id: number | null) => void;
  onHoverNeuron: (id: number | null) => void;
}

const TEX_WIDTH = 128;

export const NeuralUniverse: React.FC<NeuralUniverseProps> = ({
  network,
  selectedId,
  hoveredId,
  isolateMode,
  onSelectNeuron,
  onHoverNeuron,
}) => {
  const somaMeshRef = useRef<THREE.InstancedMesh>(null);
  const nucleusMeshRef = useRef<THREE.InstancedMesh>(null);
  const membraneMeshRef = useRef<THREE.InstancedMesh>(null);
  const boutonMeshRef = useRef<THREE.InstancedMesh>(null);

  const focusId = selectedId !== null ? selectedId : hoveredId;

  // 128x1 Float DataTexture storing per-neuron [relation, intensity, phase, hue]
  const { stateTex, stateData } = useMemo(() => {
    const data = new Float32Array(TEX_WIDTH * 4);
    const tex = new THREE.DataTexture(data, TEX_WIDTH, 1, THREE.RGBAFormat, THREE.FloatType);
    tex.minFilter = THREE.NearestFilter;
    tex.magFilter = THREE.NearestFilter;
    tex.needsUpdate = true;
    return { stateTex: tex, stateData: data };
  }, []);

  // Build merged procedural geometries once
  const dendritesGeo = useMemo(() => buildMergedDendritesGeometry(network), [network]);
  const axonsGeo = useMemo(() => buildMergedAxonsGeometry(network), [network]);

  // Base geometries for instanced soma, nucleus, membrane, and synaptic boutons
  const { somaGeo, nucleusGeo, membraneGeo, boutonGeo } = useMemo(() => {
    const count = network.neurons.length;
    const aNeuronId = new Float32Array(count);
    const aSeed = new Float32Array(count);
    const aPhase = new Float32Array(count);
    const aIntensity = new Float32Array(count);
    const aHue = new Float32Array(count);

    for (let i = 0; i < count; i++) {
      const n = network.neurons[i];
      aNeuronId[i] = n.id;
      aSeed[i] = n.seed;
      aPhase[i] = n.phase;
      aIntensity[i] = n.intensity;
      aHue[i] = n.colorHue;
    }

    const attachInstanceAttrs = (geo: THREE.BufferGeometry) => {
      geo.setAttribute('aNeuronId', new THREE.InstancedBufferAttribute(aNeuronId, 1));
      geo.setAttribute('aSeed', new THREE.InstancedBufferAttribute(aSeed, 1));
      geo.setAttribute('aPhase', new THREE.InstancedBufferAttribute(aPhase, 1));
      geo.setAttribute('aIntensity', new THREE.InstancedBufferAttribute(aIntensity, 1));
      geo.setAttribute('aHue', new THREE.InstancedBufferAttribute(aHue, 1));
      return geo;
    };

    const sGeo = attachInstanceAttrs(new THREE.IcosahedronGeometry(1, 3));
    const nGeo = attachInstanceAttrs(new THREE.IcosahedronGeometry(0.46, 2));
    const mGeo = attachInstanceAttrs(new THREE.IcosahedronGeometry(1.22, 3));
    const bGeo = new THREE.SphereGeometry(0.14, 8, 8);

    return { somaGeo: sGeo, nucleusGeo: nGeo, membraneGeo: mGeo, boutonGeo: bGeo };
  }, [network]);

  // Shader materials
  const materials = useMemo(() => {
    return {
      soma: createSomaMaterial(stateTex, TEX_WIDTH),
      nucleus: createNucleusMaterial(stateTex, TEX_WIDTH),
      membrane: createMembraneMaterial(stateTex, TEX_WIDTH),
      dendrite: createDendriteMaterial(stateTex, TEX_WIDTH),
      axon: createAxonMaterial(stateTex, TEX_WIDTH),
      bouton: new THREE.MeshBasicMaterial({
        color: new THREE.Color('#38bdf8'),
        transparent: true,
        opacity: 0.72,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    };
  }, [stateTex]);

  // Populate instance matrices
  useEffect(() => {
    const dummy = new THREE.Object3D();
    network.neurons.forEach((n, i) => {
      dummy.position.copy(n.position);
      dummy.rotation.set(n.seed * 0.2, n.seed * 0.37, n.seed * 0.11);
      dummy.scale.setScalar(n.somaRadius);
      dummy.updateMatrix();

      somaMeshRef.current?.setMatrixAt(i, dummy.matrix);
      nucleusMeshRef.current?.setMatrixAt(i, dummy.matrix);
      membraneMeshRef.current?.setMatrixAt(i, dummy.matrix);
    });

    if (somaMeshRef.current) somaMeshRef.current.instanceMatrix.needsUpdate = true;
    if (nucleusMeshRef.current) nucleusMeshRef.current.instanceMatrix.needsUpdate = true;
    if (membraneMeshRef.current) membraneMeshRef.current.instanceMatrix.needsUpdate = true;

    network.synapses.forEach((syn, i) => {
      dummy.position.copy(syn.targetTerminalPos);
      dummy.rotation.set(0, 0, 0);
      dummy.scale.setScalar(0.85 + syn.strength * 0.35);
      dummy.updateMatrix();
      boutonMeshRef.current?.setMatrixAt(i, dummy.matrix);
    });
    if (boutonMeshRef.current) boutonMeshRef.current.instanceMatrix.needsUpdate = true;
  }, [network]);

  // Update DataTexture & shader uniforms whenever focus or isolateMode changes
  useEffect(() => {
    const focusedNeuron = focusId !== null ? network.neurons[focusId] : null;
    const incomingSet = new Set(focusedNeuron?.incomingIds ?? []);
    const outgoingSet = new Set(focusedNeuron?.outgoingIds ?? []);

    for (let i = 0; i < network.neurons.length; i++) {
      const n = network.neurons[i];
      let relation = 0.0;
      if (focusId !== null) {
        if (n.id === focusId) relation = 0.33;
        else if (incomingSet.has(n.id)) relation = 0.66;
        else if (outgoingSet.has(n.id)) relation = 1.0;
      }

      const idx = i * 4;
      stateData[idx] = relation;
      stateData[idx + 1] = n.intensity;
      stateData[idx + 2] = n.phase;
      stateData[idx + 3] = n.colorHue;
    }
    stateTex.needsUpdate = true;

    const fVal = focusId !== null ? focusId : -1;
    const isoVal = isolateMode && selectedId !== null ? 1.0 : 0.0;

    [materials.soma, materials.nucleus, materials.membrane, materials.dendrite, materials.axon].forEach(
      (mat) => {
        mat.uniforms.uFocusId.value = fVal;
        mat.uniforms.uIsolate.value = isoVal;
      }
    );

    materials.bouton.opacity = isolateMode && selectedId !== null ? 0.15 : 0.68;
  }, [focusId, selectedId, isolateMode, network, stateData, stateTex, materials]);

  // Animate shader time
  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    materials.soma.uniforms.uTime.value += dt;
    materials.nucleus.uniforms.uTime.value += dt;
    materials.membrane.uniforms.uTime.value += dt;
    materials.dendrite.uniforms.uTime.value += dt;
    materials.axon.uniforms.uTime.value += dt;
  });

  // Dispose geometries & materials on unmount
  useEffect(() => {
    return () => {
      dendritesGeo.dispose();
      axonsGeo.dispose();
      somaGeo.dispose();
      nucleusGeo.dispose();
      membraneGeo.dispose();
      boutonGeo.dispose();
      stateTex.dispose();
      Object.values(materials).forEach((m) => m.dispose());
    };
  }, [dendritesGeo, axonsGeo, somaGeo, nucleusGeo, membraneGeo, boutonGeo, stateTex, materials]);

  const handlePointerOver = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    if (typeof e.instanceId === 'number') {
      document.body.style.cursor = 'pointer';
      onHoverNeuron(e.instanceId);
    }
  };

  const handlePointerOut = () => {
    document.body.style.cursor = 'auto';
    onHoverNeuron(null);
  };

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    if (typeof e.instanceId === 'number') {
      onSelectNeuron(e.instanceId === selectedId ? null : e.instanceId);
    }
  };

  return (
    <group>
      {/* Dendrites (merged procedural tree geometry) */}
      <mesh geometry={dendritesGeo} material={materials.dendrite} frustumCulled={false} />

      {/* Axons & Terminal Branches (merged procedural geometry) */}
      <mesh geometry={axonsGeo} material={materials.axon} frustumCulled={false} />

      {/* Neuron Somas (interactive InstancedMesh) */}
      <instancedMesh
        ref={somaMeshRef}
        args={[somaGeo, materials.soma, network.neurons.length]}
        onPointerOver={handlePointerOver}
        onPointerOut={handlePointerOut}
        onClick={handleClick}
        frustumCulled={false}
      />

      {/* Illuminated Cell Nuclei */}
      <instancedMesh
        ref={nucleusMeshRef}
        args={[nucleusGeo, materials.nucleus, network.neurons.length]}
        frustumCulled={false}
      />

      {/* Glowing Cellular Membranes */}
      <instancedMesh
        ref={membraneMeshRef}
        args={[membraneGeo, materials.membrane, network.neurons.length]}
        frustumCulled={false}
      />

      {/* Synaptic Boutons at Axon-Dendrite Junctions */}
      <instancedMesh
        ref={boutonMeshRef}
        args={[boutonGeo, materials.bouton, network.synapses.length]}
        frustumCulled={false}
      />
    </group>
  );
};
