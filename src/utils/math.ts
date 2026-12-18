import * as THREE from 'three';

/**
 * Deterministic PRNG (Mulberry32) for reproducible cosmic neuron morphology.
 */
export function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function randomRange(rng: () => number, min: number, max: number): number {
  return min + (max - min) * rng();
}

export function randomUnitVector(rng: () => number): THREE.Vector3 {
  const u = rng();
  const v = rng();
  const theta = 2 * Math.PI * u;
  const phi = Math.acos(2 * v - 1);
  return new THREE.Vector3(
    Math.sin(phi) * Math.cos(theta),
    Math.sin(phi) * Math.sin(theta),
    Math.cos(phi)
  );
}

/**
 * Generates a unit vector perturbed within a cone around `axis`.
 */
export function randomInCone(
  axis: THREE.Vector3,
  minAngleRad: number,
  maxAngleRad: number,
  rng: () => number
): THREE.Vector3 {
  const dir = axis.clone().normalize();
  const up = Math.abs(dir.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
  const tangent = new THREE.Vector3().crossVectors(dir, up).normalize();
  const bitangent = new THREE.Vector3().crossVectors(dir, tangent).normalize();

  const angle = randomRange(rng, minAngleRad, maxAngleRad);
  const azimuth = rng() * Math.PI * 2;

  const sinA = Math.sin(angle);
  const cosA = Math.cos(angle);

  return new THREE.Vector3()
    .addScaledVector(dir, cosA)
    .addScaledVector(tangent, sinA * Math.cos(azimuth))
    .addScaledVector(bitangent, sinA * Math.sin(azimuth))
    .normalize();
}

/**
 * Smooth 3D pseudo-noise for organic curve meandering.
 */
export function organicNoise3D(p: THREE.Vector3, seed: number): THREE.Vector3 {
  const x = p.x * 0.14 + seed * 1.37;
  const y = p.y * 0.14 + seed * 2.91;
  const z = p.z * 0.14 + seed * 4.13;

  return new THREE.Vector3(
    Math.sin(y * 1.7 + z * 1.3) * Math.cos(x * 0.9),
    Math.sin(z * 1.5 + x * 1.2) * Math.cos(y * 1.1),
    Math.sin(x * 1.6 + y * 1.4) * Math.cos(z * 0.8)
  );
}
