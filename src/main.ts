import * as THREE from 'three';
import Stats from 'stats.js';
import { GUI } from 'lil-gui';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { MeshBVH, acceleratedRaycast } from 'three-mesh-bvh';

// Enable BVH-accelerated raycasting on THREE.Mesh
(THREE.Mesh as unknown as { prototype: { raycast: unknown } }).prototype.raycast = acceleratedRaycast as unknown as typeof THREE.Mesh.prototype.raycast;

type DimensionMode = '2D' | '3D';

interface TunnelConfig {
  // width maps to Z extent (depth), length maps to X extent (streamwise)
  width: number;
  height: number;
  length: number;
  dimension: DimensionMode;
}

interface WindConfig {
  speed: number; // units per second
  azimuthDeg: number; // yaw
  elevationDeg: number; // pitch
}

interface ParticleConfig {
  count: number;
  size: number;
  jitter: number; // magnitude of random jitter per second
}

class WindTunnelBox {
  public group: THREE.Group;
  private boxMesh: THREE.LineSegments;
  private bounds: THREE.Box3;

  constructor(private config: TunnelConfig) {
    this.bounds = new THREE.Box3();
    this.group = new THREE.Group();
    this.boxMesh = this.createWireBox();
    this.group.add(this.boxMesh);
    this.updateBounds();
  }

  updateConfig(config: Partial<TunnelConfig>) {
    this.config = { ...this.config, ...config };
    this.group.remove(this.boxMesh);
    this.boxMesh.geometry.dispose();
    const material = this.boxMesh.material;
    if (Array.isArray(material)) {
      material.forEach((m) => m.dispose());
    } else {
      material.dispose();
    }
    this.boxMesh = this.createWireBox();
    this.group.add(this.boxMesh);
    this.updateBounds();
  }

  getBounds(): THREE.Box3 {
    return this.bounds.clone();
  }

  private updateBounds() {
    const { width, height, length } = this.config;
    const halfZ = width / 2;   // width -> Z
    const halfY = height / 2;  // height -> Y
    const halfX = length / 2;  // length -> X
    this.bounds.min.set(-halfX, -halfY, -halfZ);
    this.bounds.max.set(halfX, halfY, halfZ);
  }

  private createWireBox(): THREE.LineSegments {
    const { width, height, length } = this.config;
    // length along X, height along Y, width along Z
    const geometry = new THREE.BoxGeometry(length, height, width);
    const edges = new THREE.EdgesGeometry(geometry);
    const material = new THREE.LineBasicMaterial({ color: 0x555555 });
    const lines = new THREE.LineSegments(edges, material);
    geometry.dispose();
    return lines;
  }
}

class ParticleSystem {
  public points: THREE.Points;
  private positions: Float32Array;
  private velocities: Float32Array;
  private geometry: THREE.BufferGeometry;
  private bounds: THREE.Box3;
  private windVector: THREE.Vector3;
  private rng: () => number;
  private collideWithModel: boolean = true;
  private collisionRestitution: number = 0.3;

  constructor(
    private tunnel: WindTunnelBox,
    private tunnelConfig: TunnelConfig,
    private particleConfig: ParticleConfig,
    private windConfig: WindConfig,
  ) {
    this.rng = this.createMulberry32(0x12345678);
    this.bounds = tunnel.getBounds();
    this.windVector = this.computeWindVector();
    this.geometry = new THREE.BufferGeometry();
    this.positions = new Float32Array(particleConfig.count * 3);
    this.velocities = new Float32Array(particleConfig.count * 3);
    this.seedParticles();
    const material = new THREE.PointsMaterial({
      color: 0xffffff,
      size: particleConfig.size,
      sizeAttenuation: true,
    });
    this.points = new THREE.Points(this.geometry, material);
  }

  updateConfigs(
    tunnelConfig?: Partial<TunnelConfig>,
    particleConfig?: Partial<ParticleConfig>,
    windConfig?: Partial<WindConfig>,
  ) {
    if (tunnelConfig) this.tunnelConfig = { ...this.tunnelConfig, ...tunnelConfig };
    if (particleConfig) this.particleConfig = { ...this.particleConfig, ...particleConfig };
    if (windConfig) this.windConfig = { ...this.windConfig, ...windConfig };

    // Update wind vector
    this.windVector = this.computeWindVector();

    // Resize buffers if count changed
    const desiredCount = this.particleConfig.count;
    if (this.positions.length !== desiredCount * 3) {
      this.positions = new Float32Array(desiredCount * 3);
      this.velocities = new Float32Array(desiredCount * 3);
      this.geometry.setAttribute('position', new THREE.BufferAttribute(this.positions, 3));
      this.velocities = new Float32Array(desiredCount * 3);
      this.seedParticles();
    }
    // Update size
    const material = this.points.material as THREE.PointsMaterial;
    material.size = this.particleConfig.size;
  }

  reseed() {
    this.seedParticles();
  }

  update(
    dt: number,
    model: THREE.Object3D | null,
    collisionsEnabled: boolean,
    restitution: number,
    interactionsEnabled: boolean,
    interactionRadius: number,
    interactionStrength: number,
    maxNeighbors: number,
  ) {
    const { jitter } = this.particleConfig;
    const is2D = this.tunnelConfig.dimension === '2D';
    // Refresh bounds each frame (in case of UI changes)
    this.bounds = this.tunnel.getBounds();
    const min = this.bounds.min;
    const max = this.bounds.max;
    const wind = this.windVector;

    const alignFactor = 4.0; // how quickly velocities align with wind
    const rInt = interactionRadius;
    const rIntSq = rInt * rInt;

    // Spatial hash for particle-particle interactions
    let cellMap: Map<string, number[]> | null = null;
    let cellSize = rInt;
    if (interactionsEnabled && rInt > 0) {
      cellMap = new Map();
      const invCell = 1 / cellSize;
      for (let i = 0; i < this.positions.length; i += 3) {
        const x = this.positions[i];
        const y = this.positions[i + 1];
        const z = this.positions[i + 2];
        const cx = Math.floor(x * invCell);
        const cy = Math.floor(y * invCell);
        const cz = Math.floor(z * invCell);
        const key = `${cx},${cy},${cz}`;
        let arr = cellMap.get(key);
        if (!arr) {
          arr = [];
          cellMap.set(key, arr);
        }
        arr.push(i);
      }
    }
    let colliderCenter: THREE.Vector3 | null = null;
    let colliderRadius = 0;
    const useMeshCollider = collideState.method === 'Mesh';
    let meshColliders: THREE.Mesh[] = [];
    let modelGroup: THREE.Object3D | null = null;
    if (collisionsEnabled && model) {
      modelGroup = models.getColliderObject();
      if (useMeshCollider) {
        meshColliders = models.getMeshColliders();
      } else {
        const sphere = models.getWorldCollisionSphere?.() as THREE.Sphere | null;
        if (sphere) {
          colliderCenter = sphere.center;
          colliderRadius = sphere.radius;
        }
      }
    }

    for (let i = 0; i < this.positions.length; i += 3) {
      // Align velocity toward wind
      this.velocities[i] += (wind.x - this.velocities[i]) * alignFactor * dt;
      this.velocities[i + 1] += (wind.y - this.velocities[i + 1]) * alignFactor * dt;
      this.velocities[i + 2] += (wind.z - this.velocities[i + 2]) * alignFactor * dt;

      // Add jitter to velocity
      this.velocities[i] += (this.rng() - 0.5) * jitter * dt;
      if (!is2D) {
        this.velocities[i + 1] += (this.rng() - 0.5) * jitter * dt;
      } else {
        this.positions[i + 1] = 0; // constrain to mid-plane
        this.velocities[i + 1] = 0;
      }
      this.velocities[i + 2] += (this.rng() - 0.5) * jitter * dt;

      // Integrate position
      this.positions[i] += this.velocities[i] * dt;
      this.positions[i + 1] += this.velocities[i + 1] * dt;
      this.positions[i + 2] += this.velocities[i + 2] * dt;

      // Particle-particle simple repulsion
      if (cellMap) {
        const invCell = 1 / cellSize;
        const px = this.positions[i];
        const py = this.positions[i + 1];
        const pz = this.positions[i + 2];
        const cx = Math.floor(px * invCell);
        const cy = Math.floor(py * invCell);
        const cz = Math.floor(pz * invCell);
        let applied = 0;
        for (let ox = -1; ox <= 1; ox++) {
          for (let oy = -1; oy <= 1; oy++) {
            for (let oz = -1; oz <= 1; oz++) {
              const key = `${cx + ox},${cy + oy},${cz + oz}`;
              const arr = cellMap.get(key);
              if (!arr) continue;
              for (let k = 0; k < arr.length; k++) {
                const j = arr[k];
                if (j === i) continue;
                const qx = this.positions[j];
                const qy = this.positions[j + 1];
                const qz = this.positions[j + 2];
                const dx = px - qx;
                const dy = py - qy;
                const dz = pz - qz;
                const d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > 0 && d2 < rIntSq) {
                  const d = Math.sqrt(d2);
                  const invD = 1 / d;
                  // strength decays with distance
                  const strength = interactionStrength * (1 - d / rInt);
                  this.velocities[i] += (dx * invD) * strength * dt;
                  this.velocities[i + 1] += (dy * invD) * strength * dt;
                  this.velocities[i + 2] += (dz * invD) * strength * dt;
                  applied++;
                  if (applied >= maxNeighbors) break;
                }
              }
              if (applied >= maxNeighbors) break;
            }
            if (applied >= maxNeighbors) break;
          }
          if (applied >= maxNeighbors) break;
        }
      }

      // Optional collision with model
      if (!useMeshCollider && colliderCenter) {
        const px = this.positions[i];
        const py = this.positions[i + 1];
        const pz = this.positions[i + 2];
        const nx = px - colliderCenter.x;
        const ny = py - colliderCenter.y;
        const nz = pz - colliderCenter.z;
        const distSq = nx * nx + ny * ny + nz * nz;
        const r = colliderRadius;
        if (distSq > 0 && distSq < r * r) {
          const dist = Math.sqrt(distSq);
          const invDist = 1 / dist;
          const n0 = nx * invDist;
          const n1 = ny * invDist;
          const n2 = nz * invDist;
          // Push out to surface
          const targetDist = r + 1e-3;
          this.positions[i] = colliderCenter.x + n0 * targetDist;
          this.positions[i + 1] = colliderCenter.y + n1 * targetDist;
          this.positions[i + 2] = colliderCenter.z + n2 * targetDist;
          // Reflect velocity
          const vdotn = this.velocities[i] * n0 + this.velocities[i + 1] * n1 + this.velocities[i + 2] * n2;
          this.velocities[i] = (this.velocities[i] - 2 * vdotn * n0) * restitution;
          this.velocities[i + 1] = (this.velocities[i + 1] - 2 * vdotn * n1) * restitution;
          this.velocities[i + 2] = (this.velocities[i + 2] - 2 * vdotn * n2) * restitution;
        }
      } else if (useMeshCollider && meshColliders.length && modelGroup) {
        // Raycast from previous position to current to detect intersection
        const prevX = this.positions[i] - this.velocities[i] * dt;
        const prevY = this.positions[i + 1] - this.velocities[i + 1] * dt;
        const prevZ = this.positions[i + 2] - this.velocities[i + 2] * dt;
        const from = new THREE.Vector3(prevX, prevY, prevZ);
        const to = new THREE.Vector3(this.positions[i], this.positions[i + 1], this.positions[i + 2]);
        const dirRay = new THREE.Vector3().subVectors(to, from);
        const distRay = dirRay.length();
        if (distRay > 0) {
          dirRay.multiplyScalar(1 / distRay);
          const raycaster = new THREE.Raycaster(from, dirRay, 0, distRay + 1e-4);
          let bestDist = Infinity;
          let bestNormal: THREE.Vector3 | null = null;
          let bestPoint: THREE.Vector3 | null = null;
          for (const mc of meshColliders) {
            // Let BVH handle world-space raycasting directly on the mesh
            const intersects = raycaster.intersectObject(mc, false);
            if (intersects.length > 0) {
              const hit = intersects[0];
              const pointWorld = hit.point;
              const distHit = hit.distance;
              if (distHit < bestDist) {
                bestDist = distHit;
                const normal = hit.face?.normal.clone() || new THREE.Vector3();
                normal.transformDirection(mc.matrixWorld).normalize();
                bestNormal = normal;
                bestPoint = pointWorld;
              }
            }
          }
          if (bestPoint && bestNormal) {
            this.positions[i] = bestPoint.x + bestNormal.x * 1e-3;
            this.positions[i + 1] = bestPoint.y + bestNormal.y * 1e-3;
            this.positions[i + 2] = bestPoint.z + bestNormal.z * 1e-3;
            const vdotn = this.velocities[i] * bestNormal.x + this.velocities[i + 1] * bestNormal.y + this.velocities[i + 2] * bestNormal.z;
            this.velocities[i] = (this.velocities[i] - 2 * vdotn * bestNormal.x) * restitution;
            this.velocities[i + 1] = (this.velocities[i + 1] - 2 * vdotn * bestNormal.y) * restitution;
            this.velocities[i + 2] = (this.velocities[i + 2] - 2 * vdotn * bestNormal.z) * restitution;
          }
        }
      }

      // Reseed only at inlet if out of tunnel bounds
      const x = this.positions[i];
      const y = this.positions[i + 1];
      const z = this.positions[i + 2];
      if (x < min.x || x > max.x || y < min.y || y > max.y || z < min.z || z > max.z) {
        this.placeOnInlet(i, /*distributeAlongLength=*/ false);
        // Reset velocity toward wind
        this.velocities[i] = wind.x;
        this.velocities[i + 1] = is2D ? 0 : wind.y;
        this.velocities[i + 2] = wind.z;
      }
    }
    this.geometry.attributes.position.needsUpdate = true;
  }

  private seedParticles() {
    this.bounds = this.tunnel.getBounds();
    // Initialize along tunnel length to avoid initial "sheet"
    for (let i = 0; i < this.positions.length; i += 3) {
      this.placeOnInlet(i, /*distributeAlongLength=*/ true);
      // initial velocity toward wind
      this.velocities[i] = this.windVector.x;
      this.velocities[i + 1] = this.tunnelConfig.dimension === '2D' ? 0 : this.windVector.y;
      this.velocities[i + 2] = this.windVector.z;
    }
    this.geometry.setAttribute('position', new THREE.BufferAttribute(this.positions, 3));
  }

  private placeOnInlet(idx: number, distributeAlongLength: boolean = false) {
    const min = this.bounds.min;
    const max = this.bounds.max;
    const is2D = this.tunnelConfig.dimension === '2D';

    const y = is2D ? 0 : this.randomBetween(min.y, max.y);
    const z = this.randomBetween(min.z, max.z);

    const windX = this.windVector.x;
    const xInlet = windX >= 0 ? min.x : max.x;
    this.positions[idx] = xInlet;
    this.positions[idx + 1] = y;
    this.positions[idx + 2] = z;

    if (distributeAlongLength) {
      // Offset inside the tunnel along +X or -X only, to create continuous stream
      const lengthX = max.x - min.x;
      const offset = this.randomBetween(0, lengthX);
      this.positions[idx] += (windX >= 0 ? 1 : -1) * offset;
      // Clamp to bounds just in case
      this.positions[idx] = THREE.MathUtils.clamp(this.positions[idx], min.x, max.x);
    }
  }

  // dominant axis no longer used; inlet is always X-plane

  private computeWindVector(): THREE.Vector3 {
    const { speed, azimuthDeg, elevationDeg } = this.windConfig;
    const az = THREE.MathUtils.degToRad(azimuthDeg);
    const el = THREE.MathUtils.degToRad(elevationDeg);
    const dir = new THREE.Vector3(
      Math.cos(el) * Math.cos(az),
      Math.sin(el),
      Math.cos(el) * Math.sin(az),
    ).normalize();
    return dir.multiplyScalar(speed);
  }

  private randomBetween(min: number, max: number) {
    return min + (max - min) * this.rng();
  }

  private createMulberry32(seed: number) {
    // Deterministic PRNG for repeatability
    let t = seed >>> 0;
    return function () {
      t += 0x6D2B79F5;
      let r = Math.imul(t ^ (t >>> 15), 1 | t);
      r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
      return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
    };
  }
}

class ModelManager {
  public group: THREE.Group;
  private current: THREE.Object3D | null = null;
  private loader = new GLTFLoader();
  private baseScale = 1;
  private userScale = 1;
  private localCollisionSphere: THREE.Sphere | null = null;
  private meshColliders: THREE.Mesh[] = [];

  constructor() {
    this.group = new THREE.Group();
    this.setDefaultSphere();
  }

  async loadGLTFFromFile(file: File) {
    const arrayBuffer = await file.arrayBuffer();
    const blob = new Blob([arrayBuffer]);
    const url = URL.createObjectURL(blob);
    try {
      const gltf = await this.loader.loadAsync(url);
      this.replaceModel(gltf.scene);
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  setDefaultSphere() {
    const geom = new THREE.SphereGeometry(0.5, 32, 16);
    const mat = new THREE.MeshStandardMaterial({ color: 0x3399ff, roughness: 0.6, metalness: 0.0 });
    const mesh = new THREE.Mesh(geom, mat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    this.replaceModel(mesh);
  }

  setRotationEuler(xDeg: number, yDeg: number, zDeg: number) {
    if (!this.current) return;
    this.current.rotation.set(
      THREE.MathUtils.degToRad(xDeg),
      THREE.MathUtils.degToRad(yDeg),
      THREE.MathUtils.degToRad(zDeg),
    );
  }

  setScaleUniform(scale: number) {
    this.userScale = Math.max(0.001, scale);
    this.group.scale.setScalar(this.baseScale * this.userScale);
  }

  getCurrent(): THREE.Object3D | null {
    return this.current;
  }

  getColliderObject(): THREE.Object3D | null {
    return this.group;
  }

  getWorldCollisionSphere(): THREE.Sphere | null {
    if (!this.localCollisionSphere) return null;
    const worldSphere = this.localCollisionSphere.clone();
    // center in world
    worldSphere.center = this.group.localToWorld(worldSphere.center);
    // uniform scale
    const s = new THREE.Vector3();
    this.group.getWorldScale(s);
    worldSphere.radius *= s.x;
    return worldSphere;
  }

  getMeshColliders(): THREE.Mesh[] { return this.meshColliders; }

  private replaceModel(obj: THREE.Object3D) {
    this.group.clear();
    this.current = obj;
    // Center and scale to reasonable size
    // First, compute center in local space (independent of group scale)
    obj.updateWorldMatrix(true, true);
    const localBox = new THREE.Box3().setFromObject(obj);
    const size = new THREE.Vector3();
    localBox.getSize(size);
    const maxDim = Math.max(size.x, size.y, size.z);
    const center = localBox.getCenter(new THREE.Vector3());
    obj.position.sub(center);
    // After recenter, update transforms and compute local collision sphere BEFORE adding to group
    obj.updateWorldMatrix(true, true);
    this.localCollisionSphere = this.computeLocalCollisionSphere(obj);
    // Cleanup old colliders
    this.meshColliders.forEach((m) => {
      if (m.parent) m.parent.remove(m);
      m.geometry.dispose();
      if (Array.isArray(m.material)) m.material.forEach((mm) => mm.dispose());
      else m.material.dispose();
    });
    this.meshColliders = this.buildMeshColliders(obj);
    // Set new base scale on the pivot group
    this.baseScale = 1 / Math.max(maxDim, 1e-6);
    this.group.scale.setScalar(this.baseScale * this.userScale);
    this.group.add(obj);
  }

  private computeLocalCollisionSphere(root: THREE.Object3D): THREE.Sphere {
    // Aggregate child mesh bounding spheres (in root-local space)
    const spheres: THREE.Sphere[] = [];
    root.updateWorldMatrix(true, true);
    root.traverse((child) => {
      const mesh = child as THREE.Mesh;
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const geom = (mesh && (mesh as any).geometry) as THREE.BufferGeometry | undefined;
      if (!geom) return;
      if (!geom.boundingSphere) {
        geom.computeBoundingSphere();
      }
      if (!geom.boundingSphere) return;
      const localSphere = geom.boundingSphere.clone();
      const mat = mesh.matrixWorld.clone();
      // Convert world center back to root-local space by applying inverse of root matrixWorld
      const invRoot = new THREE.Matrix4().copy(root.matrixWorld).invert();
      mat.premultiply(invRoot);
      // Extract uniform-ish max scale
      const sx = new THREE.Vector3(mat.elements[0], mat.elements[1], mat.elements[2]).length();
      const sy = new THREE.Vector3(mat.elements[4], mat.elements[5], mat.elements[6]).length();
      const sz = new THREE.Vector3(mat.elements[8], mat.elements[9], mat.elements[10]).length();
      const sMax = Math.max(sx, sy, sz);
      // Transform center
      localSphere.center.applyMatrix4(mat);
      localSphere.radius *= sMax;
      spheres.push(localSphere);
    });
    if (spheres.length === 0) {
      // Fallback
      const b = new THREE.Box3().setFromObject(root);
      const s = new THREE.Sphere();
      b.getBoundingSphere(s);
      return s;
    }
    // Expand a sphere to include all parts (Ritter-like for spheres)
    let result = spheres[0].clone();
    for (let i = 1; i < spheres.length; i++) {
      const sp = spheres[i];
      const to = new THREE.Vector3().subVectors(sp.center, result.center);
      const dist = to.length();
      if (dist + sp.radius <= result.radius) continue; // already inside
      if (dist + result.radius <= sp.radius) {
        // sp fully contains result
        result.center.copy(sp.center);
        result.radius = sp.radius;
      } else {
        // merge
        const newRadius = (result.radius + dist + sp.radius) * 0.5;
        const shift = (newRadius - result.radius) / (dist || 1);
        result.center.add(to.multiplyScalar(shift));
        result.radius = newRadius;
      }
    }
    return result;
  }

  private buildMeshColliders(root: THREE.Object3D): THREE.Mesh[] {
    const invRoot = new THREE.Matrix4().copy(root.matrixWorld).invert();
    const meshes: THREE.Mesh[] = [];
    const geometries: THREE.BufferGeometry[] = [];
    root.traverse((child) => {
      const mesh = child as THREE.Mesh;
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const geom = (mesh && (mesh as any).geometry) as THREE.BufferGeometry | undefined;
      if (!geom) return;
      const g = geom.clone();
      const mat = mesh.matrixWorld.clone();
      g.applyMatrix4(mat.premultiply(invRoot));
      geometries.push(g);
    });
    if (geometries.length === 0) return meshes;
    const merged = mergeGeometries(geometries, false);
    if (merged) {
      const collider = new THREE.Mesh(merged, new THREE.MeshBasicMaterial());
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      (collider.geometry as any).boundsTree = new MeshBVH(merged as any);
      collider.visible = false;
      // Attach collider under the rotating root so it follows rotation/scale
      root.add(collider);
      meshes.push(collider);
    } else {
      // Fallback: per-piece colliders
      for (const g of geometries) {
        const collider = new THREE.Mesh(g, new THREE.MeshBasicMaterial());
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        (collider.geometry as any).boundsTree = new MeshBVH(g as any);
        collider.visible = false;
        root.add(collider);
        meshes.push(collider);
      }
    }
    return meshes;
  }
}

// Application setup
const appDiv = document.getElementById('app') as HTMLDivElement;
const canvas = document.createElement('canvas');
appDiv.appendChild(canvas);

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0e0e12);

const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 200);
camera.position.set(4, 2.5, 6);
scene.add(camera);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

// Lights
const hemi = new THREE.HemisphereLight(0xffffff, 0x223344, 0.6);
scene.add(hemi);
const dir = new THREE.DirectionalLight(0xffffff, 0.8);
dir.position.set(5, 8, 5);
dir.castShadow = true;
scene.add(dir);

// Floor grid for reference
const grid = new THREE.GridHelper(20, 20, 0x333333, 0x222222);
scene.add(grid);

// Initial configs
const tunnelConfig: TunnelConfig = {
  width: 6,
  height: 3,
  length: 12,
  dimension: '3D',
};

const windConfig: WindConfig = {
  speed: 2.0,
  azimuthDeg: 0,
  elevationDeg: 0,
};

const particleConfig: ParticleConfig = {
  count: 20000,
  size: 0.03,
  jitter: 0.5,
};

// Tunnel
const tunnel = new WindTunnelBox(tunnelConfig);
scene.add(tunnel.group);

// Wind arrow
const windDirVec = new THREE.Vector3();
const windArrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, 0), 2, 0xff9933);
scene.add(windArrow);

function updateWindArrow() {
  const az = THREE.MathUtils.degToRad(windConfig.azimuthDeg);
  const el = THREE.MathUtils.degToRad(windConfig.elevationDeg);
  windDirVec.set(
    Math.cos(el) * Math.cos(az),
    Math.sin(el),
    Math.cos(el) * Math.sin(az),
  ).normalize();
  windArrow.setDirection(windDirVec);
  windArrow.setLength(2 + windConfig.speed * 0.3);
}
updateWindArrow();

// Particles
let particles = new ParticleSystem(tunnel, tunnelConfig, particleConfig, windConfig);
scene.add(particles.points);

// Models
const models = new ModelManager();
scene.add(models.group);

// UI
const gui = new GUI({ title: 'Wind Tunnel' });
const stats = new Stats();
stats.showPanel(0);
stats.dom.style.position = 'absolute';
stats.dom.style.left = '8px';
stats.dom.style.top = '8px';
document.body.appendChild(stats.dom);

const state = {
  paused: false,
  modelScale: 1,
  modelRotX: 0,
  modelRotY: 0,
  modelRotZ: 0,
};

const fSim = gui.addFolder('Simulation');
fSim.add(state, 'paused').name('Paused');

const fTunnel = gui.addFolder('Tunnel');
fTunnel.add(tunnelConfig, 'width', 1, 20, 0.1).onChange(() => {
  tunnel.updateConfig({ width: tunnelConfig.width });
  particles.updateConfigs({ width: tunnelConfig.width });
});
fTunnel.add(tunnelConfig, 'height', 0.5, 20, 0.1).onChange(() => {
  tunnel.updateConfig({ height: tunnelConfig.height });
  particles.updateConfigs({ height: tunnelConfig.height });
});
fTunnel.add(tunnelConfig, 'length', 1, 40, 0.1).onChange(() => {
  tunnel.updateConfig({ length: tunnelConfig.length });
  particles.updateConfigs({ length: tunnelConfig.length });
});
fTunnel.add(tunnelConfig, 'dimension', ['2D', '3D']).name('Mode').onChange(() => {
  particles.updateConfigs({ dimension: tunnelConfig.dimension });
});

const fWind = gui.addFolder('Wind');
fWind.add(windConfig, 'speed', 0, 10, 0.1).name('Speed').onChange(() => {
  particles.updateConfigs(undefined, undefined, { speed: windConfig.speed });
  updateWindArrow();
});
fWind.add(windConfig, 'azimuthDeg', -180, 180, 1).name('Azimuth').onChange(() => {
  particles.updateConfigs(undefined, undefined, { azimuthDeg: windConfig.azimuthDeg });
  updateWindArrow();
});
fWind.add(windConfig, 'elevationDeg', -89, 89, 1).name('Elevation').onChange(() => {
  particles.updateConfigs(undefined, undefined, { elevationDeg: windConfig.elevationDeg });
  updateWindArrow();
});

const fParticles = gui.addFolder('Particles');
fParticles.add(particleConfig, 'count', 100, 100000, 100).name('Count').onFinishChange(() => {
  particles.updateConfigs(undefined, { count: particleConfig.count });
});
fParticles.add(particleConfig, 'size', 0.005, 0.2, 0.005).name('Size').onChange(() => {
  particles.updateConfigs(undefined, { size: particleConfig.size });
});
fParticles.add(particleConfig, 'jitter', 0, 5, 0.05).name('Jitter');
fParticles.add({ reseed: () => particles.reseed() }, 'reseed').name('Reseed');

const fCollide = gui.addFolder('Collisions');
const collideState = { enabled: true, restitution: 0.3, method: 'Mesh' as 'Mesh' | 'Sphere' };
fCollide.add(collideState, 'enabled').name('Model collisions');
fCollide.add(collideState, 'method', ['Mesh', 'Sphere']).name('Collider');
fCollide.add(collideState, 'restitution', 0, 1, 0.05).name('Restitution');

const fInteract = gui.addFolder('Particle Interactions');
const interactionState = {
  enabled: false,
  radius: 0.2,
  strength: 1.0,
  maxNeighbors: 8,
};
fInteract.add(interactionState, 'enabled').name('Enable');
fInteract.add(interactionState, 'radius', 0.05, 0.8, 0.01).name('Radius');
fInteract.add(interactionState, 'strength', 0, 5, 0.05).name('Strength');
fInteract.add(interactionState, 'maxNeighbors', 1, 32, 1).name('Max neighbors');

const fModel = gui.addFolder('Model');
fModel.add(state, 'modelScale', 0.1, 5, 0.01).name('Scale').onChange(() => {
  models.setScaleUniform(state.modelScale);
});
fModel.add(state, 'modelRotX', -180, 180, 1).name('Rot X').onChange(() => {
  models.setRotationEuler(state.modelRotX, state.modelRotY, state.modelRotZ);
});
fModel.add(state, 'modelRotY', -180, 180, 1).name('Rot Y').onChange(() => {
  models.setRotationEuler(state.modelRotX, state.modelRotY, state.modelRotZ);
});
fModel.add(state, 'modelRotZ', -180, 180, 1).name('Rot Z').onChange(() => {
  models.setRotationEuler(state.modelRotX, state.modelRotY, state.modelRotZ);
});
fModel.add({ resetSphere: () => models.setDefaultSphere() }, 'resetSphere').name('Use Sphere');

// File input + visible button for model loading
const fileInput = document.createElement('input');
fileInput.type = 'file';
fileInput.accept = '.gltf,.glb';
fileInput.style.display = 'none';
document.body.appendChild(fileInput);

const loadBtn = document.createElement('button');
loadBtn.textContent = 'Load Model (.glb/.gltf)';
loadBtn.style.position = 'fixed';
loadBtn.style.right = '16px';
loadBtn.style.bottom = '16px';
loadBtn.style.padding = '10px 14px';
loadBtn.style.borderRadius = '8px';
loadBtn.style.border = '1px solid #444';
loadBtn.style.background = '#1f1f25';
loadBtn.style.color = '#fff';
loadBtn.style.fontFamily = 'system-ui, sans-serif';
loadBtn.style.cursor = 'pointer';
loadBtn.style.zIndex = '50';
loadBtn.title = 'Browse for a .glb or .gltf file to load';
document.body.appendChild(loadBtn);

loadBtn.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', async () => {
  const file = fileInput.files?.[0];
  if (file) {
    await models.loadGLTFFromFile(file);
  }
});

// Resize handling
window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// Animation loop
const clock = new THREE.Clock();
function animate() {
  stats.begin();
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 1 / 30); // clamp for stability
  if (!state.paused) {
    particles.update(
      dt,
      models.getColliderObject(),
      collideState.enabled,
      collideState.restitution,
      interactionState.enabled,
      interactionState.radius,
      interactionState.strength,
      interactionState.maxNeighbors,
    );
  }
  controls.update();
  renderer.render(scene, camera);
  stats.end();
}
animate();


