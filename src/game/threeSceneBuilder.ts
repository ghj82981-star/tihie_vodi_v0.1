import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { TILE, TopDownWorld, WorldProp, isWaterTile } from './topDownWorld';
import { BoatSpec, Country, GraphicsQuality, GroundTile, HouseState, Season, TreeStyle, WaterBody } from './types';
import {
  makeFiberglassHullPair,
  makeMarineTeakPair,
  makeReliefBarkPair,
  makeReliefShinglePair,
  makeReliefStonePair,
  makeReliefWoodPlankPair,
} from './proceduralPBR';
export {
  buildHouseInterior3D,
  HOUSE_INTERIOR_OFFSET,
  HOUSE_HALF_W,
  HOUSE_HALF_D,
  HOUSE_HEIGHT,
  HOUSE_WALK_X,
  HOUSE_WALK_Z,
  HOUSE_ELEV_Z,
  type HouseInteriorRig,
  type HouseMoodMode,
} from './houseInteriorBuilder';

export const WORLD_UNIT = 1 / TILE; // 1 tile (16 px) = 1.0 3D meter

interface QualityBudget {
  terrainStep: number;
  terrainBump: boolean;
  terrainShadows: boolean;
  waterSegX: number;
  waterSegZ: number;
  waterMode: 'lite' | 'medium' | 'high';
  skyMode: 'lite' | 'medium' | 'high';
  trees: number;
  rocks: number;
  reeds: number;
  lilies: number;
  tufts: number;
  motes: number;
  clouds: number;
  birds: number;
  lanternLights: number;
  shadows: boolean;
  mountainCount: number;
  decorCount: number;
}

const QUALITY_BUDGETS: Record<GraphicsQuality, QualityBudget> = {
  low: {
    terrainStep: 3,
    terrainBump: false,
    terrainShadows: false,
    waterSegX: 24,
    waterSegZ: 18,
    waterMode: 'lite',
    skyMode: 'lite',
    trees: 170,
    rocks: 65,
    reeds: 60,
    lilies: 36,
    tufts: 100,
    motes: 0,
    clouds: 6,
    birds: 3,
    lanternLights: 0,
    shadows: false,
    mountainCount: 20,
    decorCount: 14,
  },
  medium: {
    terrainStep: 2,
    terrainBump: false,
    terrainShadows: false,
    waterSegX: 34,
    waterSegZ: 24,
    waterMode: 'medium',
    skyMode: 'medium',
    trees: 210,
    rocks: 80,
    reeds: 85,
    lilies: 50,
    tufts: 110,
    motes: 14,
    clouds: 7,
    birds: 4,
    lanternLights: 0,
    shadows: true,
    mountainCount: 22,
    decorCount: 16,
  },
  high: {
    terrainStep: 2,
    terrainBump: true,
    terrainShadows: true,
    waterSegX: 68,
    waterSegZ: 52,
    waterMode: 'high',
    skyMode: 'high',
    trees: 600,
    rocks: 200,
    reeds: 230,
    lilies: 140,
    tufts: 400,
    motes: 105,
    clouds: 14,
    birds: 5,
    lanternLights: 4,
    shadows: true,
    mountainCount: 34,
    decorCount: 32,
  },
};

export function detectSoftwareGl(): boolean {
  try {
    const gl = document.createElement('canvas').getContext('webgl2');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return false;
  }
}

export function getTerrainHeightAtTile(world: TopDownWorld, tx: number, ty: number): number {
  const cx = Math.max(0, Math.min(world.cols - 1, Math.floor(tx)));
  const cy = Math.max(0, Math.min(world.rows - 1, Math.floor(ty)));
  const idx = cy * world.cols + cx;
  const t = world.tiles[idx] as GroundTile;
  const sd = world.shoreDist ? world.shoreDist[idx] : 0;
  const maxSd = Math.max(1, world.maxShoreDist || 1);
  const depthNorm = Math.min(1, sd / maxSd);

  // Clear sunken pond/river basin: always strictly below waterLevel (0.0m), ranging roughly -1.0m to -4.0m
  if (t === GroundTile.WATER_DEEP) return -2.8 - depthNorm * 1.2;
  if (t === GroundTile.WATER_MID) return -1.8 - depthNorm * 1.0;
  if (t === GroundTile.WATER_SHALLOW) return -1.05 - Math.min(0.45, depthNorm * 0.6);
  // Keep bed submerged underneath the pier so ground triangles never poke through planks or water
  if (t === GroundTile.PIER_PLANK || t === GroundTile.PIER_EDGE || t === GroundTile.BRIDGE_POST) {
    return -1.35;
  }
  if (t === GroundTile.SAND) return 0.16;
  if (t === GroundTile.PATH) return 0.28;
  // Flat, gentle meadow with minimal hills so ground never blocks view of the pond
  const ripple =
    Math.sin(tx * 0.11 + ty * 0.08) * 0.045 +
    Math.cos(tx * 0.06 - ty * 0.1) * 0.035;
  return 0.3 + Math.max(0, ripple);
}

export function getWalkSurfaceY(world: TopDownWorld, wx: number, wy: number): number {
  const tx = wx / TILE;
  const ty = wy / TILE;
  const t =
    world.tiles[
      Math.max(0, Math.min(world.rows - 1, Math.floor(ty))) * world.cols +
        Math.max(0, Math.min(world.cols - 1, Math.floor(tx)))
    ] as GroundTile;
  if (t === GroundTile.PIER_PLANK || t === GroundTile.PIER_EDGE) return 0.58;
  if (isWaterTile(t)) return 0.06;
  return getTerrainHeightAtTile(world, tx, ty);
}

function makeWoodTexture(baseHex: string, darkHex: string, plankGap = 32): THREE.CanvasTexture {
  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = baseHex;
  ctx.fillRect(0, 0, size, size);
  ctx.strokeStyle = darkHex;
  for (let i = 0; i < 36; i++) {
    ctx.globalAlpha = 0.1 + (i % 3) * 0.06;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    const y = (i * 7.2) % size;
    ctx.moveTo(0, y);
    ctx.bezierCurveTo(85, y + ((i % 2) * 4 - 2), 170, y - ((i % 2) * 4 - 2), size, y);
    ctx.stroke();
  }
  ctx.globalAlpha = 0.34;
  ctx.fillStyle = darkHex;
  const step = Math.max(24, plankGap * 2);
  for (let y = 0; y < size; y += step) {
    ctx.fillRect(0, y, size, 3);
    ctx.fillStyle = 'rgba(255,230,190,0.09)';
    ctx.fillRect(0, y + 3, size, 2);
    ctx.fillStyle = darkHex;
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = 4;
  return tex;
}

function makeShingleTexture(baseHex: string, darkHex: string): THREE.CanvasTexture {
  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = baseHex;
  ctx.fillRect(0, 0, size, size);
  for (let row = 0; row < 12; row++) {
    const y = row * (size / 12);
    const sh = size / 12;
    const off = (row % 2) * 24;
    for (let x = -24; x < size + 24; x += 48) {
      const shade = ((row * 7 + x) % 3) * 0.05;
      ctx.fillStyle = `rgba(0,0,0,${shade})`;
      ctx.fillRect(x + off, y, 48, sh);
    }
    ctx.strokeStyle = darkHex;
    ctx.lineWidth = 2.2;
    ctx.globalAlpha = 0.4;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(size, y);
    ctx.stroke();
    for (let x = off; x < size; x += 48) {
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x, y + sh);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2.5, 2.5);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = 4;
  return tex;
}

function makeGroundTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#f0f1ed';
  ctx.fillRect(0, 0, 512, 512);
  // Soft painterly moss & sunlit meadow patches (neutral luminance so all 4 seasons tint cleanly)
  for (let i = 0; i < 190; i++) {
    const x = (i * 197 + (i % 7) * 31) % 512;
    const y = (i * 113 + (i % 5) * 47) % 512;
    const r = 14 + (i % 34);
    const v = 212 + (i % 36);
    const warm = i % 3 === 0 ? 6 : 0;
    ctx.fillStyle = `rgba(${v + warm},${v + 2},${v - 6},0.18)`;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }
  // Clustered clover-leaf speckles
  for (let i = 0; i < 240; i++) {
    const cx = (i * 139 + 19) % 512;
    const cy = (i * 83 + 41) % 512;
    const v = 186 + (i % 28);
    ctx.fillStyle = `rgba(${v - 4},${v + 6},${v - 8},0.28)`;
    for (let k = 0; k < 3; k++) {
      ctx.beginPath();
      ctx.arc(cx + Math.cos(k * 2.1) * 3.5, cy + Math.sin(k * 2.1) * 3.5, 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  // Rich angled grass-blade micro strokes (light & shadow blades for tactile depth)
  for (let i = 0; i < 4200; i++) {
    const x = (i * 73 + (i >> 3) * 29) % 512;
    const y = (i * 41 + (i >> 2) * 53) % 512;
    const lean = ((i % 7) - 3) * 0.45;
    const h = 4 + (i % 6);
    const v = i % 5 === 0 ? 248 : 182 + (i % 48);
    ctx.strokeStyle = `rgba(${v},${v + 2},${v - 5},0.55)`;
    ctx.lineWidth = i % 4 === 0 ? 1.8 : 1.1;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + lean * 1.4, y - h);
    ctx.stroke();
  }
  // Subtle wildflower micro-dots (soft white/ivory specks)
  for (let i = 0; i < 55; i++) {
    const fx = (i * 223 + 37) % 512;
    const fy = (i * 151 + 71) % 512;
    ctx.fillStyle = i % 2 === 0 ? 'rgba(255,253,240,0.45)' : 'rgba(248,236,188,0.35)';
    ctx.beginPath();
    ctx.arc(fx, fy, 1.8 + (i % 2) * 0.8, 0, Math.PI * 2);
    ctx.fill();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(34, 34);
  tex.anisotropy = 4;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeBarkTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#ddd7ce';
  ctx.fillRect(0, 0, 256, 256);
  // Deep vertical bark fissures + sunlit ridges
  for (let x = 0; x < 256; x += 6) {
    const v = 148 + ((x * 31) % 72);
    ctx.fillStyle = `rgb(${v},${v - 4},${v - 10})`;
    ctx.fillRect(x, 0, 4 + (x % 3), 256);
    ctx.fillStyle = 'rgba(32, 24, 18, 0.36)';
    ctx.fillRect(x + 4, (x * 19) % 90, 2, 74 + (x % 44));
    ctx.fillRect(x + 1, ((x * 43) % 160), 1.5, 48 + (x % 26));
  }
  // Subtle horizontal ring striations (adds huge realism to palm trunks & birch!)
  for (let y = 0; y < 256; y += 14) {
    ctx.fillStyle = 'rgba(42, 32, 24, 0.22)';
    ctx.fillRect(0, y, 256, 3);
    ctx.fillStyle = 'rgba(248, 242, 230, 0.14)';
    ctx.fillRect(0, y + 3, 256, 2);
  }
  // Tiny moss/lichen flecks
  for (let i = 0; i < 45; i++) {
    const mx = (i * 89) % 256;
    const my = (i * 67) % 256;
    ctx.fillStyle = i % 2 === 0 ? 'rgba(92, 118, 72, 0.18)' : 'rgba(195, 200, 175, 0.16)';
    ctx.beginPath();
    ctx.arc(mx, my, 3 + (i % 4), 0, Math.PI * 2);
    ctx.fill();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(1, 2);
  tex.anisotropy = 4;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeStoneTexture(): THREE.CanvasTexture {
  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#999792';
  ctx.fillRect(0, 0, size, size);
  for (let row = 0; row < 8; row++) {
    const y = row * 32 + 2;
    const off = (row % 2) * 28;
    for (let col = -1; col < 5; col++) {
      const x = col * 64 + off + ((row * 13 + col * 7) % 8);
      const w = 54 + ((row * 5 + col * 11) % 8);
      const v = 165 + ((row * 19 + col * 29 + 99) % 58);
      ctx.fillStyle = `rgb(${v},${v - 2},${v - 6})`;
      ctx.fillRect(x, y, w, 26);
      ctx.fillStyle = 'rgba(0,0,0,0.16)';
      ctx.fillRect(x, y + 22, w, 4);
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.anisotropy = 4;
  return tex;
}

function makeGlowSpriteTexture(innerHex: string, midHex: string): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  const g = ctx.createRadialGradient(64, 64, 2, 64, 64, 62);
  g.addColorStop(0, innerHex);
  g.addColorStop(0.28, midHex);
  g.addColorStop(1, 'rgba(255,220,150,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeContactShadowTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d')!;
  const g = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
  g.addColorStop(0, 'rgba(0,0,0,0.45)');
  g.addColorStop(0.55, 'rgba(0,0,0,0.18)');
  g.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function createWorldLabelSprite(text: string, accentHex: string): THREE.Sprite {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 96;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 512, 96);

  // Auto-fit font size & pill width so long Cyrillic signs NEVER clip outside the border!
  let fontSize = 36;
  ctx.font = `bold ${fontSize}px "Rubik", system-ui, -apple-system, sans-serif`;
  while (fontSize > 18 && ctx.measureText(text).width > 432) {
    fontSize -= 2;
    ctx.font = `bold ${fontSize}px "Rubik", system-ui, -apple-system, sans-serif`;
  }
  const textW = ctx.measureText(text).width;
  const boxW = Math.min(488, Math.max(180, textW + 64));
  const boxX = (512 - boxW) / 2;

  ctx.fillStyle = 'rgba(20, 16, 12, 0.88)';
  ctx.beginPath();
  ctx.roundRect(boxX, 12, boxW, 72, 16);
  ctx.fill();
  ctx.lineWidth = 5;
  ctx.strokeStyle = accentHex;
  ctx.stroke();

  ctx.fillStyle = '#faf3e3';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 256, 49);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  const mat = new THREE.SpriteMaterial({
    map: tex,
    transparent: true,
    depthTest: true,
    depthWrite: false,
  });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(4.0, 0.75, 1);
  return sprite;
}

function applyUniformBoxUVs(geo: THREE.BufferGeometry, tileMeters = 2.0): void {
  const pos = geo.getAttribute('position');
  const norm = geo.getAttribute('normal');
  if (!pos || !norm) return;
  const uvs = new Float32Array(pos.count * 2);
  const inv = 1 / Math.max(0.25, tileMeters);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const ax = Math.abs(norm.getX(i));
    const ay = Math.abs(norm.getY(i));
    const az = Math.abs(norm.getZ(i));
    if (ay >= ax && ay >= az) {
      uvs[i * 2] = x * inv;
      uvs[i * 2 + 1] = z * inv;
    } else if (ax >= az) {
      uvs[i * 2] = z * inv;
      uvs[i * 2 + 1] = y * inv;
    } else {
      uvs[i * 2] = x * inv;
      uvs[i * 2 + 1] = y * inv;
    }
  }
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
}

function createGabledRoofGeometry(width: number, depth: number, height: number, overhang = 0.45): THREE.BufferGeometry {
  const hw = width / 2 + overhang;
  const shape = new THREE.Shape();
  shape.moveTo(-hw, 0);
  shape.lineTo(0, height);
  shape.lineTo(hw, 0);
  shape.lineTo(hw - 0.14, -0.12);
  shape.lineTo(0, height - 0.16);
  shape.lineTo(-hw + 0.14, -0.12);
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: depth + overhang * 2,
    bevelEnabled: false,
  });
  geo.translate(0, 0, -(depth + overhang * 2) / 2);
  geo.computeVertexNormals();
  applyUniformBoxUVs(geo, 2.2);
  return geo;
}

function normalizeForMerge(g: THREE.BufferGeometry): THREE.BufferGeometry {
  const out = g.index ? g.toNonIndexed() : g.clone();
  if (!out.getAttribute('normal')) out.computeVertexNormals();
  return out;
}

function buildTreeCanopyGeometry(style: TreeStyle): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  if (style === 'pine') {
    // Lush 4-tier Nordic spruce with alternating branch angles (1 InstancedMesh draw call!)
    const t1 = new THREE.ConeGeometry(1.88, 1.9, 8);
    t1.translate(0, -0.75, 0);
    const t2 = new THREE.ConeGeometry(1.52, 1.85, 8);
    t2.rotateY(0.39);
    t2.translate(0, 0.35, 0);
    const t3 = new THREE.ConeGeometry(1.12, 1.7, 8);
    t3.rotateY(0.78);
    t3.translate(0, 1.38, 0);
    const t4 = new THREE.ConeGeometry(0.68, 1.5, 7);
    t4.rotateY(0.2);
    t4.translate(0, 2.35, 0);
    parts.push(t1, t2, t3, t4);
  } else if (style === 'cypress') {
    const t1 = new THREE.ConeGeometry(0.95, 2.6, 8);
    t1.translate(0, -0.2, 0);
    const t2 = new THREE.ConeGeometry(0.75, 2.4, 8);
    t2.rotateY(0.4);
    t2.translate(0, 1.3, 0);
    const t3 = new THREE.ConeGeometry(0.45, 1.7, 7);
    t3.translate(0, 2.6, 0);
    parts.push(t1, t2, t3);
  } else if (style === 'palm') {
    // Lush 9-frond arching feathered tropical palm + tucked coconut cluster!
    for (let i = 0; i < 9; i++) {
      const a = (i / 9) * Math.PI * 2;
      const isUpper = i % 2 === 0;
      const lift = isUpper ? 0.24 : -0.02;
      const seg1 = new THREE.ConeGeometry(0.46, 1.25, 4);
      seg1.scale(1.15, 1.0, 0.13);
      seg1.rotateX(isUpper ? Math.PI * 0.34 : Math.PI * 0.44);
      seg1.translate(0, 0.22 + lift, 0.56);
      seg1.rotateY(a);

      const seg2 = new THREE.ConeGeometry(0.48, 1.38, 4);
      seg2.scale(1.08, 1.0, 0.11);
      seg2.rotateX(isUpper ? Math.PI * 0.56 : Math.PI * 0.66);
      seg2.translate(0, 0.04 + lift, 1.46);
      seg2.rotateY(a);

      const seg3 = new THREE.ConeGeometry(0.32, 0.96, 4);
      seg3.scale(1.0, 1.0, 0.09);
      seg3.rotateX(isUpper ? Math.PI * 0.78 : Math.PI * 0.88);
      seg3.translate(0, -0.42 + lift, 2.18);
      seg3.rotateY(a);
      parts.push(seg1, seg2, seg3);
    }
    const crown = new THREE.IcosahedronGeometry(0.46, 1);
    crown.translate(0, 0.08, 0);
    parts.push(crown);
    // Small coconut cluster nestled right under fronds
    for (let k = 0; k < 3; k++) {
      const ca = (k / 3) * Math.PI * 2 + 0.4;
      const nut = new THREE.IcosahedronGeometry(0.16, 0);
      nut.translate(Math.cos(ca) * 0.24, -0.18, Math.sin(ca) * 0.24);
      parts.push(nut);
    }
  } else if (style === 'bamboo') {
    const p1 = new THREE.IcosahedronGeometry(0.76, 1);
    p1.translate(0.28, 0.32, 0);
    const p2 = new THREE.IcosahedronGeometry(0.68, 1);
    p2.translate(-0.25, -0.08, 0.25);
    const p3 = new THREE.IcosahedronGeometry(0.6, 1);
    p3.translate(0, 0.88, -0.18);
    parts.push(p1, p2, p3);
  } else if (style === 'cactus') {
    const arm1 = new THREE.CylinderGeometry(0.18, 0.2, 1.0, 6);
    arm1.rotateZ(Math.PI / 2);
    arm1.translate(0.48, -0.35, 0);
    const arm1Up = new THREE.CylinderGeometry(0.17, 0.19, 0.9, 6);
    arm1Up.translate(0.92, 0.08, 0);
    const arm2 = new THREE.CylinderGeometry(0.17, 0.19, 0.78, 6);
    arm2.rotateZ(-Math.PI / 2);
    arm2.translate(-0.42, -0.05, 0);
    const arm2Up = new THREE.CylinderGeometry(0.16, 0.18, 0.72, 6);
    arm2Up.translate(-0.78, 0.3, 0);
    parts.push(arm1, arm1Up, arm2, arm2Up);
  } else {
    // Organic rounded multi-cluster broadleaf crown (smoother Icosahedron clusters!)
    const c1 = new THREE.IcosahedronGeometry(1.16, 1);
    c1.translate(0, 0.28, 0);
    const c2 = new THREE.IcosahedronGeometry(0.9, 1);
    c2.translate(0.74, -0.1, 0.3);
    const c3 = new THREE.IcosahedronGeometry(0.86, 1);
    c3.translate(-0.68, -0.12, -0.32);
    const c4 = new THREE.IcosahedronGeometry(0.76, 1);
    c4.translate(0.08, 0.92, 0.12);
    parts.push(c1, c2, c3, c4);
  }

  const normalized = parts.map(normalizeForMerge);
  const merged = mergeGeometries(normalized, false);
  for (const p of parts) p.dispose();
  for (const n of normalized) n.dispose();
  if (!merged) return new THREE.ConeGeometry(1.4, 3.2, 7);
  merged.computeVertexNormals();
  // Bake instant zero-cost vertical AO shading (cool darker undersides, sunlit warm crown tips!)
  const posAttr = merged.getAttribute('position');
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < posAttr.count; i++) {
    const py = posAttr.getY(i);
    if (py < minY) minY = py;
    if (py > maxY) maxY = py;
  }
  const span = Math.max(0.001, maxY - minY);
  const colors = new Float32Array(posAttr.count * 3);
  for (let i = 0; i < posAttr.count; i++) {
    const h = (posAttr.getY(i) - minY) / span;
    const shade = 0.62 + h * 0.44;
    colors[i * 3] = Math.min(1.08, shade * (0.94 + h * 0.08));
    colors[i * 3 + 1] = Math.min(1.08, shade * (0.97 + h * 0.04));
    colors[i * 3 + 2] = Math.min(1.02, shade * (0.98 - h * 0.06));
  }
  merged.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  return merged;
}

export interface TreeInstanceRecord {
  prop: WorldProp;
  trunkIndex: number;
  canopyIndex: number;
  stumpIndex: number;
  baseScale: number;
  x: number;
  y: number;
  z: number;
  rotY: number;
  chopped: boolean;
  isBig: boolean;
  maxHp: number;
  hp: number;
}

export interface BigRockRecord {
  mesh: THREE.Group;
  x: number; // world px
  y: number; // world px
  wx: number; // 3d x
  wy: number; // 3d y
  wz: number; // 3d z
  radius: number; // world px collider radius
  tier: 'granite' | 'basalt' | 'crystal';
  maxHp: number;
  hp: number;
  baseScale: number;
  broken: boolean;
}

export interface SolidCollider {
  x: number; // world px
  y: number;
  r: number; // world px
}

export interface BuiltWorld {
  root: THREE.Group;
  waterMesh: THREE.Mesh;
  waterUniforms: {
    uTime: { value: number };
    uSunDir: { value: THREE.Vector3 };
    uSunColor: { value: THREE.Color };
    uHorizonColor: { value: THREE.Color };
    uSkyTopColor: { value: THREE.Color };
    uFogColor: { value: THREE.Color };
    uFogDensity: { value: number };
  };
  skyUniforms: {
    uTime: { value: number };
    uTopColor: { value: THREE.Color };
    uHorizonColor: { value: THREE.Color };
    uNightFactor: { value: number };
    uAurora: { value: number };
    uSunDir: { value: THREE.Vector3 };
    uSunColor: { value: THREE.Color };
  };
  skyDome: THREE.Mesh;
  skyDisc: THREE.Mesh;
  sunGlow: THREE.Sprite;
  cloudsGroup: THREE.Group;
  cloudMat: THREE.MeshBasicMaterial;
  birdsGroup: THREE.Group;
  ambientMotes: THREE.Points;
  ambientMoteBase: Float32Array;
  campfireLight: THREE.PointLight | null;
  campfireFlames: THREE.Mesh[];
  smokePuffs: THREE.Mesh[];
  chimneyPos: THREE.Vector3;
  lanternLights: THREE.PointLight[];
  lanternGlows: THREE.Sprite[];
  houseGroup: THREE.Group;
  houseStage0: THREE.Group;
  houseStage1: THREE.Group;
  houseStage2: THREE.Group;
  houseExtraFloors: THREE.Group[];
  houseRoofGroup: THREE.Group;
  houseBalcony: THREE.Group;
  houseDoorPivot: THREE.Group;
  houseLabel: THREE.Sprite;
  treeRecords: TreeInstanceRecord[];
  bigRockRecords: BigRockRecord[];
  treeTrunkMesh: THREE.InstancedMesh | null;
  treeCanopyMesh: THREE.InstancedMesh | null;
  treeStumpMesh: THREE.InstancedMesh | null;
  colliders: SolidCollider[];
  houseCollider: SolidCollider;
  promptRing: THREE.Mesh;
  dispose: () => void;
}

export function buildWorld3D(
  world: TopDownWorld,
  country: Country,
  water: WaterBody,
  maxAnisotropy: number,
  isSoftwareGl: boolean,
  initialHouse: HouseState,
  quality: GraphicsQuality = 'medium',
  season: Season = 'summer',
): BuiltWorld {
  const qb = QUALITY_BUDGETS[quality] || QUALITY_BUDGETS.medium;
  const allowShadows = qb.shadows && !isSoftwareGl;
  const root = new THREE.Group();
  const colliders: SolidCollider[] = [];
  const disposables: { dispose: () => void }[] = [];
  const track = <T extends { dispose: () => void }>(obj: T): T => {
    disposables.push(obj);
    return obj;
  };

  const pal = country.palette;
  const colGrass = new THREE.Color(pal.grass);
  const colGrassDark = new THREE.Color(pal.grassDark);
  const colSand = new THREE.Color(pal.sand);
  const colSoil = new THREE.Color(pal.soil);
  const colWaterBedDeep = new THREE.Color(pal.waterDeep).multiplyScalar(0.5);
  const colWaterBedShallow = new THREE.Color(pal.sand).lerp(new THREE.Color(pal.waterTop), 0.35);
  const colStone = new THREE.Color(pal.stone);
  const colStoneDark = new THREE.Color(pal.stoneDark);
  const colMountainFar = new THREE.Color(pal.mountainFar);
  const colMountainNear = new THREE.Color(pal.mountainNear);

  // Crisp 1-sample tangent-space normalMaps + baked AO albedo (5x more 3D relief & faster than bumpMap on Mali/Adreno!)
  const groundPair = makeReliefStonePair('#e6e6e0', '#b3b2a8', 18, 14, maxAnisotropy, 3.1, 256);
  const groundTex = track(groundPair.map);
  const groundNormal = track(groundPair.normalMap);
  const barkPair = makeReliefBarkPair(maxAnisotropy, 256);
  const barkTex = track(barkPair.map);
  const barkNormal = track(barkPair.normalMap);
  const stonePair = makeReliefStonePair('#a8a69f', '#605e59', 2, 2, maxAnisotropy, 3.5, 256);
  const stoneTex = track(stonePair.map);
  const stoneNormal = track(stonePair.normalMap);
  const woodPair = makeReliefWoodPlankPair('#96683f', '#6d4728', 2, 2, maxAnisotropy, 256);
  const woodTex = track(woodPair.map);
  const woodNormal = track(woodPair.normalMap);
  const logPair = makeReliefWoodPlankPair('#7f5532', '#52341c', 2, 1, maxAnisotropy, 256);
  const logTex = track(logPair.map);
  const logNormal = track(logPair.normalMap);
  const roofPair = makeReliefShinglePair('#74442d', '#341c11', 3, 3, maxAnisotropy, 256);
  const roofShingle = track(roofPair.map);
  const roofNormal = track(roofPair.normalMap);
  const greenRoofPair = makeReliefShinglePair('#356b52', '#173427', 3, 3, maxAnisotropy, 256);
  const greenShingle = track(greenRoofPair.map);
  const greenRoofNormal = track(greenRoofPair.normalMap);
  const sunGlowTex = track(makeGlowSpriteTexture('rgba(255,250,220,0.95)', 'rgba(255,204,112,0.42)'));
  const lanternGlowTex = track(makeGlowSpriteTexture('rgba(255,235,175,0.85)', 'rgba(255,168,68,0.34)'));

  // --- 1. Heightmapped Terrain Mesh (adaptive step keeps vertex count mobile-friendly even on 5x seas!) ---
  const mapArea = world.cols * world.rows;
  const targetVerts = quality === 'low' ? 3000 : quality === 'medium' ? 5200 : 6400;
  const effTerrainStep = Math.max(qb.terrainStep, Math.ceil(Math.sqrt(mapArea / targetVerts)));
  const segX = Math.max(20, Math.floor((world.cols - 1) / effTerrainStep));
  const segZ = Math.max(16, Math.floor((world.rows - 1) / effTerrainStep));
  const tGeo = track(new THREE.PlaneGeometry(world.cols, world.rows, segX, segZ));
  tGeo.rotateX(-Math.PI / 2);
  tGeo.translate(world.cols / 2, 0, world.rows / 2);

  const posAttr = tGeo.attributes.position as THREE.BufferAttribute;
  const colors = new Float32Array(posAttr.count * 3);
  const tmpColor = new THREE.Color();

  // Season-driven ground palette shifts (winter snow+ice, spring thaw+puddles, autumn gold, summer lush!)
  const isSnowySeason = season === 'winter' || (season !== 'summer' && season !== 'spring' && (water.weatherBias === 'snow' || water.tempC <= 4));
  const isSpringSeason = season === 'spring';
  const isAutumnSeason = season === 'autumn' || (season !== 'winter' && season !== 'spring' && country.id === 'ca' && !isSnowySeason);
  const isSakuraSeason = season === 'spring' || (country.id === 'jp' && water.weatherBias === 'petals');
  const colSnowGround = new THREE.Color(0xe6eef5);
  const colAutumnGround = new THREE.Color(0x9e7535);
  const colSpringGrass = new THREE.Color(0x699b52);
  const colPetalTint = new THREE.Color(0xf7c9da);

  const sampleTileSafe = (px: number, pz: number): GroundTile => {
    const sx = Math.max(0, Math.min(world.cols - 1, Math.floor(px)));
    const sz = Math.max(0, Math.min(world.rows - 1, Math.floor(pz)));
    return world.tiles[sz * world.cols + sx] as GroundTile;
  };
  const isSubmergedTile = (t: GroundTile) =>
    isWaterTile(t) || t === GroundTile.PIER_PLANK || t === GroundTile.PIER_EDGE || t === GroundTile.BRIDGE_POST;

  const probe = Math.max(1, Math.round(effTerrainStep * 0.55));
  for (let i = 0; i < posAttr.count; i++) {
    const x = posAttr.getX(i);
    const z = posAttr.getZ(i);
    const tile = sampleTileSafe(x, z);
    let h = getTerrainHeightAtTile(world, x, z);

    // Prevent coarse-grid triangles from stretching land height over adjacent water tiles
    if (!isSubmergedTile(tile)) {
      let waterHits = 0;
      for (let dz = -1; dz <= 1; dz++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dz === 0) continue;
          if (isSubmergedTile(sampleTileSafe(x + dx * probe, z + dz * probe))) {
            waterHits++;
          }
        }
      }
      if (waterHits >= 5) {
        h = -1.05;
      } else if (waterHits >= 1) {
        // Smooth gentle shoreline slope meeting water cleanly
        h = Math.min(h, 0.12);
      }
    }

    const edgeDist = Math.min(x, world.cols - x, z, world.rows - z);
    if (!isSubmergedTile(tile) && edgeDist < 10) {
      const lift = (1 - edgeDist / 10) * 0.45;
      h += lift * (0.7 + 0.3 * Math.sin(x * 0.2 + z * 0.18));
    }
    posAttr.setY(i, h);

    if (tile === GroundTile.WATER_DEEP) tmpColor.copy(colWaterBedDeep);
    else if (tile === GroundTile.WATER_MID) tmpColor.copy(colWaterBedShallow).lerp(colWaterBedDeep, 0.55);
    else if (tile === GroundTile.WATER_SHALLOW || tile === GroundTile.PIER_PLANK || tile === GroundTile.PIER_EDGE || tile === GroundTile.BRIDGE_POST) {
      tmpColor.copy(colWaterBedShallow);
    } else if (tile === GroundTile.SAND) {
      tmpColor.copy(colSand);
      if (isSnowySeason) tmpColor.lerp(colSnowGround, 0.42);
    } else if (tile === GroundTile.PATH) {
      tmpColor.copy(colSoil);
      if (isSnowySeason) tmpColor.lerp(colSnowGround, 0.55);
      else if (isSpringSeason) tmpColor.multiplyScalar(0.76);
    } else if (tile === GroundTile.GRASS_ALT) {
      tmpColor.copy(colGrassDark);
      if (isSnowySeason) tmpColor.lerp(colSnowGround, 0.72);
      else if (isSpringSeason) tmpColor.lerp(colSpringGrass, 0.25);
      else if (isAutumnSeason) tmpColor.lerp(colAutumnGround, 0.42);
    } else {
      const mix = (Math.sin(x * 0.35) * Math.cos(z * 0.31) + 1) * 0.5;
      tmpColor.copy(colGrass).lerp(colGrassDark, mix * 0.45);
      if (isSnowySeason) tmpColor.lerp(colSnowGround, 0.68 + mix * 0.22);
      else if (isSpringSeason) {
        tmpColor.lerp(colSpringGrass, 0.35);
        if (mix > 0.84) tmpColor.lerp(colSnowGround, 0.45); // Melting spring snow patches!
      } else if (isAutumnSeason) tmpColor.lerp(colAutumnGround, 0.28 + mix * 0.36);
      else if (isSakuraSeason && mix > 0.72) tmpColor.lerp(colPetalTint, 0.22);
    }
    if (edgeDist < 5 && !isSubmergedTile(tile)) {
      tmpColor.lerp(isSnowySeason ? colSnowGround : colStoneDark, (1 - edgeDist / 5) * 0.3);
    }
    colors[i * 3] = tmpColor.r;
    colors[i * 3 + 1] = tmpColor.g;
    colors[i * 3 + 2] = tmpColor.b;
  }
  tGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  tGeo.computeVertexNormals();

  const tMat = track(
    new THREE.MeshStandardMaterial({
      vertexColors: true,
      map: groundTex,
      normalMap: groundNormal,
      normalScale: new THREE.Vector2(0.55, 0.55),
      roughness: 0.92,
      metalness: 0.0,
      envMapIntensity: 0.0,
      flatShading: false,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    }),
  );
  const terrainMesh = new THREE.Mesh(tGeo, tMat);
  terrainMesh.receiveShadow = allowShadows && qb.terrainShadows;
  root.add(terrainMesh);

  // Spring thaw reflective puddles on grass & dirt paths (single InstancedMesh = 1 draw call!)
  if (isSpringSeason) {
    const puddleCandidates: { x: number; z: number; sx: number; sz: number; rot: number }[] = [];
    const maxPuddles = quality === 'low' ? 28 : 54;
    const step = Math.max(4, Math.floor(Math.sqrt((world.cols * world.rows) / 280)));
    for (let py = 4; py < world.rows - 4 && puddleCandidates.length < maxPuddles; py += step) {
      for (let px = 4; px < world.cols - 4 && puddleCandidates.length < maxPuddles; px += step) {
        const t = world.tiles[py * world.cols + px] as GroundTile;
        if (t !== GroundTile.GRASS && t !== GroundTile.GRASS_ALT && t !== GroundTile.PATH) continue;
        const hash = Math.sin(px * 12.9898 + py * 78.233) * 43758.5453;
        const frac = hash - Math.floor(hash);
        if (frac < 0.52) continue;
        const distCabin = Math.hypot(px - world.houseZone.x / TILE, py - world.houseZone.y / TILE);
        if (distCabin < 3.5) continue;
        puddleCandidates.push({
          x: px + (frac - 0.5) * 1.6,
          z: py + (((frac * 17) % 1) - 0.5) * 1.6,
          sx: 0.75 + (frac - 0.5) * 1.7,
          sz: 0.55 + ((frac * 11) % 1) * 0.9,
          rot: frac * Math.PI * 2,
        });
      }
    }
    if (puddleCandidates.length > 0) {
      const pudGeo = track(new THREE.CircleGeometry(1, 12));
      pudGeo.rotateX(-Math.PI / 2);
      const pudMat = track(
        new THREE.MeshBasicMaterial({
          color: 0x7cb9d8,
          transparent: true,
          opacity: 0.62,
          depthWrite: false,
          polygonOffset: true,
          polygonOffsetFactor: -1,
          polygonOffsetUnits: -1,
        }),
      );
      const pudInst = new THREE.InstancedMesh(pudGeo, pudMat, puddleCandidates.length);
      pudInst.renderOrder = 1;
      const pDummy = new THREE.Object3D();
      puddleCandidates.forEach((p, idx) => {
        pDummy.position.set(p.x, getTerrainHeightAtTile(world, Math.round(p.x), Math.round(p.z)) + 0.04, p.z);
        pDummy.rotation.set(0, p.rot, 0);
        pDummy.scale.set(p.sx, 1, p.sz);
        pDummy.updateMatrix();
        pudInst.setMatrixAt(idx, pDummy.matrix);
      });
      pudInst.instanceMatrix.needsUpdate = true;
      root.add(pudInst);
    }
  }

  // Outer perimeter ground — 4 flat skirt strips placed strictly OUTSIDE [0..cols] x [0..rows]
  // so outer meadow NEVER overlaps or cuts across the playable pond, river, or open sea!
  const isSeaMap = water.type === 'sea' || water.type === 'ocean';
  const skirtPad = water.type === 'ocean' ? Math.max(world.cols, world.rows) * 1.15 : isSeaMap ? Math.max(world.cols, world.rows) * 1.45 : Math.max(world.cols, world.rows) * 1.1;
  const isIslandOcean = world.layout === 'island_cove' || isSeaMap;
  const outerCol = isIslandOcean
    ? colWaterBedDeep
    : isSnowySeason
      ? colSnowGround.clone().lerp(colGrassDark, 0.25)
      : colGrassDark;
  const outerY = isIslandOcean ? -3.4 : 0.26;
  const outerMat = track(new THREE.MeshStandardMaterial({ color: outerCol, roughness: 0.98, envMapIntensity: 0.0 }));
  const addSkirt = (w: number, d: number, cx: number, cz: number, mat: THREE.Material = outerMat, y = outerY) => {
    const g = track(new THREE.PlaneGeometry(w, d));
    g.rotateX(-Math.PI / 2);
    const m = new THREE.Mesh(g, mat);
    m.position.set(cx, y, cz);
    root.add(m);
  };
  addSkirt(world.cols + skirtPad * 2, skirtPad, world.cols * 0.5, -skirtPad * 0.5);
  addSkirt(world.cols + skirtPad * 2, skirtPad, world.cols * 0.5, world.rows + skirtPad * 0.5);
  addSkirt(skirtPad, world.rows, -skirtPad * 0.5, world.rows * 0.5);
  addSkirt(skirtPad, world.rows, world.cols + skirtPad * 0.5, world.rows * 0.5);
  if (isIslandOcean) {
    // Seamless endless ocean water surface outside the playable sea rect so there is zero edge cliff!
    const farWaterMat = track(
      new THREE.MeshStandardMaterial({
        color: new THREE.Color(pal.waterDeep).lerp(new THREE.Color(pal.waterTop), 0.32),
        roughness: 0.22,
        metalness: 0.12,
        envMapIntensity: 0.15,
      }),
    );
    addSkirt(world.cols + skirtPad * 2, skirtPad, world.cols * 0.5, -skirtPad * 0.5, farWaterMat, -0.05);
    addSkirt(world.cols + skirtPad * 2, skirtPad, world.cols * 0.5, world.rows + skirtPad * 0.5, farWaterMat, -0.05);
    addSkirt(skirtPad, world.rows, -skirtPad * 0.5, world.rows * 0.5, farWaterMat, -0.05);
    addSkirt(skirtPad, world.rows, world.cols + skirtPad * 0.5, world.rows * 0.5, farWaterMat, -0.05);
  }

  // --- Biome & Season-Specific Horizon Backdrop (strictly outside map bounds, gentle rural hills!) ---
  const dummy = new THREE.Object3D();
  // On vast open seas show fewer distant silhouette islands for wide ocean feel + lower GPU load!
  const mtnCount = isSeaMap ? Math.max(6, Math.floor(qb.mountainCount * 0.42)) : qb.mountainCount;

  const isDesert = country.id === 'eg' || country.id === 'mx';
  const isTropical = country.id === 'br' || country.id === 'th';
  const isRuralPlain = country.id === 'ru' && !isSnowySeason;
  const isAlpinePeaks = (country.id === 'no' || country.id === 'nz' || country.id === 'is') || isSnowySeason;

  const makeHorizonGeo = () => {
    let g: THREE.BufferGeometry;
    if (isRuralPlain || (country.id === 'jp' && !isSnowySeason)) {
      // Low, gentle green countryside hills on the distant horizon (never blocking the pond!)
      g = track(new THREE.SphereGeometry(22, 10, 5, 0, Math.PI * 2, 0, Math.PI * 0.52));
      g.scale(1.25, 0.34, 0.95);
    } else if (isDesert) {
      // Flat-topped sandstone mesas / desert dunes
      g = track(new THREE.CylinderGeometry(16, 30, 20, 7, 2));
    } else if (isTropical) {
      // Tall karst limestone jungle towers (Thailand) / lush rainforest hills (Brazil)
      g = track(country.id === 'th' ? new THREE.CylinderGeometry(8, 15, 36, 7, 2) : new THREE.ConeGeometry(26, 28, 7, 2));
    } else {
      // Alpine / Nordic fjord peaks (only where peaks actually belong!)
      g = track(new THREE.ConeGeometry(26, 42, 7, 3));
    }
    const p = g.attributes.position as THREE.BufferAttribute;
    const cols = new Float32Array(p.count * 3);
    const tc = new THREE.Color();
    const baseCol = isRuralPlain
      ? colGrass.clone().lerp(colMountainFar, 0.35)
      : country.id === 'ca' && !isSnowySeason
        ? colGrassDark.clone().lerp(new THREE.Color(0xc46b32), 0.45)
        : isDesert
          ? colSand.clone().lerp(colMountainNear, 0.45)
          : isTropical
            ? colMountainNear.clone().lerp(new THREE.Color(0x2d6b45), 0.48)
            : country.id === 'is'
              ? new THREE.Color(0x3a434c)
              : colMountainNear;
    const peakCol = isAlpinePeaks
      ? new THREE.Color(country.id === 'is' ? 0xcfdce6 : 0xeef5fc)
      : isRuralPlain
        ? colGrassDark.clone().lerp(colMountainFar, 0.42)
        : isDesert
          ? colSand.clone().multiplyScalar(1.06)
          : isTropical
            ? new THREE.Color(0x3b8c4e)
            : country.id === 'ca'
              ? new THREE.Color(0xd9843b)
              : colMountainFar;
    const maxY = isRuralPlain ? 7.5 : isDesert ? 10 : isTropical ? 18 : 21;
    const minY = -maxY;
    const capStart = isAlpinePeaks ? (country.id === 'no' || isSnowySeason ? 0.56 : 0.68) : 0.55;
    for (let i = 0; i < p.count; i++) {
      const vx = p.getX(i);
      const vy = p.getY(i);
      const vz = p.getZ(i);
      const nh = Math.max(0, Math.min(1, (vy - minY) / (maxY - minY)));
      if (isAlpinePeaks && nh > 0.08 && nh < 0.94) {
        const crag = 1 + Math.sin(vx * 0.22 + vz * 0.19) * 0.14;
        p.setX(i, vx * crag);
        p.setZ(i, vz * crag);
      }
      if (nh > capStart) {
        tc.copy(baseCol).lerp(peakCol, Math.min(1, (nh - capStart) / 0.28));
      } else {
        tc.copy(baseCol).multiplyScalar(0.84 + nh * 0.2);
      }
      cols[i * 3] = tc.r;
      cols[i * 3 + 1] = tc.g;
      cols[i * 3 + 2] = tc.b;
    }
    g.setAttribute('color', new THREE.BufferAttribute(cols, 3));
    g.computeVertexNormals();
    return g;
  };

  // Guarantee every horizon hill/mountain sits strictly outside the playable map rectangle!
  const hillBaseRadius = isRuralPlain ? 28 : isDesert ? 30 : 27;
  const maxHillScale = 1.65;
  const safeMargin = hillBaseRadius * maxHillScale + 24;
  const radiusX = world.cols * 0.5 + safeMargin;
  const radiusZ = world.rows * 0.5 + safeMargin;

  const mtnGeo = makeHorizonGeo();
  const mtnMat = track(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.94,
      envMapIntensity: 0.0,
      flatShading: !isRuralPlain,
    }),
  );
  const mtnMesh = new THREE.InstancedMesh(mtnGeo, mtnMat, mtnCount);
  for (let i = 0; i < mtnCount; i++) {
    const a = (i / mtnCount) * Math.PI * 2 + (water.seed % 7) * 0.1;
    const isFar = i % 2 === 0;
    const distScale = isFar ? 1.18 + (i % 3) * 0.08 : 1.0 + (i % 3) * 0.05;
    const cxDir = Math.cos(a);
    const czDir = Math.sin(a);
    const sq = Math.max(Math.abs(cxDir), Math.abs(czDir)) || 1;
    const mx = world.cols / 2 + (cxDir / sq) * radiusX * distScale;
    const mz = world.rows / 2 + (czDir / sq) * radiusZ * distScale;
    const sy = isRuralPlain
      ? 0.55 + ((i * 19 + water.seed) % 10) * 0.05
      : (isFar ? 1.05 : 0.78) + ((i * 19 + water.seed) % 10) * 0.09;
    const sx = (isFar ? 1.2 : 0.95) + ((i * 11) % 7) * 0.1;
    const halfH = isRuralPlain ? 0.2 : isDesert ? 10 : isTropical ? (country.id === 'th' ? 18 : 14) : 21;
    const baseY = isRuralPlain ? -0.1 : halfH * sy - 1.2;
    dummy.position.set(mx, baseY, mz);
    dummy.rotation.set(0, a * 1.7, 0);
    dummy.scale.set(sx, sy, sx * 0.85);
    dummy.updateMatrix();
    mtnMesh.setMatrixAt(i, dummy.matrix);
    mtnMesh.setColorAt(i, isFar ? new THREE.Color(0xffffff).lerp(colMountainFar, 0.25) : new THREE.Color(0xffffff));
  }
  mtnMesh.instanceMatrix.needsUpdate = true;
  if (mtnMesh.instanceColor) mtnMesh.instanceColor.needsUpdate = true;
  mtnMesh.computeBoundingSphere();
  root.add(mtnMesh);

  // Iconic Country Landmark Silhouettes on the Far Horizon (1–2 draw calls!)
  if (country.id === 'jp') {
    const fujiGeo = track(new THREE.ConeGeometry(44, 58, 12, 3));
    const fp = fujiGeo.attributes.position as THREE.BufferAttribute;
    const fc = new Float32Array(fp.count * 3);
    const tc = new THREE.Color();
    for (let i = 0; i < fp.count; i++) {
      const nh = (fp.getY(i) + 29) / 58;
      tc.copy(nh > 0.62 ? new THREE.Color(0xf2f6fc) : new THREE.Color(0x525d7d));
      fc[i * 3] = tc.r;
      fc[i * 3 + 1] = tc.g;
      fc[i * 3 + 2] = tc.b;
    }
    fujiGeo.setAttribute('color', new THREE.BufferAttribute(fc, 3));
    const fuji = new THREE.Mesh(
      fujiGeo,
      track(new THREE.MeshBasicMaterial({ vertexColors: true, fog: true })),
    );
    fuji.position.set(world.cols / 2 + 12, 24, -radiusZ * 1.05);
    root.add(fuji);
  } else if (country.id === 'eg') {
    const pyrMat = track(new THREE.MeshStandardMaterial({ color: 0xd4b27c, roughness: 0.94, envMapIntensity: 0.0, flatShading: true }));
    const pyrGeo = track(new THREE.ConeGeometry(24, 30, 4));
    for (const [ox, oz, sc] of [[-48, -radiusZ * 1.0, 1.15], [0, -radiusZ * 1.08, 1.35], [46, -radiusZ * 0.98, 0.78]]) {
      const pyr = new THREE.Mesh(pyrGeo, pyrMat);
      pyr.position.set(world.cols / 2 + ox, 13 * sc - 1, oz);
      pyr.rotation.y = Math.PI * 0.25;
      pyr.scale.setScalar(sc);
      root.add(pyr);
    }
  } else if (isRuralPlain) {
    // Classic distant wooden Russian village windmill sitting on the far meadow beyond the pond
    const wm = new THREE.Group();
    wm.position.set(world.cols / 2 - 42, 0.25, -42);
    const wmMat = track(new THREE.MeshStandardMaterial({ color: 0x705136, roughness: 0.9, envMapIntensity: 0.0 }));
    const tower = new THREE.Mesh(track(new THREE.CylinderGeometry(2.6, 4.8, 14, 6)), wmMat);
    tower.position.y = 7;
    const cap = new THREE.Mesh(track(new THREE.ConeGeometry(3.2, 4.2, 6)), track(new THREE.MeshStandardMaterial({ color: 0x523924, roughness: 0.9, envMapIntensity: 0.0 })));
    cap.position.y = 16;
    const blade1 = new THREE.Mesh(track(new THREE.BoxGeometry(1.1, 15, 0.35)), wmMat);
    blade1.position.set(0, 12.2, 3.3);
    blade1.rotation.z = 0.55;
    const blade2 = new THREE.Mesh(track(new THREE.BoxGeometry(15, 1.1, 0.35)), wmMat);
    blade2.position.set(0, 12.2, 3.3);
    blade2.rotation.z = 0.55;
    wm.add(tower, cap, blade1, blade2);
    root.add(wm);
  }

  // --- Quality-Scaled Atmospheric Sky Dome (ZERO heavy FBM on Low/Medium for massive mobile FPS gain!) ---
  const skyUniforms = {
    uTime: { value: 0 },
    uTopColor: { value: new THREE.Color(pal.skyDayTop) },
    uHorizonColor: { value: new THREE.Color(pal.skyDayBot) },
    uNightFactor: { value: 0.0 },
    uAurora: { value: pal.aurora ? 1.0 : 0.0 },
    uSunDir: { value: new THREE.Vector3(0.4, 0.5, -0.7).normalize() },
    uSunColor: { value: new THREE.Color(0xfff0c2) },
  };
  const skySegs = qb.skyMode === 'lite' ? 24 : qb.skyMode === 'medium' ? 28 : 32;
  const skyDomeGeo = track(new THREE.SphereGeometry(220, skySegs, Math.floor(skySegs * 0.68)));
  const skyDomeMat = track(
    new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      fog: false,
      uniforms: skyUniforms,
      vertexShader: `
        varying vec3 vWorldDir;
        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldDir = normalize(position);
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: `
        uniform float uTime;
        uniform vec3 uTopColor;
        uniform vec3 uHorizonColor;
        uniform float uNightFactor;
        uniform float uAurora;
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        varying vec3 vWorldDir;

        float hash21(vec2 p) {
          p = fract(p * vec2(234.34, 435.345));
          p += dot(p, p + 34.23);
          return fract(p.x * p.y);
        }

        float vnoise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          vec2 u = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
            mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
            u.y
          );
        }

        float fbm(vec2 p) {
          float s = 0.0;
          float a = 0.54;
          for (int i = 0; i < ${qb.skyMode === 'high' ? 3 : 2}; i++) {
            s += a * vnoise(p);
            p = p * 2.08 + vec2(1.7, 9.2);
            a *= 0.5;
          }
          return s;
        }

        void main() {
          vec3 dir = normalize(vWorldDir);
          float h = clamp(dir.y, 0.0, 1.0);
          vec3 col = mix(uHorizonColor, uTopColor, pow(h, 0.54));

          vec3 sDir = normalize(uSunDir);
          float sunDot = max(0.0, dot(dir, sDir));
          float horizonBand = pow(1.0 - h, 3.6);
          col += mix(uHorizonColor, uSunColor, 0.72) * horizonBand * (0.34 + sunDot * 0.3);
          col += uSunColor * pow(sunDot, 8.0) * 0.34;
          col += uSunColor * pow(sunDot, 52.0) * 0.85;

          ${
            qb.skyMode === 'lite'
              ? `// Ultra-fast layered analytical cumulus sky (ZERO FBM loops -> locked 60 FPS on Samsung A32 Mali-G52!)
          if (dir.y > 0.04) {
            vec2 cuv = dir.xz / (dir.y + 0.24) * 1.25 + vec2(uTime * 0.011, uTime * 0.004);
            float c1 = sin(cuv.x * 1.9 + sin(cuv.y * 1.5)) * cos(cuv.y * 1.7 - cuv.x * 0.7);
            float c2 = sin(cuv.x * 3.8 - cuv.y * 2.3 + uTime * 0.02) * cos(cuv.y * 3.4 + cuv.x * 2.1);
            float cl = c1 * 0.38 + c2 * 0.16 + 0.52;
            float density = smoothstep(0.49, 0.84, cl) * smoothstep(0.04, 0.2, dir.y);
            // Sunlit silver-lining cream tops & cool blue-slate cloud bellies
            vec3 cloudBelly = vec3(0.72, 0.82, 0.93);
            vec3 cloudLit = vec3(1.0, 0.98, 0.93) + uSunColor * pow(sunDot, 3.5) * 0.32;
            vec3 cloudDay = mix(cloudBelly, cloudLit, smoothstep(0.46, 0.86, cl + sunDot * 0.22));
            vec3 cloudCol = mix(cloudDay, vec3(0.14, 0.21, 0.35), uNightFactor * 0.88);
            col = mix(col, cloudCol, density * (0.72 - uNightFactor * 0.28));
          }`
              : `if (dir.y > 0.04) {
            vec2 cloudUv = dir.xz / (dir.y + 0.2) * 1.4 + vec2(uTime * 0.012, uTime * 0.005);
            float cl = fbm(cloudUv);
            float density = smoothstep(0.46, 0.78, cl) * smoothstep(0.04, 0.19, dir.y);
            vec3 cloudDay = mix(vec3(0.76, 0.84, 0.94), vec3(1.0, 0.98, 0.94), smoothstep(0.45, 0.85, cl + sunDot * 0.25));
            vec3 cloudNight = vec3(0.16, 0.22, 0.36);
            vec3 cloudCol = mix(cloudDay, cloudNight, uNightFactor * 0.88);
            cloudCol += uSunColor * pow(sunDot, 4.0) * 0.34 * (1.0 - uNightFactor * 0.8);
            col = mix(col, cloudCol, density * (0.72 - uNightFactor * 0.3));
          }`
          }

          // Twinkling night stars (fade in smoothly only once sunset deepens into night)
          if (uNightFactor > 0.45 && dir.y > 0.08) {
            float starFade = smoothstep(0.45, 0.92, uNightFactor);
            float mw = exp(-pow(dir.x * 1.6 - dir.z * 0.8 + 0.15, 2.0) * 6.0) * smoothstep(0.08, 0.55, dir.y);
            col += vec3(0.14, 0.22, 0.42) * mw * starFade * 0.34;
            vec2 starUv = floor(dir.xz / max(0.16, dir.y) * 135.0);
            float n = hash21(starUv);
            if (n > 0.996) {
              float tw = 0.55 + 0.45 * sin(uTime * 2.8 + n * 420.0);
              vec3 stCol = n > 0.9985 ? vec3(1.0, 0.92, 0.8) : vec3(0.84, 0.93, 1.0);
              col += stCol * tw * starFade * smoothstep(0.08, 0.45, dir.y) * 0.9;
            }
          }

          // Shimmering dual-curtain Northern Lights in Norway at dusk/night!
          if (uAurora > 0.5 && uNightFactor > 0.2 && dir.y > 0.1 && dir.y < 0.78) {
            float wave = sin(dir.x * 4.8 + uTime * 0.36) * 0.08 + sin(dir.z * 6.8 - uTime * 0.22) * 0.05;
            float band = smoothstep(0.2, 0.37, dir.y + wave) * (1.0 - smoothstep(0.46, 0.74, dir.y + wave));
            float curtain = 0.45 + 0.55 * sin(dir.x * 14.0 + dir.z * 6.0 + uTime * 0.82);
            vec3 aCol = mix(vec3(0.12, 0.98, 0.62), vec3(0.48, 0.48, 1.0), smoothstep(0.26, 0.64, dir.y));
            col += aCol * band * curtain * uNightFactor * 0.58;
          }

          gl_FragColor = vec4(col, 1.0);
        }
      `,
    }),
  );
  const skyDome = new THREE.Mesh(skyDomeGeo, skyDomeMat);
  skyDome.position.set(world.cols / 2, 0, world.rows / 2);
  skyDome.renderOrder = -100;
  skyDome.frustumCulled = false;
  root.add(skyDome);

  // Sun / Moon Disc + Additive Golden Bloom Halo Sprite
  const skyDisc = new THREE.Mesh(
    track(new THREE.SphereGeometry(5.2, 16, 16)),
    track(new THREE.MeshBasicMaterial({ color: 0xfff5d4, fog: false })),
  );
  const sunGlow = new THREE.Sprite(
    track(
      new THREE.SpriteMaterial({
        map: sunGlowTex,
        transparent: true,
        opacity: 0.78,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        fog: false,
      }),
    ),
  );
  sunGlow.scale.set(34, 34, 1);
  skyDisc.add(sunGlow);
  root.add(skyDisc);

  // Soft volumetric multi-puff painterly clouds (replaces harsh sharp grey dodecahedrons!)
  const cloudCanvas = document.createElement('canvas');
  cloudCanvas.width = 256;
  cloudCanvas.height = 128;
  {
    const cctx = cloudCanvas.getContext('2d')!;
    cctx.clearRect(0, 0, 256, 128);
    const puffs: [number, number, number, number][] = [
      [74, 78, 46, 0.72],
      [128, 60, 56, 0.9],
      [182, 78, 44, 0.7],
      [104, 86, 40, 0.6],
      [156, 86, 40, 0.6],
    ];
    for (const [px, py, pr, a] of puffs) {
      const rg = cctx.createRadialGradient(px, py - pr * 0.2, pr * 0.08, px, py, pr);
      rg.addColorStop(0, `rgba(255,255,255,${a})`);
      rg.addColorStop(0.55, `rgba(235,242,250,${a * 0.65})`);
      rg.addColorStop(1, 'rgba(220,232,245,0.0)');
      cctx.fillStyle = rg;
      cctx.beginPath();
      cctx.arc(px, py, pr, 0, Math.PI * 2);
      cctx.fill();
    }
  }
  const cloudTex = track(new THREE.CanvasTexture(cloudCanvas));
  cloudTex.colorSpace = THREE.SRGBColorSpace;
  const cloudsGroup = new THREE.Group();
  const cloudMat = track(
    new THREE.MeshBasicMaterial({
      map: cloudTex,
      color: 0xf4f9ff,
      transparent: true,
      opacity: 0.78,
      depthWrite: false,
      side: THREE.DoubleSide,
      fog: true,
    }),
  );
  const cloudPlaneGeo = track(new THREE.PlaneGeometry(18, 9));
  const cCenterX = world.cols / 2;
  const cCenterZ = world.rows / 2;
  for (let i = 0; i < qb.clouds; i++) {
    const a = (i / Math.max(1, qb.clouds)) * Math.PI * 2;
    const dist = 54 + (i % 4) * 26;
    const cx = cCenterX + Math.cos(a) * dist;
    const cz = cCenterZ + Math.sin(a) * dist;
    const cg = new THREE.Mesh(cloudPlaneGeo, cloudMat);
    cg.position.set(cx, 32 + (i % 3) * 7, cz);
    cg.lookAt(cCenterX, 18, cCenterZ);
    const sc = 0.85 + (i % 3) * 0.35;
    cg.scale.set(sc * 1.15, sc * 0.9, 1);
    cloudsGroup.add(cg);
  }
  root.add(cloudsGroup);

  // Lightweight circling shore birds (quality-scaled)
  const birdsGroup = new THREE.Group();
  const birdMat = track(new THREE.MeshBasicMaterial({ color: 0xf5f5f2, side: THREE.DoubleSide }));
  const wingGeo = track(new THREE.BoxGeometry(0.95, 0.04, 0.28));
  wingGeo.translate(0.47, 0, 0);
  for (let i = 0; i < qb.birds; i++) {
    const bg = new THREE.Group();
    const body = new THREE.Mesh(track(new THREE.BoxGeometry(0.22, 0.14, 0.52)), birdMat);
    const wL = new THREE.Mesh(wingGeo, birdMat);
    const wR = new THREE.Mesh(wingGeo, birdMat);
    wR.rotation.y = Math.PI;
    bg.add(body, wL, wR);
    bg.userData = {
      angle: (i / Math.max(1, qb.birds)) * Math.PI * 2,
      radius: 22 + (i % 3) * 14,
      height: 15 + (i % 3) * 4.5,
      speed: 0.16 + (i % 3) * 0.04,
      flapOffset: i * 1.3,
      wL,
      wR,
    };
    birdsGroup.add(bg);
  }
  root.add(birdsGroup);

  // --- 2. Quality-Scaled Water Surface (Ultra-fast custom ShaderMaterial on Low/Medium!) ---
  const wSegX = qb.waterSegX;
  const wSegZ = qb.waterSegZ;
  const wExtra = isIslandOcean ? skirtPad * 2 : 0;
  const wGeo = track(new THREE.PlaneGeometry(world.cols + wExtra, world.rows + wExtra, wSegX, wSegZ));
  wGeo.rotateX(-Math.PI / 2);
  wGeo.translate(world.cols / 2, 0.0, world.rows / 2);

  const waterUniforms = {
    uTime: { value: 0 },
    uSunDir: { value: new THREE.Vector3(0.4, 0.5, -0.7).normalize() },
    uSunColor: { value: new THREE.Color(0xfff0c2) },
    uHorizonColor: { value: new THREE.Color(pal.skyDayBot) },
    uSkyTopColor: { value: new THREE.Color(pal.skyDayTop) },
    uFogColor: { value: new THREE.Color(pal.skyDayBot) },
    uFogDensity: { value: 0.0085 },
  };
  const wColor = new THREE.Color(pal.waterTop).lerp(new THREE.Color(pal.waterDeep), 0.28);
  const wOpacity = water.clarity === 'crystal' ? 0.72 : water.clarity === 'clear' ? 0.8 : 0.88;
  let wMat: THREE.Material;

  if (qb.waterMode === 'high') {
    const stdW = new THREE.MeshStandardMaterial({
      color: wColor,
      roughness: water.clarity === 'crystal' ? 0.05 : water.clarity === 'clear' ? 0.09 : 0.2,
      metalness: 0.42,
      transparent: true,
      opacity: wOpacity,
      depthWrite: false,
    });
    stdW.onBeforeCompile = (shader) => {
      shader.uniforms.uTime = waterUniforms.uTime;
      shader.uniforms.uSunDir = waterUniforms.uSunDir;
      shader.uniforms.uSunColor = waterUniforms.uSunColor;
      shader.uniforms.uHorizonColor = waterUniforms.uHorizonColor;
      shader.uniforms.uSkyTopColor = waterUniforms.uSkyTopColor;
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', '#include <common>\nuniform float uTime;\nvarying float vWaveH;\nvarying vec2 vWaterUv;\nvarying vec3 vWorldPosW;')
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          float wave = sin(position.x * 0.62 + uTime * 1.55) * 0.072
                     + cos(position.z * 0.54 - uTime * 1.25) * 0.058
                     + sin((position.x + position.z) * 0.34 + uTime * 0.95) * 0.042
                     + cos((position.x - position.z) * 0.75 + uTime * 2.05) * 0.02;
          vWaveH = wave;
          vWaterUv = position.xz;
          transformed.y += wave;
          vWorldPosW = (modelMatrix * vec4(transformed, 1.0)).xyz;`,
        );
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', '#include <common>\nuniform float uTime;\nuniform vec3 uSunDir;\nuniform vec3 uSunColor;\nuniform vec3 uHorizonColor;\nuniform vec3 uSkyTopColor;\nvarying float vWaveH;\nvarying vec2 vWaterUv;\nvarying vec3 vWorldPosW;')
        .replace(
          '#include <color_fragment>',
          `#include <color_fragment>
          float ca1 = sin(vWaterUv.x * 1.7 + uTime * 1.3 + sin(vWaterUv.y * 1.3 - uTime * 0.9));
          float ca2 = cos(vWaterUv.y * 1.9 - uTime * 1.1 + cos(vWaterUv.x * 1.5 + uTime * 0.8));
          float caustics = smoothstep(0.55, 1.72, ca1 * ca2 + 0.95);
          diffuseColor.rgb += vec3(0.24, 0.58, 0.6) * caustics * 0.24;
          // Crisp animated white foam lacing along higher wave crests
          float glint = sin(vWaterUv.x * 2.6 + uTime * 2.5) * cos(vWaterUv.y * 2.8 - uTime * 1.95);
          float foam = smoothstep(0.085, 0.165, vWaveH + glint * 0.05);
          float crest = smoothstep(0.05, 0.14, vWaveH + glint * 0.04);
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.95, 0.99, 1.0), crest * 0.28 + foam * 0.36);
          vec3 viewW = normalize(cameraPosition - vWorldPosW);
          float ndv = max(0.0, viewW.y);
          float fresnel = pow(1.0 - ndv, 2.6);
          // Rich turquoise-shallow -> deep-sapphire viewing gradient + sun subsurface scatter
          vec3 shallowTint = vec3(0.08, 0.62, 0.66);
          vec3 deepTint = vec3(0.03, 0.22, 0.42);
          float scatter = max(0.0, dot(normalize(uSunDir), -viewW)) * 0.5 + 0.5;
          diffuseColor.rgb = mix(diffuseColor.rgb, mix(deepTint, shallowTint, ndv * 0.85 + scatter * 0.25), 0.24);
          vec3 skyRefl = mix(uSkyTopColor * 0.94, uHorizonColor * 1.04, fresnel);
          diffuseColor.rgb = mix(diffuseColor.rgb, skyRefl, fresnel * 0.48);
          vec3 rippleN = normalize(vec3(
            cos(vWaterUv.x * 1.3 + uTime * 1.85) * 0.18 + sin(vWaterUv.y * 3.1 - uTime * 2.3) * 0.08,
            1.0,
            sin(vWaterUv.y * 1.15 - uTime * 1.55) * 0.18 + cos(vWaterUv.x * 2.9 + uTime * 2.1) * 0.08
          ));
          vec3 halfV = normalize(normalize(uSunDir) + viewW);
          float ndh = max(0.0, dot(rippleN, halfV));
          float sparkle = smoothstep(0.86, 0.995, sin(vWaterUv.x * 8.4 + uTime * 3.2) * cos(vWaterUv.y * 7.8 - uTime * 2.8));
          diffuseColor.rgb += uSunColor * (pow(ndh, 38.0) * 0.48 + pow(ndh, 220.0) * 1.75 + sparkle * pow(ndh, 12.0) * 0.68);`,
        );
    };
    wMat = track(stdW);
  } else {
    // Fast custom shader water: skips PBR lighting loop, PMREM envMap & shadow sampling!
    const isMed = qb.waterMode === 'medium';
    wMat = track(
      new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        uniforms: {
          uTime: waterUniforms.uTime,
          uSunDir: waterUniforms.uSunDir,
          uSunColor: waterUniforms.uSunColor,
          uHorizonColor: waterUniforms.uHorizonColor,
          uSkyTopColor: waterUniforms.uSkyTopColor,
          uFogColor: waterUniforms.uFogColor,
          uFogDensity: waterUniforms.uFogDensity,
          uBaseColor: { value: wColor },
          uOpacity: { value: wOpacity },
        },
        vertexShader: `
          uniform float uTime;
          varying float vWaveH;
          varying vec2 vWaterUv;
          varying vec3 vWorldPosW;
          void main() {
            vec3 pos = position;
            float wave = sin(pos.x * 0.62 + uTime * 1.55) * 0.07
                       + cos(pos.z * 0.54 - uTime * 1.25) * 0.055;
            vWaveH = wave;
            vWaterUv = pos.xz;
            pos.y += wave;
            vec4 wp = modelMatrix * vec4(pos, 1.0);
            vWorldPosW = wp.xyz;
            gl_Position = projectionMatrix * viewMatrix * wp;
          }
        `,
        fragmentShader: `
          uniform float uTime;
          uniform vec3 uSunDir;
          uniform vec3 uSunColor;
          uniform vec3 uHorizonColor;
          uniform vec3 uSkyTopColor;
          uniform vec3 uFogColor;
          uniform float uFogDensity;
          uniform vec3 uBaseColor;
          uniform float uOpacity;
          varying float vWaveH;
          varying vec2 vWaterUv;
          varying vec3 vWorldPosW;
          void main() {
            vec3 col = uBaseColor;
            // Fast animated underwater caustics shimmer (pure ALU -> 60 FPS on Samsung A32!)
            float ca = sin(vWaterUv.x * 1.65 + uTime * 1.25 + sin(vWaterUv.y * 1.2 - uTime * 0.85))
                     * cos(vWaterUv.y * 1.75 - uTime * 1.05);
            col += vec3(0.18, 0.42, 0.46) * smoothstep(0.2, 0.92, ca) * ${isMed ? '0.22' : '0.17'};
            // Animated wave crest foam lacing
            float fNoise = sin(vWaterUv.x * 2.5 + uTime * 2.3) * cos(vWaterUv.y * 2.7 - uTime * 1.9);
            float crest = smoothstep(0.045, 0.115, vWaveH + fNoise * 0.032);
            float foam = smoothstep(0.075, 0.13, vWaveH + fNoise * 0.042);
            col = mix(col, vec3(0.95, 0.99, 1.0), crest * 0.24 + foam * 0.34);
            vec3 viewVec = cameraPosition - vWorldPosW;
            float dist = length(viewVec);
            vec3 viewW = viewVec / max(0.001, dist);
            float ndv = max(0.0, viewW.y);
            float fresnel = pow(1.0 - ndv, 2.5);
            // Rich shallow-turquoise -> deep-sapphire viewing gradient
            col = mix(col, mix(vec3(0.03, 0.22, 0.42), vec3(0.08, 0.60, 0.65), ndv), 0.22);
            vec3 skyRefl = mix(uSkyTopColor * 0.94, uHorizonColor * 1.05, fresnel);
            col = mix(col, skyRefl, fresnel * 0.48);
            vec3 rippleN = normalize(vec3(
              cos(vWaterUv.x * 1.3 + uTime * 1.75) * 0.17 + sin(vWaterUv.y * 2.8 - uTime * 2.1) * 0.06,
              1.0,
              sin(vWaterUv.y * 1.15 - uTime * 1.45) * 0.17 + cos(vWaterUv.x * 2.6 + uTime * 1.9) * 0.06
            ));
            vec3 halfV = normalize(normalize(uSunDir) + viewW);
            float ndh = max(0.0, dot(rippleN, halfV));
            float sparkle = smoothstep(0.84, 0.99, sin(vWaterUv.x * 7.6 + uTime * 3.0) * cos(vWaterUv.y * 7.1 - uTime * 2.5));
            col += uSunColor * (pow(ndh, ${isMed ? '84.0' : '64.0'}) * ${isMed ? '1.25' : '1.0'} + pow(ndh, 18.0) * 0.18 + sparkle * pow(ndh, 10.0) * 0.58);
            float fogFactor = 1.0 - exp(-uFogDensity * uFogDensity * dist * dist);
            col = mix(col, uFogColor, clamp(fogFactor, 0.0, 1.0));
            gl_FragColor = vec4(col, uOpacity);
          }
        `,
      }),
    );
  }
  if (season === 'winter') {
    // Solid frosted winter ice sheet — walkable on foot, ultra-fast single draw call on all phones!
    wMat = track(
      new THREE.MeshStandardMaterial({
        color: 0xcbe8f7,
        roughness: 0.24,
        metalness: 0.14,
        transparent: true,
        opacity: 0.94,
        envMapIntensity: allowShadows ? 0.45 : 0.0,
      }),
    );
  }
  const waterMesh = new THREE.Mesh(wGeo, wMat);
  if (season === 'winter') {
    waterMesh.position.y = 0.04;
  }
  waterMesh.receiveShadow = qb.waterMode === 'high' && allowShadows;
  waterMesh.renderOrder = 2;
  root.add(waterMesh);

  // --- 3. Detailed Pier Planks & Support Pilings ---
  const pierMat = track(new THREE.MeshStandardMaterial({ map: woodTex, normalMap: woodNormal, normalScale: new THREE.Vector2(0.65, 0.65), roughness: 0.84, metalness: 0.02, envMapIntensity: 0.0 }));
  const logMat = track(new THREE.MeshStandardMaterial({ map: logTex, normalMap: logNormal, normalScale: new THREE.Vector2(0.65, 0.65), roughness: 0.9, metalness: 0.02, envMapIntensity: 0.0 }));
  const plankGeo = track(new THREE.BoxGeometry(0.986, 0.16, 0.986));
  const pilingGeo = track(new THREE.CylinderGeometry(0.11, 0.13, 4.6, 6));

  if (world.pierTiles.length > 0) {
    const pierInst = new THREE.InstancedMesh(plankGeo, pierMat, world.pierTiles.length);
    pierInst.castShadow = allowShadows;
    pierInst.receiveShadow = true;
    const pilingPositions: { x: number; z: number }[] = [];
    for (let i = 0; i < world.pierTiles.length; i++) {
      const pt = world.pierTiles[i];
      dummy.position.set(pt.x + 0.5, 0.5, pt.y + 0.5);
      dummy.rotation.set(0, 0, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      pierInst.setMatrixAt(i, dummy.matrix);
      if ((pt.x + pt.y) % 2 === 0) pilingPositions.push({ x: pt.x + 0.5, z: pt.y + 0.5 });
    }
    pierInst.instanceMatrix.needsUpdate = true;
    pierInst.computeBoundingSphere();
    root.add(pierInst);

    if (pilingPositions.length > 0) {
      const pilings = new THREE.InstancedMesh(pilingGeo, logMat, pilingPositions.length);
      for (let i = 0; i < pilingPositions.length; i++) {
        // Piling height is 4.6m; center at -2.04m puts top at +0.26m, well below plank bottom (+0.42m)!
        dummy.position.set(pilingPositions[i].x, -2.04, pilingPositions[i].z);
        dummy.rotation.set(0, 0, 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        pilings.setMatrixAt(i, dummy.matrix);
      }
      pilings.instanceMatrix.needsUpdate = true;
      pilings.computeBoundingSphere();
      root.add(pilings);
    }

    // Low flat-mounted iron mooring cleats strictly ON TOP of outer pier edges (no stakes poking through planks!)
    const pierSet = new Set(world.pierTiles.map((pt) => `${pt.x},${pt.y}`));
    const edgeCleats: { x: number; z: number; rotY: number }[] = [];
    for (const pt of world.pierTiles) {
      const hasL = pierSet.has(`${pt.x - 1},${pt.y}`);
      const hasR = pierSet.has(`${pt.x + 1},${pt.y}`);
      const hasU = pierSet.has(`${pt.x},${pt.y - 1}`);
      const hasD = pierSet.has(`${pt.x},${pt.y + 1}`);
      const txL = pt.x > 0 && isWaterTile(world.tiles[pt.y * world.cols + (pt.x - 1)] as GroundTile);
      const txR = pt.x < world.cols - 1 && isWaterTile(world.tiles[pt.y * world.cols + (pt.x + 1)] as GroundTile);
      const tyU = pt.y > 0 && isWaterTile(world.tiles[(pt.y - 1) * world.cols + pt.x] as GroundTile);
      const tyD = pt.y < world.rows - 1 && isWaterTile(world.tiles[(pt.y + 1) * world.cols + pt.x] as GroundTile);
      if ((pt.x + pt.y) % 3 !== 0) continue;
      if (!hasL && txL) edgeCleats.push({ x: pt.x + 0.06, z: pt.y + 0.5, rotY: Math.PI / 2 });
      else if (!hasR && txR) edgeCleats.push({ x: pt.x + 0.94, z: pt.y + 0.5, rotY: Math.PI / 2 });
      else if (!hasU && tyU) edgeCleats.push({ x: pt.x + 0.5, z: pt.y + 0.06, rotY: 0 });
      else if (!hasD && tyD) edgeCleats.push({ x: pt.x + 0.5, z: pt.y + 0.94, rotY: 0 });
    }
    const chosenCleats = edgeCleats.slice(0, 10);
    if (chosenCleats.length > 0) {
      const cleatGeo = track(new THREE.BoxGeometry(0.28, 0.08, 0.09));
      const cleatMat = track(new THREE.MeshStandardMaterial({ color: 0x3b424c, roughness: 0.42, metalness: 0.82 }));
      const bMesh = new THREE.InstancedMesh(cleatGeo, cleatMat, chosenCleats.length);
      for (let i = 0; i < chosenCleats.length; i++) {
        // Deck top is y = 0.58; cleat height 0.08 centered at 0.62 rests flush ON TOP with zero penetration
        dummy.position.set(chosenCleats[i].x, 0.62, chosenCleats[i].z);
        dummy.rotation.set(0, chosenCleats[i].rotY, 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        bMesh.setMatrixAt(i, dummy.matrix);
      }
      bMesh.instanceMatrix.needsUpdate = true;
      bMesh.computeBoundingSphere();
      root.add(bMesh);
    }
  }

  // Shared 3D-relief materials (1-sample normalMaps + zero envMap overhead for budget Androids!)
  const ironMat = track(new THREE.MeshStandardMaterial({ color: 0x353b42, normalMap: stoneNormal, normalScale: new THREE.Vector2(0.55, 0.55), roughness: 0.36, metalness: 0.84, envMapIntensity: 0.0 }));
  const brassMat = track(new THREE.MeshStandardMaterial({ color: 0xd9a84e, roughness: 0.28, metalness: 0.86, envMapIntensity: 0.0 }));
  const stoneMat = track(
    new THREE.MeshStandardMaterial({
      color: colStone,
      map: stoneTex,
      normalMap: stoneNormal,
      normalScale: new THREE.Vector2(0.8, 0.8),
      roughness: 0.92,
      envMapIntensity: 0.0,
      flatShading: true,
    }),
  );
  const clothRedMat = track(new THREE.MeshStandardMaterial({ color: 0xb84637, roughness: 0.84, envMapIntensity: 0.0 }));
  const clothCreamMat = track(new THREE.MeshStandardMaterial({ color: 0xf2e7ce, roughness: 0.86, envMapIntensity: 0.0 }));
  const roofMat = track(new THREE.MeshStandardMaterial({ map: roofShingle, normalMap: roofNormal, normalScale: new THREE.Vector2(0.75, 0.75), roughness: 0.82, envMapIntensity: 0.0, side: THREE.DoubleSide }));
  const roofGreenMat = track(new THREE.MeshStandardMaterial({ map: greenShingle, normalMap: greenRoofNormal, normalScale: new THREE.Vector2(0.75, 0.75), roughness: 0.8, envMapIntensity: 0.0, side: THREE.DoubleSide }));
  const glowWindowMat = track(
    new THREE.MeshStandardMaterial({
      color: 0xffe29c,
      emissive: 0xffa438,
      emissiveIntensity: 1.5,
      roughness: 0.2,
    }),
  );

  const attachWindSway = (mat: THREE.MeshStandardMaterial, freq: number, amp: number, yBias = 0.0) => {
    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uTime = waterUniforms.uTime;
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', '#include <common>\nuniform float uTime;')
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          #ifdef USE_INSTANCING
            float wPhase = instanceMatrix[3].x * 0.31 + instanceMatrix[3].z * 0.27;
          #else
            float wPhase = 0.0;
          #endif
          float wFactor = max(0.0, transformed.y + ${yBias.toFixed(2)});
          transformed.x += sin(uTime * ${freq.toFixed(2)} + wPhase) * ${amp.toFixed(3)} * wFactor;
          transformed.z += cos(uTime * ${(freq * 0.82).toFixed(2)} + wPhase * 1.13) * ${(amp * 0.72).toFixed(3)} * wFactor;`,
        );
    };
  };

  const lanternLights: THREE.PointLight[] = [];
  const lanternGlows: THREE.Sprite[] = [];
  const makeLanternPost = (x: number, z: number, yBase: number) => {
    const g = new THREE.Group();
    g.position.set(x, yBase, z);
    const pole = new THREE.Mesh(track(new THREE.CylinderGeometry(0.06, 0.085, 2.0, 6)), logMat);
    pole.position.y = 1.0;
    pole.castShadow = !isSoftwareGl;
    g.add(pole);
    const arm = new THREE.Mesh(track(new THREE.BoxGeometry(0.46, 0.08, 0.08)), ironMat);
    arm.position.set(0.2, 1.92, 0);
    g.add(arm);
    const cap = new THREE.Mesh(track(new THREE.ConeGeometry(0.17, 0.14, 4)), ironMat);
    cap.position.set(0.36, 1.78, 0);
    g.add(cap);
    const bulb = new THREE.Mesh(track(new THREE.BoxGeometry(0.17, 0.22, 0.17)), glowWindowMat);
    bulb.position.set(0.36, 1.62, 0);
    g.add(bulb);
    const glow = new THREE.Sprite(
      track(
        new THREE.SpriteMaterial({
          map: lanternGlowTex,
          transparent: true,
          opacity: 0.45,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        }),
      ),
    );
    glow.position.set(0.36, 1.62, 0);
    glow.scale.set(2.4, 2.4, 1);
    g.add(glow);
    lanternGlows.push(glow);
    root.add(g);
    if (allowShadows && lanternLights.length < qb.lanternLights) {
      const l = new THREE.PointLight(0xffb454, 7.0, 14, 2);
      l.position.set(x + 0.36, yBase + 1.6, z);
      root.add(l);
      lanternLights.push(l);
    }
  };

  // Painted realistic window glass texture (warm amber hearth glow + reflective blue-sky sheen!)
  const winCanvas = document.createElement('canvas');
  winCanvas.width = 128;
  winCanvas.height = 128;
  {
    const wctx = winCanvas.getContext('2d')!;
    const wg = wctx.createLinearGradient(0, 0, 0, 128);
    wg.addColorStop(0, '#4f6d8a');
    wg.addColorStop(0.45, '#d49d53');
    wg.addColorStop(1, '#ffcf78');
    wctx.fillStyle = wg;
    wctx.fillRect(0, 0, 128, 128);
    // Diagonal glass reflection highlights
    wctx.fillStyle = 'rgba(255, 250, 235, 0.24)';
    wctx.beginPath();
    wctx.moveTo(14, 0);
    wctx.lineTo(42, 0);
    wctx.lineTo(0, 56);
    wctx.lineTo(0, 28);
    wctx.closePath();
    wctx.fill();
    wctx.beginPath();
    wctx.moveTo(64, 0);
    wctx.lineTo(80, 0);
    wctx.lineTo(0, 108);
    wctx.lineTo(0, 88);
    wctx.closePath();
    wctx.fill();
    // Subtle inner shadow border
    wctx.strokeStyle = 'rgba(25, 16, 10, 0.45)';
    wctx.lineWidth = 10;
    wctx.strokeRect(5, 5, 118, 118);
  }
  const winTex = track(new THREE.CanvasTexture(winCanvas));
  winTex.colorSpace = THREE.SRGBColorSpace;
  const winGlassMat = track(
    new THREE.MeshStandardMaterial({
      map: winTex,
      emissive: 0xff9f38,
      emissiveMap: winTex,
      emissiveIntensity: 0.72,
      roughness: 0.14,
      metalness: 0.35,
    }),
  );

  // Helper to add a framed glowing architectural window with sill, lintel & mullions
  const makeWindow = (parent: THREE.Group, wx: number, wy: number, wz: number, rotY = 0) => {
    const wg = new THREE.Group();
    wg.position.set(wx, wy, wz);
    wg.rotation.y = rotY;
    const frame = new THREE.Mesh(track(new THREE.BoxGeometry(1.12, 0.94, 0.14)), logMat);
    const sill = new THREE.Mesh(track(new THREE.BoxGeometry(1.24, 0.09, 0.24)), logMat);
    sill.position.set(0, -0.49, 0.04);
    const lintel = new THREE.Mesh(track(new THREE.BoxGeometry(1.2, 0.08, 0.2)), logMat);
    lintel.position.set(0, 0.49, 0.02);
    const pane = new THREE.Mesh(track(new THREE.BoxGeometry(0.92, 0.74, 0.16)), winGlassMat);
    const barV = new THREE.Mesh(track(new THREE.BoxGeometry(0.055, 0.76, 0.18)), logMat);
    const barH = new THREE.Mesh(track(new THREE.BoxGeometry(0.94, 0.055, 0.18)), logMat);
    wg.add(frame, sill, lintel, pane, barV, barH);
    parent.add(wg);
  };

  // Helper to add soft ambient ground contact shadow disc beneath buildings & props
  const contactShadowTex = track(makeContactShadowTexture());
  const addContactShadow = (parent: THREE.Group, rx: number, rz: number, opacity = 0.42) => {
    const sm = new THREE.Mesh(
      track(new THREE.PlaneGeometry(rx, rz)),
      track(
        new THREE.MeshBasicMaterial({
          map: contactShadowTex,
          transparent: true,
          opacity,
          depthWrite: false,
          polygonOffset: true,
          polygonOffsetFactor: -1,
          polygonOffsetUnits: -2,
        }),
      ),
    );
    sm.rotation.x = -Math.PI / 2;
    sm.position.y = 0.045;
    sm.renderOrder = 1;
    parent.add(sm);
  };

  // --- 4. Upgraded Composite Buildings & Crisp 3D Floating Labels ---
  // Market Stall
  {
    const x = world.marketZone.x * WORLD_UNIT;
    const z = world.marketZone.y * WORLD_UNIT;
    const y = getWalkSurfaceY(world, world.marketZone.x, world.marketZone.y);
    const g = new THREE.Group();
    g.position.set(x, y, z);

    const floorGeo = track(new THREE.BoxGeometry(3.8, 0.18, 2.5));
    applyUniformBoxUVs(floorGeo, 1.8);
    const floor = new THREE.Mesh(floorGeo, logMat);
    floor.position.y = 0.09;
    floor.receiveShadow = true;
    g.add(floor);
    for (const [px, pz] of [[-1.65, -1.05], [1.65, -1.05], [-1.65, 1.05], [1.65, 1.05]]) {
      const p = new THREE.Mesh(track(new THREE.BoxGeometry(0.18, 2.3, 0.18)), logMat);
      p.position.set(px, 1.15, pz);
      p.castShadow = !isSoftwareGl;
      g.add(p);
    }
    const counterGeo = track(new THREE.BoxGeometry(3.3, 0.9, 0.82));
    applyUniformBoxUVs(counterGeo, 1.6);
    const counter = new THREE.Mesh(counterGeo, pierMat);
    counter.position.set(0, 0.54, 0.52);
    counter.castShadow = !isSoftwareGl;
    g.add(counter);

    // Striped canopy awning
    for (let s = -2; s <= 2; s++) {
      const seg = new THREE.Mesh(
        track(new THREE.BoxGeometry(0.82, 0.14, 2.9)),
        Math.abs(s) % 2 === 0 ? clothRedMat : clothCreamMat,
      );
      seg.position.set(s * 0.82, 2.42, 0.05);
      seg.rotation.x = 0.18;
      seg.castShadow = !isSoftwareGl;
      g.add(seg);
    }
    // Crates & fish display
    const crate1 = new THREE.Mesh(track(new THREE.BoxGeometry(0.82, 0.45, 0.62)), pierMat);
    crate1.position.set(-0.9, 1.2, 0.5);
    const crate2 = new THREE.Mesh(track(new THREE.BoxGeometry(0.76, 0.45, 0.62)), pierMat);
    crate2.position.set(0.85, 1.2, 0.5);
    const fish1 = new THREE.Mesh(
      track(new THREE.BoxGeometry(0.42, 0.12, 0.18)),
      track(new THREE.MeshStandardMaterial({ color: 0x6ea8d6, roughness: 0.3, metalness: 0.4 })),
    );
    fish1.position.set(-0.9, 1.46, 0.5);
    const fish2 = new THREE.Mesh(
      track(new THREE.BoxGeometry(0.42, 0.12, 0.18)),
      track(new THREE.MeshStandardMaterial({ color: 0xd99b43, roughness: 0.3, metalness: 0.4 })),
    );
    fish2.position.set(0.85, 1.46, 0.5);
    g.add(crate1, crate2, fish1, fish2);

    const lbl = createWorldLabelSprite('РЫНОК', '#e08b63');
    lbl.position.set(0, 3.65, 0);
    g.add(lbl);
    addContactShadow(g, 5.4, 4.2, 0.45);
    root.add(g);
    colliders.push({ x: world.marketZone.x, y: world.marketZone.y, r: 48 });
  }

  // Tackle Shop (GRAND Expanded Two-Bay Timber Store with Porch, Rod Racks, Barrels & Lantern!)
  {
    const x = world.tackleZone.x * WORLD_UNIT;
    const z = world.tackleZone.y * WORLD_UNIT;
    const y = getWalkSurfaceY(world, world.tackleZone.x, world.tackleZone.y);
    const g = new THREE.Group();
    g.position.set(x, y, z);

    addContactShadow(g, 8.8, 6.8, 0.5);

    const baseGeo = track(new THREE.BoxGeometry(6.8, 0.42, 4.8));
    applyUniformBoxUVs(baseGeo, 2.0);
    const base = new THREE.Mesh(baseGeo, stoneMat);
    base.position.y = 0.21;
    base.receiveShadow = true;
    g.add(base);
    const wallsGeo = track(new THREE.BoxGeometry(6.2, 2.85, 4.1));
    applyUniformBoxUVs(wallsGeo, 2.0);
    const walls = new THREE.Mesh(wallsGeo, pierMat);
    walls.position.y = 1.82;
    walls.castShadow = !isSoftwareGl;
    walls.receiveShadow = true;
    g.add(walls);

    // Horizontal log ribs for handcrafted cabin texture
    for (const cy of [0.95, 1.75, 2.55, 3.15]) {
      const rib = new THREE.Mesh(track(new THREE.BoxGeometry(6.42, 0.14, 4.32)), logMat);
      rib.position.y = cy;
      g.add(rib);
    }

    // Overhanging gabled green-shingle roof + ridge beam
    const roof = new THREE.Mesh(track(createGabledRoofGeometry(6.6, 4.4, 2.15, 0.65)), roofGreenMat);
    roof.position.y = 3.25;
    roof.castShadow = !isSoftwareGl;
    g.add(roof);
    const shopRidge = new THREE.Mesh(track(new THREE.BoxGeometry(0.24, 0.24, 5.75)), logMat);
    shopRidge.position.y = 5.38;
    g.add(shopRidge);

    // Solid wooden triangular gable walls closing front & back under roof peak!
    const gableShape = new THREE.Shape();
    gableShape.moveTo(-3.12, 0);
    gableShape.lineTo(0, 1.98);
    gableShape.lineTo(3.12, 0);
    gableShape.closePath();
    const gableGeo = track(new THREE.ExtrudeGeometry(gableShape, { depth: 4.12, bevelEnabled: false }));
    gableGeo.translate(0, 0, -2.06);
    gableGeo.computeVertexNormals();
    applyUniformBoxUVs(gableGeo, 2.1);
    const gableMesh = new THREE.Mesh(gableGeo, pierMat);
    gableMesh.position.y = 3.24;
    g.add(gableMesh);

    // Covered front porch with stone footing pads, wooden steps, posts, railings & properly fitted sloped awning
    const porchDeck = new THREE.Mesh(track(new THREE.BoxGeometry(6.4, 0.24, 1.7)), logMat);
    porchDeck.position.set(0, 0.42, 2.85);
    porchDeck.receiveShadow = true;
    const porchSteps = new THREE.Mesh(track(new THREE.BoxGeometry(2.1, 0.22, 0.65)), stoneMat);
    porchSteps.position.set(0, 0.19, 3.92);
    g.add(porchDeck, porchSteps);
    for (const px of [-2.9, -1.15, 1.15, 2.9]) {
      const post = new THREE.Mesh(track(new THREE.BoxGeometry(0.18, 2.38, 0.18)), logMat);
      post.position.set(px, 1.62, 3.55);
      post.castShadow = !isSoftwareGl;
      const footing = new THREE.Mesh(track(new THREE.BoxGeometry(0.28, 0.18, 0.28)), stoneMat);
      footing.position.set(px, 0.49, 3.55);
      g.add(post, footing);
    }
    const headerBeam = new THREE.Mesh(track(new THREE.BoxGeometry(6.05, 0.16, 0.22)), logMat);
    headerBeam.position.set(0, 2.74, 3.55);
    const railL = new THREE.Mesh(track(new THREE.BoxGeometry(1.75, 0.11, 0.12)), logMat);
    railL.position.set(-2.02, 1.25, 3.55);
    const railR = new THREE.Mesh(track(new THREE.BoxGeometry(1.75, 0.11, 0.12)), logMat);
    railR.position.set(2.02, 1.25, 3.55);
    g.add(headerBeam, railL, railR);

    // Properly fitted sloped striped canvas awning (flush between wall z=2.08 & porch beam z=3.55, zero overshoot!)
    const segCount = 9;
    const totalAwningW = 5.92;
    const segW = totalAwningW / segCount;
    for (let s = 0; s < segCount; s++) {
      const ax = -totalAwningW / 2 + segW * (s + 0.5);
      const mat = s % 2 === 0 ? clothCreamMat : roofGreenMat;
      const seg = new THREE.Mesh(track(new THREE.BoxGeometry(segW, 0.08, 1.62)), mat);
      seg.position.set(ax, 2.94, 2.86);
      seg.rotation.x = 0.22;
      seg.castShadow = !isSoftwareGl;
      const valance = new THREE.Mesh(track(new THREE.BoxGeometry(segW, 0.24, 0.06)), mat);
      valance.position.set(ax, 2.66, 3.63);
      g.add(seg, valance);
    }

    // Wide double entrance doors
    const doorFrame = new THREE.Mesh(track(new THREE.BoxGeometry(1.56, 2.02, 0.18)), logMat);
    doorFrame.position.set(0, 1.42, 2.08);
    const doorL = new THREE.Mesh(track(new THREE.BoxGeometry(0.64, 1.86, 0.2)), pierMat);
    doorL.position.set(-0.34, 1.38, 2.1);
    const doorR = new THREE.Mesh(track(new THREE.BoxGeometry(0.64, 1.86, 0.2)), pierMat);
    doorR.position.set(0.34, 1.38, 2.1);
    const knobL = new THREE.Mesh(track(new THREE.SphereGeometry(0.06, 6, 6)), brassMat);
    knobL.position.set(-0.1, 1.26, 2.22);
    const knobR = new THREE.Mesh(track(new THREE.SphereGeometry(0.06, 6, 6)), brassMat);
    knobR.position.set(0.1, 1.26, 2.22);
    g.add(doorFrame, doorL, doorR, knobL, knobR);

    // Rich glowing display windows all around
    makeWindow(g, -1.9, 1.72, 2.08);
    makeWindow(g, 1.9, 1.72, 2.08);
    makeWindow(g, -1.8, 1.72, -2.08);
    makeWindow(g, 1.8, 1.72, -2.08);
    makeWindow(g, 3.12, 1.72, 0, Math.PI / 2);
    makeWindow(g, -3.12, 1.72, 0, Math.PI / 2);

    // Grounded wooden rod rack with base tray, slotted bar, cork handles & reels!
    const rackBase = new THREE.Mesh(track(new THREE.BoxGeometry(1.32, 0.16, 0.34)), logMat);
    rackBase.position.set(-2.11, 0.62, 2.66);
    const rackBar = new THREE.Mesh(track(new THREE.BoxGeometry(1.32, 0.1, 0.16)), logMat);
    rackBar.position.set(-2.11, 1.56, 2.48);
    g.add(rackBase, rackBar);
    const rodColors = [0xd4a448, 0x4ca66f, 0x4f88c2, 0xd45a4a, 0xe8d5b0];
    const corkMat = track(new THREE.MeshStandardMaterial({ color: 0xa67c52, roughness: 0.9 }));
    for (let i = 0; i < 5; i++) {
      const rx = -2.55 + i * 0.22;
      const rod = new THREE.Mesh(
        track(new THREE.CylinderGeometry(0.016, 0.032, 2.18, 6)),
        track(new THREE.MeshStandardMaterial({ color: rodColors[i], roughness: 0.32 })),
      );
      rod.position.set(rx, 1.72, 2.48);
      rod.rotation.x = -0.15;
      const handle = new THREE.Mesh(track(new THREE.CylinderGeometry(0.036, 0.038, 0.34, 6)), corkMat);
      handle.position.set(rx, 0.84, 2.62);
      handle.rotation.x = -0.15;
      const reel = new THREE.Mesh(track(new THREE.CylinderGeometry(0.055, 0.055, 0.06, 8)), brassMat);
      reel.rotation.z = Math.PI / 2;
      reel.position.set(rx, 1.0, 2.66);
      g.add(rod, handle, reel);
    }

    // Wooden tackle crates & barrel on the porch
    const barrel = new THREE.Mesh(track(new THREE.CylinderGeometry(0.38, 0.34, 0.86, 8)), logMat);
    barrel.position.set(2.35, 0.96, 2.75);
    const crate1 = new THREE.Mesh(track(new THREE.BoxGeometry(0.75, 0.56, 0.65)), pierMat);
    crate1.position.set(1.55, 0.82, 2.85);
    const porchBulb = new THREE.Mesh(track(new THREE.BoxGeometry(0.24, 0.3, 0.24)), glowWindowMat);
    porchBulb.position.set(0, 2.46, 3.45);
    g.add(barrel, crate1, porchBulb);

    const chimney = new THREE.Mesh(track(new THREE.BoxGeometry(0.68, 2.0, 0.68)), stoneMat);
    chimney.position.set(1.9, 4.15, -0.95);
    g.add(chimney);

    const lbl = createWorldLabelSprite('МАГАЗИН СНАСТЕЙ', '#78bd86');
    lbl.position.set(0, 6.25, 0);
    lbl.scale.set(4.5, 0.84, 1);
    g.add(lbl);
    root.add(g);
    colliders.push({ x: world.tackleZone.x, y: world.tackleZone.y, r: 64 });
  }

  // Atlas Signpost with rich illustrated parchment cartographic World Map!
  {
    const x = world.atlasZone.x * WORLD_UNIT;
    const z = world.atlasZone.y * WORLD_UNIT;
    const y = getWalkSurfaceY(world, world.atlasZone.x, world.atlasZone.y);
    const g = new THREE.Group();
    g.position.set(x, y, z);

    const mapCanvas = document.createElement('canvas');
    mapCanvas.width = 512;
    mapCanvas.height = 320;
    {
      const mctx = mapCanvas.getContext('2d')!;
      // Aged ocean gradient with subtle bathymetry rings
      const og = mctx.createRadialGradient(256, 160, 20, 256, 160, 280);
      og.addColorStop(0, '#5aa2c4');
      og.addColorStop(0.6, '#397ea3');
      og.addColorStop(1, '#265c7a');
      mctx.fillStyle = og;
      mctx.fillRect(0, 0, 512, 320);
      // Latitude / longitude grid lines
      mctx.strokeStyle = 'rgba(235, 244, 250, 0.16)';
      mctx.lineWidth = 1.5;
      for (let gx = 64; gx < 512; gx += 64) {
        mctx.beginPath(); mctx.moveTo(gx, 0); mctx.lineTo(gx, 320); mctx.stroke();
      }
      for (let gy = 64; gy < 320; gy += 64) {
        mctx.beginPath(); mctx.moveTo(0, gy); mctx.lineTo(512, gy); mctx.stroke();
      }
      // Continents & islands (lush cartographic landmass + sandy shore rim)
      const drawIsland = (pts: [number, number][]) => {
        mctx.beginPath();
        pts.forEach(([px, py], i) => (i === 0 ? mctx.moveTo(px, py) : mctx.lineTo(px, py)));
        mctx.closePath();
        mctx.fillStyle = '#d9c698';
        mctx.fill();
        mctx.lineWidth = 8;
        mctx.strokeStyle = 'rgba(130, 210, 224, 0.45)';
        mctx.stroke();
        mctx.fillStyle = '#6da15a';
        mctx.fill();
        mctx.lineWidth = 2;
        mctx.strokeStyle = '#3b5732';
        mctx.stroke();
      };
      drawIsland([[48, 86], [122, 58], [174, 88], [160, 148], [124, 178], [72, 162], [44, 122]]);
      drawIsland([[226, 72], [312, 62], [372, 108], [358, 172], [296, 188], [244, 152]]);
      drawIsland([[152, 212], [224, 200], [260, 242], [202, 278], [142, 256]]);
      drawIsland([[384, 206], [448, 198], [472, 244], [428, 274], [376, 250]]);
      // Dashed nautical fishing routes
      mctx.setLineDash([7, 6]);
      mctx.strokeStyle = 'rgba(255, 232, 168, 0.85)';
      mctx.lineWidth = 2.5;
      mctx.beginPath();
      mctx.moveTo(135, 130);
      mctx.quadraticCurveTo(195, 108, 258, 122);
      mctx.quadraticCurveTo(320, 140, 405, 226);
      mctx.stroke();
      mctx.setLineDash([]);
      // Red location pins
      for (const [px, py] of [[126, 124], [284, 118], [198, 236], [424, 234]]) {
        mctx.fillStyle = '#e04a3f';
        mctx.beginPath();
        mctx.arc(px, py, 7, 0, Math.PI * 2);
        mctx.fill();
        mctx.strokeStyle = '#fff5e0';
        mctx.lineWidth = 2;
        mctx.stroke();
      }
      // Ornate compass rose
      const cx = 62;
      const cy = 262;
      mctx.fillStyle = 'rgba(24, 34, 42, 0.65)';
      mctx.beginPath(); mctx.arc(cx, cy, 28, 0, Math.PI * 2); mctx.fill();
      mctx.strokeStyle = '#f5d27a'; mctx.lineWidth = 2.5; mctx.stroke();
      mctx.fillStyle = '#f5d27a';
      mctx.beginPath(); mctx.moveTo(cx, cy - 22); mctx.lineTo(cx + 6, cy); mctx.lineTo(cx, cy + 22); mctx.lineTo(cx - 6, cy); mctx.closePath(); mctx.fill();
      mctx.beginPath(); mctx.moveTo(cx - 22, cy); mctx.lineTo(cx, cy + 6); mctx.lineTo(cx + 22, cy); mctx.lineTo(cx, cy - 6); mctx.closePath(); mctx.fill();
      // Decorative parchment frame border
      mctx.strokeStyle = '#5c3c22';
      mctx.lineWidth = 14;
      mctx.strokeRect(7, 7, 498, 306);
      mctx.strokeStyle = '#d9b264';
      mctx.lineWidth = 3;
      mctx.strokeRect(16, 16, 480, 288);
    }
    const mapTex = track(new THREE.CanvasTexture(mapCanvas));
    mapTex.colorSpace = THREE.SRGBColorSpace;
    mapTex.anisotropy = maxAnisotropy;

    const plinth = new THREE.Mesh(track(new THREE.CylinderGeometry(0.62, 0.78, 0.36, 8)), stoneMat);
    plinth.position.y = 0.18;
    g.add(plinth);
    const p1 = new THREE.Mesh(track(new THREE.BoxGeometry(0.16, 1.88, 0.16)), logMat);
    p1.position.set(-0.86, 1.08, 0);
    const p2 = new THREE.Mesh(track(new THREE.BoxGeometry(0.16, 1.88, 0.16)), logMat);
    p2.position.set(0.86, 1.08, 0);
    const board = new THREE.Mesh(track(new THREE.BoxGeometry(2.04, 1.32, 0.14)), logMat);
    board.position.set(0, 1.56, 0);
    board.castShadow = !isSoftwareGl;
    const mapFace = new THREE.Mesh(
      track(new THREE.PlaneGeometry(1.82, 1.14)),
      track(
        new THREE.MeshBasicMaterial({
          map: mapTex,
          polygonOffset: true,
          polygonOffsetFactor: -2,
          polygonOffsetUnits: -2,
        }),
      ),
    );
    mapFace.position.set(0, 1.56, 0.095);
    const mapFaceBack = mapFace.clone();
    mapFaceBack.rotation.y = Math.PI;
    mapFaceBack.position.z = -0.095;
    const roofCap = new THREE.Mesh(track(createGabledRoofGeometry(2.26, 0.62, 0.44, 0.2)), roofMat);
    roofCap.position.set(0, 2.24, 0);
    g.add(p1, p2, board, mapFace, mapFaceBack, roofCap);

    const lbl = createWorldLabelSprite('КАРТА МИРА', '#75b6f0');
    lbl.position.set(0, 3.2, 0);
    lbl.scale.set(3.5, 0.66, 1);
    g.add(lbl);
    root.add(g);
    colliders.push({ x: world.atlasZone.x, y: world.atlasZone.y, r: 24 });
  }

  // Worm Patch
  {
    const x = world.wormZone.x * WORLD_UNIT;
    const z = world.wormZone.y * WORLD_UNIT;
    const y = getWalkSurfaceY(world, world.wormZone.x, world.wormZone.y);
    const g = new THREE.Group();
    g.position.set(x, y, z);
    const dirt = new THREE.Mesh(
      track(new THREE.CylinderGeometry(1.35, 1.55, 0.26, 9)),
      track(new THREE.MeshStandardMaterial({ color: 0x4b3322, roughness: 0.98 })),
    );
    dirt.position.y = 0.08;
    dirt.receiveShadow = true;
    g.add(dirt);
    const shovelHandle = new THREE.Mesh(track(new THREE.CylinderGeometry(0.045, 0.045, 1.2, 5)), pierMat);
    shovelHandle.position.set(0.35, 0.58, 0.1);
    shovelHandle.rotation.z = 0.25;
    const shovelBlade = new THREE.Mesh(track(new THREE.BoxGeometry(0.26, 0.3, 0.05)), ironMat);
    shovelBlade.position.set(0.5, 0.2, 0.1);
    shovelBlade.rotation.z = 0.25;
    g.add(shovelHandle, shovelBlade);

    const lbl = createWorldLabelSprite('ЧЕРВИ', '#d6a46f');
    lbl.position.set(0, 2.05, 0);
    g.add(lbl);
    root.add(g);
  }

  // --- Player Grand Log Mansion / House (2x Width & Depth, 3 Stages + Wrap-Around Porch + Chimney Smoke!) ---
  const houseGroup = new THREE.Group();
  const hx3 = world.houseZone.x * WORLD_UNIT;
  const hz3 = world.houseZone.y * WORLD_UNIT;
  const hy3 = getWalkSurfaceY(world, world.houseZone.x, world.houseZone.y);
  houseGroup.position.set(hx3, hy3, hz3);

  const houseStage0 = new THREE.Group();
  const houseStage1 = new THREE.Group();
  const houseStage2 = new THREE.Group();

  // Stage 0: grand staked foundation + timber log pile
  for (const [sx, sz] of [[-4.0, -3.2], [4.0, -3.2], [-4.0, 3.2], [4.0, 3.2], [0, -3.2], [0, 3.2]]) {
    const stake = new THREE.Mesh(track(new THREE.BoxGeometry(0.32, 0.9, 0.32)), logMat);
    stake.position.set(sx, 0.45, sz);
    houseStage0.add(stake);
  }
  const pile1 = new THREE.Mesh(track(new THREE.CylinderGeometry(0.36, 0.36, 4.2, 8)), pierMat);
  pile1.rotation.z = Math.PI / 2;
  pile1.position.set(-0.3, 0.34, -0.3);
  const pile2 = new THREE.Mesh(track(new THREE.CylinderGeometry(0.34, 0.34, 4.2, 8)), logMat);
  pile2.rotation.z = Math.PI / 2;
  pile2.position.set(0.2, 0.72, -0.1);
  houseStage0.add(pile1, pile2);

  // Stage 1: stone plinth + wide timber walls & corner beams
  const h1BaseGeo = track(new THREE.BoxGeometry(8.8, 0.5, 7.2));
  applyUniformBoxUVs(h1BaseGeo, 2.0);
  const h1Base = new THREE.Mesh(h1BaseGeo, stoneMat);
  h1Base.position.y = 0.25;
  houseStage1.add(h1Base);
  const h1WallsGeo = track(new THREE.BoxGeometry(8.1, 1.85, 6.5));
  applyUniformBoxUVs(h1WallsGeo, 2.1);
  const h1Walls = new THREE.Mesh(h1WallsGeo, pierMat);
  h1Walls.position.y = 1.38;
  h1Walls.castShadow = !isSoftwareGl;
  houseStage1.add(h1Walls);
  for (const [px, pz] of [[-4.05, -3.25], [4.05, -3.25], [-4.05, 3.25], [4.05, 3.25]]) {
    const post = new THREE.Mesh(track(new THREE.BoxGeometry(0.34, 3.2, 0.34)), logMat);
    post.position.set(px, 1.8, pz);
    houseStage1.add(post);
  }

  // Stage 2: GRAND 2x Log Manor with Gabled Roof, Wrap-Around Porch, Double Doors, Windows & Stone Chimney
  const HW = 8.4; // ~2x old 4.4
  const HD = 6.8; // ~2x old 3.6
  const h2BaseGeo = track(new THREE.BoxGeometry(HW + 0.9, 0.55, HD + 0.9));
  applyUniformBoxUVs(h2BaseGeo, 2.0);
  const h2Base = new THREE.Mesh(h2BaseGeo, stoneMat);
  h2Base.position.y = 0.275;
  h2Base.receiveShadow = true;
  houseStage2.add(h2Base);
  const h2WallsGeo = track(new THREE.BoxGeometry(HW, 3.05, HD));
  applyUniformBoxUVs(h2WallsGeo, 2.1);
  const h2Walls = new THREE.Mesh(h2WallsGeo, pierMat);
  h2Walls.position.y = 2.02;
  h2Walls.castShadow = !isSoftwareGl;
  h2Walls.receiveShadow = true;
  houseStage2.add(h2Walls);
  // Horizontal carved log ribs (offset outward cleanly to eliminate Z-fighting)
  for (const ly of [0.95, 1.65, 2.35, 3.05, 3.45]) {
    const logRib = new THREE.Mesh(track(new THREE.BoxGeometry(HW + 0.34, 0.16, HD + 0.34)), logMat);
    logRib.position.y = ly;
    houseStage2.add(logRib);
  }
  // Notched corner log ends
  for (const [cx, cz] of [[-HW / 2, -HD / 2], [HW / 2, -HD / 2], [-HW / 2, HD / 2], [HW / 2, HD / 2]]) {
    const corner = new THREE.Mesh(track(new THREE.BoxGeometry(0.46, 3.2, 0.46)), logMat);
    corner.position.set(cx, 2.05, cz);
    houseStage2.add(corner);
  }

  // Dynamic upper floors (2..10) + movable roof group + panoramic top balcony
  const houseExtraFloors: THREE.Group[] = [];
  const floorHeight = 2.55;
  const builtFloors = Math.max(1, Math.min(10, initialHouse.floors ?? 1));
  for (let f = 2; f <= 10; f++) {
    const fg = new THREE.Group();
    const baseY = 3.55 + (f - 2) * floorHeight;
    fg.position.y = baseY;
    const fWallColor =
      f === 2 ? 0xa37850
      : f === 3 ? 0x7a6552
      : f === 4 ? 0x996d46
      : f === 5 ? 0x3b485c
      : f === 6 ? 0x5c4328
      : f === 7 ? 0x453b38
      : f === 8 ? 0x355c4a
      : f === 9 ? 0x1d3b54
      : 0x2e2942;
    const fwMat = track(new THREE.MeshStandardMaterial({ color: fWallColor, roughness: 0.8, envMapIntensity: 0.0 }));
    const fWallsGeo = track(new THREE.BoxGeometry(HW, floorHeight, HD));
    applyUniformBoxUVs(fWallsGeo, 2.1);
    const fWalls = new THREE.Mesh(fWallsGeo, f >= 5 ? fwMat : pierMat);
    fWalls.position.y = floorHeight * 0.5;
    fWalls.castShadow = allowShadows && f <= 6;
    fg.add(fWalls);
    const trim = new THREE.Mesh(track(new THREE.BoxGeometry(HW + 0.42, 0.2, HD + 0.42)), logMat);
    trim.position.y = 0.08;
    fg.add(trim);
    for (const sx of [-1, 1]) {
      for (const sz of [-1, 1]) {
        const cPost = new THREE.Mesh(track(new THREE.BoxGeometry(0.32, floorHeight + 0.06, 0.32)), logMat);
        cPost.position.set(sx * (HW / 2 + 0.04), floorHeight * 0.5, sz * (HD / 2 + 0.04));
        fg.add(cPost);
      }
    }
    if (f === 5 || f >= 8) {
      const glassColor = f === 8 ? 0x8ef5c8 : f === 9 ? 0x62d4ff : f === 10 ? 0xffb3ec : 0x9fd8ff;
      const emissiveColor = f === 8 ? 0x257a55 : f === 9 ? 0x1f6d9e : f === 10 ? 0x8a3b7d : 0x4a82b5;
      const gMat = track(
        new THREE.MeshStandardMaterial({
          color: glassColor,
          emissive: emissiveColor,
          emissiveIntensity: 0.52,
          roughness: 0.14,
          metalness: 0.35,
        }),
      );
      const gF = new THREE.Mesh(track(new THREE.BoxGeometry(HW - 0.8, 1.48, 0.1)), gMat);
      gF.position.set(0, floorHeight * 0.56, HD / 2 + 0.07);
      const gB = gF.clone(); gB.position.z = -HD / 2 - 0.07;
      const gL = new THREE.Mesh(track(new THREE.BoxGeometry(0.1, 1.48, HD - 0.8)), gMat);
      gL.position.set(-HW / 2 - 0.07, floorHeight * 0.56, 0);
      const gR = gL.clone(); gR.position.x = HW / 2 + 0.07;
      fg.add(gF, gB, gL, gR);
    } else {
      makeWindow(fg, -2.5, floorHeight * 0.52, HD / 2 + 0.08);
      makeWindow(fg, 0, floorHeight * 0.52, HD / 2 + 0.08);
      makeWindow(fg, 2.5, floorHeight * 0.52, HD / 2 + 0.08);
      makeWindow(fg, -2.3, floorHeight * 0.52, -HD / 2 - 0.08);
      makeWindow(fg, 2.3, floorHeight * 0.52, -HD / 2 - 0.08);
      makeWindow(fg, HW / 2 + 0.08, floorHeight * 0.52, -1.6, Math.PI / 2);
      makeWindow(fg, HW / 2 + 0.08, floorHeight * 0.52, 1.6, Math.PI / 2);
      makeWindow(fg, -HW / 2 - 0.08, floorHeight * 0.52, 0, Math.PI / 2);
    }
    fg.visible = initialHouse.stage === 2 && builtFloors >= f;
    houseStage2.add(fg);
    houseExtraFloors.push(fg);
  }

  const houseBalcony = new THREE.Group();
  const balFloor = new THREE.Mesh(track(new THREE.BoxGeometry(HW + 1.8, 0.2, HD + 1.8)), logMat);
  houseBalcony.add(balFloor);
  for (const [bx, bz, bw, bd] of [
    [0, (HD + 1.7) / 2, HW + 1.8, 0.14],
    [0, -(HD + 1.7) / 2, HW + 1.8, 0.14],
    [-(HW + 1.7) / 2, 0, 0.14, HD + 1.8],
    [(HW + 1.7) / 2, 0, 0.14, HD + 1.8],
  ]) {
    const rail = new THREE.Mesh(track(new THREE.BoxGeometry(bw, 0.85, bd)), brassMat);
    rail.position.set(bx, 0.48, bz);
    houseBalcony.add(rail);
  }
  houseBalcony.position.y = 3.55 + Math.max(3, builtFloors - 2) * floorHeight;
  houseBalcony.visible = initialHouse.stage === 2 && builtFloors >= 5;
  houseStage2.add(houseBalcony);

  const houseRoofGroup = new THREE.Group();
  const h2Roof = new THREE.Mesh(track(createGabledRoofGeometry(HW + 0.5, HD + 0.5, 2.75, 0.85)), roofMat);
  h2Roof.castShadow = !isSoftwareGl;
  // Solid triangular gable infill walls under main roof
  const hGableShape = new THREE.Shape();
  hGableShape.moveTo(-HW / 2 - 0.12, 0);
  hGableShape.lineTo(0, 2.55);
  hGableShape.lineTo(HW / 2 + 0.12, 0);
  hGableShape.closePath();
  const hGableGeo = track(new THREE.ExtrudeGeometry(hGableShape, { depth: HD + 0.18, bevelEnabled: false }));
  hGableGeo.translate(0, 0, -(HD + 0.18) / 2);
  hGableGeo.computeVertexNormals();
  applyUniformBoxUVs(hGableGeo, 2.2);
  const hGableMesh = new THREE.Mesh(hGableGeo, pierMat);
  houseRoofGroup.add(h2Roof, hGableMesh);

  const ridgeBeam = new THREE.Mesh(track(new THREE.BoxGeometry(0.32, 0.32, HD + 2.2)), logMat);
  ridgeBeam.position.y = 2.72;
  houseRoofGroup.add(ridgeBeam);

  const h2Chimney = new THREE.Mesh(track(new THREE.BoxGeometry(0.95, 2.8, 0.95)), stoneMat);
  h2Chimney.position.set(2.4, 1.55, -1.6);
  const h2ChimCap = new THREE.Mesh(track(new THREE.BoxGeometry(1.18, 0.2, 1.18)), stoneMat);
  h2ChimCap.position.set(2.4, 3.0, -1.6);
  houseRoofGroup.add(h2Chimney, h2ChimCap);

  houseRoofGroup.position.y = 3.55 + (builtFloors - 1) * floorHeight;
  houseStage2.add(houseRoofGroup);

  // Grand double front entrance door with brass knobs
  const h2DoorFrame = new THREE.Mesh(track(new THREE.BoxGeometry(2.1, 2.2, 0.22)), logMat);
  h2DoorFrame.position.set(0, 1.62, HD / 2 + 0.08);
  const houseDoorPivot = new THREE.Group();
  houseDoorPivot.position.set(-0.92, 1.54, HD / 2 + 0.12);
  const h2Door = new THREE.Mesh(track(new THREE.BoxGeometry(1.84, 2.02, 0.16)), logMat);
  h2Door.position.set(0.92, 0, 0);
  const h2Knob = new THREE.Mesh(track(new THREE.SphereGeometry(0.08, 8, 8)), brassMat);
  h2Knob.position.set(1.58, -0.06, 0.12);
  houseDoorPivot.add(h2Door, h2Knob);
  const h2DoorBacking = new THREE.Mesh(
    track(new THREE.BoxGeometry(1.86, 2.04, 0.08)),
    track(new THREE.MeshBasicMaterial({ color: 0x160e08 })),
  );
  h2DoorBacking.position.set(0, 1.54, HD / 2 + 0.04);
  houseStage2.add(h2DoorFrame, h2DoorBacking, houseDoorPivot);

  // Ground-floor sunlit windows all around
  makeWindow(houseStage2, -2.55, 1.95, HD / 2 + 0.08);
  makeWindow(houseStage2, 2.55, 1.95, HD / 2 + 0.08);
  makeWindow(houseStage2, -2.35, 1.95, -HD / 2 - 0.08);
  makeWindow(houseStage2, 2.35, 1.95, -HD / 2 - 0.08);
  makeWindow(houseStage2, HW / 2 + 0.08, 1.95, -1.6, Math.PI / 2);
  makeWindow(houseStage2, HW / 2 + 0.08, 1.95, 1.6, Math.PI / 2);
  makeWindow(houseStage2, -HW / 2 - 0.08, 1.95, 0, Math.PI / 2);

  // Grand front covered timber porch with stone footing pillars, railings, steps & glowing lanterns!
  const h2Porch = new THREE.Mesh(track(new THREE.BoxGeometry(HW + 0.6, 0.28, 2.0)), logMat);
  h2Porch.position.set(0, 0.44, HD / 2 + 1.0);
  const h2Step = new THREE.Mesh(track(new THREE.BoxGeometry(2.6, 0.28, 0.85)), stoneMat);
  h2Step.position.set(0, 0.14, HD / 2 + 2.25);
  for (const px of [-4.0, -1.5, 1.5, 4.0]) {
    const post = new THREE.Mesh(track(new THREE.BoxGeometry(0.22, 2.5, 0.22)), logMat);
    post.position.set(px, 1.72, HD / 2 + 1.82);
    const pad = new THREE.Mesh(track(new THREE.BoxGeometry(0.36, 0.42, 0.36)), stoneMat);
    pad.position.set(px, 0.21, HD / 2 + 1.82);
    houseStage2.add(post, pad);
  }
  const pRailL = new THREE.Mesh(track(new THREE.BoxGeometry(2.5, 0.14, 0.14)), logMat);
  pRailL.position.set(-2.75, 1.25, HD / 2 + 1.82);
  const pRailR = pRailL.clone();
  pRailR.position.x = 2.75;
  const pAwning = new THREE.Mesh(track(new THREE.BoxGeometry(HW + 0.8, 0.16, 2.15)), roofMat);
  pAwning.position.set(0, 3.04, HD / 2 + 1.05);
  pAwning.rotation.x = 0.2;
  const pLanternL = new THREE.Mesh(track(new THREE.BoxGeometry(0.24, 0.32, 0.24)), glowWindowMat);
  pLanternL.position.set(-1.5, 2.35, HD / 2 + 1.98);
  const pLanternR = pLanternL.clone();
  pLanternR.position.x = 1.5;
  houseStage2.add(h2Porch, h2Step, pRailL, pRailR, pAwning, pLanternL, pLanternR);

  const houseLabelText = initialHouse.stage === 0 ? 'СТРОЙКА ДОМА' : initialHouse.stage === 1 ? 'ДОСТРОИТЬ ДОМ' : builtFloors > 1 ? `МОЙ ДОМ (${builtFloors} эт.)` : 'МОЙ ДОМ';
  const houseLabel = createWorldLabelSprite(houseLabelText, '#f5d27a');
  houseLabel.position.set(0, 7.1 + (builtFloors - 1) * floorHeight, 0);
  houseLabel.scale.set(4.8, 0.9, 1);

  houseStage0.visible = initialHouse.stage === 0;
  houseStage1.visible = initialHouse.stage === 1;
  houseStage2.visible = initialHouse.stage === 2;
  addContactShadow(houseGroup, 11.4, 9.6, 0.48);
  houseGroup.add(houseStage0, houseStage1, houseStage2, houseLabel);
  root.add(houseGroup);
  const houseCollider: SolidCollider = {
    x: world.houseZone.x,
    y: world.houseZone.y,
    r: initialHouse.stage === 0 ? 32 : 76,
  };
  colliders.push(houseCollider);

  // Soft wispy rounded chimney smoke puffs (replaces chunky hexagonal dodecahedrons!)
  const smokePuffs: THREE.Mesh[] = [];
  const smokeMat = track(new THREE.MeshBasicMaterial({ color: 0xeef2f6, transparent: true, opacity: 0.3, depthWrite: false }));
  const smokeGeo = track(new THREE.SphereGeometry(0.42, 8, 6));
  for (let i = 0; i < 4; i++) {
    const puff = new THREE.Mesh(smokeGeo, smokeMat);
    puff.visible = initialHouse.stage === 2;
    root.add(puff);
    smokePuffs.push(puff);
  }
  const chimneyPos = new THREE.Vector3(hx3 + 2.4, hy3 + 6.7, hz3 - 1.6);

  // Special props
  let campfireLight: THREE.PointLight | null = null;
  const campfireFlames: THREE.Mesh[] = [];
  for (const sp of world.specialProps) {
    const x = sp.x * WORLD_UNIT;
    const z = sp.y * WORLD_UNIT;
    const y = getWalkSurfaceY(world, sp.x, sp.y);
    if (sp.kind === 'campfire') {
      const g = new THREE.Group();
      g.position.set(x, y, z);
      for (let i = 0; i < 6; i++) {
        const a = (i / 6) * Math.PI * 2;
        const st = new THREE.Mesh(track(new THREE.DodecahedronGeometry(0.18, 0)), stoneMat);
        st.position.set(Math.cos(a) * 0.55, 0.1, Math.sin(a) * 0.55);
        g.add(st);
      }
      const fl1 = new THREE.Mesh(
        track(new THREE.ConeGeometry(0.28, 0.78, 5)),
        track(new THREE.MeshStandardMaterial({ color: 0xff9a2e, emissive: 0xff6200, emissiveIntensity: 2.2, roughness: 0.4 })),
      );
      fl1.position.y = 0.44;
      const fl2 = new THREE.Mesh(
        track(new THREE.ConeGeometry(0.16, 0.52, 5)),
        track(new THREE.MeshStandardMaterial({ color: 0xffe46b, emissive: 0xffbb24, emissiveIntensity: 2.5, roughness: 0.3 })),
      );
      fl2.position.y = 0.34;
      g.add(fl1, fl2);
      campfireFlames.push(fl1, fl2);
      root.add(g);
      colliders.push({ x: sp.x, y: sp.y, r: 16 });
      if (allowShadows && qb.lanternLights > 0) {
        campfireLight = new THREE.PointLight(0xff8a30, 8, 16, 2);
        campfireLight.position.set(x, y + 1.0, z);
        root.add(campfireLight);
      }
    } else if (sp.kind === 'lantern' || sp.kind === 'stone_lantern') {
      makeLanternPost(x, z, y);
    } else if (sp.kind === 'torii') {
      const g = new THREE.Group();
      g.position.set(x, y, z);
      const tMatRed = track(new THREE.MeshStandardMaterial({ color: 0xc22b26, roughness: 0.58 }));
      for (const px of [-1.25, 1.25]) {
        const col = new THREE.Mesh(track(new THREE.CylinderGeometry(0.18, 0.22, 3.6, 8)), tMatRed);
        col.position.set(px, 1.8, 0);
        g.add(col);
      }
      const topBar = new THREE.Mesh(track(new THREE.BoxGeometry(4.0, 0.28, 0.4)), tMatRed);
      topBar.position.set(0, 3.65, 0);
      const subBar = new THREE.Mesh(track(new THREE.BoxGeometry(3.2, 0.18, 0.24)), tMatRed);
      subBar.position.set(0, 2.85, 0);
      g.add(topBar, subBar);
      root.add(g);
      colliders.push({ x: sp.x - 1.25 * TILE, y: sp.y, r: 10 });
      colliders.push({ x: sp.x + 1.25 * TILE, y: sp.y, r: 10 });
    } else if (sp.kind === 'lighthouse') {
      const g = new THREE.Group();
      g.position.set(x, y, z);
      const tower = new THREE.Mesh(track(new THREE.CylinderGeometry(0.85, 1.4, 6.4, 10)), clothCreamMat);
      tower.position.y = 3.2;
      tower.castShadow = !isSoftwareGl;
      const band = new THREE.Mesh(track(new THREE.CylinderGeometry(1.05, 1.2, 1.2, 10)), clothRedMat);
      band.position.y = 3.2;
      const lightBox = new THREE.Mesh(track(new THREE.CylinderGeometry(0.78, 0.78, 0.85, 8)), glowWindowMat);
      lightBox.position.y = 6.7;
      const dome = new THREE.Mesh(track(new THREE.ConeGeometry(1.0, 1.0, 8)), roofMat);
      dome.position.y = 7.6;
      g.add(tower, band, lightBox, dome);
      root.add(g);
      colliders.push({ x: sp.x, y: sp.y, r: 28 });
    }
  }

  // Note: pier end already has a grounded lantern prop; skip floating water-side dock lantern.

  // --- 5. High-Craft Instanced Biome Trees (3-Tier Spruce / Multi-Cluster Canopies!) ---
  const rawTrees: WorldProp[] = [];
  const rawRocks: WorldProp[] = [];
  const rawReeds: WorldProp[] = [];
  const rawLilies: WorldProp[] = [];
  for (const pr of world.props) {
    if (pr.kind === 'tree') rawTrees.push(pr);
    else if (pr.kind === 'rock' || pr.kind === 'water_rock') rawRocks.push(pr);
    else if (pr.kind === 'reed') rawReeds.push(pr);
    else if (pr.kind === 'lily' || pr.kind === 'lily_flower') rawLilies.push(pr);
  }

  const sampleEvenly = <T,>(arr: T[], maxCount: number): T[] => {
    if (arr.length <= maxCount) return arr;
    const out: T[] = [];
    const stride = arr.length / maxCount;
    for (let i = 0; i < maxCount; i++) out.push(arr[Math.floor(i * stride)]);
    return out;
  };

  const trees = sampleEvenly(rawTrees, qb.trees);
  const rocks = sampleEvenly(rawRocks, qb.rocks);
  const reeds = sampleEvenly(rawReeds, qb.reeds);
  const lilies = sampleEvenly(rawLilies, qb.lilies);

  const treeRecords: TreeInstanceRecord[] = [];
  let treeTrunkMesh: THREE.InstancedMesh | null = null;
  let treeCanopyMesh: THREE.InstancedMesh | null = null;
  let treeStumpMesh: THREE.InstancedMesh | null = null;

  if (trees.length > 0) {
    const style = country.treeStyle;
    const buildPalmTrunk = () => {
      const segs: THREE.BufferGeometry[] = [];
      for (let s = 0; s < 4; s++) {
        const t = s / 3;
        const rBot = 0.34 - s * 0.04;
        const rTop = 0.29 - s * 0.036;
        const seg = new THREE.CylinderGeometry(rTop, rBot, 0.68, 7).toNonIndexed();
        // Slight graceful curve returning cleanly to x=0 at top so crown aligns perfectly!
        const xOff = -0.22 * (1 - t) * (1 - t) + 0.14 * Math.sin(t * Math.PI);
        seg.rotateZ(-0.14 * Math.cos(t * Math.PI));
        seg.translate(xOff, -0.92 + s * 0.62, 0);
        segs.push(seg);
      }
      const m = mergeGeometries(segs, false)!;
      for (const s of segs) s.dispose();
      m.computeVertexNormals();
      return m;
    };
    const trunkGeo = track(
      style === 'bamboo'
        ? new THREE.CylinderGeometry(0.11, 0.14, 3.8, 6)
        : style === 'cactus'
          ? new THREE.CylinderGeometry(0.28, 0.34, 2.8, 7)
          : style === 'baobab'
            ? new THREE.CylinderGeometry(0.58, 0.9, 3.1, 7)
            : style === 'palm'
              ? buildPalmTrunk()
              : new THREE.CylinderGeometry(0.22, 0.36, 2.4, 6),
    );
    const canopyGeo = track(buildTreeCanopyGeometry(style));
    const stumpGeo = track(new THREE.CylinderGeometry(0.24, 0.36, 0.5, 6));

    const trunkColor = style === 'birch' ? 0xe8e2d5 : style === 'cactus' ? 0x3b6e3c : pal.treeTrunk;
    const trunkMat = track(
      new THREE.MeshStandardMaterial({
        color: trunkColor,
        map: barkTex,
        normalMap: barkNormal,
        normalScale: new THREE.Vector2(0.75, 0.75),
        roughness: 0.94,
        envMapIntensity: 0.0,
        flatShading: style !== 'palm',
      }),
    );
    const canopyMat = track(new THREE.MeshStandardMaterial({ color: 0xffffff, vertexColors: true, roughness: 0.82, envMapIntensity: 0.0, flatShading: true }));
    if (style !== 'cactus' && qb.waterMode !== 'lite') attachWindSway(canopyMat, 1.05, 0.04, 1.0);
    const stumpMat = track(new THREE.MeshStandardMaterial({ color: pal.treeTrunk, map: barkTex, normalMap: barkNormal, normalScale: new THREE.Vector2(0.6, 0.6), roughness: 0.94, envMapIntensity: 0.0, flatShading: true }));

    treeTrunkMesh = new THREE.InstancedMesh(trunkGeo, trunkMat, trees.length);
    treeCanopyMesh = new THREE.InstancedMesh(canopyGeo, canopyMat, trees.length);
    treeStumpMesh = new THREE.InstancedMesh(stumpGeo, stumpMat, trees.length);
    treeTrunkMesh.castShadow = allowShadows;
    treeCanopyMesh.castShadow = allowShadows;
    treeCanopyMesh.receiveShadow = allowShadows;

    const leafA = new THREE.Color(pal.treeLeaf);
    const leafB = new THREE.Color(pal.treeLeafAlt);
    const tmpTint = new THREE.Color();

    for (let i = 0; i < trees.length; i++) {
      const pr = trees[i];
      // Strictly keep trees OUTSIDE the 2x mansion interior & West elevator cabin!
      const dxHouse = (pr.x - world.houseZone.x) * WORLD_UNIT;
      const dzHouse = (pr.y - world.houseZone.y) * WORLD_UNIT;
      const insideHouseLot = dxHouse > -13.5 && dxHouse < 11.2 && dzHouse > -9.8 && dzHouse < 10.0;
      const x = pr.x * WORLD_UNIT;
      const z = pr.y * WORLD_UNIT;
      const y = getWalkSurfaceY(world, pr.x, pr.y);
      const isBig = ((i * 17 + water.seed * 7) % 9) < 2;
      const scale = isBig
        ? 1.48 + ((i * 13 + water.seed) % 10) * 0.03
        : 0.86 + ((i * 29 + water.seed) % 34) * 0.011;
      const maxHp = isBig ? 120 : 50;
      const rotY = ((i * 47 + water.seed) % 628) * 0.01;
      const chopped = Boolean(pr.stump);

      if (insideHouseLot) {
        dummy.position.set(x, -100, z);
        dummy.scale.set(0.001, 0.001, 0.001);
        dummy.updateMatrix();
        treeTrunkMesh.setMatrixAt(i, dummy.matrix);
        treeCanopyMesh.setMatrixAt(i, dummy.matrix);
        treeStumpMesh.setMatrixAt(i, dummy.matrix);
        treeCanopyMesh.setColorAt(i, leafA);
        continue;
      }

      treeRecords.push({
        prop: pr,
        trunkIndex: i,
        canopyIndex: i,
        stumpIndex: i,
        baseScale: scale,
        x,
        y,
        z,
        rotY,
        chopped,
        isBig,
        maxHp,
        hp: maxHp,
      });

      if (chopped) {
        dummy.position.set(x, -100, z);
        dummy.scale.set(0.001, 0.001, 0.001);
        dummy.updateMatrix();
        treeTrunkMesh.setMatrixAt(i, dummy.matrix);
        treeCanopyMesh.setMatrixAt(i, dummy.matrix);

        dummy.position.set(x, y + 0.22, z);
        dummy.rotation.set(0, rotY, 0);
        dummy.scale.setScalar(scale);
        dummy.updateMatrix();
        treeStumpMesh.setMatrixAt(i, dummy.matrix);
      } else {
        const tHalfH = style === 'bamboo' ? 1.9 : style === 'cactus' ? 1.4 : style === 'baobab' ? 1.55 : 1.15;
        dummy.position.set(x, y + tHalfH * scale - 0.12, z);
        dummy.rotation.set(0, rotY, 0);
        dummy.scale.setScalar(scale);
        dummy.updateMatrix();
        treeTrunkMesh.setMatrixAt(i, dummy.matrix);

        const cY =
          style === 'pine'
            ? 3.15
            : style === 'cypress'
              ? 2.8
              : style === 'palm'
                ? 2.45
                : style === 'bamboo'
                  ? 3.5
                  : style === 'cactus'
                    ? 1.75
                    : 2.95;
        dummy.position.set(x, y + cY * scale, z);
        dummy.rotation.set(0, rotY, 0);
        dummy.scale.setScalar(scale);
        dummy.updateMatrix();
        treeCanopyMesh.setMatrixAt(i, dummy.matrix);

        dummy.position.set(x, -100, z);
        dummy.scale.set(0.001, 0.001, 0.001);
        dummy.updateMatrix();
        treeStumpMesh.setMatrixAt(i, dummy.matrix);
      }

      tmpTint.copy(leafA).lerp(leafB, ((i * 17) % 100) / 100);
      if (style === 'cactus') tmpTint.setHex(0x478042);
      else if (isSnowySeason && i % 3 !== 0) tmpTint.lerp(colSnowGround, 0.48);
      if (isBig) tmpTint.multiplyScalar(0.84);
      treeCanopyMesh.setColorAt(i, tmpTint);
    }

    treeTrunkMesh.instanceMatrix.needsUpdate = true;
    treeCanopyMesh.instanceMatrix.needsUpdate = true;
    if (treeCanopyMesh.instanceColor) treeCanopyMesh.instanceColor.needsUpdate = true;
    treeStumpMesh.instanceMatrix.needsUpdate = true;
    treeTrunkMesh.computeBoundingSphere();
    treeCanopyMesh.computeBoundingSphere();
    treeStumpMesh.computeBoundingSphere();
    root.add(treeTrunkMesh, treeCanopyMesh, treeStumpMesh);
  }

  if (rocks.length > 0) {
    const rGeo = track(new THREE.DodecahedronGeometry(0.68, 0));
    const rMat = track(new THREE.MeshStandardMaterial({ color: 0xffffff, map: stoneTex, roughness: 0.9, envMapIntensity: 0.0, flatShading: true }));
    const rMesh = new THREE.InstancedMesh(rGeo, rMat, rocks.length);
    rMesh.castShadow = allowShadows;
    rMesh.receiveShadow = allowShadows;
    for (let i = 0; i < rocks.length; i++) {
      const pr = rocks[i];
      const dxHouse = (pr.x - world.houseZone.x) * WORLD_UNIT;
      const dzHouse = (pr.y - world.houseZone.y) * WORLD_UNIT;
      const insideHouseLot = dxHouse > -13.5 && dxHouse < 11.2 && dzHouse > -9.8 && dzHouse < 10.0;
      const x = pr.x * WORLD_UNIT;
      const z = pr.y * WORLD_UNIT;
      if (insideHouseLot) {
        dummy.position.set(x, -100, z);
        dummy.scale.set(0.001, 0.001, 0.001);
        dummy.updateMatrix();
        rMesh.setMatrixAt(i, dummy.matrix);
        rMesh.setColorAt(i, colStone);
        continue;
      }
      const isWater = pr.kind === 'water_rock';
      const y = isWater ? 0.08 : getWalkSurfaceY(world, pr.x, pr.y);
      const s = 0.72 + ((i * 23 + water.seed) % 35) * 0.02;
      dummy.position.set(x, y + 0.16 * s, z);
      dummy.rotation.set(i * 0.4, i * 1.1, i * 0.25);
      dummy.scale.set(s * 1.18, s * 0.68, s * 0.95);
      dummy.updateMatrix();
      rMesh.setMatrixAt(i, dummy.matrix);
      rMesh.setColorAt(i, i % 2 === 0 ? colStone : colStoneDark);
      if (!isWater) colliders.push({ x: pr.x, y: pr.y, r: Math.max(11, 13 * s) });
    }
    rMesh.instanceMatrix.needsUpdate = true;
    if (rMesh.instanceColor) rMesh.instanceColor.needsUpdate = true;
    rMesh.computeBoundingSphere();
    root.add(rMesh);
  }

  // Towering Giant Mineable Rock Outcrops (with glowing quartz / amber / crystal veins!)
  const bigRockRecords: BigRockRecord[] = [];
  {
    const giantCount = qb.shadows ? 10 : 8;
    const gMainGeo = track(new THREE.DodecahedronGeometry(1.45, 0));
    const gSideGeo = track(new THREE.DodecahedronGeometry(0.95, 0));
    const gCrystalGeo = track(new THREE.OctahedronGeometry(0.42, 0));
    const matGranite = track(new THREE.MeshStandardMaterial({ color: 0x9aa1a8, map: stoneTex, roughness: 0.88, metalness: 0.06, flatShading: true }));
    const matBasalt = track(new THREE.MeshStandardMaterial({ color: 0x4b5563, map: stoneTex, roughness: 0.82, metalness: 0.14, flatShading: true }));
    const matQuartzVein = track(new THREE.MeshStandardMaterial({ color: 0xeef6ff, emissive: 0x60a5fa, emissiveIntensity: 0.42, roughness: 0.18, metalness: 0.28 }));
    const matAmberVein = track(new THREE.MeshStandardMaterial({ color: 0xfbbf24, emissive: 0xd97706, emissiveIntensity: 0.52, roughness: 0.16, metalness: 0.3 }));
    const matCrystalVein = track(new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0ea5e9, emissiveIntensity: 0.85, roughness: 0.12, metalness: 0.4 }));

    const worldW = world.cols * TILE;
    const worldH = world.rows * TILE;
    const isClearForGiantRock = (px: number, py: number) => {
      if (px < 120 || py < 120 || px > worldW - 120 || py > worldH - 120) return false;
      const t = world.tiles[Math.floor(py / TILE) * world.cols + Math.floor(px / TILE)];
      if (t !== GroundTile.GRASS && t !== GroundTile.GRASS_ALT && t !== GroundTile.SAND) return false;
      const avoid = [
        [world.spawnX, world.spawnY, 130],
        [world.marketZone.x, world.marketZone.y, 145],
        [world.tackleZone.x, world.tackleZone.y, 145],
        [world.atlasZone.x, world.atlasZone.y, 125],
        [world.wormZone.x, world.wormZone.y, 110],
        [world.houseZone.x, world.houseZone.y, 260],
        [world.boatDockX, world.boatDockY, 120],
      ];
      for (const [ax, ay, ar] of avoid) {
        if (Math.hypot(px - ax, py - ay) < ar) return false;
      }
      for (const r of bigRockRecords) {
        if (Math.hypot(px - r.x, py - r.y) < 125) return false;
      }
      return true;
    };

    const seedBase = water.seed * 73 + 919;
    let tries = 0;
    while (bigRockRecords.length < giantCount && tries < 220) {
      tries++;
      const h1 = Math.abs(Math.sin(seedBase + tries * 12.9898) * 43758.5453) % 1;
      const h2 = Math.abs(Math.sin(seedBase + tries * 78.233 + 1.7) * 24634.6345) % 1;
      const rx = 130 + h1 * (worldW - 260);
      const ry = 130 + h2 * (worldH - 260);
      if (!isClearForGiantRock(rx, ry)) continue;

      const idx = bigRockRecords.length;
      const tier: BigRockRecord['tier'] = idx % 5 === 4 ? 'crystal' : idx % 2 === 1 ? 'basalt' : 'granite';
      const baseScale = tier === 'crystal' ? 1.52 : tier === 'basalt' ? 1.36 : 1.22 + (idx % 3) * 0.14;
      const maxHp = tier === 'crystal' ? 320 : tier === 'basalt' ? 200 : 120;
      const rg = new THREE.Group();
      const bodyMat = tier === 'granite' ? matGranite : matBasalt;

      const main = new THREE.Mesh(gMainGeo, bodyMat);
      main.position.y = 0.98;
      main.scale.set(1.18, 1.52, 1.08);
      main.rotation.set(0.2, idx * 1.1, 0.12);
      main.castShadow = allowShadows;
      main.receiveShadow = allowShadows;
      rg.add(main);

      const s1 = new THREE.Mesh(gSideGeo, bodyMat);
      s1.position.set(1.02, 0.56, 0.44);
      s1.scale.set(1.12, 1.22, 0.96);
      s1.rotation.set(0.4, idx * 0.7, -0.3);
      rg.add(s1);

      const s2 = new THREE.Mesh(gSideGeo, bodyMat);
      s2.position.set(-0.96, 0.5, -0.54);
      s2.scale.set(1.24, 0.94, 1.08);
      s2.rotation.set(-0.2, idx * 1.5, 0.35);
      rg.add(s2);

      // Glowing mineral/gem veins embedded in the towering rock face!
      const veinMat = tier === 'crystal' ? matCrystalVein : tier === 'basalt' ? matAmberVein : matQuartzVein;
      const veinCount = tier === 'crystal' ? 5 : 3;
      for (let v = 0; v < veinCount; v++) {
        const va = (v / veinCount) * Math.PI * 2 + idx * 0.6;
        const cr = new THREE.Mesh(gCrystalGeo, veinMat);
        cr.position.set(Math.cos(va) * 1.16, 1.0 + (v % 2) * 0.82, Math.sin(va) * 1.08);
        cr.rotation.set(Math.cos(va) * 0.6, va, Math.sin(va) * 0.5);
        cr.scale.set(0.85, 1.48 + (v % 2) * 0.4, 0.85);
        rg.add(cr);
      }

      const wx = rx * WORLD_UNIT;
      const wz = ry * WORLD_UNIT;
      const wy = getWalkSurfaceY(world, rx, ry);
      rg.position.set(wx, wy, wz);
      rg.scale.setScalar(baseScale);
      root.add(rg);

      bigRockRecords.push({
        mesh: rg,
        x: rx,
        y: ry,
        wx,
        wy,
        wz,
        radius: 26 * baseScale,
        tier,
        maxHp,
        hp: maxHp,
        baseScale,
        broken: false,
      });
    }
  }

  if (reeds.length > 0) {
    const reedGeo = track(new THREE.CylinderGeometry(0.03, 0.06, 2.0, 4));
    const reedMat = track(new THREE.MeshStandardMaterial({ color: 0x5c7d3c, roughness: 0.86 }));
    attachWindSway(reedMat, 1.75, 0.095, 0.95);
    const reedMesh = new THREE.InstancedMesh(reedGeo, reedMat, reeds.length);
    const catGeo = track(new THREE.CylinderGeometry(0.065, 0.065, 0.28, 5));
    const catMat = track(new THREE.MeshStandardMaterial({ color: 0x4d311d, roughness: 0.92 }));
    attachWindSway(catMat, 1.75, 0.095, 1.35);
    const catCount = Math.floor(reeds.length / 2);
    const catMesh = catCount > 0 ? new THREE.InstancedMesh(catGeo, catMat, catCount) : null;
    let ci = 0;
    for (let i = 0; i < reeds.length; i++) {
      const pr = reeds[i];
      const sc = 0.8 + (i % 4) * 0.15;
      const rx = ((i % 5) - 2) * 0.08;
      const rz = ((i % 7) - 3) * 0.06;
      dummy.position.set(pr.x * WORLD_UNIT, 0.14, pr.y * WORLD_UNIT);
      dummy.rotation.set(rx, i * 1.3, rz);
      dummy.scale.set(1, sc, 1);
      dummy.updateMatrix();
      reedMesh.setMatrixAt(i, dummy.matrix);
      if (catMesh && i % 2 === 0 && ci < catCount) {
        dummy.position.set(pr.x * WORLD_UNIT, 0.14 + 0.88 * sc, pr.y * WORLD_UNIT);
        dummy.rotation.set(rx, i * 1.3, rz);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        catMesh.setMatrixAt(ci++, dummy.matrix);
      }
    }
    reedMesh.instanceMatrix.needsUpdate = true;
    reedMesh.computeBoundingSphere();
    root.add(reedMesh);
    if (catMesh) {
      catMesh.instanceMatrix.needsUpdate = true;
      catMesh.computeBoundingSphere();
      root.add(catMesh);
    }
  }

  if (lilies.length > 0) {
    const lGeo = track(new THREE.CylinderGeometry(0.42, 0.42, 0.04, 8));
    const lMat = track(new THREE.MeshStandardMaterial({ color: 0x3b7d45, roughness: 0.72 }));
    const lMesh = new THREE.InstancedMesh(lGeo, lMat, lilies.length);
    const lotusGeo = track(new THREE.ConeGeometry(0.14, 0.2, 6));
    const lotusMat = track(new THREE.MeshStandardMaterial({ color: 0xffd1e0, roughness: 0.55 }));
    const lotusCount = Math.floor(lilies.length / 2);
    const lotusMesh = lotusCount > 0 ? new THREE.InstancedMesh(lotusGeo, lotusMat, lotusCount) : null;
    let lIdx = 0;
    for (let i = 0; i < lilies.length; i++) {
      const pr = lilies[i];
      dummy.position.set(pr.x * WORLD_UNIT, 0.06, pr.y * WORLD_UNIT);
      dummy.rotation.set(0, i * 0.9, 0);
      dummy.scale.setScalar(0.75 + (i % 5) * 0.12);
      dummy.updateMatrix();
      lMesh.setMatrixAt(i, dummy.matrix);
      if (lotusMesh && i % 2 === 0 && lIdx < lotusCount) {
        dummy.position.set(pr.x * WORLD_UNIT, 0.16, pr.y * WORLD_UNIT);
        dummy.rotation.set(Math.PI, i * 1.1, 0);
        dummy.scale.setScalar(0.9 + (i % 3) * 0.18);
        dummy.updateMatrix();
        lotusMesh.setMatrixAt(lIdx++, dummy.matrix);
      }
    }
    lMesh.instanceMatrix.needsUpdate = true;
    lMesh.computeBoundingSphere();
    root.add(lMesh);
    if (lotusMesh) {
      lotusMesh.instanceMatrix.needsUpdate = true;
      lotusMesh.computeBoundingSphere();
      root.add(lotusMesh);
    }
  }

  // Lush Instanced Grass Tufts & Wildflowers across meadow tiles (1 draw call each!)
  {
    const maxTufts = qb.tufts;
    const tuftPositions: { x: number; z: number; y: number }[] = [];
    const step = 4;
    for (let ty = 3; ty < world.rows - 3; ty += step) {
      for (let tx = 3; tx < world.cols - 3; tx += step) {
        const hash = (tx * 73856093) ^ (ty * 19349663) ^ (water.seed * 83492791);
        if ((Math.abs(hash) % 100) > 28) continue;
        const tile = world.tiles[ty * world.cols + tx] as GroundTile;
        if (tile !== GroundTile.GRASS && tile !== GroundTile.GRASS_ALT) continue;
        const wx = (tx + 0.5) * TILE;
        const wy = (ty + 0.5) * TILE;
        const dxHouse = (wx - world.houseZone.x) * WORLD_UNIT;
        const dzHouse = (wy - world.houseZone.y) * WORLD_UNIT;
        if (dxHouse > -12.8 && dxHouse < 10.6 && dzHouse > -9.2 && dzHouse < 9.2) continue;
        if (Math.hypot(wx - world.marketZone.x, wy - world.marketZone.y) < 62) continue;
        if (Math.hypot(wx - world.tackleZone.x, wy - world.tackleZone.y) < 92) continue;
        if (Math.hypot(wx - world.atlasZone.x, wy - world.atlasZone.y) < 38) continue;
        if (Math.hypot(wx - world.wormZone.x, wy - world.wormZone.y) < 36) continue;
        tuftPositions.push({
          x: tx + 0.2 + ((Math.abs(hash) % 60) / 100),
          z: ty + 0.2 + ((Math.abs(hash >> 4) % 60) / 100),
          y: getWalkSurfaceY(world, wx, wy),
        });
      }
    }
    const chosen = sampleEvenly(tuftPositions, maxTufts);
    if (chosen.length > 0) {
      // Merged 3-blade crossed grass tuft — 3x fuller realistic meadow silhouettes in the EXACT SAME 1 draw call!
      const makeBlade = (h: number, ox: number, oz: number, rotY: number, tiltZ: number) => {
        const g = new THREE.ConeGeometry(0.085, h, 3).toNonIndexed();
        g.scale(1.0, 1.0, 0.38);
        g.translate(0, h * 0.5 - 0.18, 0);
        g.rotateZ(tiltZ);
        g.rotateY(rotY);
        g.translate(ox, 0, oz);
        return g;
      };
      const b1 = makeBlade(0.62, 0.0, 0.0, 0.0, 0.14);
      const b2 = makeBlade(0.52, 0.11, 0.06, 2.1, -0.22);
      const b3 = makeBlade(0.48, -0.09, 0.07, 4.2, 0.24);
      const tuftGeo = track(mergeGeometries([b1, b2, b3], false)!);
      b1.dispose();
      b2.dispose();
      b3.dispose();
      const tuftMat = track(new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.88, envMapIntensity: 0.0, flatShading: true }));
      if (qb.waterMode !== 'lite') attachWindSway(tuftMat, 2.0, 0.09, 0.28);
      const tuftMesh = new THREE.InstancedMesh(tuftGeo, tuftMat, chosen.length);
      const flowerGeo = track(new THREE.DodecahedronGeometry(0.12, 0));
      const flowerMat = track(new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.72, envMapIntensity: 0.0 }));
      const flowerCount = isSnowySeason ? 0 : Math.floor(chosen.length / 4);
      const flowerMesh = flowerCount > 0 ? new THREE.InstancedMesh(flowerGeo, flowerMat, flowerCount) : null;
      const flowerColors = isSakuraSeason
        ? [new THREE.Color(0xffb5cc), new THREE.Color(0xffd9e6), new THREE.Color(0xfff5f8)]
        : isAutumnSeason
          ? [new THREE.Color(0xd96b27), new THREE.Color(0xe69f35), new THREE.Color(0xb8432a)]
          : [new THREE.Color(0xffe166), new THREE.Color(0xfff5e6), new THREE.Color(0xff9ebd), new THREE.Color(0x9bd8ff)];
      let fi = 0;
      for (let i = 0; i < chosen.length; i++) {
        const p = chosen[i];
        dummy.position.set(p.x, p.y + 0.22, p.z);
        dummy.rotation.set(0, i * 1.15, (i % 3 - 1) * 0.14);
        const s = 0.72 + (i % 5) * 0.14;
        dummy.scale.set(s, s * 1.05, s);
        dummy.updateMatrix();
        tuftMesh.setMatrixAt(i, dummy.matrix);
        tuftMesh.setColorAt(i, i % 2 === 0 ? colGrass : colGrassDark);

        if (flowerMesh && i % 4 === 0 && fi < flowerCount) {
          dummy.position.set(p.x + 0.14, p.y + 0.42, p.z + 0.08);
          dummy.scale.setScalar(0.8 + (i % 3) * 0.18);
          dummy.updateMatrix();
          flowerMesh.setMatrixAt(fi, dummy.matrix);
          flowerMesh.setColorAt(fi, flowerColors[(i >> 2) % flowerColors.length]);
          fi++;
        }
      }
      tuftMesh.instanceMatrix.needsUpdate = true;
      if (tuftMesh.instanceColor) tuftMesh.instanceColor.needsUpdate = true;
      tuftMesh.computeBoundingSphere();
      root.add(tuftMesh);
      if (flowerMesh) {
        flowerMesh.instanceMatrix.needsUpdate = true;
        if (flowerMesh.instanceColor) flowerMesh.instanceColor.needsUpdate = true;
        flowerMesh.computeBoundingSphere();
        root.add(flowerMesh);
      }
    }
  }

  // --- Biome & Season Ground Decorations (InstancedMesh = 1–2 draw calls!) ---
  {
    const decorSpots: { x: number; z: number; y: number }[] = [];
    for (let ty = 4; ty < world.rows - 4; ty += 6) {
      for (let tx = 4; tx < world.cols - 4; tx += 6) {
        if (decorSpots.length >= qb.decorCount) break;
        const hash = Math.abs((tx * 92837111) ^ (ty * 689287499) ^ (water.seed * 283923481));
        if (hash % 100 > 38) continue;
        const tile = world.tiles[ty * world.cols + tx] as GroundTile;
        if (tile !== GroundTile.GRASS && tile !== GroundTile.GRASS_ALT && tile !== GroundTile.SAND) continue;
        const wx = (tx + 0.5) * TILE;
        const wy = (ty + 0.5) * TILE;
        const dxHouse = (wx - world.houseZone.x) * WORLD_UNIT;
        const dzHouse = (wy - world.houseZone.y) * WORLD_UNIT;
        if (dxHouse > -13.2 && dxHouse < 10.8 && dzHouse > -9.6 && dzHouse < 9.6) continue;
        if (Math.hypot(wx - world.marketZone.x, wy - world.marketZone.y) < 82) continue;
        if (Math.hypot(wx - world.tackleZone.x, wy - world.tackleZone.y) < 105) continue;
        if (Math.hypot(wx - world.atlasZone.x, wy - world.atlasZone.y) < 58) continue;
        if (Math.hypot(wx - world.wormZone.x, wy - world.wormZone.y) < 56) continue;
        if (Math.hypot(wx - world.spawnX, wy - world.spawnY) < 70) continue;
        decorSpots.push({ x: tx + 0.5, z: ty + 0.5, y: getWalkSurfaceY(world, wx, wy) });
      }
    }
    if (decorSpots.length > 0) {
      if (isRuralPlain) {
        // Golden hay bales (стога сена) & rustic timber fence posts around Russian village ponds!
        const hayGeo = track(new THREE.CylinderGeometry(0.68, 0.72, 1.05, 8));
        hayGeo.rotateZ(Math.PI / 2);
        const hayMat = track(new THREE.MeshStandardMaterial({ color: 0xd9b14c, roughness: 0.94, envMapIntensity: 0.0, flatShading: true }));
        const hayCount = Math.max(1, Math.min(8, Math.floor(decorSpots.length / 2)));
        const hayMesh = new THREE.InstancedMesh(hayGeo, hayMat, hayCount);
        for (let i = 0; i < hayCount; i++) {
          const p = decorSpots[i];
          dummy.position.set(p.x, p.y + 0.56, p.z);
          dummy.rotation.set(0, i * 0.9, 0);
          dummy.scale.setScalar(0.88 + (i % 3) * 0.14);
          dummy.updateMatrix();
          hayMesh.setMatrixAt(i, dummy.matrix);
        }
        hayMesh.instanceMatrix.needsUpdate = true;
        hayMesh.computeBoundingSphere();
        root.add(hayMesh);
      } else if (isSnowySeason) {
        // Crisp frosted snowdrifts on banks + icy floes on freezing lakes!
        const driftGeo = track(new THREE.SphereGeometry(1.1, 7, 5, 0, Math.PI * 2, 0, Math.PI * 0.5));
        const driftMat = track(new THREE.MeshStandardMaterial({ color: 0xeef5fc, roughness: 0.9, envMapIntensity: 0.0, flatShading: true }));
        const driftMesh = new THREE.InstancedMesh(driftGeo, driftMat, decorSpots.length);
        for (let i = 0; i < decorSpots.length; i++) {
          const p = decorSpots[i];
          dummy.position.set(p.x, p.y - 0.06, p.z);
          dummy.rotation.set(0, i * 1.1, 0);
          dummy.scale.set(1.0 + (i % 3) * 0.4, 0.34 + (i % 2) * 0.12, 0.9 + (i % 4) * 0.25);
          dummy.updateMatrix();
          driftMesh.setMatrixAt(i, dummy.matrix);
        }
        driftMesh.instanceMatrix.needsUpdate = true;
        driftMesh.computeBoundingSphere();
        root.add(driftMesh);
      } else if (isDesert) {
        // Dry desert scrub bushes & sunlit sandstone boulders
        const scrubGeo = track(new THREE.DodecahedronGeometry(0.48, 0));
        const scrubMat = track(new THREE.MeshStandardMaterial({ color: 0x8f8a48, roughness: 0.96, envMapIntensity: 0.0, flatShading: true }));
        const scrubMesh = new THREE.InstancedMesh(scrubGeo, scrubMat, decorSpots.length);
        for (let i = 0; i < decorSpots.length; i++) {
          const p = decorSpots[i];
          dummy.position.set(p.x, p.y + 0.2, p.z);
          dummy.rotation.set(0, i * 0.8, 0);
          dummy.scale.set(1.1, 0.55 + (i % 3) * 0.16, 1.0);
          dummy.updateMatrix();
          scrubMesh.setMatrixAt(i, dummy.matrix);
        }
        scrubMesh.instanceMatrix.needsUpdate = true;
        scrubMesh.computeBoundingSphere();
        root.add(scrubMesh);
      } else if (isTropical) {
        // Giant emerald tropical fern bushes along jungle shores
        const fernGeo = track(new THREE.ConeGeometry(0.95, 0.85, 6));
        const fernMat = track(new THREE.MeshStandardMaterial({ color: 0x2d7d3f, roughness: 0.88, envMapIntensity: 0.0, flatShading: true }));
        const fernMesh = new THREE.InstancedMesh(fernGeo, fernMat, decorSpots.length);
        for (let i = 0; i < decorSpots.length; i++) {
          const p = decorSpots[i];
          dummy.position.set(p.x, p.y + 0.3, p.z);
          dummy.rotation.set(Math.PI, i * 1.2, 0);
          dummy.scale.setScalar(0.8 + (i % 3) * 0.26);
          dummy.updateMatrix();
          fernMesh.setMatrixAt(i, dummy.matrix);
        }
        fernMesh.instanceMatrix.needsUpdate = true;
        fernMesh.computeBoundingSphere();
        root.add(fernMesh);
      } else if (country.id === 'is') {
        // Steaming geothermal geyser mounds in Iceland!
        const ventGeo = track(new THREE.ConeGeometry(0.9, 1.1, 6));
        const ventMat = track(new THREE.MeshStandardMaterial({ color: 0x45494f, roughness: 0.96, envMapIntensity: 0.0, flatShading: true }));
        const steamGeo = track(new THREE.SphereGeometry(0.75, 6, 5));
        const steamMat = track(new THREE.MeshBasicMaterial({ color: 0xdbe8f0, transparent: true, opacity: 0.32, depthWrite: false }));
        const vCount = Math.min(8, decorSpots.length);
        const ventMesh = new THREE.InstancedMesh(ventGeo, ventMat, vCount);
        const steamMesh = new THREE.InstancedMesh(steamGeo, steamMat, vCount);
        for (let i = 0; i < vCount; i++) {
          const p = decorSpots[i];
          dummy.position.set(p.x, p.y + 0.38, p.z);
          dummy.rotation.set(0, i, 0);
          dummy.scale.setScalar(0.9 + (i % 2) * 0.3);
          dummy.updateMatrix();
          ventMesh.setMatrixAt(i, dummy.matrix);
          dummy.position.set(p.x, p.y + 1.9 + (i % 3) * 0.5, p.z);
          dummy.scale.set(1.2, 1.8, 1.2);
          dummy.updateMatrix();
          steamMesh.setMatrixAt(i, dummy.matrix);
        }
        ventMesh.instanceMatrix.needsUpdate = true;
        steamMesh.instanceMatrix.needsUpdate = true;
        ventMesh.computeBoundingSphere();
        steamMesh.computeBoundingSphere();
        root.add(ventMesh, steamMesh);
      } else if (isAutumnSeason || isSakuraSeason) {
        // Fallen autumn leaf carpets / pink sakura petal drifts
        const patchGeo = track(new THREE.CircleGeometry(1.05, 7));
        patchGeo.rotateX(-Math.PI / 2);
        const patchMat = track(new THREE.MeshBasicMaterial({
          color: isSakuraSeason ? 0xffc7db : 0xc96b2b,
          transparent: true,
          opacity: isSakuraSeason ? 0.65 : 0.72,
          depthWrite: false,
        }));
        const patchMesh = new THREE.InstancedMesh(patchGeo, patchMat, decorSpots.length);
        for (let i = 0; i < decorSpots.length; i++) {
          const p = decorSpots[i];
          dummy.position.set(p.x, p.y + 0.05, p.z);
          dummy.rotation.set(0, i * 0.7, 0);
          dummy.scale.setScalar(0.85 + (i % 4) * 0.25);
          dummy.updateMatrix();
          patchMesh.setMatrixAt(i, dummy.matrix);
        }
        patchMesh.instanceMatrix.needsUpdate = true;
        patchMesh.computeBoundingSphere();
        root.add(patchMesh);
      }
    }
  }

  const promptRing = new THREE.Mesh(
    track(new THREE.RingGeometry(1.15, 1.42, 24)),
    track(
      new THREE.MeshBasicMaterial({
        color: 0xf5d27a,
        transparent: true,
        opacity: 0.82,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    ),
  );
  promptRing.rotation.x = -Math.PI / 2;
  promptRing.visible = false;
  root.add(promptRing);

  // Ambient living particles: disabled on Low preset for zero CPU buffer upload overhead!
  const moteCount = Math.max(1, qb.motes);
  const motePos = new Float32Array(moteCount * 3);
  const ambientMoteBase = new Float32Array(moteCount * 3);
  for (let i = 0; i < moteCount; i++) {
    const a = ((i * 137.5 + water.seed * 17) % 360) * (Math.PI / 180);
    const rad = 8 + ((i * 29 + water.seed * 7) % 52);
    const mx = world.waterCenterX * WORLD_UNIT + Math.cos(a) * rad;
    const mz = world.waterCenterY * WORLD_UNIT + Math.sin(a) * rad;
    const my = 0.8 + ((i * 19) % 45) * 0.1;
    motePos[i * 3] = mx;
    motePos[i * 3 + 1] = my;
    motePos[i * 3 + 2] = mz;
    ambientMoteBase[i * 3] = mx;
    ambientMoteBase[i * 3 + 1] = my;
    ambientMoteBase[i * 3 + 2] = mz;
  }
  const moteGeo = track(new THREE.BufferGeometry());
  moteGeo.setAttribute('position', new THREE.BufferAttribute(motePos, 3));
  const moteMat = track(
    new THREE.PointsMaterial({
      color: 0xffe484,
      map: lanternGlowTex,
      size: 0.82,
      transparent: true,
      opacity: 0.55,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      sizeAttenuation: true,
    }),
  );
  const ambientMotes = new THREE.Points(moteGeo, moteMat);
  ambientMotes.visible = qb.motes > 0;
  root.add(ambientMotes);

  // Freeze static world matrices once so Three.js skips thousands of matrix multiplies every frame
  const dynamicRoots = new Set<THREE.Object3D>([
    skyDome,
    skyDisc,
    sunGlow,
    cloudsGroup,
    birdsGroup,
    ambientMotes,
    promptRing,
    houseGroup,
    houseStage0,
    houseStage1,
    houseStage2,
    houseRoofGroup,
    houseBalcony,
    houseDoorPivot,
    ...houseExtraFloors,
    ...campfireFlames,
    ...smokePuffs,
    ...lanternGlows,
    ...bigRockRecords.map((r) => r.mesh),
  ]);
  if (treeTrunkMesh) dynamicRoots.add(treeTrunkMesh);
  if (treeCanopyMesh) dynamicRoots.add(treeCanopyMesh);
  if (treeStumpMesh) dynamicRoots.add(treeStumpMesh);
  const freezeStatic = (obj: THREE.Object3D) => {
    if (dynamicRoots.has(obj)) return;
    obj.updateMatrix();
    if (obj !== root) {
      obj.matrixAutoUpdate = false;
    }
    for (const child of obj.children) freezeStatic(child);
  };
  root.updateMatrixWorld(true);
  freezeStatic(root);

  return {
    root,
    waterMesh,
    waterUniforms,
    skyUniforms,
    skyDome,
    skyDisc,
    sunGlow,
    cloudsGroup,
    cloudMat,
    birdsGroup,
    ambientMotes,
    ambientMoteBase,
    campfireLight,
    campfireFlames,
    smokePuffs,
    chimneyPos,
    lanternLights,
    lanternGlows,
    houseGroup,
    houseStage0,
    houseStage1,
    houseStage2,
    houseExtraFloors,
    houseRoofGroup,
    houseBalcony,
    houseDoorPivot,
    houseLabel,
    treeRecords,
    bigRockRecords,
    treeTrunkMesh,
    treeCanopyMesh,
    treeStumpMesh,
    colliders,
    houseCollider,
    promptRing,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}

export interface FirstPersonRig {
  group: THREE.Group;
  rodGroup: THREE.Group;
  rodMat: THREE.MeshStandardMaterial;
  rodTipLocal: THREE.Vector3;
  rodTipAnchor: THREE.Object3D;
  reelCrankPivot: THREE.Group;
  reelRotorPivot: THREE.Group;
  axeGroup: THREE.Group;
  pickaxeGroup: THREE.Group;
  updateRodColor: (hex: string) => void;
  updateAxeAppearance: (bladeHex: string, handleHex: string) => void;
  updatePickaxeAppearance: (headHex: string, handleHex: string) => void;
  updateRodBend: (bendAmount: number, whipX?: number) => void;
}

export function buildFirstPersonRig(): FirstPersonRig {
  const group = new THREE.Group();

  // Anatomically accurate 3-segment flexible spinning/float rod aligned purely along local -Z!
  const rodGroup = new THREE.Group();
  rodGroup.position.set(0.36, -0.34, -0.5);
  rodGroup.rotation.set(0.18, -0.14, 0.05);

  const corkMat = new THREE.MeshStandardMaterial({ color: 0xb88954, roughness: 0.92 });
  const evaMat = new THREE.MeshStandardMaterial({ color: 0x26292e, roughness: 0.85 });
  const metalMat = new THREE.MeshStandardMaterial({ color: 0xc9d2da, roughness: 0.22, metalness: 0.9 });
  const darkMetalMat = new THREE.MeshStandardMaterial({ color: 0x2b313a, roughness: 0.34, metalness: 0.82 });
  const goldMat = new THREE.MeshStandardMaterial({ color: 0xe3b149, roughness: 0.26, metalness: 0.9 });
  const ceramicMat = new THREE.MeshStandardMaterial({ color: 0x1e2228, roughness: 0.16, metalness: 0.4 });
  const rodMat = new THREE.MeshStandardMaterial({ color: 0x3b7285, roughness: 0.32, metalness: 0.28 });
  const lineSpoolMat = new THREE.MeshStandardMaterial({ color: 0xdcebf2, roughness: 0.35, metalness: 0.15 });

  // Helper to build a tapered cylinder along -Z from z=0 to z=-len
  const makeZTube = (rNear: number, rFar: number, len: number, radialSegs = 8) => {
    const geo = new THREE.CylinderGeometry(rFar, rNear, len, radialSegs);
    geo.rotateX(-Math.PI / 2);
    geo.translate(0, 0, -len / 2);
    return geo;
  };

  // Helper to mount a realistic ceramic guide ring WITH metallic leg directly onto a blank segment!
  const makeGuideRing = (zPos: number, outerR: number, legH: number, blankR: number) => {
    const rg = new THREE.Group();
    rg.position.set(0, 0, zPos);
    // Metallic mounting foot wrapping onto the blank underside
    const wrap = new THREE.Mesh(makeZTube(blankR + 0.002, blankR + 0.002, 0.028, 7), goldMat);
    wrap.position.z = 0.014;
    const leg = new THREE.Mesh(new THREE.BoxGeometry(0.0045, legH, 0.008), darkMetalMat);
    leg.position.set(0, -(blankR + legH * 0.5), 0);
    // Slight diagonal strut forward like a real Fuji K-guide
    const strut = new THREE.Mesh(new THREE.BoxGeometry(0.0038, legH * 1.18, 0.005), darkMetalMat);
    strut.position.set(0, -(blankR + legH * 0.48), -0.01);
    strut.rotation.x = 0.42;
    const frame = new THREE.Mesh(new THREE.TorusGeometry(outerR, 0.0036, 6, 14), darkMetalMat);
    frame.position.set(0, -(blankR + legH + outerR * 0.72), -0.014);
    const insert = new THREE.Mesh(new THREE.TorusGeometry(outerR * 0.76, 0.0022, 6, 12), ceramicMat);
    insert.position.copy(frame.position);
    rg.add(wrap, leg, strut, frame, insert);
    return rg;
  };

  // Rear cork butt + cap + ergonomic handle + hooded reel seat (straight along -Z)
  const buttCap = new THREE.Mesh(makeZTube(0.026, 0.024, 0.03, 10), darkMetalMat);
  buttCap.position.z = 0.24;
  const buttTrim = new THREE.Mesh(makeZTube(0.025, 0.025, 0.014, 10), goldMat);
  buttTrim.position.z = 0.21;
  const rearGrip = new THREE.Mesh(makeZTube(0.023, 0.021, 0.26, 10), corkMat);
  rearGrip.position.z = 0.21;
  const reelSeat = new THREE.Mesh(makeZTube(0.022, 0.022, 0.14, 10), darkMetalMat);
  reelSeat.position.z = -0.05;
  const foreGrip = new THREE.Mesh(makeZTube(0.022, 0.017, 0.08, 10), evaMat);
  foreGrip.position.z = -0.19;
  const windingCheck = new THREE.Mesh(makeZTube(0.018, 0.016, 0.018, 10), goldMat);
  windingCheck.position.z = -0.27;
  rodGroup.add(buttCap, buttTrim, rearGrip, reelSeat, foreGrip, windingCheck);

  // Detailed Spinning Reel mounted cleanly UNDERNEATH the reel seat
  const reelGroup = new THREE.Group();
  reelGroup.position.set(0, -0.022, -0.11);
  const reelStem = new THREE.Mesh(new THREE.BoxGeometry(0.014, 0.075, 0.028), darkMetalMat);
  reelStem.position.set(0, -0.035, 0);
  const reelBody = new THREE.Mesh(new THREE.BoxGeometry(0.044, 0.056, 0.072), darkMetalMat);
  reelBody.position.set(0, -0.08, 0.012);
  // Rotor + bail wire + spool aligned along -Z
  const reelRotorPivot = new THREE.Group();
  reelRotorPivot.position.set(0, -0.076, -0.04);
  const rotorArmL = new THREE.Mesh(new THREE.BoxGeometry(0.008, 0.014, 0.058), metalMat);
  rotorArmL.position.set(-0.038, 0, -0.018);
  const rotorArmR = new THREE.Mesh(new THREE.BoxGeometry(0.008, 0.014, 0.058), metalMat);
  rotorArmR.position.set(0.038, 0, -0.018);
  const bailArc = new THREE.Mesh(new THREE.TorusGeometry(0.04, 0.0028, 5, 14, Math.PI), metalMat);
  bailArc.position.set(0, 0.006, -0.045);
  bailArc.rotation.y = Math.PI / 2;
  bailArc.rotation.z = Math.PI / 2;
  reelRotorPivot.add(rotorArmL, rotorArmR, bailArc);

  const spool = new THREE.Mesh(makeZTube(0.03, 0.03, 0.046, 12), lineSpoolMat);
  spool.position.set(0, -0.076, -0.038);
  const spoolLip = new THREE.Mesh(makeZTube(0.033, 0.033, 0.009, 12), goldMat);
  spoolLip.position.set(0, -0.076, -0.078);
  const dragKnob = new THREE.Mesh(makeZTube(0.017, 0.012, 0.012, 10), darkMetalMat);
  dragKnob.position.set(0, -0.076, -0.088);

  // Rotating Crank Handle Pivot (on left side of reel)
  const reelCrankPivot = new THREE.Group();
  reelCrankPivot.position.set(-0.03, -0.082, 0.012);
  const crankAxle = new THREE.Mesh(new THREE.CylinderGeometry(0.006, 0.006, 0.036, 8), metalMat);
  crankAxle.rotation.z = Math.PI / 2;
  crankAxle.position.x = -0.014;
  const crankArm = new THREE.Mesh(new THREE.BoxGeometry(0.007, 0.058, 0.012), metalMat);
  crankArm.position.set(-0.032, 0.024, 0);
  const crankKnob = new THREE.Mesh(new THREE.CylinderGeometry(0.009, 0.009, 0.032, 8), evaMat);
  crankKnob.rotation.z = Math.PI / 2;
  crankKnob.position.set(-0.048, 0.05, 0);
  reelCrankPivot.add(crankAxle, crankArm, crankKnob);

  reelGroup.add(reelStem, reelBody, reelRotorPivot, spool, spoolLip, dragKnob, reelCrankPivot);
  rodGroup.add(reelGroup);

  // 3-Segment Flexible Blank Hierarchy (each guide ring is parented to its exact segment!)
  const baseSeg = new THREE.Group();
  baseSeg.position.set(0, 0, -0.28);
  const baseLen = 0.78;
  baseSeg.add(new THREE.Mesh(makeZTube(0.0145, 0.0112, baseLen, 8), rodMat));
  baseSeg.add(makeGuideRing(-0.42, 0.022, 0.026, 0.013));
  baseSeg.add(makeGuideRing(-0.74, 0.017, 0.02, 0.0115));

  const midSeg = new THREE.Group();
  midSeg.position.set(0, 0, -baseLen);
  const midLen = 0.72;
  midSeg.add(new THREE.Mesh(makeZTube(0.0112, 0.0078, midLen, 8), rodMat));
  midSeg.add(makeGuideRing(-0.34, 0.013, 0.016, 0.0096));
  midSeg.add(makeGuideRing(-0.68, 0.0105, 0.012, 0.008));

  const tipSeg = new THREE.Group();
  tipSeg.position.set(0, 0, -midLen);
  const tipLen = 0.62;
  tipSeg.add(new THREE.Mesh(makeZTube(0.0078, 0.0042, tipLen, 7), rodMat));
  tipSeg.add(makeGuideRing(-0.3, 0.0088, 0.009, 0.006));
  // Bright high-vis tip wrap + tip-top guide ring!
  const tipWrap = new THREE.Mesh(makeZTube(0.0052, 0.0046, 0.06, 7), new THREE.MeshStandardMaterial({ color: 0xff6f3d, emissive: 0xd9381e, emissiveIntensity: 0.35, roughness: 0.35 }));
  tipWrap.position.z = -(tipLen - 0.06);
  const tipRing = new THREE.Mesh(new THREE.TorusGeometry(0.0076, 0.0022, 6, 12), goldMat);
  tipRing.position.set(0, -0.008, -tipLen);
  const rodTipAnchor = new THREE.Object3D();
  rodTipAnchor.position.set(0, -0.008, -tipLen);
  tipSeg.add(tipWrap, tipRing, rodTipAnchor);

  midSeg.add(tipSeg);
  baseSeg.add(midSeg);
  rodGroup.add(baseSeg);
  group.add(rodGroup);

  // Upgraded First-Person Woodcutting Axe
  const axeGroup = new THREE.Group();
  axeGroup.position.set(0.42, -0.34, -0.52);
  axeGroup.rotation.set(0.24, 0.22, -0.08);
  const aHandle = new THREE.Mesh(
    new THREE.CylinderGeometry(0.022, 0.032, 0.88, 8),
    new THREE.MeshStandardMaterial({ color: 0x8f623a, roughness: 0.84 }),
  );
  aHandle.position.set(0, 0.16, -0.18);
  aHandle.rotation.x = -0.36;
  const aGripWrap = new THREE.Mesh(
    new THREE.CylinderGeometry(0.033, 0.034, 0.2, 8),
    new THREE.MeshStandardMaterial({ color: 0x3b2a1d, roughness: 0.92 }),
  );
  aGripWrap.position.set(0, -0.12, -0.08);
  aGripWrap.rotation.x = -0.36;
  const aBlade = new THREE.Mesh(
    new THREE.BoxGeometry(0.044, 0.25, 0.3),
    new THREE.MeshStandardMaterial({ color: 0xbcc7d1, roughness: 0.26, metalness: 0.88 }),
  );
  aBlade.position.set(0, 0.48, -0.34);
  aBlade.rotation.x = -0.36;
  const aEdge = new THREE.Mesh(
    new THREE.BoxGeometry(0.014, 0.26, 0.045),
    new THREE.MeshStandardMaterial({ color: 0xecf3f8, roughness: 0.16, metalness: 0.95 }),
  );
  aEdge.position.set(0, 0.43, -0.49);
  aEdge.rotation.x = -0.36;
  axeGroup.add(aHandle, aGripWrap, aBlade, aEdge);
  axeGroup.visible = false;
  group.add(axeGroup);

  // Massive First-Person Mining Pickaxe (double-ended curved steel/titan/diamond head!)
  const pickaxeGroup = new THREE.Group();
  pickaxeGroup.position.set(0.42, -0.34, -0.52);
  pickaxeGroup.rotation.set(0.24, 0.22, -0.08);
  const pHandle = new THREE.Mesh(
    new THREE.CylinderGeometry(0.024, 0.036, 1.02, 8),
    new THREE.MeshStandardMaterial({ color: 0x6e472c, roughness: 0.85 }),
  );
  pHandle.position.set(0, 0.2, -0.2);
  pHandle.rotation.x = -0.36;
  const pGrip = new THREE.Mesh(
    new THREE.CylinderGeometry(0.038, 0.04, 0.24, 8),
    new THREE.MeshStandardMaterial({ color: 0x221b15, roughness: 0.94 }),
  );
  pGrip.position.set(0, -0.14, -0.08);
  pGrip.rotation.x = -0.36;
  const pHeadMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.22, metalness: 0.9 });
  const pCollar = new THREE.Mesh(new THREE.BoxGeometry(0.095, 0.14, 0.11), pHeadMat);
  pCollar.position.set(0, 0.56, -0.35);
  pCollar.rotation.x = -0.36;
  const pSpikeF = new THREE.Mesh(new THREE.ConeGeometry(0.056, 0.42, 6), pHeadMat);
  pSpikeF.position.set(0, 0.52, -0.56);
  pSpikeF.rotation.x = -Math.PI * 0.65;
  const pSpikeB = new THREE.Mesh(new THREE.ConeGeometry(0.05, 0.34, 6), pHeadMat);
  pSpikeB.position.set(0, 0.62, -0.16);
  pSpikeB.rotation.x = Math.PI * 0.35;
  pickaxeGroup.add(pHandle, pGrip, pCollar, pSpikeF, pSpikeB);
  pickaxeGroup.visible = false;
  group.add(pickaxeGroup);

  const rodTipLocal = new THREE.Vector3(0.36, 0.02, -2.85);
  const updateRodColor = (hex: string) => rodMat.color.set(hex);
  const updateRodBend = (bendAmount: number, whipX = 0) => {
    const b = Math.max(-0.45, Math.min(1.15, bendAmount));
    // True progressive parabolic bend: tip bends MUCH more than mid, mid more than base!
    rodGroup.rotation.x = 0.18 - b * 0.14;
    baseSeg.rotation.x = -b * 0.12;
    midSeg.rotation.x = -b * 0.26;
    tipSeg.rotation.x = -b * 0.42;
    baseSeg.rotation.y = whipX * 0.08;
    midSeg.rotation.y = whipX * 0.16;
    tipSeg.rotation.y = whipX * 0.26;
    rodTipLocal.set(0.36, 0.02 - b * 0.52, -2.85 + Math.abs(b) * 0.28);
  };

  const updateAxeAppearance = (bladeHex: string, handleHex: string) => {
    (aBlade.material as THREE.MeshStandardMaterial).color.set(bladeHex);
    (aEdge.material as THREE.MeshStandardMaterial).color.set(bladeHex).offsetHSL(0, 0, 0.14);
    (aHandle.material as THREE.MeshStandardMaterial).color.set(handleHex);
  };

  const updatePickaxeAppearance = (headHex: string, handleHex: string) => {
    pHeadMat.color.set(headHex);
    (pHandle.material as THREE.MeshStandardMaterial).color.set(handleHex);
  };

  return { group, rodGroup, rodMat, rodTipLocal, rodTipAnchor, reelCrankPivot, reelRotorPivot, axeGroup, pickaxeGroup, updateRodColor, updateAxeAppearance, updatePickaxeAppearance, updateRodBend };
}

export interface PlayerRig {
  group: THREE.Group;
  leftLeg: THREE.Mesh;
  rightLeg: THREE.Mesh;
  rightArm: THREE.Group;
  rodGroup: THREE.Group;
  rodTipLocal: THREE.Vector3;
  axeGroup: THREE.Group;
  pickaxeGroup: THREE.Group;
  shadowPlane: THREE.Mesh;
  updateRodColor: (hex: string) => void;
  updateAxeAppearance: (bladeHex: string, handleHex: string) => void;
  updatePickaxeAppearance: (headHex: string, handleHex: string) => void;
  updateRodBend: (bendAmount: number) => void;
}

export function buildPlayerRig(isSoftwareGl: boolean): PlayerRig {
  const group = new THREE.Group();
  const shadowMat = new THREE.MeshBasicMaterial({
    map: makeContactShadowTexture(),
    transparent: true,
    depthWrite: false,
    opacity: 0.52,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
  });
  const shadowPlane = new THREE.Mesh(new THREE.PlaneGeometry(1.3, 1.3), shadowMat);
  shadowPlane.rotation.x = -Math.PI / 2;
  shadowPlane.position.y = 0.06;
  shadowPlane.renderOrder = 1;
  group.add(shadowPlane);

  const bootMat = new THREE.MeshStandardMaterial({ color: 0x3b2a1e, roughness: 0.88 });
  const pantsMat = new THREE.MeshStandardMaterial({ color: 0x364759, roughness: 0.85 });
  const jacketMat = new THREE.MeshStandardMaterial({ color: 0x4d7346, roughness: 0.72 });
  const vestMat = new THREE.MeshStandardMaterial({ color: 0xc29557, roughness: 0.78 });
  const skinMat = new THREE.MeshStandardMaterial({ color: 0xeac096, roughness: 0.65 });
  const hatMat = new THREE.MeshStandardMaterial({ color: 0x6b4f32, roughness: 0.84 });

  const legGeo = new THREE.BoxGeometry(0.22, 0.58, 0.24);
  const leftLeg = new THREE.Mesh(legGeo, pantsMat);
  leftLeg.position.set(-0.15, 0.34, 0);
  leftLeg.castShadow = !isSoftwareGl;
  const lBoot = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.14, 0.32), bootMat);
  lBoot.position.set(0, -0.25, 0.05);
  leftLeg.add(lBoot);
  group.add(leftLeg);

  const rightLeg = new THREE.Mesh(legGeo, pantsMat);
  rightLeg.position.set(0.15, 0.34, 0);
  rightLeg.castShadow = !isSoftwareGl;
  const rBoot = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.14, 0.32), bootMat);
  rBoot.position.set(0, -0.25, 0.05);
  rightLeg.add(rBoot);
  group.add(rightLeg);

  const torso = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.66, 0.36), jacketMat);
  torso.position.y = 0.96;
  torso.castShadow = !isSoftwareGl;
  const vest = new THREE.Mesh(new THREE.BoxGeometry(0.6, 0.48, 0.4), vestMat);
  vest.position.y = 0.94;
  const leftArm = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.52, 0.2), jacketMat);
  leftArm.position.set(-0.39, 0.98, 0);
  const head = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.42, 0.42), skinMat);
  head.position.y = 1.52;
  const hatBrim = new THREE.Mesh(new THREE.CylinderGeometry(0.4, 0.42, 0.08, 10), hatMat);
  hatBrim.position.y = 1.72;
  const hatTop = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.28, 0.22, 10), hatMat);
  hatTop.position.y = 1.84;
  group.add(torso, vest, leftArm, head, hatBrim, hatTop);

  const rightArm = new THREE.Group();
  rightArm.position.set(0.39, 1.16, 0);
  const armMesh = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.52, 0.2), jacketMat);
  armMesh.position.y = -0.18;
  rightArm.add(armMesh);

  const rodGroup = new THREE.Group();
  rodGroup.position.set(0, -0.32, 0.16);
  const rodMat = new THREE.MeshStandardMaterial({ color: 0xb07e46, roughness: 0.42, metalness: 0.15 });
  const rodGeo = new THREE.CylinderGeometry(0.018, 0.045, 2.8, 6);
  rodGeo.translate(0, 1.4, 0);
  rodGeo.rotateX(Math.PI * 0.34);
  rodGroup.add(new THREE.Mesh(rodGeo, rodMat));
  rightArm.add(rodGroup);

  const axeGroup = new THREE.Group();
  axeGroup.position.set(0, -0.32, 0.16);
  const axeHandle = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.045, 1.05, 6), new THREE.MeshStandardMaterial({ color: 0x8a5f39, roughness: 0.82 }));
  axeHandle.position.set(0, 0.28, 0.22);
  axeHandle.rotation.x = Math.PI * 0.25;
  const axeBlade = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.32, 0.34), new THREE.MeshStandardMaterial({ color: 0xbfc7cf, roughness: 0.28, metalness: 0.86 }));
  axeBlade.position.set(0, 0.62, 0.62);
  axeGroup.add(axeHandle, axeBlade);
  axeGroup.visible = false;
  rightArm.add(axeGroup);

  const pickaxeGroup = new THREE.Group();
  pickaxeGroup.position.set(0, -0.32, 0.16);
  const tpHandle = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.048, 1.18, 6), new THREE.MeshStandardMaterial({ color: 0x6e472c, roughness: 0.84 }));
  tpHandle.position.set(0, 0.34, 0.25);
  tpHandle.rotation.x = Math.PI * 0.25;
  const tpHeadMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.24, metalness: 0.88 });
  const tpHead = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.16, 0.72), tpHeadMat);
  tpHead.position.set(0, 0.72, 0.68);
  pickaxeGroup.add(tpHandle, tpHead);
  pickaxeGroup.visible = false;
  rightArm.add(pickaxeGroup);
  group.add(rightArm);

  const rodTipLocal = new THREE.Vector3(0, 1.32, 2.45);
  return {
    group,
    leftLeg,
    rightLeg,
    rightArm,
    rodGroup,
    rodTipLocal,
    axeGroup,
    pickaxeGroup,
    shadowPlane,
    updateRodColor: (hex: string) => rodMat.color.set(hex),
    updateAxeAppearance: (bladeHex: string, handleHex: string) => {
      (axeBlade.material as THREE.MeshStandardMaterial).color.set(bladeHex);
      (axeHandle.material as THREE.MeshStandardMaterial).color.set(handleHex);
    },
    updatePickaxeAppearance: (headHex: string, handleHex: string) => {
      tpHeadMat.color.set(headHex);
      (tpHandle.material as THREE.MeshStandardMaterial).color.set(handleHex);
    },
    updateRodBend: (b: number) => {
      const c = Math.max(-0.15, Math.min(1.0, b));
      rodGroup.rotation.x = c * 0.42;
      rodTipLocal.set(0, 1.32 - c * 0.72, 2.45 + c * 0.22);
    },
  };
}

export interface BoatRig {
  group: THREE.Group;
  hullMat: THREE.MeshStandardMaterial;
  trimMat: THREE.MeshStandardMaterial;
  motorGroup: THREE.Group;
  cabinMesh: THREE.Group;
  oarLeft: THREE.Group;
  oarRight: THREE.Group;
  props: THREE.Group[];
  radars: THREE.Object3D[];
  wheels: THREE.Object3D[];
  applySpec: (spec: BoatSpec) => void;
}

/**
 * Exact shared yacht hull contour: +Z is pointed BOW, -Z is wide flat STERN!
 * Full proud midships beam wraps around the cabin/salon, then tapers smoothly forward.
 */
function getHullHalfWidthAtZ(halfW: number, sternZ: number, bowZ: number, z: number): number {
  const len = Math.max(0.01, bowZ - sternZ);
  const t = THREE.MathUtils.clamp((z - sternZ) / len, 0, 1);
  if (t <= 0.12) {
    const u = t / 0.12;
    return halfW * (0.86 + 0.14 * Math.sin(u * Math.PI * 0.5));
  }
  if (t <= 0.70) {
    const u = (t - 0.12) / 0.58;
    return halfW * (1.0 + 0.02 * Math.sin(u * Math.PI));
  }
  const u = (t - 0.70) / 0.30;
  return halfW * Math.pow(Math.max(0, 1 - Math.pow(u, 1.55)), 0.72);
}

function makeCurvedHullGeo(halfW: number, sternZ: number, bowZ: number, height: number, bevel = 0.08): THREE.ExtrudeGeometry {
  const s = new THREE.Shape();
  const segs = 18;
  // Build in CCW order in (sx, sy) = (x, -z) so geo.rotateX(-PI/2) produces EXACTLY (x, y, +z):
  // down port side (-x, z: stern->bow), up starboard side (+x, z: bow->stern), across stern transom!
  const sternHW = getHullHalfWidthAtZ(halfW, sternZ, bowZ, sternZ);
  s.moveTo(-sternHW, -sternZ);
  for (let i = 1; i < segs; i++) {
    const z = sternZ + ((bowZ - sternZ) * i) / segs;
    s.lineTo(-getHullHalfWidthAtZ(halfW, sternZ, bowZ, z), -z);
  }
  s.lineTo(0, -bowZ);
  for (let i = segs - 1; i >= 1; i--) {
    const z = sternZ + ((bowZ - sternZ) * i) / segs;
    s.lineTo(getHullHalfWidthAtZ(halfW, sternZ, bowZ, z), -z);
  }
  s.lineTo(sternHW, -sternZ);
  s.quadraticCurveTo(0, -(sternZ - Math.min(0.48, halfW * 0.12)), -sternHW, -sternZ);

  const safeBevel = Math.min(bevel, height * 0.32);
  const innerDepth = Math.max(0.02, height - safeBevel * 2);
  const geo = new THREE.ExtrudeGeometry(s, {
    depth: innerDepth,
    bevelEnabled: true,
    bevelThickness: safeBevel,
    bevelSize: safeBevel * 0.75,
    bevelSegments: 2,
    curveSegments: 8,
  });
  geo.rotateX(-Math.PI / 2);
  // Shift so local Y ALWAYS spans EXACTLY [0, height] — ZERO buried decks or Z-fighting!
  geo.translate(0, safeBevel, 0);
  geo.computeVertexNormals();
  applyUniformBoxUVs(geo, 2.2);
  return geo;
}

/**
 * Builds a sleek, continuous stainless-steel or gold yacht railing strictly along exact deck (x, z) points.
 * Every stanchion welds cleanly down into yBase with zero floating posts or protruding corners!
 */
function makeContourRail(
  pts: [number, number][],
  yBase: number,
  railH: number,
  mat: THREE.Material,
  closed = false,
): THREE.Group {
  const g = new THREE.Group();
  const topGeo = new THREE.CylinderGeometry(0.036, 0.036, 1, 6);
  const midGeo = new THREE.CylinderGeometry(0.02, 0.02, 1, 5);
  const postGeo = new THREE.CylinderGeometry(0.024, 0.028, railH + 0.06, 6);
  const footGeo = new THREE.CylinderGeometry(0.055, 0.062, 0.04, 6);
  const jointGeo = new THREE.SphereGeometry(0.038, 6, 5);

  const addSeg = (a: [number, number], b: [number, number]) => {
    const dx = b[0] - a[0];
    const dz = b[1] - a[1];
    const len = Math.hypot(dx, dz);
    if (len < 0.05) return;
    const mx = (a[0] + b[0]) * 0.5;
    const mz = (a[1] + b[1]) * 0.5;
    const ang = Math.atan2(dx, dz);

    const top = new THREE.Mesh(topGeo, mat);
    top.scale.set(1, len, 1);
    top.rotation.order = 'YXZ';
    top.rotation.set(Math.PI / 2, ang, 0);
    top.position.set(mx, yBase + railH, mz);

    const mid = new THREE.Mesh(midGeo, mat);
    mid.scale.set(1, len, 1);
    mid.rotation.order = 'YXZ';
    mid.rotation.set(Math.PI / 2, ang, 0);
    mid.position.set(mx, yBase + railH * 0.52, mz);
    g.add(top, mid);
  };

  for (let i = 0; i < pts.length; i++) {
    const [px, pz] = pts[i];
    const post = new THREE.Mesh(postGeo, mat);
    post.position.set(px, yBase + railH * 0.5 - 0.03, pz);
    const foot = new THREE.Mesh(footGeo, mat);
    foot.position.set(px, yBase + 0.015, pz);
    const cap = new THREE.Mesh(jointGeo, mat);
    cap.position.set(px, yBase + railH, pz);
    g.add(post, foot, cap);
    if (i < pts.length - 1) addSeg(pts[i], pts[i + 1]);
  }
  if (closed && pts.length > 2) addSeg(pts[pts.length - 1], pts[0]);
  return g;
}

/**
 * Generates exact curved side-hull railing waypoints following the deck edge between zStart..zEnd.
 */
function sampleHullEdgePts(
  halfW: number,
  sternZ: number,
  bowZ: number,
  zStart: number,
  zEnd: number,
  side: -1 | 1,
  inset = 0.14,
  steps = 4,
): [number, number][] {
  const out: [number, number][] = [];
  for (let i = 0; i <= steps; i++) {
    const z = zStart + ((zEnd - zStart) * i) / steps;
    const hw = Math.max(0.08, getHullHalfWidthAtZ(halfW, sternZ, bowZ, z) - inset);
    out.push([side * hw, z]);
  }
  return out;
}

function makeLifebuoy(whiteMat: THREE.Material, redMat: THREE.Material): THREE.Group {
  const g = new THREE.Group();
  const ring = new THREE.Mesh(new THREE.TorusGeometry(0.28, 0.075, 7, 14), whiteMat);
  g.add(ring);
  for (let i = 0; i < 4; i++) {
    const band = new THREE.Mesh(new THREE.TorusGeometry(0.28, 0.08, 6, 6, 0.42), redMat);
    band.rotation.z = (i * Math.PI) / 2 - 0.21;
    g.add(band);
  }
  return g;
}

function makeBowAnchor(metalMat: THREE.Material): THREE.Group {
  const g = new THREE.Group();
  const shank = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.038, 0.62, 6), metalMat);
  const stock = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.024, 0.42, 6), metalMat);
  stock.rotation.z = Math.PI / 2;
  stock.position.y = 0.22;
  const fluke = new THREE.Mesh(new THREE.TorusGeometry(0.22, 0.03, 5, 10, Math.PI), metalMat);
  fluke.rotation.z = Math.PI;
  fluke.position.y = -0.14;
  g.add(shank, stock, fluke);
  return g;
}

function makeSwimLadder(width: number, height: number, mat: THREE.Material): THREE.Group {
  const g = new THREE.Group();
  for (const sx of [-width * 0.5, width * 0.5]) {
    const rail = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.026, height, 6), mat);
    rail.position.set(sx, height * 0.5, 0);
    g.add(rail);
  }
  const rungs = Math.max(3, Math.round(height / 0.28));
  for (let i = 0; i < rungs; i++) {
    const r = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, width, 6), mat);
    r.rotation.z = Math.PI / 2;
    r.position.set(0, 0.18 + ((height - 0.32) * i) / Math.max(1, rungs - 1), 0);
    g.add(r);
  }
  return g;
}

function makeCleat(mat: THREE.Material): THREE.Group {
  const g = new THREE.Group();
  const bar = new THREE.Mesh(new THREE.CapsuleGeometry(0.028, 0.22, 4, 6), mat);
  bar.rotation.z = Math.PI / 2;
  bar.position.y = 0.08;
  const l = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.026, 0.08, 6), mat);
  l.position.set(-0.06, 0.04, 0);
  const r = l.clone(); r.position.x = 0.06;
  g.add(bar, l, r);
  return g;
}

function makeBoatLabel(text: string, y: number, scaleW: number): THREE.Sprite {
  const sp = createWorldLabelSprite(text, '#75d5f0');
  sp.position.set(0, y, 0);
  sp.scale.set(scaleW, scaleW * 0.24, 1);
  return sp;
}

function makePropeller(mat: THREE.Material, radius = 0.22): THREE.Group {
  const hub = new THREE.Group();
  const cone = new THREE.Mesh(new THREE.ConeGeometry(radius * 0.28, radius * 0.52, 8), mat);
  cone.rotation.x = -Math.PI / 2;
  hub.add(cone);
  for (let i = 0; i < 3; i++) {
    const blade = new THREE.Mesh(new THREE.BoxGeometry(radius * 0.32, radius * 0.95, 0.025), mat);
    blade.rotation.z = (i * Math.PI * 2) / 3;
    blade.rotation.y = 0.38;
    blade.position.set(Math.sin((i * Math.PI * 2) / 3) * radius * 0.45, Math.cos((i * Math.PI * 2) / 3) * radius * 0.45, 0);
    hub.add(blade);
  }
  return hub;
}

function makeOarGroup(side: -1 | 1, woodMat: THREE.Material, bladeMat: THREE.Material): THREE.Group {
  const g = new THREE.Group();
  g.position.set(side * 0.86, 0.62, 0.0);
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.034, 1.48, 7), woodMat);
  shaft.rotation.z = Math.PI / 2;
  shaft.position.set(side * 0.55, -0.06, 0);
  const blade = new THREE.Mesh(new THREE.SphereGeometry(0.14, 7, 5), bladeMat);
  blade.scale.set(2.15, 0.2, 0.78);
  blade.position.set(side * 1.38, -0.1, 0);
  const grip = new THREE.Mesh(new THREE.CylinderGeometry(0.038, 0.038, 0.24, 6), bladeMat);
  grip.rotation.z = Math.PI / 2;
  grip.position.set(-side * 0.14, -0.04, 0);
  g.add(shaft, blade, grip);
  return g;
}

function makeShipWheel(woodMat: THREE.Material, brassMat: THREE.Material, radius = 0.32): THREE.Group {
  const g = new THREE.Group();
  const rim = new THREE.Mesh(new THREE.TorusGeometry(radius, 0.032, 7, 16), woodMat);
  const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.075, 0.08, 8), brassMat);
  hub.rotation.x = Math.PI / 2;
  g.add(rim, hub);
  for (let i = 0; i < 6; i++) {
    const spoke = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, radius * 2.38, 5), brassMat);
    spoke.rotation.z = (i * Math.PI) / 3;
    g.add(spoke);
  }
  return g;
}

function makeHelmConsole(
  consoleMat: THREE.Material,
  woodMat: THREE.Material,
  brassMat: THREE.Material,
  screenMat: THREE.Material,
  chairMat: THREE.Material,
  wheelsOut: THREE.Object3D[],
): THREE.Group {
  const g = new THREE.Group();
  const base = new THREE.Mesh(new THREE.BoxGeometry(1.35, 0.92, 0.62), consoleMat);
  base.position.set(0, 0.46, 0.18);
  const dash = new THREE.Mesh(new THREE.BoxGeometry(1.38, 0.22, 0.56), woodMat);
  dash.position.set(0, 0.96, 0.16);
  dash.rotation.x = -0.35;
  const screen = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.26, 0.05), screenMat);
  screen.position.set(0.32, 1.08, 0.26);
  screen.rotation.x = -0.25;
  const screenL = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.2, 0.05), screenMat);
  screenL.position.set(-0.34, 1.06, 0.26);
  screenL.rotation.x = -0.25;
  const wheel = makeShipWheel(woodMat, brassMat, 0.28);
  wheel.position.set(0, 0.96, -0.18);
  wheel.rotation.x = 0.28;
  wheelsOut.push(wheel);
  // Throttle lever
  const throttle = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.24, 6), brassMat);
  throttle.position.set(0.42, 1.08, -0.04);
  throttle.rotation.x = 0.2;
  const knob = new THREE.Mesh(new THREE.SphereGeometry(0.045, 7, 6), consoleMat);
  knob.position.set(0.42, 1.19, -0.02);
  // Captain chair
  const seat = new THREE.Mesh(new THREE.BoxGeometry(0.58, 0.14, 0.54), chairMat);
  seat.position.set(0, 0.52, -0.68);
  const back = new THREE.Mesh(new THREE.BoxGeometry(0.58, 0.62, 0.12), chairMat);
  back.position.set(0, 0.86, -0.92);
  const ped = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.12, 0.48, 7), brassMat);
  ped.position.set(0, 0.24, -0.68);
  g.add(base, dash, screen, screenL, wheel, throttle, knob, seat, back, ped);
  return g;
}

function makeYachtBed(
  w: number,
  l: number,
  frameMat: THREE.Material,
  mattressMat: THREE.Material,
  blanketMat: THREE.Material,
  pillowMat: THREE.Material,
  lampMat: THREE.Material,
  brassMat: THREE.Material,
): THREE.Group {
  const g = new THREE.Group();
  const base = new THREE.Mesh(new THREE.BoxGeometry(w + 0.16, 0.34, l + 0.16), frameMat);
  base.position.y = 0.17;
  const headboard = new THREE.Mesh(new THREE.BoxGeometry(w + 0.24, 0.92, 0.14), frameMat);
  headboard.position.set(0, 0.62, l * 0.5 + 0.08);
  const mattress = new THREE.Mesh(new THREE.BoxGeometry(w, 0.24, l), mattressMat);
  mattress.position.y = 0.44;
  const blanket = new THREE.Mesh(new THREE.BoxGeometry(w + 0.04, 0.26, l * 0.64), blanketMat);
  blanket.position.set(0, 0.455, -l * 0.18);
  const pilCount = w > 1.2 ? 2 : 1;
  for (let i = 0; i < pilCount; i++) {
    const px = pilCount === 2 ? (i === 0 ? -w * 0.24 : w * 0.24) : 0;
    const pil = new THREE.Mesh(new THREE.BoxGeometry(w > 1.2 ? w * 0.38 : w * 0.62, 0.14, 0.36), pillowMat);
    pil.position.set(px, 0.62, l * 0.31);
    g.add(pil);
  }
  // Nightstand + warm bedside lamp
  const stand = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.44, 0.38), frameMat);
  stand.position.set(-w * 0.5 - 0.3, 0.22, l * 0.32);
  const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.05, 0.22, 6), brassMat);
  stem.position.set(-w * 0.5 - 0.3, 0.55, l * 0.32);
  const shade = new THREE.Mesh(new THREE.ConeGeometry(0.14, 0.2, 8), lampMat);
  shade.position.set(-w * 0.5 - 0.3, 0.72, l * 0.32);
  g.add(base, headboard, mattress, blanket, stand, stem, shade);
  return g;
}

function makeDoorWall(
  totalW: number,
  doorW: number,
  h: number,
  thick: number,
  mat: THREE.Material,
  trimMat: THREE.Material,
  yBase: number,
  zPos: number,
): THREE.Group {
  const g = new THREE.Group();
  const sideW = Math.max(0.15, (totalW - doorW) / 2);
  const sideGeo = new THREE.BoxGeometry(sideW, h, thick);
  applyUniformBoxUVs(sideGeo, 1.8);
  const left = new THREE.Mesh(sideGeo, mat);
  left.position.set(-(doorW / 2 + sideW / 2), yBase + h / 2, zPos);
  const right = new THREE.Mesh(sideGeo, mat);
  right.position.set(doorW / 2 + sideW / 2, yBase + h / 2, zPos);
  const lintelH = Math.max(0.24, h * 0.16);
  const lintel = new THREE.Mesh(new THREE.BoxGeometry(doorW + 0.18, lintelH, thick + 0.04), trimMat);
  lintel.position.set(0, yBase + h - lintelH / 2, zPos);
  const jambGeo = new THREE.BoxGeometry(0.09, h, thick + 0.06);
  const jambL = new THREE.Mesh(jambGeo, trimMat);
  jambL.position.set(-doorW / 2, yBase + h / 2, zPos);
  const jambR = new THREE.Mesh(jambGeo, trimMat);
  jambR.position.set(doorW / 2, yBase + h / 2, zPos);
  g.add(left, right, lintel, jambL, jambR);
  return g;
}

function makeWindowSideWall(
  lenZ: number,
  h: number,
  xPos: number,
  yBase: number,
  zCenter: number,
  wallMat: THREE.Material,
  glassMat: THREE.Material,
  trimMat: THREE.Material,
): THREE.Group {
  const g = new THREE.Group();
  const lowerH = h * 0.36;
  const glassH = h * 0.5;
  const upperH = h * 0.14;
  const lowerGeo = new THREE.BoxGeometry(0.14, lowerH, lenZ);
  applyUniformBoxUVs(lowerGeo, 1.8);
  const lower = new THREE.Mesh(lowerGeo, wallMat);
  lower.position.set(xPos, yBase + lowerH / 2, zCenter);
  const sill = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.06, lenZ + 0.04), trimMat);
  sill.position.set(xPos, yBase + lowerH, zCenter);
  const glass = new THREE.Mesh(new THREE.BoxGeometry(0.05, glassH, lenZ - 0.16), glassMat);
  glass.position.set(xPos, yBase + lowerH + glassH / 2, zCenter);
  const upper = new THREE.Mesh(new THREE.BoxGeometry(0.18, upperH, lenZ + 0.04), trimMat);
  upper.position.set(xPos, yBase + lowerH + glassH + upperH / 2, zCenter);
  const mullions = Math.max(2, Math.round(lenZ / 1.9));
  const mulGeo = new THREE.BoxGeometry(0.1, glassH + 0.04, 0.1);
  for (let i = 0; i <= mullions; i++) {
    const mz = zCenter - lenZ / 2 + (lenZ * i) / mullions;
    const mul = new THREE.Mesh(mulGeo, trimMat);
    mul.position.set(xPos, yBase + lowerH + glassH / 2, mz);
    g.add(mul);
  }
  g.add(lower, sill, glass, upper);
  return g;
}

function makeStairFlight(
  steps: number,
  width: number,
  yStart: number,
  yEnd: number,
  zStart: number,
  zEnd: number,
  xPos: number,
  treadMat: THREE.Material,
  railMat: THREE.Material,
): THREE.Group {
  const g = new THREE.Group();
  const dz = zEnd - zStart;
  const dy = yEnd - yStart;
  const stepDepth = Math.abs(dz) / steps + 0.08;
  for (let i = 0; i < steps; i++) {
    const t = (i + 0.5) / steps;
    const tread = new THREE.Mesh(new THREE.BoxGeometry(width, 0.075, stepDepth), treadMat);
    tread.position.set(xPos, THREE.MathUtils.lerp(yStart, yEnd, t), THREE.MathUtils.lerp(zStart, zEnd, t));
    g.add(tread);
  }
  const len = Math.hypot(dy, dz);
  const ang = Math.atan2(dy, Math.abs(dz));
  const rotX = dz >= 0 ? Math.PI / 2 - ang : Math.PI / 2 + ang;
  // Twin stringers underneath + twin continuous angled handrails
  for (const sx of [-1, 1]) {
    const rail = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.028, len, 6), railMat);
    rail.position.set(xPos + sx * (width * 0.48), (yStart + yEnd) / 2 + 0.72, (zStart + zEnd) / 2);
    rail.rotation.x = rotX;
    const stringer = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.14, len), railMat);
    stringer.position.set(xPos + sx * (width * 0.44), (yStart + yEnd) / 2 - 0.05, (zStart + zEnd) / 2);
    stringer.rotation.x = dz >= 0 ? -ang : ang;
    const postBot = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.024, 0.72, 6), railMat);
    postBot.position.set(xPos + sx * (width * 0.48), yStart + 0.36, zStart);
    const postTop = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.024, 0.72, 6), railMat);
    postTop.position.set(xPos + sx * (width * 0.48), yEnd + 0.36, zEnd);
    g.add(rail, stringer, postBot, postTop);
  }
  return g;
}

export function buildBoatRig(isSoftwareGl: boolean): BoatRig {
  const group = new THREE.Group();
  const boatWoodPair = makeReliefWoodPlankPair('#a8784e', '#8f623c', 2, 2, 2, 256);
  const marineTeakPair = makeMarineTeakPair(1, 1, 2, 256);
  const hullGelcoatPair = makeFiberglassHullPair('#f4f7fb', 1, 1, 2, 256);
  const hullMat = new THREE.MeshStandardMaterial({ color: 0xffffff, map: boatWoodPair.map, normalMap: boatWoodPair.normalMap, normalScale: new THREE.Vector2(0.45, 0.45), roughness: 0.56, metalness: 0.08, envMapIntensity: 0 });
  const trimMat = new THREE.MeshStandardMaterial({ color: 0xe3cca6, map: boatWoodPair.map, normalMap: boatWoodPair.normalMap, normalScale: new THREE.Vector2(0.28, 0.28), roughness: 0.62, metalness: 0.06, envMapIntensity: 0 });
  const deckTeakMat = new THREE.MeshStandardMaterial({ color: 0xffffff, map: marineTeakPair.map, normalMap: marineTeakPair.normalMap, normalScale: new THREE.Vector2(0.55, 0.55), roughness: 0.64, envMapIntensity: 0 });
  const floorOakMat = new THREE.MeshStandardMaterial({ color: 0xd4b082, map: boatWoodPair.map, normalMap: boatWoodPair.normalMap, normalScale: new THREE.Vector2(0.25, 0.25), roughness: 0.62, envMapIntensity: 0 });
  const whiteMat = new THREE.MeshStandardMaterial({ color: 0xffffff, map: hullGelcoatPair.map, normalMap: hullGelcoatPair.normalMap, normalScale: new THREE.Vector2(0.32, 0.32), roughness: 0.24, metalness: 0.14, envMapIntensity: 0 });
  const creamWallMat = new THREE.MeshStandardMaterial({ color: 0xf5efe4, roughness: 0.58, metalness: 0.04, envMapIntensity: 0 });
  const mahoganyMat = new THREE.MeshStandardMaterial({ color: 0x5c2f1c, roughness: 0.36, metalness: 0.12, envMapIntensity: 0 });
  // Real transparent clear glass so players inside ALWAYS see the ocean, sky, and fish!
  const clearGlassMat = new THREE.MeshStandardMaterial({
    color: 0xaadfff,
    roughness: 0.08,
    metalness: 0.25,
    transparent: true,
    opacity: 0.22,
    depthWrite: false,
    side: THREE.DoubleSide,
    envMapIntensity: 0,
  });
  const sofaCreamMat = new THREE.MeshStandardMaterial({ color: 0xece3d2, roughness: 0.78, envMapIntensity: 0 });
  const blanketNavyMat = new THREE.MeshStandardMaterial({ color: 0x1e436e, roughness: 0.82, envMapIntensity: 0 });
  const blanketGoldMat = new THREE.MeshStandardMaterial({ color: 0x996d28, roughness: 0.78, envMapIntensity: 0 });
  const mattressMat = new THREE.MeshStandardMaterial({ color: 0xf7f5ef, roughness: 0.86, envMapIntensity: 0 });
  const lampGlowMat = new THREE.MeshBasicMaterial({ color: 0xffe4a8 });
  const radarScreenMat = new THREE.MeshBasicMaterial({ color: 0x20d6c8 });
  const chromeMat = new THREE.MeshStandardMaterial({ color: 0xdce6ee, roughness: 0.2, metalness: 0.88, envMapIntensity: 0 });
  const bronzeMat = new THREE.MeshStandardMaterial({ color: 0xd9a441, roughness: 0.28, metalness: 0.86, envMapIntensity: 0 });
  const darkMetalMat = new THREE.MeshStandardMaterial({ color: 0x27303b, roughness: 0.32, metalness: 0.78, envMapIntensity: 0 });
  const navyStripeMat = new THREE.MeshStandardMaterial({ color: 0x183c66, roughness: 0.32, metalness: 0.22, envMapIntensity: 0 });
  const goldStripeMat = new THREE.MeshStandardMaterial({ color: 0xd8ab44, roughness: 0.26, metalness: 0.72, envMapIntensity: 0 });
  const marbleMat = new THREE.MeshStandardMaterial({ color: 0xeaf0f5, roughness: 0.24, metalness: 0.14, envMapIntensity: 0 });
  const redNavMat = new THREE.MeshBasicMaterial({ color: 0xff3b3b });
  const greenNavMat = new THREE.MeshBasicMaterial({ color: 0x3bff78 });

  const props: THREE.Group[] = [];
  const radars: THREE.Object3D[] = [];
  const wheels: THREE.Object3D[] = [];

  // ── 1. Classic Open Boat (paddle / oars / motor) ──
  const stdGroup = new THREE.Group();
  const hullGeo = makeCurvedHullGeo(0.95, -1.72, 2.25, 0.46, 0.08);
  const hullShell = new THREE.Mesh(hullGeo, hullMat);
  hullShell.position.y = 0.04;
  hullShell.castShadow = !isSoftwareGl;
  hullShell.receiveShadow = true;
  stdGroup.add(hullShell);

  const deckGeo = makeCurvedHullGeo(0.84, -1.56, 2.02, 0.06, 0.02);
  const deckInset = new THREE.Mesh(deckGeo, trimMat);
  deckInset.position.y = 0.50;
  stdGroup.add(deckInset);

  const rubRail = new THREE.Mesh(makeCurvedHullGeo(0.98, -1.74, 2.28, 0.07, 0.02), darkMetalMat);
  rubRail.position.y = 0.41;
  const cleat = new THREE.Mesh(new THREE.CapsuleGeometry(0.035, 0.2, 4, 6), chromeMat);
  cleat.rotation.z = Math.PI / 2;
  cleat.position.set(0, 0.65, 1.56);
  const benchF = new THREE.Mesh(new THREE.CapsuleGeometry(0.14, 1.24, 4, 7), deckTeakMat);
  benchF.rotation.z = Math.PI / 2;
  benchF.scale.set(0.42, 1.0, 1.25);
  benchF.position.set(0, 0.58, 0.45);
  const benchB = benchF.clone();
  benchB.position.z = -0.82;
  const lockL = new THREE.Mesh(new THREE.TorusGeometry(0.06, 0.018, 5, 10), bronzeMat);
  lockL.position.set(-0.88, 0.62, 0);
  const lockR = lockL.clone();
  lockR.position.x = 0.88;
  stdGroup.add(rubRail, cleat, benchF, benchB, lockL, lockR);

  const motorGroup = new THREE.Group();
  const cowl = new THREE.Mesh(new THREE.CapsuleGeometry(0.2, 0.24, 5, 9), darkMetalMat);
  cowl.scale.set(0.95, 1.1, 1.2);
  cowl.position.set(0, 0.84, -1.78);
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.048, 0.72, 7), darkMetalMat);
  shaft.position.set(0, 0.36, -1.8);
  const lowerUnit = new THREE.Mesh(new THREE.CapsuleGeometry(0.075, 0.22, 4, 7), darkMetalMat);
  lowerUnit.rotation.x = Math.PI / 2;
  lowerUnit.position.set(0, 0.04, -1.82);
  const stdProp = makePropeller(bronzeMat, 0.2);
  stdProp.position.set(0, 0.04, -2.0);
  props.push(stdProp);
  motorGroup.add(cowl, shaft, lowerUnit, stdProp);
  stdGroup.add(motorGroup);

  const oarLeft = makeOarGroup(-1, trimMat, hullMat);
  const oarRight = makeOarGroup(1, trimMat, hullMat);
  stdGroup.add(oarLeft, oarRight, makeBoatLabel('ЛОДКА', 2.4, 2.3));
  group.add(stdGroup);

  // ── 2. WALKABLE HOLLOW CABIN CRUISER (~8.0 m long, 3.1 m wide!) ──
  const cabinMesh = new THREE.Group();
  cabinMesh.visible = false;
  const cHull = new THREE.Mesh(makeCurvedHullGeo(1.54, -3.55, 4.45, 0.56, 0.1), hullMat);
  cHull.position.y = 0.0;
  cHull.castShadow = !isSoftwareGl;
  const cDeck = new THREE.Mesh(makeCurvedHullGeo(1.46, -3.38, 4.18, 0.08, 0.02), deckTeakMat);
  cDeck.position.y = 0.56;
  const cSwim = new THREE.Mesh(makeCurvedHullGeo(1.26, -4.18, -3.35, 0.12, 0.03), deckTeakMat);
  cSwim.position.y = 0.12;
  const cLadder = makeSwimLadder(0.46, 0.76, chromeMat);
  cLadder.position.set(0.88, -0.08, -4.08);
  const cCleatL = makeCleat(chromeMat); cCleatL.position.set(-1.12, 0.64, -3.15);
  const cCleatR = makeCleat(chromeMat); cCleatR.position.set(1.12, 0.64, -3.15);
  const cAnchor = makeBowAnchor(chromeMat);
  cAnchor.position.set(0, 0.58, 4.22);
  cAnchor.rotation.x = -0.52;
  const cBuoy = makeLifebuoy(whiteMat, redNavMat);
  cBuoy.position.set(-1.3, 1.38, 0.85);
  cBuoy.rotation.y = Math.PI / 2;

  // Perfectly hull-fitted stainless railings on stern deck + curved bow pulpit!
  const cSternPort = sampleHullEdgePts(1.46, -3.38, 4.18, -3.34, -0.45, -1, 0.12, 4);
  const cSternStbd = sampleHullEdgePts(1.46, -3.38, 4.18, -3.34, -0.45, 1, 0.12, 4);
  const cBowPulpit: [number, number][] = [
    ...sampleHullEdgePts(1.46, -3.38, 4.18, 2.55, 4.02, -1, 0.12, 3),
    [0, 4.1],
    ...sampleHullEdgePts(1.46, -3.38, 4.18, 4.02, 2.55, 1, 0.12, 3),
  ];
  const cTransomL: [number, number][] = [[-1.18, -3.34], [-0.46, -3.38]];
  const cTransomR: [number, number][] = [[0.46, -3.38], [1.18, -3.34]];
  cabinMesh.add(
    cHull, cDeck, cSwim, cLadder, cCleatL, cCleatR, cAnchor, cBuoy,
    makeContourRail(cSternPort, 0.64, 0.84, chromeMat),
    makeContourRail(cSternStbd, 0.64, 0.84, chromeMat),
    makeContourRail(cTransomL, 0.64, 0.84, chromeMat),
    makeContourRail(cTransomR, 0.64, 0.84, chromeMat),
    makeContourRail(cBowPulpit, 0.64, 0.62, chromeMat),
  );
  // Fishing rod holders mounted right on stern rails
  for (const rx of [-0.95, -0.62, 0.62, 0.95]) {
    const holder = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.038, 0.34, 6), chromeMat);
    holder.position.set(rx, 1.38, -3.36);
    holder.rotation.x = -0.35;
    cabinMesh.add(holder);
  }

  // Hollow Cabin (z: -0.4 to +2.78, x: -1.18 to +1.18 — fits 100% INSIDE the curved teak deck!)
  const cFloorGeo = new THREE.BoxGeometry(2.36, 0.06, 3.18);
  applyUniformBoxUVs(cFloorGeo, 1.5);
  const cFloor = new THREE.Mesh(cFloorGeo, floorOakMat);
  cFloor.position.set(0, 0.65, 1.19);
  const cThreshold = new THREE.Mesh(new THREE.BoxGeometry(1.16, 0.05, 0.22), mahoganyMat);
  cThreshold.position.set(0, 0.66, -0.4);
  const cRoofGeo = new THREE.BoxGeometry(2.68, 0.14, 3.55);
  applyUniformBoxUVs(cRoofGeo, 1.8);
  const cRoof = new THREE.Mesh(cRoofGeo, whiteMat);
  cRoof.position.set(0, 2.76, 1.12);
  const cCeilingLight = new THREE.Mesh(new THREE.BoxGeometry(0.9, 0.04, 0.35), lampGlowMat);
  cCeilingLight.position.set(0, 2.67, 1.0);
  const cFrontLowerGeo = new THREE.BoxGeometry(2.36, 0.88, 0.14);
  applyUniformBoxUVs(cFrontLowerGeo, 1.8);
  const cFrontLower = new THREE.Mesh(cFrontLowerGeo, whiteMat);
  cFrontLower.position.set(0, 1.06, 2.75);
  const cFrontGlass = new THREE.Mesh(new THREE.BoxGeometry(2.24, 1.02, 0.05), clearGlassMat);
  cFrontGlass.position.set(0, 2.02, 2.75);
  const cFrontTop = new THREE.Mesh(new THREE.BoxGeometry(2.44, 0.18, 0.18), mahoganyMat);
  cFrontTop.position.set(0, 2.62, 2.75);
  const cRadar = new THREE.Mesh(new THREE.BoxGeometry(0.95, 0.08, 0.18), chromeMat);
  cRadar.position.set(0, 2.98, 1.0);
  radars.push(cRadar);
  const cNavL = new THREE.Mesh(new THREE.SphereGeometry(0.065, 6, 6), redNavMat);
  cNavL.position.set(-1.32, 2.84, 1.85);
  const cNavR = new THREE.Mesh(new THREE.SphereGeometry(0.065, 6, 6), greenNavMat);
  cNavR.position.set(1.32, 2.84, 1.85);
  // Outboard twin bronze props mounted cleanly under the flat stern swim platform
  for (const px of [-0.48, 0.48]) {
    const pC = makePropeller(bronzeMat, 0.24);
    pC.position.set(px, 0.04, -3.72);
    props.push(pC);
    cabinMesh.add(pC);
  }
  const cHelm = makeHelmConsole(darkMetalMat, mahoganyMat, bronzeMat, radarScreenMat, sofaCreamMat, wheels);
  cHelm.position.set(0.46, 0.68, 1.55);
  const cBed = makeYachtBed(0.9, 1.65, mahoganyMat, mattressMat, blanketNavyMat, sofaCreamMat, lampGlowMat, bronzeMat);
  cBed.position.set(-0.56, 0.68, 1.8);
  cabinMesh.add(
    cFloor, cThreshold, cRoof, cCeilingLight, cFrontLower, cFrontGlass, cFrontTop, cRadar, cNavL, cNavR,
    makeDoorWall(2.4, 1.12, 2.1, 0.14, whiteMat, mahoganyMat, 0.62, -0.4),
    makeWindowSideWall(3.18, 2.1, -1.18, 0.62, 1.19, whiteMat, clearGlassMat, mahoganyMat),
    makeWindowSideWall(3.18, 2.1, 1.18, 0.62, 1.19, whiteMat, clearGlassMat, mahoganyMat),
    cHelm, cBed, makeBoatLabel('КАТЕР С КАЮТОЙ', 3.65, 3.0),
  );
  group.add(cabinMesh);

  // ── 3. MASSIVE WALKABLE 2-DECK LUXURY YACHT («Морской Лев», ~14.2 m long, 5.2 m wide!) ──
  const yacht2Group = new THREE.Group();
  yacht2Group.visible = false;
  const y2Hull = new THREE.Mesh(makeCurvedHullGeo(2.68, -6.5, 7.85, 1.12, 0.16), whiteMat);
  y2Hull.position.y = 0.0;
  y2Hull.castShadow = !isSoftwareGl;
  const y2Stripe = new THREE.Mesh(makeCurvedHullGeo(2.72, -6.4, 7.65, 0.24, 0.04), navyStripeMat);
  y2Stripe.position.y = 0.66;
  const y2Teak = new THREE.Mesh(makeCurvedHullGeo(2.52, -6.2, 7.25, 0.09, 0.02), deckTeakMat);
  y2Teak.position.y = 1.12;
  const y2Swim = new THREE.Mesh(makeCurvedHullGeo(2.24, -7.55, -6.1, 0.14, 0.03), deckTeakMat);
  y2Swim.position.y = 0.12;
  const y2Ladder = makeSwimLadder(0.54, 1.04, chromeMat);
  y2Ladder.position.set(1.42, -0.06, -7.45);
  const y2Anchor = makeBowAnchor(chromeMat);
  y2Anchor.position.set(0, 1.15, 7.52);
  y2Anchor.rotation.x = -0.5;
  const y2BuoyL = makeLifebuoy(whiteMat, redNavMat);
  y2BuoyL.position.set(-2.16, 2.02, -0.2);
  y2BuoyL.rotation.y = Math.PI / 2;
  const y2BuoyR = y2BuoyL.clone(); y2BuoyR.position.x = 2.16;

  // Deck 1 Interior Floor + Walls (hollow Grand Salon z:-1.6..+3.0 + Bow Bedroom z:+3.0..+5.7)
  const y2SalonFloorGeo = new THREE.BoxGeometry(4.15, 0.06, 7.2);
  applyUniformBoxUVs(y2SalonFloorGeo, 1.6);
  const y2SalonFloor = new THREE.Mesh(y2SalonFloorGeo, floorOakMat);
  y2SalonFloor.position.set(0, 1.22, 2.05);
  const y2Ceiling = new THREE.Mesh(new THREE.BoxGeometry(4.45, 0.18, 7.6), whiteMat);
  y2Ceiling.position.set(0, 3.55, 1.9);
  const y2BowWallGeo = new THREE.BoxGeometry(3.25, 2.32, 0.16);
  applyUniformBoxUVs(y2BowWallGeo, 2.0);
  const y2BowWall = new THREE.Mesh(y2BowWallGeo, whiteMat);
  y2BowWall.position.set(0, 2.38, 5.75);
  const y2BowGlass = new THREE.Mesh(new THREE.BoxGeometry(2.8, 0.9, 0.06), clearGlassMat);
  y2BowGlass.position.set(0, 2.55, 5.76);
  // Warm ceiling LED light strips
  for (const lz of [-0.2, 1.8, 4.4]) {
    const led = new THREE.Mesh(new THREE.BoxGeometry(1.8, 0.04, 0.22), lampGlowMat);
    led.position.set(0, 3.44, lz);
    yacht2Group.add(led);
  }
  // Salon L-Sofa + coffee table
  const y2SofaA = new THREE.Mesh(new THREE.BoxGeometry(0.75, 0.44, 2.4), sofaCreamMat);
  y2SofaA.position.set(-1.58, 1.46, 0.25);
  const y2SofaBack = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.72, 2.4), sofaCreamMat);
  y2SofaBack.position.set(-1.88, 1.72, 0.25);
  const y2Table = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.34, 1.15), mahoganyMat);
  y2Table.position.set(-0.85, 1.41, 0.25);
  // Main Helm Console inside salon
  const y2Helm1 = makeHelmConsole(navyStripeMat, mahoganyMat, bronzeMat, radarScreenMat, sofaCreamMat, wheels);
  y2Helm1.position.set(0.35, 1.25, 2.1);
  // Bow Master Bedroom (safe from Sea Devil!)
  const y2Bed = makeYachtBed(1.58, 1.85, mahoganyMat, mattressMat, blanketNavyMat, sofaCreamMat, lampGlowMat, bronzeMat);
  y2Bed.position.set(0, 1.25, 4.6);

  // Exterior Staircase to Deck 2 Flybridge (twin handrails!)
  const y2Stairs = makeStairFlight(8, 0.72, 1.25, 3.65, -4.15, -1.65, 1.65, deckTeakMat, chromeMat);
  // Fishing rod holders on stern rail
  for (const rx of [-1.4, -0.9, 0.9, 1.4]) {
    const holder = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.045, 0.38, 6), chromeMat);
    holder.position.set(rx, 2.0, -6.12);
    holder.rotation.x = -0.35;
    yacht2Group.add(holder);
  }

  // Deck 2 Flybridge (y = 3.64)
  const y2D2FloorGeo = new THREE.BoxGeometry(4.0, 0.14, 5.4);
  applyUniformBoxUVs(y2D2FloorGeo, 1.6);
  const y2D2Floor = new THREE.Mesh(y2D2FloorGeo, deckTeakMat);
  y2D2Floor.position.set(0, 3.62, 0.55);
  const y2D2Wind = new THREE.Mesh(new THREE.BoxGeometry(3.8, 0.78, 0.08), clearGlassMat);
  y2D2Wind.position.set(0, 4.08, 3.2);
  const y2Helm2 = makeHelmConsole(navyStripeMat, mahoganyMat, bronzeMat, radarScreenMat, sofaCreamMat, wheels);
  y2Helm2.position.set(0, 3.69, 2.1);
  // Flybridge sun loungers
  for (const lx of [-1.15, 1.15]) {
    const bed = new THREE.Mesh(new THREE.BoxGeometry(0.76, 0.28, 1.85), sofaCreamMat);
    bed.position.set(lx, 3.83, -0.85);
    yacht2Group.add(bed);
  }
  const y2Arch = new THREE.Mesh(new THREE.TorusGeometry(1.9, 0.16, 7, 18, Math.PI), whiteMat);
  y2Arch.position.set(0, 3.7, -1.35);
  const y2Radar = new THREE.Mesh(new THREE.BoxGeometry(1.75, 0.12, 0.28), chromeMat);
  y2Radar.position.set(0, 5.75, -1.35);
  radars.push(y2Radar);
  const y2NavL = new THREE.Mesh(new THREE.SphereGeometry(0.11, 6, 6), redNavMat);
  y2NavL.position.set(-2.02, 4.35, 2.4);
  const y2NavR = new THREE.Mesh(new THREE.SphereGeometry(0.11, 6, 6), greenNavMat);
  y2NavR.position.set(2.02, 4.35, 2.4);
  // Twin bronze propellers
  for (const px of [-1.08, 1.08]) {
    const p2 = makePropeller(bronzeMat, 0.42);
    p2.position.set(px, 0.02, -6.68);
    props.push(p2);
    yacht2Group.add(p2);
  }

  // Hull-fitted curved railings for Deck 1 stern, bow pulpit & Deck 2 flybridge
  const y2SternPort = sampleHullEdgePts(2.52, -6.2, 7.25, -6.15, -1.6, -1, 0.16, 5);
  const y2SternStbd = sampleHullEdgePts(2.52, -6.2, 7.25, -6.15, -1.6, 1, 0.16, 5);
  const y2BowPulpit: [number, number][] = [
    ...sampleHullEdgePts(2.52, -6.2, 7.25, 4.9, 7.05, -1, 0.16, 4),
    [0, 7.12],
    ...sampleHullEdgePts(2.52, -6.2, 7.25, 7.05, 4.9, 1, 0.16, 4),
  ];
  yacht2Group.add(
    y2Hull, y2Stripe, y2Teak, y2Swim, y2Ladder, y2Anchor, y2BuoyL, y2BuoyR,
    y2SalonFloor, y2Ceiling, y2BowWall, y2BowGlass,
    makeDoorWall(4.15, 1.65, 2.32, 0.16, whiteMat, mahoganyMat, 1.22, -1.6),
    makeDoorWall(4.15, 1.25, 2.32, 0.14, creamWallMat, mahoganyMat, 1.22, 3.0),
    makeWindowSideWall(7.35, 2.32, -2.08, 1.22, 2.08, whiteMat, clearGlassMat, mahoganyMat),
    makeWindowSideWall(7.35, 2.32, 2.08, 1.22, 2.08, whiteMat, clearGlassMat, mahoganyMat),
    makeContourRail(y2SternPort, 1.21, 0.9, chromeMat),
    makeContourRail(y2SternStbd, 1.21, 0.9, chromeMat),
    makeContourRail([[-2.0, -6.15], [-0.55, -6.15]], 1.21, 0.9, chromeMat),
    makeContourRail([[0.55, -6.15], [2.0, -6.15]], 1.21, 0.9, chromeMat),
    makeContourRail(y2BowPulpit, 1.21, 0.72, chromeMat),
    makeContourRail([[-1.92, -2.08], [-1.92, 3.12]], 3.68, 0.88, chromeMat),
    makeContourRail([[1.92, -2.08], [1.92, 3.12]], 3.68, 0.88, chromeMat),
    makeContourRail([[-1.92, -2.08], [1.12, -2.08]], 3.68, 0.88, chromeMat),
    y2SofaA, y2SofaBack, y2Table, y2Helm1, y2Bed, y2Stairs,
    y2D2Floor, y2D2Wind, y2Helm2, y2Arch, y2Radar, y2NavL, y2NavR,
    makeBoatLabel('2-ЭТ. ЯХТА «МОРСКОЙ ЛЕВ»', 6.55, 4.6),
  );
  group.add(yacht2Group);

  // ── 4. COLOSSAL WALKABLE 3-DECK MEGA-YACHT («Император Океана», ~20.4 m long, 6.8 m wide!) ──
  const yacht3Group = new THREE.Group();
  yacht3Group.visible = false;
  const y3Hull = new THREE.Mesh(makeCurvedHullGeo(3.48, -9.5, 11.1, 1.44, 0.2), whiteMat);
  y3Hull.position.y = 0.0;
  y3Hull.castShadow = !isSoftwareGl;
  const y3Gold = new THREE.Mesh(makeCurvedHullGeo(3.54, -9.35, 10.8, 0.28, 0.05), goldStripeMat);
  y3Gold.position.y = 0.86;
  const y3Teak = new THREE.Mesh(makeCurvedHullGeo(3.26, -9.15, 10.35, 0.09, 0.02), deckTeakMat);
  y3Teak.position.y = 1.44;
  const y3Beach = new THREE.Mesh(makeCurvedHullGeo(2.94, -10.8, -8.9, 0.16, 0.03), deckTeakMat);
  y3Beach.position.y = 0.14;
  const y3Ladder = makeSwimLadder(0.62, 1.24, goldStripeMat);
  y3Ladder.position.set(1.9, -0.05, -10.68);
  const y3Anchor = makeBowAnchor(goldStripeMat);
  y3Anchor.position.set(0, 1.46, 10.85);
  y3Anchor.rotation.x = -0.5;
  const y3BuoyL = makeLifebuoy(whiteMat, redNavMat);
  y3BuoyL.position.set(-2.78, 2.4, -0.8);
  y3BuoyL.rotation.y = Math.PI / 2;
  const y3BuoyR = y3BuoyL.clone(); y3BuoyR.position.x = 2.78;
  // Golden bow helipad ring
  const y3Heli = new THREE.Mesh(new THREE.RingGeometry(1.1, 1.38, 22), goldStripeMat);
  y3Heli.rotation.x = -Math.PI / 2;
  y3Heli.position.set(0, 1.56, 8.2);

  // Deck 1: Hollow Grand Salon (z:-2.8..+3.6) + Royal Master Bedroom (z:+3.6..+7.4)
  const y3D1FloorGeo = new THREE.BoxGeometry(5.4, 0.08, 10.2);
  applyUniformBoxUVs(y3D1FloorGeo, 1.7);
  const y3D1Floor = new THREE.Mesh(y3D1FloorGeo, floorOakMat);
  y3D1Floor.position.set(0, 1.54, 2.3);
  const y3D1Ceil = new THREE.Mesh(new THREE.BoxGeometry(5.8, 0.2, 10.6), whiteMat);
  y3D1Ceil.position.set(0, 4.05, 2.1);
  const y3BowWallGeo = new THREE.BoxGeometry(4.2, 2.52, 0.18);
  applyUniformBoxUVs(y3BowWallGeo, 2.0);
  const y3BowWall = new THREE.Mesh(y3BowWallGeo, whiteMat);
  y3BowWall.position.set(0, 2.8, 7.38);
  const y3BowGlass = new THREE.Mesh(new THREE.BoxGeometry(3.5, 1.05, 0.06), clearGlassMat);
  y3BowGlass.position.set(0, 2.96, 7.4);
  for (const lz of [-0.9, 1.4, 5.2]) {
    const led = new THREE.Mesh(new THREE.BoxGeometry(2.6, 0.05, 0.26), lampGlowMat);
    led.position.set(0, 3.92, lz);
    yacht3Group.add(led);
  }
  // Salon curved U-sofa + Marble Bar
  const y3SofaL = new THREE.Mesh(new THREE.BoxGeometry(0.9, 0.48, 3.4), sofaCreamMat);
  y3SofaL.position.set(-2.05, 1.8, 0.35);
  const y3SofaR = y3SofaL.clone(); y3SofaR.position.x = 2.05;
  const y3Bar = new THREE.Mesh(new THREE.BoxGeometry(2.1, 0.96, 0.65), marbleMat);
  y3Bar.position.set(0, 2.02, 2.65);
  const y3BarTop = new THREE.Mesh(new THREE.BoxGeometry(2.24, 0.08, 0.78), goldStripeMat);
  y3BarTop.position.set(0, 2.54, 2.65);
  // Royal Master Bedroom (100% safe from Sea Devil!)
  const y3Bed = makeYachtBed(2.05, 2.2, mahoganyMat, mattressMat, blanketGoldMat, sofaCreamMat, lampGlowMat, goldStripeMat);
  y3Bed.position.set(0, 1.58, 5.85);
  // Fishing rod holders on beach club stern rail
  for (const rx of [-2.1, -1.25, 1.25, 2.1]) {
    const holder = new THREE.Mesh(new THREE.CylinderGeometry(0.065, 0.052, 0.42, 6), goldStripeMat);
    holder.position.set(rx, 2.32, -9.02);
    holder.rotation.x = -0.35;
    yacht3Group.add(holder);
  }

  // Deck 2: Captain's Bridge Deck (y = 4.16) — Hollow Wheelhouse + Panoramic Aft Terrace
  const y3D2FloorGeo = new THREE.BoxGeometry(5.1, 0.16, 7.8);
  applyUniformBoxUVs(y3D2FloorGeo, 1.7);
  const y3D2Floor = new THREE.Mesh(y3D2FloorGeo, deckTeakMat);
  y3D2Floor.position.set(0, 4.12, 0.5);
  const y3D2Ceil = new THREE.Mesh(new THREE.BoxGeometry(4.65, 0.18, 5.4), whiteMat);
  y3D2Ceil.position.set(0, 6.56, 1.05);
  const y3D2FrontLower = new THREE.Mesh(new THREE.BoxGeometry(4.4, 0.98, 0.16), whiteMat);
  y3D2FrontLower.position.set(0, 4.66, 3.68);
  const y3D2FrontGlass = new THREE.Mesh(new THREE.BoxGeometry(4.2, 1.25, 0.06), clearGlassMat);
  y3D2FrontGlass.position.set(0, 5.76, 3.68);
  const y3Helm = makeHelmConsole(navyStripeMat, mahoganyMat, goldStripeMat, radarScreenMat, sofaCreamMat, wheels);
  y3Helm.position.set(0, 4.2, 2.25);

  // Deck 3: Sky Lounge (y = 6.68) — Jacuzzi, Sunbeds, Twin Funnels, Sat Domes & Gold Radar Mast!
  const y3D3FloorGeo = new THREE.BoxGeometry(4.4, 0.14, 5.2);
  applyUniformBoxUVs(y3D3FloorGeo, 1.7);
  const y3D3Floor = new THREE.Mesh(y3D3FloorGeo, deckTeakMat);
  y3D3Floor.position.set(0, 6.65, 0.85);
  const y3JacuzziRim = new THREE.Mesh(new THREE.CylinderGeometry(1.12, 1.18, 0.56, 16), whiteMat);
  y3JacuzziRim.position.set(0, 6.96, 1.95);
  const y3JacuzziWater = new THREE.Mesh(new THREE.CircleGeometry(0.96, 16), new THREE.MeshBasicMaterial({ color: 0x3ef2ff }));
  y3JacuzziWater.rotation.x = -Math.PI / 2;
  y3JacuzziWater.position.set(0, 7.25, 1.95);
  for (const lx of [-1.45, 1.45]) {
    const bed = new THREE.Mesh(new THREE.BoxGeometry(0.82, 0.3, 1.95), sofaCreamMat);
    bed.position.set(lx, 6.87, -0.45);
    yacht3Group.add(bed);
  }
  for (const fx of [-1.02, 1.02]) {
    const fun = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.42, 1.45, 8), navyStripeMat);
    fun.position.set(fx, 7.45, -1.65);
    fun.rotation.x = -0.22;
    yacht3Group.add(fun);
  }
  const y3Arch = new THREE.Mesh(new THREE.TorusGeometry(1.85, 0.18, 7, 18, Math.PI), whiteMat);
  y3Arch.position.set(0, 6.72, -0.45);
  const y3SatL = new THREE.Mesh(new THREE.SphereGeometry(0.42, 10, 8), whiteMat);
  y3SatL.position.set(-0.92, 8.72, -0.45);
  const y3SatR = y3SatL.clone(); y3SatR.position.x = 0.92;
  const y3Mast = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.14, 2.2, 7), chromeMat);
  y3Mast.position.set(0, 9.65, -0.45);
  const y3Radar = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.14, 0.34), goldStripeMat);
  y3Radar.position.set(0, 9.35, -0.45);
  radars.push(y3Radar);
  const y3Beacon = new THREE.Mesh(new THREE.SphereGeometry(0.18, 7, 7), lampGlowMat);
  y3Beacon.position.set(0, 10.8, -0.45);

  const y3NavL = new THREE.Mesh(new THREE.SphereGeometry(0.14, 6, 6), redNavMat);
  y3NavL.position.set(-2.52, 4.95, 2.45);
  const y3NavR = new THREE.Mesh(new THREE.SphereGeometry(0.14, 6, 6), greenNavMat);
  y3NavR.position.set(2.52, 4.95, 2.45);

  for (const px of [-1.55, 1.55]) {
    const p3 = makePropeller(bronzeMat, 0.56);
    p3.position.set(px, 0.04, -9.72);
    props.push(p3);
    yacht3Group.add(p3);
  }

  // Perfectly hull-fitted gold railings on ALL 3 decks + curved bow pulpit!
  const y3SternPort = sampleHullEdgePts(3.26, -9.15, 10.35, -9.05, -2.8, -1, 0.2, 6);
  const y3SternStbd = sampleHullEdgePts(3.26, -9.15, 10.35, -9.05, -2.8, 1, 0.2, 6);
  const y3BowPulpit: [number, number][] = [
    ...sampleHullEdgePts(3.26, -9.15, 10.35, 6.2, 10.05, -1, 0.2, 5),
    [0, 10.15],
    ...sampleHullEdgePts(3.26, -9.15, 10.35, 10.05, 6.2, 1, 0.2, 5),
  ];
  yacht3Group.add(
    y3Hull, y3Gold, y3Teak, y3Beach, y3Ladder, y3Anchor, y3BuoyL, y3BuoyR, y3Heli,
    y3D1Floor, y3D1Ceil, y3BowWall, y3BowGlass,
    makeDoorWall(5.4, 2.1, 2.52, 0.18, whiteMat, goldStripeMat, 1.54, -2.8),
    makeDoorWall(5.4, 1.5, 2.52, 0.16, creamWallMat, goldStripeMat, 1.54, 3.6),
    makeWindowSideWall(10.2, 2.52, -2.7, 1.54, 2.3, whiteMat, clearGlassMat, goldStripeMat),
    makeWindowSideWall(10.2, 2.52, 2.7, 1.54, 2.3, whiteMat, clearGlassMat, goldStripeMat),
    makeContourRail(y3SternPort, 1.53, 0.94, goldStripeMat),
    makeContourRail(y3SternStbd, 1.53, 0.94, goldStripeMat),
    makeContourRail([[-2.62, -9.05], [-0.72, -9.05]], 1.53, 0.94, goldStripeMat),
    makeContourRail([[0.72, -9.05], [2.62, -9.05]], 1.53, 0.94, goldStripeMat),
    makeContourRail(y3BowPulpit, 1.53, 0.78, goldStripeMat),
    makeStairFlight(9, 0.85, 1.56, 4.18, -6.2, -3.2, 2.15, deckTeakMat, goldStripeMat),
    y3SofaL, y3SofaR, y3Bar, y3BarTop, y3Bed,
    y3D2Floor, y3D2Ceil, y3D2FrontLower, y3D2FrontGlass, y3Helm,
    makeDoorWall(4.4, 1.65, 2.36, 0.16, whiteMat, goldStripeMat, 4.16, -0.9),
    makeWindowSideWall(4.6, 2.36, -2.2, 4.16, 1.4, whiteMat, clearGlassMat, goldStripeMat),
    makeWindowSideWall(4.6, 2.36, 2.2, 4.16, 1.4, whiteMat, clearGlassMat, goldStripeMat),
    makeContourRail([[-2.46, -3.32], [-2.46, 4.32], [2.46, 4.32], [2.46, -3.32]], 4.19, 0.9, goldStripeMat, false),
    makeContourRail([[-2.46, -3.32], [1.62, -3.32]], 4.19, 0.9, goldStripeMat),
    makeStairFlight(8, 0.78, 4.2, 6.7, -3.1, -0.6, -1.85, deckTeakMat, goldStripeMat),
    y3D3Floor, y3JacuzziRim, y3JacuzziWater,
    makeContourRail([[-2.12, -1.68], [-2.12, 3.36], [2.12, 3.36], [2.12, -1.68]], 6.72, 0.88, goldStripeMat, false),
    makeContourRail([[-1.35, -1.68], [2.12, -1.68]], 6.72, 0.88, goldStripeMat),
    y3Arch, y3SatL, y3SatR, y3Mast, y3Radar, y3Beacon, y3NavL, y3NavR,
    makeBoatLabel('3-ЭТ. МЕГА-ЯХТА «ИМПЕРАТОР ОКЕАНА»', 11.75, 6.2),
  );
  group.add(yacht3Group);

  // Freeze every static sub-mesh inside the boat rig (big CPU win while sailing 3-deck yacht!)
  const dynamicBoatObjs = new Set<THREE.Object3D>([
    group, stdGroup, cabinMesh, yacht2Group, yacht3Group, motorGroup, oarLeft, oarRight, ...props, ...radars, ...wheels,
  ]);
  const freezeBoatStatic = (obj: THREE.Object3D) => {
    if (!dynamicBoatObjs.has(obj)) {
      obj.updateMatrix();
      obj.matrixAutoUpdate = false;
    }
    for (const child of obj.children) freezeBoatStatic(child);
  };
  group.updateMatrixWorld(true);
  freezeBoatStatic(group);

  return {
    group,
    hullMat,
    trimMat,
    motorGroup,
    cabinMesh,
    oarLeft,
    oarRight,
    props,
    radars,
    wheels,
    applySpec: (spec: BoatSpec) => {
      hullMat.color.set(spec.hullColor);
      trimMat.color.set(spec.trimColor);
      const isCruiser = spec.engineKind === 'cruiser';
      const isY2 = spec.engineKind === 'yacht_2deck';
      const isY3 = spec.engineKind === 'yacht_3deck';
      stdGroup.visible = !isCruiser && !isY2 && !isY3;
      cabinMesh.visible = isCruiser;
      yacht2Group.visible = isY2;
      yacht3Group.visible = isY3;
      motorGroup.visible = spec.engineKind === 'motor';
      oarLeft.visible = spec.engineKind === 'oars' || spec.engineKind === 'paddle';
      oarRight.visible = spec.engineKind === 'oars' || spec.engineKind === 'paddle';
      if (isY2) {
        navyStripeMat.color.set(spec.trimColor);
      } else if (isY3) {
        goldStripeMat.color.set(spec.trimColor);
      }
    },
  };
}

export interface WolfAnimRefs {
  bodyGroup: THREE.Group;
  headGroup: THREE.Group;
  jawGroup: THREE.Group;
  tailGroup: THREE.Group;
  legFL: THREE.Group;
  legFR: THREE.Group;
  legBL: THREE.Group;
  legBR: THREE.Group;
  phase: number;
}

export interface SeaDevilAnimRefs {
  jawGroup: THREE.Group;
  lureGroup: THREE.Group;
  lureBulb: THREE.Mesh;
  glowHalo: THREE.Mesh;
  finL: THREE.Group;
  finR: THREE.Group;
  tailGroup: THREE.Group;
}

// Shared wolf materials & lightweight curved geometries (zero draw-call bloat, fast on Mali-G52)
let _wolfShared: {
  furDark: THREE.MeshStandardMaterial;
  furMid: THREE.MeshStandardMaterial;
  furLight: THREE.MeshStandardMaterial;
  innerEar: THREE.MeshStandardMaterial;
  noseMat: THREE.MeshStandardMaterial;
  eyeMat: THREE.MeshBasicMaterial;
  toothMat: THREE.MeshBasicMaterial;
} | null = null;

function getWolfMaterials() {
  if (!_wolfShared) {
    _wolfShared = {
      furDark: new THREE.MeshStandardMaterial({ color: 0x262428, roughness: 0.92, metalness: 0.02 }),
      furMid: new THREE.MeshStandardMaterial({ color: 0x4b484d, roughness: 0.9, metalness: 0.02 }),
      furLight: new THREE.MeshStandardMaterial({ color: 0x9b948c, roughness: 0.88, metalness: 0.02 }),
      innerEar: new THREE.MeshStandardMaterial({ color: 0x3b2626, roughness: 0.94 }),
      noseMat: new THREE.MeshStandardMaterial({ color: 0x0f0f12, roughness: 0.24, metalness: 0.1 }),
      eyeMat: new THREE.MeshBasicMaterial({ color: 0xffa62b }),
      toothMat: new THREE.MeshBasicMaterial({ color: 0xf4f1e8 }),
    };
  }
  return _wolfShared;
}

export function buildBeastRig(): THREE.Group {
  const m = getWolfMaterials();
  const root = new THREE.Group();
  const bodyGroup = new THREE.Group();
  bodyGroup.position.y = 0.72;
  root.add(bodyGroup);

  // Muscular barrel chest (front torso)
  const chest = new THREE.Mesh(new THREE.SphereGeometry(0.32, 10, 8), m.furMid);
  chest.scale.set(0.95, 1.0, 1.38);
  chest.position.set(0, 0.06, 0.3);
  bodyGroup.add(chest);

  // Pale underchest fur
  const underChest = new THREE.Mesh(new THREE.SphereGeometry(0.24, 8, 6), m.furLight);
  underChest.scale.set(0.86, 0.76, 1.25);
  underChest.position.set(0, -0.09, 0.3);
  bodyGroup.add(underChest);

  // Lean midsection/ribcage
  const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.22, 0.56, 4, 8), m.furMid);
  torso.rotation.x = Math.PI / 2;
  torso.scale.set(0.96, 1.0, 0.92);
  torso.position.set(0, 0.03, -0.05);
  bodyGroup.add(torso);

  // Dark dorsal spine saddle fur
  const backRidge = new THREE.Mesh(new THREE.CapsuleGeometry(0.14, 0.82, 4, 6), m.furDark);
  backRidge.rotation.x = Math.PI / 2;
  backRidge.scale.set(1.1, 1.0, 0.55);
  backRidge.position.set(0, 0.22, 0.02);
  bodyGroup.add(backRidge);

  // Haunches / pelvis
  const hips = new THREE.Mesh(new THREE.SphereGeometry(0.25, 8, 7), m.furMid);
  hips.scale.set(0.92, 0.96, 1.24);
  hips.position.set(0, 0.04, -0.44);
  bodyGroup.add(hips);

  // Thick wolf shoulder ruff / mane
  const ruff = new THREE.Mesh(new THREE.ConeGeometry(0.32, 0.42, 8), m.furLight);
  ruff.rotation.x = Math.PI * 0.62;
  ruff.position.set(0, 0.14, 0.52);
  ruff.scale.set(1.06, 0.95, 0.92);
  bodyGroup.add(ruff);

  // Neck & articulated Head Group
  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.17, 0.24, 0.38, 8), m.furMid);
  neck.rotation.x = Math.PI * 0.3;
  neck.position.set(0, 0.2, 0.64);
  bodyGroup.add(neck);

  const headGroup = new THREE.Group();
  headGroup.position.set(0, 0.31, 0.8);
  bodyGroup.add(headGroup);

  // Sculpted skull + cheek ruffs
  const skull = new THREE.Mesh(new THREE.SphereGeometry(0.22, 9, 8), m.furMid);
  skull.scale.set(0.96, 0.86, 1.12);
  headGroup.add(skull);

  const crown = new THREE.Mesh(new THREE.SphereGeometry(0.18, 8, 6), m.furDark);
  crown.scale.set(0.92, 0.52, 1.0);
  crown.position.set(0, 0.09, -0.02);
  headGroup.add(crown);

  for (const side of [-1, 1]) {
    const cheek = new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.24, 6), m.furLight);
    cheek.rotation.z = side * Math.PI * 0.44;
    cheek.rotation.y = -side * 0.35;
    cheek.position.set(side * 0.2, -0.02, -0.04);
    headGroup.add(cheek);
  }

  // Tapered upper snout + pale muzzle sides + dark nose bridge
  const snout = new THREE.Mesh(new THREE.CylinderGeometry(0.068, 0.125, 0.34, 8), m.furLight);
  snout.rotation.x = Math.PI / 2 + 0.08;
  snout.scale.set(1.0, 1.0, 0.8);
  snout.position.set(0, -0.02, 0.24);
  headGroup.add(snout);

  const snoutBridge = new THREE.Mesh(new THREE.BoxGeometry(0.09, 0.06, 0.3), m.furDark);
  snoutBridge.position.set(0, 0.048, 0.24);
  snoutBridge.rotation.x = 0.14;
  headGroup.add(snoutBridge);

  const nose = new THREE.Mesh(new THREE.SphereGeometry(0.056, 7, 6), m.noseMat);
  nose.scale.set(1.12, 0.82, 0.9);
  nose.position.set(0, -0.025, 0.41);
  headGroup.add(nose);

  // Upper fangs
  for (const side of [-1, 1]) {
    const fang = new THREE.Mesh(new THREE.ConeGeometry(0.016, 0.068, 5), m.toothMat);
    fang.rotation.x = Math.PI;
    fang.position.set(side * 0.046, -0.075, 0.34);
    headGroup.add(fang);
  }

  // Articulated Lower Jaw
  const jawGroup = new THREE.Group();
  jawGroup.position.set(0, -0.08, 0.09);
  headGroup.add(jawGroup);
  const lowerJaw = new THREE.Mesh(new THREE.CylinderGeometry(0.046, 0.086, 0.28, 7), m.furLight);
  lowerJaw.rotation.x = Math.PI / 2;
  lowerJaw.scale.set(0.95, 1.0, 0.62);
  lowerJaw.position.set(0, -0.02, 0.13);
  jawGroup.add(lowerJaw);
  for (const side of [-1, 1]) {
    const lFang = new THREE.Mesh(new THREE.ConeGeometry(0.012, 0.05, 5), m.toothMat);
    lFang.position.set(side * 0.036, 0.02, 0.23);
    jawGroup.add(lFang);
  }

  // Alert pointed ears with dark recessed inner shell
  for (const side of [-1, 1]) {
    const earG = new THREE.Group();
    earG.position.set(side * 0.13, 0.17, -0.02);
    earG.rotation.z = -side * 0.16;
    earG.rotation.x = 0.16;
    earG.rotation.y = side * 0.22;
    const outer = new THREE.Mesh(new THREE.ConeGeometry(0.072, 0.22, 6), m.furDark);
    outer.position.y = 0.09;
    const inner = new THREE.Mesh(new THREE.ConeGeometry(0.044, 0.16, 5), m.innerEar);
    inner.position.set(0, 0.08, 0.028);
    earG.add(outer, inner);
    headGroup.add(earG);
  }

  // Fierce amber eyes tucked under dark brow ridges
  for (const side of [-1, 1]) {
    const brow = new THREE.Mesh(new THREE.BoxGeometry(0.085, 0.03, 0.07), m.furDark);
    brow.position.set(side * 0.095, 0.082, 0.16);
    brow.rotation.z = -side * 0.22;
    headGroup.add(brow);
    const eye = new THREE.Mesh(new THREE.SphereGeometry(0.03, 6, 6), m.eyeMat);
    eye.position.set(side * 0.092, 0.055, 0.175);
    headGroup.add(eye);
  }

  // Helper to build anatomically proportioned wolf leg
  const makeLeg = (x: number, y: number, z: number, isBack: boolean): THREE.Group => {
    const hip = new THREE.Group();
    hip.position.set(x, y, z);
    // Muscular upper thigh / shoulder
    const upper = new THREE.Mesh(
      new THREE.CapsuleGeometry(isBack ? 0.095 : 0.082, 0.26, 4, 7),
      m.furMid,
    );
    upper.position.set(0, -0.18, isBack ? -0.02 : 0.01);
    upper.rotation.x = isBack ? 0.24 : -0.1;
    hip.add(upper);

    // Slender lower leg
    const lower = new THREE.Mesh(new THREE.CylinderGeometry(0.048, 0.056, 0.36, 6), m.furLight);
    lower.position.set(0, -0.45, isBack ? -0.08 : 0.02);
    lower.rotation.x = isBack ? -0.18 : 0.08;
    hip.add(lower);

    // Dark furred paw flush near ground
    const paw = new THREE.Mesh(new THREE.SphereGeometry(0.068, 7, 6), m.furDark);
    paw.scale.set(0.95, 0.55, 1.38);
    paw.position.set(0, -0.64, isBack ? -0.04 : 0.06);
    hip.add(paw);
    return hip;
  };

  const legFL = makeLeg(-0.21, -0.02, 0.34, false);
  const legFR = makeLeg(0.21, -0.02, 0.34, false);
  const legBL = makeLeg(-0.19, 0.0, -0.44, true);
  const legBR = makeLeg(0.19, 0.0, -0.44, true);
  bodyGroup.add(legFL, legFR, legBL, legBR);

  // Articulated bushy timber wolf tail
  const tailGroup = new THREE.Group();
  tailGroup.position.set(0, 0.1, -0.68);
  tailGroup.rotation.x = -0.48;
  bodyGroup.add(tailGroup);

  const tailMid = new THREE.Mesh(new THREE.CapsuleGeometry(0.082, 0.42, 4, 7), m.furMid);
  tailMid.rotation.x = Math.PI / 2;
  tailMid.position.set(0, -0.04, -0.25);
  const tailTip = new THREE.Mesh(new THREE.ConeGeometry(0.085, 0.28, 7), m.furDark);
  tailTip.rotation.x = -Math.PI / 2;
  tailTip.position.set(0, -0.04, -0.56);
  tailGroup.add(tailMid, tailTip);

  // Slight ominous scale presence
  root.scale.setScalar(1.16);
  root.userData.wolfRefs = {
    bodyGroup,
    headGroup,
    jawGroup,
    tailGroup,
    legFL,
    legFR,
    legBL,
    legBR,
    phase: Math.random() * Math.PI * 2,
  } satisfies WolfAnimRefs;
  return root;
}

export interface DogAnimRefs {
  bodyGroup: THREE.Group;
  headGroup: THREE.Group;
  jawGroup: THREE.Group;
  tailGroup: THREE.Group;
  legFL: THREE.Group;
  legFR: THREE.Group;
  legBL: THREE.Group;
  legBR: THREE.Group;
  earL: THREE.Group;
  earR: THREE.Group;
  barkRing: THREE.Mesh;
  phase: number;
}

export function buildDogRig(): THREE.Group {
  const coatMat = new THREE.MeshStandardMaterial({ color: 0xc98b49, roughness: 0.88, metalness: 0.02, envMapIntensity: 0 });
  const creamMat = new THREE.MeshStandardMaterial({ color: 0xf2e3c8, roughness: 0.88, metalness: 0.02, envMapIntensity: 0 });
  const darkFur = new THREE.MeshStandardMaterial({ color: 0x6b4423, roughness: 0.9, envMapIntensity: 0 });
  const collarMat = new THREE.MeshStandardMaterial({ color: 0xb82e2e, roughness: 0.55, envMapIntensity: 0 });
  const tagMat = new THREE.MeshStandardMaterial({ color: 0xf2c852, roughness: 0.25, metalness: 0.85, envMapIntensity: 0 });
  const noseMat = new THREE.MeshStandardMaterial({ color: 0x161414, roughness: 0.24, metalness: 0.12, envMapIntensity: 0 });
  const eyeMat = new THREE.MeshBasicMaterial({ color: 0x1a1410 });
  const tongueMat = new THREE.MeshBasicMaterial({ color: 0xe36f7b });

  const root = new THREE.Group();
  const bodyGroup = new THREE.Group();
  bodyGroup.position.y = 0.6;
  root.add(bodyGroup);

  const chest = new THREE.Mesh(new THREE.SphereGeometry(0.28, 10, 8), coatMat);
  chest.scale.set(0.96, 0.98, 1.3);
  chest.position.set(0, 0.04, 0.25);
  bodyGroup.add(chest);

  const chestFluff = new THREE.Mesh(new THREE.SphereGeometry(0.185, 8, 6), creamMat);
  chestFluff.scale.set(0.84, 0.86, 0.76);
  chestFluff.position.set(0, -0.02, 0.44);
  bodyGroup.add(chestFluff);

  const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.21, 0.48, 4, 8), coatMat);
  torso.rotation.x = Math.PI / 2;
  torso.position.set(0, 0.02, -0.06);
  bodyGroup.add(torso);

  const hips = new THREE.Mesh(new THREE.SphereGeometry(0.22, 8, 7), coatMat);
  hips.scale.set(0.94, 0.95, 1.15);
  hips.position.set(0, 0.03, -0.38);
  bodyGroup.add(hips);

  // Red leather collar snugly hugging neck + dangling brass ID tag (zero cheek clipping!)
  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.145, 0.2, 0.3, 8), coatMat);
  neck.rotation.x = Math.PI * 0.22;
  neck.position.set(0, 0.19, 0.46);
  bodyGroup.add(neck);

  const collar = new THREE.Mesh(new THREE.TorusGeometry(0.165, 0.028, 7, 16), collarMat);
  collar.rotation.x = Math.PI * 0.5 + 0.69;
  collar.position.set(0, 0.15, 0.46);
  bodyGroup.add(collar);
  const tag = new THREE.Mesh(new THREE.CylinderGeometry(0.038, 0.038, 0.014, 10), tagMat);
  tag.rotation.x = Math.PI / 2;
  tag.position.set(0, 0.01, 0.56);
  bodyGroup.add(tag);

  const headGroup = new THREE.Group();
  headGroup.position.set(0, 0.3, 0.62);
  bodyGroup.add(headGroup);

  const skull = new THREE.Mesh(new THREE.SphereGeometry(0.21, 10, 8), coatMat);
  skull.scale.set(0.98, 0.9, 1.08);
  headGroup.add(skull);

  const muzzle = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.12, 0.25, 8), creamMat);
  muzzle.rotation.x = Math.PI / 2 + 0.06;
  muzzle.position.set(0, -0.04, 0.2);
  headGroup.add(muzzle);

  const nose = new THREE.Mesh(new THREE.SphereGeometry(0.052, 7, 6), noseMat);
  nose.scale.set(1.15, 0.85, 0.9);
  nose.position.set(0, -0.03, 0.32);
  headGroup.add(nose);

  const jawGroup = new THREE.Group();
  jawGroup.position.set(0, -0.1, 0.1);
  headGroup.add(jawGroup);
  const lower = new THREE.Mesh(new THREE.CylinderGeometry(0.046, 0.078, 0.2, 7), creamMat);
  lower.rotation.x = Math.PI / 2;
  lower.position.set(0, -0.02, 0.1);
  const tongue = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.015, 0.12), tongueMat);
  tongue.position.set(0, 0.01, 0.16);
  jawGroup.add(lower, tongue);

  // Cute floppy ears
  const ears: THREE.Group[] = [];
  for (const side of [-1, 1]) {
    const earG = new THREE.Group();
    earG.position.set(side * 0.17, 0.1, -0.02);
    earG.rotation.z = side * 0.42;
    const flap = new THREE.Mesh(new THREE.CapsuleGeometry(0.052, 0.16, 4, 6), darkFur);
    flap.scale.set(0.75, 1.0, 1.15);
    flap.position.set(0, -0.09, 0);
    earG.add(flap);
    headGroup.add(earG);
    ears.push(earG);

    const eye = new THREE.Mesh(new THREE.SphereGeometry(0.034, 7, 6), eyeMat);
    eye.position.set(side * 0.095, 0.048, 0.165);
    const glint = new THREE.Mesh(new THREE.SphereGeometry(0.011, 5, 5), new THREE.MeshBasicMaterial({ color: 0xffffff }));
    glint.position.set(side * 0.088, 0.058, 0.19);
    headGroup.add(eye, glint);
  }

  const makeDogLeg = (x: number, y: number, z: number): THREE.Group => {
    const hip = new THREE.Group();
    hip.position.set(x, y, z);
    const upper = new THREE.Mesh(new THREE.CapsuleGeometry(0.072, 0.22, 4, 6), coatMat);
    upper.position.y = -0.14;
    const lower = new THREE.Mesh(new THREE.CylinderGeometry(0.046, 0.054, 0.28, 6), creamMat);
    lower.position.y = -0.38;
    const paw = new THREE.Mesh(new THREE.SphereGeometry(0.062, 7, 5), creamMat);
    paw.scale.set(0.95, 0.55, 1.32);
    paw.position.set(0, -0.52, 0.04);
    hip.add(upper, lower, paw);
    return hip;
  };
  const legFL = makeDogLeg(-0.18, -0.02, 0.28);
  const legFR = makeDogLeg(0.18, -0.02, 0.28);
  const legBL = makeDogLeg(-0.17, -0.01, -0.36);
  const legBR = makeDogLeg(0.17, -0.01, -0.36);
  bodyGroup.add(legFL, legFR, legBL, legBR);

  // Cheerful curved tail
  const tailGroup = new THREE.Group();
  tailGroup.position.set(0, 0.11, -0.56);
  tailGroup.rotation.x = 0.55;
  bodyGroup.add(tailGroup);
  const tailSeg = new THREE.Mesh(new THREE.CapsuleGeometry(0.052, 0.32, 4, 7), coatMat);
  tailSeg.rotation.x = Math.PI * 0.38;
  tailSeg.position.set(0, 0.12, -0.14);
  const tailTip = new THREE.Mesh(new THREE.SphereGeometry(0.058, 7, 6), creamMat);
  tailTip.position.set(0, 0.19, -0.29);
  tailGroup.add(tailSeg, tailTip);

  // Visual bark pulse ring (visible briefly when barking at wolves!)
  const barkRing = new THREE.Mesh(
    new THREE.RingGeometry(0.55, 0.72, 18),
    new THREE.MeshBasicMaterial({ color: 0xffd86b, transparent: true, opacity: 0.75, side: THREE.DoubleSide }),
  );
  barkRing.rotation.x = -Math.PI / 2;
  barkRing.position.y = 0.08;
  barkRing.visible = false;
  root.add(barkRing);

  root.scale.setScalar(1.02);
  root.userData.dogRefs = {
    bodyGroup,
    headGroup,
    jawGroup,
    tailGroup,
    legFL,
    legFR,
    legBL,
    legBR,
    earL: ears[0],
    earR: ears[1],
    barkRing,
    phase: 0,
  } satisfies DogAnimRefs;
  return root;
}

export function buildSeaDevilRig(): THREE.Group {
  const g = new THREE.Group();
  const skinMat = new THREE.MeshStandardMaterial({
    color: 0x0d1926,
    roughness: 0.24,
    metalness: 0.22,
  });
  const bellyMat = new THREE.MeshStandardMaterial({
    color: 0x1b3344,
    roughness: 0.34,
    metalness: 0.12,
  });
  const finMat = new THREE.MeshStandardMaterial({
    color: 0x122638,
    roughness: 0.38,
    transparent: true,
    opacity: 0.88,
    side: THREE.DoubleSide,
  });
  const mouthInsideMat = new THREE.MeshBasicMaterial({ color: 0x26060d });
  const eyeMat = new THREE.MeshBasicMaterial({ color: 0xbffcff });
  const lureMat = new THREE.MeshBasicMaterial({ color: 0x5df7ff });
  const haloMat = new THREE.MeshBasicMaterial({
    color: 0x3ae6ff,
    transparent: true,
    opacity: 0.34,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const toothMat = new THREE.MeshBasicMaterial({ color: 0xeefbff });

  // Massive grotesque bulbous head/body
  const body = new THREE.Mesh(new THREE.SphereGeometry(1.12, 14, 10), skinMat);
  body.scale.set(1.06, 0.94, 1.24);
  body.position.set(0, 0.05, 0);
  g.add(body);

  // Darker dorsal crest bumps & spines
  for (let i = 0; i < 4; i++) {
    const spine = new THREE.Mesh(new THREE.ConeGeometry(0.11 - i * 0.014, 0.42 - i * 0.06, 5), skinMat);
    spine.position.set(0, 0.92 - i * 0.18, 0.2 - i * 0.48);
    spine.rotation.x = -0.58 - i * 0.15;
    g.add(spine);
  }

  // Tapered muscular tail body & sweeping caudal fin
  const tailGroup = new THREE.Group();
  tailGroup.position.set(0, -0.02, -1.12);
  g.add(tailGroup);

  const tailBody = new THREE.Mesh(new THREE.ConeGeometry(0.68, 1.75, 9), skinMat);
  tailBody.rotation.x = -Math.PI / 2;
  tailBody.scale.set(0.76, 1.0, 0.95);
  tailBody.position.set(0, 0, -0.78);
  tailGroup.add(tailBody);

  const tailFinShape = new THREE.Shape();
  tailFinShape.moveTo(0, 0);
  tailFinShape.quadraticCurveTo(0.25, 0.85, 0.85, 1.05);
  tailFinShape.quadraticCurveTo(0.45, 0.1, 0.92, -0.82);
  tailFinShape.quadraticCurveTo(0.2, -0.68, 0, 0);
  const tailFinGeo = new THREE.ExtrudeGeometry(tailFinShape, { depth: 0.05, bevelEnabled: false });
  tailFinGeo.rotateY(Math.PI / 2);
  const tailFin = new THREE.Mesh(tailFinGeo, finMat);
  tailFin.position.set(-0.025, 0, -1.45);
  tailGroup.add(tailFin);

  // Dark gaping mouth cavity backdrop
  const mouthCavity = new THREE.Mesh(new THREE.SphereGeometry(0.84, 10, 8), mouthInsideMat);
  mouthCavity.scale.set(1.06, 0.72, 0.65);
  mouthCavity.position.set(0, -0.05, 0.82);
  g.add(mouthCavity);

  // Upper jaw arch & curved needle-sharp translucent fangs
  const upperLip = new THREE.Mesh(new THREE.TorusGeometry(0.82, 0.15, 7, 14, Math.PI), skinMat);
  upperLip.rotation.z = 0;
  upperLip.rotation.x = Math.PI * 0.14;
  upperLip.position.set(0, 0.05, 0.88);
  g.add(upperLip);

  for (let i = 0; i < 11; i++) {
    const a = (i / 10) * Math.PI;
    const len = i === 1 || i === 9 || i === 4 || i === 6 ? 0.56 : 0.36;
    const tooth = new THREE.Mesh(new THREE.ConeGeometry(0.055, len, 5), toothMat);
    tooth.position.set(Math.cos(a) * 0.78, Math.sin(a) * 0.66 + 0.08, 1.04 - Math.abs(Math.cos(a)) * 0.14);
    tooth.rotation.x = Math.PI * 0.86;
    tooth.rotation.z = (a - Math.PI / 2) * 0.55;
    g.add(tooth);
  }

  // Heavy bulging brow ridges & eerie milky-cyan abyssal eyes
  for (const side of [-1, 1]) {
    const brow = new THREE.Mesh(new THREE.SphereGeometry(0.24, 7, 6), skinMat);
    brow.scale.set(1.15, 0.65, 1.2);
    brow.position.set(side * 0.68, 0.56, 0.78);
    g.add(brow);

    const eye = new THREE.Mesh(new THREE.SphereGeometry(0.11, 8, 8), eyeMat);
    eye.position.set(side * 0.7, 0.44, 0.96);
    g.add(eye);
  }

  // Hinged massive Lower Jaw (animates wide open -> slams shut!)
  const jawGroup = new THREE.Group();
  jawGroup.position.set(0, -0.35, 0.42);
  g.add(jawGroup);

  const lowerJaw = new THREE.Mesh(new THREE.TorusGeometry(0.84, 0.19, 7, 14, Math.PI), bellyMat);
  lowerJaw.rotation.z = Math.PI;
  lowerJaw.rotation.x = -Math.PI * 0.45;
  lowerJaw.position.set(0, -0.06, 0.42);
  jawGroup.add(lowerJaw);

  const chin = new THREE.Mesh(new THREE.SphereGeometry(0.68, 10, 7), bellyMat);
  chin.scale.set(1.14, 0.36, 0.96);
  chin.position.set(0, -0.22, 0.48);
  jawGroup.add(chin);

  // 13 huge upward-curving needle fangs on lower jaw
  for (let i = 0; i < 13; i++) {
    const a = (i / 12) * Math.PI;
    const isMain = i === 0 || i === 12 || i === 3 || i === 9 || i === 6;
    const len = isMain ? 0.68 : 0.42;
    const tooth = new THREE.Mesh(new THREE.ConeGeometry(0.058, len, 5), toothMat);
    tooth.position.set(
      Math.cos(a) * 0.8,
      0.06 + (isMain ? 0.08 : 0),
      0.92 + Math.sin(a) * 0.4 - Math.abs(Math.cos(a)) * 0.12,
    );
    tooth.rotation.x = -0.28;
    tooth.rotation.z = -(a - Math.PI / 2) * 0.32;
    jawGroup.add(tooth);
  }

  // Curved bioluminescent fishing stalk (illicium) & pulsing esca lure
  const lureGroup = new THREE.Group();
  lureGroup.position.set(0, 0.88, 0.56);
  g.add(lureGroup);

  const stalkCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0.82, 0.25),
    new THREE.Vector3(0, 1.15, 0.95),
    new THREE.Vector3(0, 0.72, 1.56),
  ]);
  const stalk = new THREE.Mesh(new THREE.TubeGeometry(stalkCurve, 12, 0.045, 6, false), skinMat);
  lureGroup.add(stalk);

  const lureBulb = new THREE.Mesh(new THREE.SphereGeometry(0.2, 10, 8), lureMat);
  lureBulb.position.set(0, 0.64, 1.58);
  lureGroup.add(lureBulb);

  const glowHalo = new THREE.Mesh(new THREE.RingGeometry(0.22, 0.46, 14), haloMat);
  glowHalo.position.set(0, 0.64, 1.62);
  lureGroup.add(glowHalo);

  // Articulated flared pectoral fins
  const makeSideFin = (side: -1 | 1): THREE.Group => {
    const fg = new THREE.Group();
    fg.position.set(side * 1.04, -0.1, 0.05);
    const fin = new THREE.Mesh(new THREE.CircleGeometry(0.56, 8, 0, Math.PI * 1.1), finMat);
    fin.scale.set(1.3, 0.85, 1);
    fin.rotation.y = side * Math.PI * 0.45;
    fin.rotation.z = side > 0 ? -0.45 : Math.PI + 0.45;
    fg.add(fin);
    return fg;
  };
  const finL = makeSideFin(-1);
  const finR = makeSideFin(1);
  g.add(finL, finR);

  g.userData.seaDevilRefs = {
    jawGroup,
    lureGroup,
    lureBulb,
    glowHalo,
    finL,
    finR,
    tailGroup,
  } satisfies SeaDevilAnimRefs;
  return g;
}

export interface LureRig {
  group: THREE.Group;
  floatGroup: THREE.Group;
  floatTopMat: THREE.MeshStandardMaterial;
  wobblerGroup: THREE.Group;
  wobblerBodyMat: THREE.MeshStandardMaterial;
  spinnerGroup: THREE.Group;
  spinnerBlade: THREE.Mesh;
  spinnerBladeMat: THREE.MeshStandardMaterial;
  spoonGroup: THREE.Group;
  spoonMesh: THREE.Mesh;
  spoonMat: THREE.MeshStandardMaterial;
  updateKind: (kind: 'bait' | 'wobbler' | 'spinner' | 'spoon', colorHex: string) => void;
}

export function buildLureRig(): LureRig {
  const group = new THREE.Group();
  const metalMat = new THREE.MeshStandardMaterial({ color: 0xc8d2dc, roughness: 0.2, metalness: 0.92 });

  // 1. Float / Bobber (ONLY for float rods!)
  const floatGroup = new THREE.Group();
  const bobBot = new THREE.Mesh(
    new THREE.SphereGeometry(0.16, 10, 10),
    new THREE.MeshStandardMaterial({ color: 0xf4efe6, roughness: 0.28 }),
  );
  const floatTopMat = new THREE.MeshStandardMaterial({
    color: 0xe6453a,
    emissive: 0x3b0806,
    roughness: 0.24,
  });
  const bobTop = new THREE.Mesh(new THREE.ConeGeometry(0.13, 0.28, 10), floatTopMat);
  bobTop.position.y = 0.15;
  const bobAntenna = new THREE.Mesh(
    new THREE.CylinderGeometry(0.024, 0.024, 0.42, 6),
    new THREE.MeshBasicMaterial({ color: 0xffd24c }),
  );
  bobAntenna.position.y = 0.36;
  floatGroup.add(bobBot, bobTop, bobAntenna);

  // 2. Wobbler / Minnow Plug (angled diving lip + fish body + tail hook)
  const wobblerGroup = new THREE.Group();
  const wobblerBodyMat = new THREE.MeshStandardMaterial({
    color: 0x73b37a,
    emissive: 0x1a281d,
    roughness: 0.22,
    metalness: 0.45,
  });
  const wBody = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.22, 0.72), wobblerBodyMat);
  wBody.position.y = 0.04;
  const wBack = new THREE.Mesh(
    new THREE.BoxGeometry(0.14, 0.08, 0.62),
    new THREE.MeshStandardMaterial({ color: 0x22332a, roughness: 0.3 }),
  );
  wBack.position.set(0, 0.16, 0);
  const wLip = new THREE.Mesh(
    new THREE.BoxGeometry(0.18, 0.03, 0.28),
    new THREE.MeshStandardMaterial({ color: 0xd9f2ff, transparent: true, opacity: 0.72, roughness: 0.1 }),
  );
  wLip.position.set(0, -0.04, 0.42);
  wLip.rotation.x = 0.58;
  const wEyeL = new THREE.Mesh(new THREE.SphereGeometry(0.035, 6, 6), new THREE.MeshBasicMaterial({ color: 0xffe45c }));
  wEyeL.position.set(-0.09, 0.08, 0.24);
  const wEyeR = wEyeL.clone();
  wEyeR.position.x = 0.09;
  const wHook = new THREE.Mesh(new THREE.TorusGeometry(0.06, 0.015, 5, 8, Math.PI * 1.4), metalMat);
  wHook.position.set(0, -0.06, -0.4);
  wobblerGroup.add(wBody, wBack, wLip, wEyeL, wEyeR, wHook);
  wobblerGroup.visible = false;

  // 3. Spinner (wire shaft + spinning oval blade + red feathered treble)
  const spinnerGroup = new THREE.Group();
  const sShaft = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.015, 0.85, 5), metalMat);
  sShaft.rotation.x = Math.PI / 2;
  const sBead = new THREE.Mesh(
    new THREE.SphereGeometry(0.08, 8, 8),
    new THREE.MeshStandardMaterial({ color: 0xe6b84c, roughness: 0.22, metalness: 0.88 }),
  );
  sBead.position.set(0, 0, -0.06);
  const spinnerBladeMat = new THREE.MeshStandardMaterial({
    color: 0xe8edf2,
    emissive: 0x1a2026,
    roughness: 0.14,
    metalness: 0.94,
    side: THREE.DoubleSide,
  });
  const spinnerBlade = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.02, 0.44), spinnerBladeMat);
  spinnerBlade.position.set(0, 0.11, 0.16);
  spinnerBlade.rotation.x = 0.35;
  const sTuft = new THREE.Mesh(
    new THREE.ConeGeometry(0.09, 0.24, 6),
    new THREE.MeshStandardMaterial({ color: 0xe03d31, roughness: 0.78 }),
  );
  sTuft.rotation.x = -Math.PI / 2;
  sTuft.position.set(0, 0, -0.46);
  spinnerGroup.add(sShaft, sBead, spinnerBlade, sTuft);
  spinnerGroup.visible = false;

  // 4. Spoon / Блесна (curved oscillating shiny metal spoon + red bead + hook)
  const spoonGroup = new THREE.Group();
  const spoonMat = new THREE.MeshStandardMaterial({
    color: 0xd4b257,
    emissive: 0x241d08,
    roughness: 0.16,
    metalness: 0.92,
    side: THREE.DoubleSide,
  });
  const spoonMesh = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.035, 0.76), spoonMat);
  spoonMesh.rotation.x = 0.12;
  const spTail = new THREE.Mesh(
    new THREE.BoxGeometry(0.14, 0.05, 0.18),
    new THREE.MeshStandardMaterial({ color: 0xd9382e, roughness: 0.4 }),
  );
  spTail.position.set(0, 0, -0.42);
  const spHook = new THREE.Mesh(new THREE.TorusGeometry(0.065, 0.015, 5, 8, Math.PI * 1.4), metalMat);
  spHook.position.set(0, -0.05, -0.5);
  spoonMesh.add(spTail, spHook);
  spoonGroup.add(spoonMesh);
  spoonGroup.visible = false;

  group.add(floatGroup, wobblerGroup, spinnerGroup, spoonGroup);

  const updateKind = (kind: 'bait' | 'wobbler' | 'spinner' | 'spoon', colorHex: string) => {
    floatGroup.visible = kind === 'bait';
    wobblerGroup.visible = kind === 'wobbler';
    spinnerGroup.visible = kind === 'spinner';
    spoonGroup.visible = kind === 'spoon';
    if (kind === 'wobbler') wobblerBodyMat.color.set(colorHex);
    else if (kind === 'spinner') spinnerBladeMat.color.set(colorHex);
    else if (kind === 'spoon') spoonMat.color.set(colorHex);
  };

  return {
    group,
    floatGroup,
    floatTopMat,
    wobblerGroup,
    wobblerBodyMat,
    spinnerGroup,
    spinnerBlade,
    spinnerBladeMat,
    spoonGroup,
    spoonMesh,
    spoonMat,
    updateKind,
  };
}

