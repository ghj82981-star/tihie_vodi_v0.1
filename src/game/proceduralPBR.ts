import * as THREE from 'three';

/**
 * Ultra-fast procedural PBR heightfield -> baked-AO albedo + tangent-space Sobel normalMap.
 * Why normalMap instead of bumpMap on Samsung/Realme/OPPO/Tecno/Infinix (Mali/PowerVR/Adreno):
 * - Three.js bumpMap calls texture2D() 3x per pixel + dFdx/dFdy stalls (kills fill rate on Mali-G52!).
 * - A precomputed tangent-space normalMap is ONLY 1 texture sample AND produces 5x sharper 3D bevels!
 */

export interface ReliefPBRPair {
  map: THREE.CanvasTexture;
  normalMap: THREE.DataTexture;
}

function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : v | 0;
}

function hash2D(x: number, y: number): number {
  const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}

function parseHex(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const n = parseInt(clean, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function configureColorTex(tex: THREE.CanvasTexture, rx: number, ry: number, maxAniso: number): THREE.CanvasTexture {
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(rx, ry);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = Math.max(1, maxAniso);
  return tex;
}

/**
 * Converts a tileable float heightfield [0..1] into a crisp RGBA tangent-space normalMap DataTexture.
 */
export function heightToNormalMap(
  heights: Float32Array,
  size: number,
  strength: number,
  rx: number,
  ry: number,
  maxAniso: number,
): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  const mask = size - 1;
  const isPow2 = (size & mask) === 0;
  const idx = (x: number, y: number) => {
    const wx = isPow2 ? x & mask : ((x % size) + size) % size;
    const wy = isPow2 ? y & mask : ((y % size) + size) % size;
    return wy * size + wx;
  };
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      // 3x3 Sobel filter for smooth, sharp, artifact-free 3D bevels
      const tl = heights[idx(x - 1, y - 1)];
      const t = heights[idx(x, y - 1)];
      const tr = heights[idx(x + 1, y - 1)];
      const l = heights[idx(x - 1, y)];
      const r = heights[idx(x + 1, y)];
      const bl = heights[idx(x - 1, y + 1)];
      const b = heights[idx(x, y + 1)];
      const br = heights[idx(x + 1, y + 1)];

      const dx = (tr + 2 * r + br - (tl + 2 * l + bl)) * strength;
      const dy = (bl + 2 * b + br - (tl + 2 * t + tr)) * strength;
      const dz = 1.0;
      const invLen = 1.0 / Math.sqrt(dx * dx + dy * dy + dz * dz);

      const o = (y * size + x) * 4;
      data[o] = clampByte((-dx * invLen * 0.5 + 0.5) * 255);
      data[o + 1] = clampByte((dy * invLen * 0.5 + 0.5) * 255);
      data[o + 2] = clampByte((dz * invLen * 0.5 + 0.5) * 255);
      data[o + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(rx, ry);
  tex.colorSpace = THREE.NoColorSpace;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = Math.max(1, maxAniso);
  tex.needsUpdate = true;
  return tex;
}

/**
 * Generates deeply beveled 3D stone/slate/marble/wood floor tiles with crevice AO & grain.
 */
export function makeReliefTilePair(
  hexA: string,
  hexB: string,
  groutHex: string,
  cells: number,
  rx: number,
  ry: number,
  maxAniso = 2,
  strength = 2.6,
  size = 256,
): ReliefPBRPair {
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const px = img.data;
  const heights = new Float32Array(size * size);

  const cA = parseHex(hexA);
  const cB = parseHex(hexB);
  const cG = parseHex(groutHex);
  const step = size / cells;
  const groutW = Math.max(2, Math.round(size / 84));
  const bevelW = Math.max(4, Math.round(size / 36));

  for (let y = 0; y < size; y++) {
    const cy = Math.floor(y / step);
    const ly = y - cy * step;
    for (let x = 0; x < size; x++) {
      const cx = Math.floor(x / step);
      const lx = x - cx * step;
      const distEdge = Math.min(lx, ly, step - 1 - lx, step - 1 - ly);
      const base = (cx + cy) % 2 === 0 ? cA : cB;
      const tileSeed = hash2D(cx + 3.1, cy + 7.7);
      const coarse = (Math.sin(x * 0.14 + tileSeed * 6) * Math.cos(y * 0.11 + tileSeed * 9)) * 0.5 + 0.5;
      const grit = (hash2D(x * 0.7, y * 0.7) - 0.5) * 0.22;

      const i = y * size + x;
      let h = 0.78 + coarse * 0.14 + grit * 0.25;
      let ao = 0.88 + coarse * 0.12 + grit * 0.22;
      let r = base[0];
      let g = base[1];
      let b = base[2];

      if (distEdge < groutW) {
        h = 0.34 + grit * 0.05;
        ao = 0.78 + grit * 0.08;
        r = cG[0];
        g = cG[1];
        b = cG[2];
      } else if (distEdge < groutW + bevelW) {
        const t = (distEdge - groutW) / bevelW;
        h = 0.44 + t * 0.38 + grit * 0.08;
        const isTopLeft = lx < bevelW + groutW || ly < bevelW + groutW;
        const bevelLight = isTopLeft ? 1.05 : 0.9;
        ao *= (0.88 + t * 0.12) * bevelLight;
      }
      // Subtle per-tile tonal variation so floor never looks stamped
      const tone = 0.95 + tileSeed * 0.1;
      heights[i] = Math.max(0, Math.min(1, h));
      const o = i * 4;
      px[o] = clampByte(r * tone * ao);
      px[o + 1] = clampByte(g * tone * ao);
      px[o + 2] = clampByte(b * tone * ao);
      px[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return {
    map: configureColorTex(new THREE.CanvasTexture(c), rx, ry, maxAniso),
    normalMap: heightToNormalMap(heights, size, strength * 0.52, rx, ry, maxAniso),
  };
}

/**
 * Rugged chiseled 3D masonry brick with deep dark mortar, uneven chipped edges, and mineral grain.
 */
export function makeReliefBrickPair(
  rx = 2,
  ry = 2,
  maxAniso = 2,
  baseHex = '#8d4330',
  mortarHex = '#3a312b',
  size = 256,
): ReliefPBRPair {
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const px = img.data;
  const heights = new Float32Array(size * size);

  const bCol = parseHex(baseHex);
  const mCol = parseHex(mortarHex);
  const rows = 8;
  const cols = 4;
  const bh = size / rows;
  const bw = size / cols;

  for (let y = 0; y < size; y++) {
    const row = Math.floor(y / bh);
    const ly = y - row * bh;
    const xShift = (row % 2) * (bw * 0.5);
    for (let x = 0; x < size; x++) {
      const sx = (x + xShift) % size;
      const col = Math.floor(sx / bw);
      const lx = sx - col * bw;
      const chip = (hash2D(x * 0.45, y * 0.45) - 0.5) * 2.2;
      const distEdge = Math.min(lx, ly, bw - 1 - lx, bh - 1 - ly) + chip * 0.65;
      const seed = hash2D(col * 3.7 + row * 1.3, row * 7.1 + col * 2.1);
      const coarse = Math.sin(sx * 0.19 + seed * 8) * Math.cos(y * 0.25 + seed * 5) * 0.5 + 0.5;
      const pit = hash2D(x * 0.9, y * 0.9);
      const i = y * size + x;
      let r: number;
      let g: number;
      let b: number;
      let h: number;

      if (distEdge < 2.2) {
        h = 0.34 + pit * 0.08;
        const ao = 0.85 + pit * 0.15;
        r = mCol[0] * ao;
        g = mCol[1] * ao;
        b = mCol[2] * ao;
      } else {
        const bev = Math.min(1, (distEdge - 2.2) / 4.2);
        h = 0.48 + bev * 0.38 + coarse * 0.1 - (pit > 0.9 ? 0.08 : 0);
        const topLight = ly < 6 ? 1.07 : ly > bh - 6 ? 0.88 : 1.0;
        const shade = (0.88 + seed * 0.2) * (0.86 + bev * 0.14) * topLight * (0.94 + coarse * 0.08);
        const soot = pit > 0.94 ? 0.86 : 1.0;
        r = (bCol[0] + (seed - 0.5) * 18) * shade * soot;
        g = (bCol[1] + (seed - 0.5) * 10) * shade * soot;
        b = (bCol[2] + (seed - 0.5) * 8) * shade * soot;
      }
      heights[i] = Math.max(0, Math.min(1, h));
      const o = i * 4;
      px[o] = clampByte(r);
      px[o + 1] = clampByte(g);
      px[o + 2] = clampByte(b);
      px[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return {
    map: configureColorTex(new THREE.CanvasTexture(c), rx, ry, maxAniso),
    normalMap: heightToNormalMap(heights, size, 1.75, rx, ry, maxAniso),
  };
}

/**
 * Warm, smooth, comfortable long wood planks with delicate wavy grain and subtle seams (no harsh dark bricks!).
 */
export function makeReliefWoodPlankPair(
  hexA: string,
  hexB: string,
  rx = 4,
  ry = 3,
  maxAniso = 2,
  size = 256,
): ReliefPBRPair {
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const px = img.data;
  const heights = new Float32Array(size * size);

  const cA = parseHex(hexA);
  const cB = parseHex(hexB);
  const rows = 6;
  const ph = size / rows;

  for (let y = 0; y < size; y++) {
    const row = Math.floor(y / ph);
    const ly = y - row * ph;
    const seamY = Math.min(ly, ph - 1 - ly);
    const rowSeed = hash2D(row * 5.3 + 1.7, row * 2.9 + 3.1);
    const base = rowSeed > 0.45 ? cA : cB;
    const tone = 0.94 + rowSeed * 0.1;
    for (let x = 0; x < size; x++) {
      // Gentle continuous horizontal wood fibers (tileable in X!)
      const u = (x / size) * Math.PI * 2;
      const wave = Math.sin(u * 2 + rowSeed * 6.28) * 1.8 + Math.cos(u * 4 - rowSeed * 3.1) * 0.65;
      const grain = Math.sin((ly * 0.48 + wave)) * 0.5 + 0.5;
      const silky = Math.sin(u + ly * 0.12) * 0.5 + 0.5;
      const fine = (hash2D(x * 0.18, y * 0.9) - 0.5) * 0.05;

      const i = y * size + x;
      let h = 0.62 + grain * 0.1 + silky * 0.05 + fine;
      let ao = 0.92 + grain * 0.09 + silky * 0.04 + fine;
      // Soft subtle board join (warm shadow, NEVER pitch-black brick border!)
      if (seamY < 1.2) {
        h = 0.36;
        ao = 0.78;
      } else if (seamY < 3.6) {
        const t = (seamY - 1.2) / 2.4;
        h *= 0.76 + t * 0.24;
        ao *= 0.87 + t * 0.13;
      }
      heights[i] = Math.max(0, Math.min(1, h));
      const o = i * 4;
      px[o] = clampByte(base[0] * tone * ao);
      px[o + 1] = clampByte(base[1] * tone * ao);
      px[o + 2] = clampByte(base[2] * tone * ao);
      px[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return {
    map: configureColorTex(new THREE.CanvasTexture(c), rx, ry, maxAniso),
    normalMap: heightToNormalMap(heights, size, 1.05, rx, ry, maxAniso),
  };
}

/**
 * Soft, cozy rounded cedar cabin logs with warm natural shading and gentle relief (easy on the eyes!).
 */
export function makeReliefLogWallPair(rx = 3.5, ry = 1.5, maxAniso = 2, size = 256): ReliefPBRPair {
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const px = img.data;
  const heights = new Float32Array(size * size);

  const logs = 6;
  const lh = size / logs;

  for (let y = 0; y < size; y++) {
    const li = Math.floor(y / lh);
    const t = (y - li * lh) / lh; // 0..1 across one round log
    const cyl = Math.sin(t * Math.PI); // 0 at seams, 1 at crest
    const seed = hash2D(li * 3.1, 4.7);
    for (let x = 0; x < size; x++) {
      const u = (x / size) * Math.PI * 2;
      const grain = Math.sin(t * 20 + Math.sin(u * 2 + seed * 6) * 1.6) * 0.5 + 0.5;
      const i = y * size + x;

      if (t < 0.045 || t > 0.955) {
        // Warm pale cedar seam (soft, zero harsh black stripes)
        heights[i] = 0.34;
        const o = i * 4;
        px[o] = 152;
        px[o + 1] = 126;
        px[o + 2] = 98;
        px[o + 3] = 255;
      } else {
        const h = 0.42 + cyl * 0.42 + grain * 0.06;
        const ao = 0.8 + cyl * 0.24 + grain * 0.05;
        const tone = 0.95 + seed * 0.08;
        heights[i] = Math.max(0, Math.min(1, h));
        const o = i * 4;
        px[o] = clampByte(178 * tone * ao);
        px[o + 1] = clampByte(132 * tone * ao);
        px[o + 2] = clampByte(88 * tone * ao);
        px[o + 3] = 255;
      }
    }
  }
  ctx.putImageData(img, 0, 0);
  return {
    map: configureColorTex(new THREE.CanvasTexture(c), rx, ry, maxAniso),
    normalMap: heightToNormalMap(heights, size, 1.35, rx, ry, maxAniso),
  };
}

/**
 * Rough sculpted 3D stone/rock/earth/granite with multi-scale strata, crevices & mineral grit.
 */
export function makeReliefStonePair(
  hexLight: string,
  hexDark: string,
  rx = 3,
  ry = 3,
  maxAniso = 2,
  strength = 3.2,
  size = 256,
): ReliefPBRPair {
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const px = img.data;
  const heights = new Float32Array(size * size);

  const cL = parseHex(hexLight);
  const cD = parseHex(hexDark);

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      // Seamless trigonometric multi-octave fBM approximation (super fast, zero seams!)
      const u = (x / size) * Math.PI * 2;
      const v = (y / size) * Math.PI * 2;
      const n1 = Math.sin(u * 2 + Math.cos(v * 2) * 1.1) * Math.cos(v * 2 - Math.sin(u * 2) * 0.9);
      const n2 = Math.sin(u * 5 + v * 3) * Math.cos(v * 5 - u * 4) * 0.5;
      const n3 = Math.sin(u * 11 - v * 9) * 0.25;
      const grit = (hash2D(x * 0.65, y * 0.65) - 0.5) * 0.12;
      const crack = Math.abs(Math.sin(u * 3 + n1 * 1.6)) < 0.06 ? -0.14 : 0;

      const h = Math.max(0, Math.min(1, 0.5 + n1 * 0.18 + n2 * 0.12 + n3 * 0.07 + grit + crack));
      heights[y * size + x] = h;
      const ao = 0.8 + h * 0.28;
      const o = (y * size + x) * 4;
      px[o] = clampByte((cD[0] + (cL[0] - cD[0]) * h) * ao);
      px[o + 1] = clampByte((cD[1] + (cL[1] - cD[1]) * h) * ao);
      px[o + 2] = clampByte((cD[2] + (cL[2] - cD[2]) * h) * ao);
      px[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return {
    map: configureColorTex(new THREE.CanvasTexture(c), rx, ry, maxAniso),
    normalMap: heightToNormalMap(heights, size, strength * 0.48, rx, ry, maxAniso),
  };
}

/**
 * Overlapping 3D roof shingles with thick bottom lip shadows & crisp normal ridges.
 */
export function makeReliefShinglePair(
  hexMain: string,
  hexDark: string,
  rx = 3,
  ry = 3,
  maxAniso = 2,
  size = 256,
): ReliefPBRPair {
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const px = img.data;
  const heights = new Float32Array(size * size);

  const cM = parseHex(hexMain);
  const cD = parseHex(hexDark);
  const rows = 8;
  const cols = 6;
  const rh = size / rows;
  const cw = size / cols;

  for (let y = 0; y < size; y++) {
    const row = Math.floor(y / rh);
    const ly = (y - row * rh) / rh; // 0 top .. 1 bottom lip
    const xOff = (row % 2) * (cw * 0.5);
    for (let x = 0; x < size; x++) {
      const sx = (x + xOff) % size;
      const col = Math.floor(sx / cw);
      const lx = sx - col * cw;
      const seed = hash2D(col * 4.3 + row * 1.9, row * 3.7);
      const grit = (hash2D(x * 0.7, y * 0.7) - 0.5) * 0.14;
      const isGap = lx < 1.8 || ly > 0.92;
      const h = isGap ? 0.34 : 0.42 + ly * 0.44 + grit * 0.6;
      const ao = isGap ? 0.72 : 0.84 + ly * 0.2 + (seed - 0.5) * 0.14 + grit * 0.4;
      heights[y * size + x] = Math.max(0, Math.min(1, h));
      const o = (y * size + x) * 4;
      px[o] = clampByte((cD[0] + (cM[0] - cD[0]) * ly) * ao);
      px[o + 1] = clampByte((cD[1] + (cM[1] - cD[1]) * ly) * ao);
      px[o + 2] = clampByte((cD[2] + (cM[2] - cD[2]) * ly) * ao);
      px[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return {
    map: configureColorTex(new THREE.CanvasTexture(c), rx, ry, maxAniso),
    normalMap: heightToNormalMap(heights, size, 1.55, rx, ry, maxAniso),
  };
}

/**
 * Deeply fissured 3D tree bark with vertical ridges & dark crevice AO.
 */
export function makeReliefBarkPair(maxAniso = 2, size = 256): ReliefPBRPair {
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const px = img.data;
  const heights = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = (y / size) * Math.PI * 2;
    for (let x = 0; x < size; x++) {
      const u = (x / size) * Math.PI * 2;
      const ridge = Math.sin(u * 9 + Math.sin(v * 3) * 1.2) * 0.5 + 0.5;
      const micro = Math.sin(u * 18 - Math.cos(v * 5) * 1.5) * 0.2 + 0.2;
      const grit = (hash2D(x * 0.7, y * 0.4) - 0.5) * 0.1;
      const h = Math.max(0, Math.min(1, ridge * 0.65 + micro * 0.35 + grit));
      heights[y * size + x] = h;
      const ao = 0.72 + h * 0.38;
      const o = (y * size + x) * 4;
      px[o] = clampByte(148 * ao);
      px[o + 1] = clampByte(128 * ao);
      px[o + 2] = clampByte(108 * ao);
      px[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return {
    map: configureColorTex(new THREE.CanvasTexture(c), 2, 2, maxAniso),
    normalMap: heightToNormalMap(heights, size, 1.6, 2, 2, maxAniso),
  };
}

/**
 * Yacht-grade narrow teak strips with crisp dark Sikaflex caulking lines & subtle golden wood fibers.
 */
export function makeMarineTeakPair(rx = 1, ry = 1, maxAniso = 2, size = 256): ReliefPBRPair {
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const px = img.data;
  const heights = new Float32Array(size * size);

  const strips = 8;
  const sw = size / strips;
  for (let y = 0; y < size; y++) {
    const v = (y / size) * Math.PI * 2;
    for (let x = 0; x < size; x++) {
      const stripIdx = Math.floor(x / sw);
      const lx = x - stripIdx * sw;
      const distSeam = Math.min(lx, sw - 1 - lx);
      const seed = hash2D(stripIdx * 3.17, 7.91);
      const wave = Math.sin(v * 2 + seed * 6.28) * 1.4;
      const grain = Math.sin(lx * 0.65 + wave) * 0.5 + 0.5;
      const fine = (hash2D(x * 0.8, y * 0.16) - 0.5) * 0.08;
      const i = y * size + x;
      let r: number;
      let g: number;
      let b: number;
      let h: number;

      if (distSeam < 1.6) {
        h = 0.25;
        r = 34;
        g = 28;
        b = 24;
      } else {
        const bev = Math.min(1, (distSeam - 1.6) / 2.2);
        const tone = 0.9 + seed * 0.18;
        const ao = 0.86 + bev * 0.14 + grain * 0.08 + fine;
        h = 0.58 + bev * 0.22 + grain * 0.07 + fine;
        r = 188 * tone * ao;
        g = 136 * tone * ao;
        b = 86 * tone * ao;
      }
      heights[i] = Math.max(0, Math.min(1, h));
      const o = i * 4;
      px[o] = clampByte(r);
      px[o + 1] = clampByte(g);
      px[o + 2] = clampByte(b);
      px[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return {
    map: configureColorTex(new THREE.CanvasTexture(c), rx, ry, maxAniso),
    normalMap: heightToNormalMap(heights, size, 1.35, rx, ry, maxAniso),
  };
}

/**
 * Clean marine fiberglass gelcoat with subtle lapstrake/hull molding seams so hulls never look flat.
 */
export function makeFiberglassHullPair(
  hexBase = '#f2f6fa',
  rx = 1,
  ry = 1,
  maxAniso = 2,
  size = 256,
): ReliefPBRPair {
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const px = img.data;
  const heights = new Float32Array(size * size);
  const col = parseHex(hexBase);
  const strakes = 6;
  const sh = size / strakes;

  for (let y = 0; y < size; y++) {
    const ly = y % sh;
    const isLine = ly < 1.6;
    const ramp = ly / sh;
    for (let x = 0; x < size; x++) {
      const micro = (hash2D(x * 0.5, y * 0.5) - 0.5) * 0.03;
      const seamX = (x % 128) < 1.2;
      const h = isLine ? 0.36 : 0.62 + ramp * 0.12 - (seamX ? 0.08 : 0) + micro;
      const ao = isLine ? 0.9 : seamX ? 0.94 : 0.97 + ramp * 0.04 + micro;
      const i = y * size + x;
      heights[i] = Math.max(0, Math.min(1, h));
      const o = i * 4;
      px[o] = clampByte(col[0] * ao);
      px[o + 1] = clampByte(col[1] * ao);
      px[o + 2] = clampByte(col[2] * ao);
      px[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return {
    map: configureColorTex(new THREE.CanvasTexture(c), rx, ry, maxAniso),
    normalMap: heightToNormalMap(heights, size, 0.9, rx, ry, maxAniso),
  };
}

/**
 * Rich speckled architectural granite/slate with crisp stone grain for workshop, observatory & bars.
 */
export function makeGranitePair(
  hexBase = '#3c4552',
  rx = 4,
  ry = 4,
  maxAniso = 2,
  size = 256,
): ReliefPBRPair {
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const px = img.data;
  const heights = new Float32Array(size * size);
  const base = parseHex(hexBase);
  const tile = size / 4;

  for (let y = 0; y < size; y++) {
    const ty = y % tile;
    for (let x = 0; x < size; x++) {
      const tx = x % tile;
      const edge = Math.min(tx, ty, tile - 1 - tx, tile - 1 - ty);
      const speck = hash2D(x * 0.85, y * 0.85);
      const cloud = Math.sin(x * 0.09 + y * 0.07) * 0.5 + 0.5;
      const h = edge < 2 ? 0.36 : 0.65 + (speck - 0.5) * 0.22 + cloud * 0.1;
      const ao = edge < 2 ? 0.72 : 0.84 + speck * 0.26 + (cloud - 0.5) * 0.1;
      const i = y * size + x;
      heights[i] = Math.max(0, Math.min(1, h));
      const o = i * 4;
      px[o] = clampByte(base[0] * ao);
      px[o + 1] = clampByte(base[1] * ao);
      px[o + 2] = clampByte(base[2] * ao);
      px[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return {
    map: configureColorTex(new THREE.CanvasTexture(c), rx, ry, maxAniso),
    normalMap: heightToNormalMap(heights, size, 1.35, rx, ry, maxAniso),
  };
}

/**
 * Warm aromatic Nordic cedar slats with tight fine horizontal grain for saunas & spa benches.
 */
export function makeCedarPlankPair(rx = 2, ry = 2, maxAniso = 2, size = 256): ReliefPBRPair {
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const px = img.data;
  const heights = new Float32Array(size * size);
  const slats = 10;
  const sh = size / slats;

  for (let y = 0; y < size; y++) {
    const idx = Math.floor(y / sh);
    const ly = y - idx * sh;
    const edge = Math.min(ly, sh - 1 - ly);
    const seed = hash2D(idx * 4.13, 2.71);
    for (let x = 0; x < size; x++) {
      const grain = Math.sin(ly * 0.9 + Math.sin(x * 0.05 + seed * 6.28) * 1.6) * 0.5 + 0.5;
      const i = y * size + x;
      let h = 0.65 + grain * 0.1;
      let ao = 0.9 + seed * 0.12 + (grain - 0.5) * 0.08;
      if (edge < 1.2) {
        h = 0.3;
        ao = 0.62;
      }
      heights[i] = Math.max(0, Math.min(1, h));
      const o = i * 4;
      px[o] = clampByte(198 * ao);
      px[o + 1] = clampByte(138 * ao);
      px[o + 2] = clampByte(84 * ao);
      px[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return {
    map: configureColorTex(new THREE.CanvasTexture(c), rx, ry, maxAniso),
    normalMap: heightToNormalMap(heights, size, 1.15, rx, ry, maxAniso),
  };
}

