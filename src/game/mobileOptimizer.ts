import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

/**
 * Hardware performance tier tailored for budget & mid-range Android devices
 * (Realme, Samsung A/M/F, Oppo, Redmi/POCO, Tecno, Infinix, Itel, OnePlus Nord)
 * as well as PC GPUs and software WebGL fallbacks.
 */
export type HardwareTier =
  | 'software_gl'
  | 'ultra_budget'
  | 'budget'
  | 'mid_mobile'
  | 'flagship_mobile'
  | 'pc_standard'
  | 'pc_high';

export type GraphicsQualityMode = 'low' | 'medium' | 'high';

export interface BrandMatchInfo {
  brand:
    | 'realme'
    | 'samsung'
    | 'oppo'
    | 'redmi'
    | 'poco'
    | 'xiaomi'
    | 'tecno'
    | 'infinix'
    | 'itel'
    | 'oneplus'
    | 'vivo'
    | 'honor'
    | 'huawei'
    | 'motorola'
    | 'nokia'
    | 'apple'
    | 'desktop'
    | 'other';
  modelHint: string;
  isBudgetFamily: boolean;
}

export interface GpuCapabilityInfo {
  rendererString: string;
  vendorString: string;
  isSoftware: boolean;
  isTileBasedMobile: boolean;
  maxTextureSize: number;
  maxAnisotropy: number;
  maxVaryings: number;
  maxFragmentUniforms: number;
  depthBits: number;
  isWebGL2: boolean;
  isPowerVR: boolean;
  isMaliLegacyOrBudget: boolean;
  isMaliMid: boolean;
  isAdrenoBudget: boolean;
  isAdrenoMid: boolean;
  isUnisocOrSpreadtrum: boolean;
  isVivanteOrVideoCore: boolean;
  supportsHalfFloat: boolean;
  gpuScore: number; // 0..100 heuristic
}

export interface HardwareProfile {
  tier: HardwareTier;
  brand: BrandMatchInfo;
  gpu: GpuCapabilityInfo;
  isAndroid: boolean;
  isMobile: boolean;
  isBudgetAndroid: boolean;
  isUltraBudgetAndroid: boolean;
  deviceMemoryGb: number;
  hardwareCores: number;
  screenMaxSide: number;
  // Recommended rendering parameters
  targetFps: number;
  maxPixelRatioLow: number;
  maxPixelRatioMed: number;
  maxPixelRatioHigh: number;
  minAdaptiveDpr: number;
  maxAnisotropy: number;
  allowShadowsLow: boolean;
  allowShadowsMed: boolean;
  allowShadowsHigh: boolean;
  shadowMapSize: number;
  shadowUpdateEveryNFrames: number;
  shadowDistance: number;
  allowRimLight: boolean;
  allowPmremEnv: boolean;
  allowAntialiasHigh: boolean;
  maxActivePointLights: number;
  maxWorldLanternLights: number;
  allowExteriorNormalMaps: boolean;
  allowSmallPropNormalMaps: boolean;
  convertRoughUntexturedToLambert: boolean;
  enableStaticBatching: boolean;
  enableTextureDedupe: boolean;
  cameraNear: number;
  cameraFarLow: number;
  cameraFarMed: number;
  cameraFarHigh: number;
  weatherParticleCapLow: number;
  weatherParticleCapMed: number;
  weatherParticleCapHigh: number;
  ambientMotesCap: number;
  propCullDistance: number;
  detailCullDistance: number;
  shadowCullDistance: number;
  textureBudgetMb: number;
}

export interface ZFightFixStats {
  meshesVisited: number;
  transparentFixed: number;
  polygonOffsetApplied: number;
  coplanarNudged: number;
  depthWriteDisabled: number;
  renderOrderAssigned: number;
}

export interface MaterialDedupeStats {
  meshesVisited: number;
  uniqueMaterialsBefore: number;
  uniqueMaterialsAfter: number;
  materialsReplaced: number;
  duplicateBytesSavedEst: number;
}

export interface BudgetMaterialStats {
  meshesVisited: number;
  lambertConverted: number;
  normalMapsStripped: number;
  envIntensityZeroed: number;
  shadowsTrimmed: number;
  anisotropyClamped: number;
}

export interface BatchGroupStats {
  groupsScanned: number;
  bucketsMerged: number;
  sourceMeshesRemoved: number;
  mergedMeshesCreated: number;
  drawCallsSaved: number;
  skippedMeshes: number;
}

export interface TextureOptimizeStats {
  texturesVisited: number;
  colorSpaceCorrected: number;
  anisotropyUpdated: number;
  filterAdjusted: number;
  estimatedVramMb: number;
}

export interface SceneIntegrityReport {
  totalMeshes: number;
  totalInstancedMeshes: number;
  totalSprites: number;
  totalLights: number;
  totalTriangles: number;
  uniqueGeometries: number;
  uniqueMaterials: number;
  nanPositionsFound: number;
  nanNormalsFound: number;
  zeroScaleObjects: number;
  missingUvTexturedMeshes: number;
  fixedIssues: number;
  warnings: string[];
}

export interface FrameGovernorState {
  avgFrameMs: number;
  p95FrameMs: number;
  instantFps: number;
  avgFps: number;
  dprScale: number;
  thermalThrottled: boolean;
  shadowStride: number;
  particleFactor: number;
  cullDistanceFactor: number;
  lastAdjustTimeMs: number;
}

// ============================================================================
// 1. REAL-WORLD ANDROID BRAND & CHIPSET/GPU DETECTION DATABASE
// ============================================================================

interface GpuRule {
  pattern: RegExp;
  score: number;
  isTileBased: boolean;
  isBudget: boolean;
  flag?:
    | 'powervr'
    | 'mali_budget'
    | 'mali_mid'
    | 'adreno_budget'
    | 'adreno_mid'
    | 'unisoc'
    | 'vivante';
}

const GPU_RULES: readonly GpuRule[] = [
  // Software renderers
  { pattern: /SwiftShader|llvmpipe|softpipe|Software|Basic Render|WARP/i, score: 8, isTileBased: false, isBudget: true },

  // Ultra-budget PowerVR / Imagination / Vivante / VideoCore / Old Mali (Itel, Tecno Spark/Pop, Infinix Smart/Hot, Redmi A, Realme C11/C20/C21/C25/C30/C33, Oppo A15/A16/A17/A18)
  { pattern: /PowerVR.*GE8[0-9]{3}|Rogue GE8|IMG8322|IMG8320|PowerVR.*SGX/i, score: 14, isTileBased: true, isBudget: true, flag: 'powervr' },
  { pattern: /PowerVR.*GM9446|PowerVR.*GX|PowerVR.*BXM/i, score: 24, isTileBased: true, isBudget: true, flag: 'powervr' },
  { pattern: /Vivante|VideoCore|Mali-400|Mali-450|Mali-T6|Mali-T720|Mali-T760/i, score: 12, isTileBased: true, isBudget: true, flag: 'vivante' },
  { pattern: /Unisoc|Spreadtrum|SC9863|T606|T610|T612|T616|T618|T700/i, score: 22, isTileBased: true, isBudget: true, flag: 'unisoc' },

  // Budget Mali GPUs (Helio G25/G35/G37/G80/G85/G88/G99, Exynos 850/1280/1330, Dimensity 6020/6100+/700/810)
  { pattern: /Mali-G31|Mali-T820|Mali-T830|Mali-T860|Mali-T880/i, score: 16, isTileBased: true, isBudget: true, flag: 'mali_budget' },
  { pattern: /Mali-G51|Mali-G52/i, score: 22, isTileBased: true, isBudget: true, flag: 'mali_budget' },
  { pattern: /Mali-G57/i, score: 30, isTileBased: true, isBudget: true, flag: 'mali_budget' },
  { pattern: /Mali-G68|Mali-G72|Mali-G76/i, score: 44, isTileBased: true, isBudget: false, flag: 'mali_mid' },
  { pattern: /Mali-G77|Mali-G78|Mali-G710|Mali-G715|Mali-G610|Mali-G615|Immortalis/i, score: 66, isTileBased: true, isBudget: false, flag: 'mali_mid' },

  // Budget Qualcomm Adreno (Snapdragon 4xx/660/662/665/680/685/4 Gen 1/2, 695)
  { pattern: /Adreno.*(30[0-9]|320|330|405|418|420|430)/i, score: 15, isTileBased: true, isBudget: true, flag: 'adreno_budget' },
  { pattern: /Adreno.*(50[0-9]|51[0-9]|530|540)/i, score: 22, isTileBased: true, isBudget: true, flag: 'adreno_budget' },
  { pattern: /Adreno.*(610|612|613|615|616|618|619|620)/i, score: 32, isTileBased: true, isBudget: true, flag: 'adreno_budget' },
  { pattern: /Adreno.*(630|640|642|643|644|650)/i, score: 52, isTileBased: true, isBudget: false, flag: 'adreno_mid' },
  { pattern: /Adreno.*(660|710|720|725|730|732|735|740|750|830)/i, score: 74, isTileBased: true, isBudget: false, flag: 'adreno_mid' },

  // Samsung Xclipse (Exynos 2200/2400/1480)
  { pattern: /Xclipse 530/i, score: 42, isTileBased: true, isBudget: false, flag: 'mali_mid' },
  { pattern: /Xclipse 9[0-9]{2}/i, score: 76, isTileBased: true, isBudget: false, flag: 'mali_mid' },

  // Apple Mobile GPUs
  { pattern: /Apple GPU|Apple A1[0-9]/i, score: 78, isTileBased: true, isBudget: false },

  // Desktop GPUs
  { pattern: /Intel.*(HD Graphics|UHD Graphics [456]|Iris.*5[0-9]{2})/i, score: 45, isTileBased: false, isBudget: false },
  { pattern: /Intel.*(Iris Xe|Arc|UHD Graphics 7)/i, score: 62, isTileBased: false, isBudget: false },
  { pattern: /NVIDIA|GeForce|RTX|GTX|Radeon|AMD|Apple M[1-4]/i, score: 92, isTileBased: false, isBudget: false },
];

// Budget model code patterns across requested Android brands
const BUDGET_MODEL_PATTERNS: readonly RegExp[] = [
  // Samsung Galaxy A0x/A1x/A2x/A3x/M0x/M1x/M2x/F0x/F1x/J-series
  /SM-[AMF](0[1-7]|1[0-7]|2[0-7]|3[0-5])/i,
  /SM-J[1-8]/i,
  /SM-G53[0-9]|SM-G61[0-9]/i,
  // Realme C-series, Narzo budget, Note 50/60, RMX low-end
  /Realme\s*(C\d+|Note\s*\d+|Narzo\s*[1-6]0|5i|6i|7i|8i|9i|10|11x)/i,
  /RMX(18|19|20|21|306|319|320|323|324|326|328|350|351|352|362|363|371|374|376|378|383|389|393|394)/i,
  // Oppo A-series budget
  /OPPO\s*A(1[0-9]|2[0-9]|3[0-9]|5[0-9]|6[0-9]|7[0-9])/i,
  /CPH(18|19|20|21|22|23|24[789]|25[0-9]|26[0-9])/i,
  // Redmi / POCO budget
  /Redmi\s*(A[1-5]|7|8|9|10|11|12|13|Note\s*[7-9]|Note\s*1[0-3]\b)/i,
  /POCO\s*(C\d+|M[2-6])/i,
  /M(19|20|21)0[0-9]/i,
  /220[0-9]|230[0-9]|231[0-9]|240[0-9]/i,
  // Tecno Spark / Pop / Pova Neo / Camon budget
  /TECNO\s*(POP|SPARK|POVA\s*Neo|BG|BF|KE|KF|KG|KH|KI|KJ|KL)/i,
  // Infinix Smart / Hot / Note budget
  /Infinix\s*(SMART|HOT|X6[0-9]{2}|X65|X66|X67|X68)/i,
  // Itel A / P / S / Vision series
  /itel\s*(A\d+|P\d+|S\d+|Vision)/i,
  // OnePlus Nord N-series / Nord CE Lite
  /OnePlus.*Nord\s*(N\d+|CE\s*\d*\s*Lite)/i,
  /(DE2117|DE2118|BE2025|BE2026|GN2200|CPH2381|CPH2465|CPH2467|CPH2513|CPH2515|EB2101|DN2101|DN2103)/i,
];

function detectBrand(ua: string): BrandMatchInfo {
  let brand: BrandMatchInfo['brand'] = 'other';
  let modelHint = 'unknown';

  if (/OnePlus|ONEPLUS|\b(LE21|KB20|IN20|DN21|DE21|BE20|EB21|CPH2449|CPH2465|CPH2467|CPH2513|CPH2515|CPH2573|GN2200)\w*/i.test(ua)) {
    brand = 'oneplus';
    const m = ua.match(/(OnePlus[^;)]+|ONEPLUS[^;)]+|\b(?:LE|KB|IN|DN|DE|BE|EB)\d{4}\b)/i);
    if (m) modelHint = m[0].trim();
  } else if (/Realme|\bRMX\d{4}\w*/i.test(ua)) {
    brand = 'realme';
    const m = ua.match(/(Realme[^;)]+|\bRMX\d{4}\w*)/i);
    if (m) modelHint = m[0].trim();
  } else if (/Samsung|\bSM-[A-Z]\d{3}\w*|\bGT-[A-Z]\d+/i.test(ua)) {
    brand = 'samsung';
    const m = ua.match(/(\bSM-[A-Z]\d{3}\w*|Samsung[^;)]+)/i);
    if (m) modelHint = m[0].trim();
  } else if (/OPPO|\bCPH\d{4}\w*|\bPB[A-Z]\d+|\bPD[A-Z]\d+/i.test(ua)) {
    brand = 'oppo';
    const m = ua.match(/(OPPO[^;)]+|\bCPH\d{4}\w*)/i);
    if (m) modelHint = m[0].trim();
  } else if (/POCO/i.test(ua)) {
    brand = 'poco';
    const m = ua.match(/POCO[^;)]+/i);
    if (m) modelHint = m[0].trim();
  } else if (/Redmi/i.test(ua)) {
    brand = 'redmi';
    const m = ua.match(/Redmi[^;)]+/i);
    if (m) modelHint = m[0].trim();
  } else if (/TECNO/i.test(ua)) {
    brand = 'tecno';
    const m = ua.match(/TECNO[^;)]+/i);
    if (m) modelHint = m[0].trim();
  } else if (/Infinix/i.test(ua)) {
    brand = 'infinix';
    const m = ua.match(/Infinix[^;)]+/i);
    if (m) modelHint = m[0].trim();
  } else if (/\bitel\b/i.test(ua)) {
    brand = 'itel';
    const m = ua.match(/itel[^;)]+/i);
    if (m) modelHint = m[0].trim();
  } else if (/Xiaomi|\bMi\s+\d+|\b2[1234]\d{2}[0-9A-Z]{4,}/i.test(ua)) {
    brand = 'xiaomi';
    const m = ua.match(/(Xiaomi[^;)]+|Mi\s+\d+[^;)]*)/i);
    if (m) modelHint = m[0].trim();
  } else if (/vivo|\bV\d{4}[A-Z]?\b/i.test(ua)) {
    brand = 'vivo';
  } else if (/HONOR/i.test(ua)) {
    brand = 'honor';
  } else if (/HUAWEI/i.test(ua)) {
    brand = 'huawei';
  } else if (/Moto|Motorola/i.test(ua)) {
    brand = 'motorola';
  } else if (/Nokia/i.test(ua)) {
    brand = 'nokia';
  } else if (/iPhone|iPad|iPod/i.test(ua)) {
    brand = 'apple';
  } else if (!/Android|Mobile/i.test(ua)) {
    brand = 'desktop';
  }

  let isBudgetFamily = BUDGET_MODEL_PATTERNS.some((rx) => rx.test(ua));
  if (brand === 'itel' || brand === 'tecno' || brand === 'infinix') {
    // Majority of Itel/Tecno/Infinix devices in circulation use Helio/Unisoc/Mali-G52/PowerVR
    isBudgetFamily = true;
  }

  return { brand, modelHint, isBudgetFamily };
}

function probeGpuCapabilities(): GpuCapabilityInfo {
  const fallback: GpuCapabilityInfo = {
    rendererString: 'unknown',
    vendorString: 'unknown',
    isSoftware: false,
    isTileBasedMobile: false,
    maxTextureSize: 2048,
    maxAnisotropy: 1,
    maxVaryings: 8,
    maxFragmentUniforms: 64,
    depthBits: 24,
    isWebGL2: false,
    isPowerVR: false,
    isMaliLegacyOrBudget: false,
    isMaliMid: false,
    isAdrenoBudget: false,
    isAdrenoMid: false,
    isUnisocOrSpreadtrum: false,
    isVivanteOrVideoCore: false,
    supportsHalfFloat: false,
    gpuScore: 45,
  };

  if (typeof document === 'undefined') return fallback;

  let gl: WebGL2RenderingContext | WebGLRenderingContext | null = null;
  let isWebGL2 = false;
  try {
    const probeCanvas = document.createElement('canvas');
    probeCanvas.width = 1;
    probeCanvas.height = 1;
    gl = probeCanvas.getContext('webgl2', {
      powerPreference: 'high-performance',
      antialias: false,
      depth: true,
      stencil: false,
    });
    if (gl) {
      isWebGL2 = true;
    } else {
      gl =
        probeCanvas.getContext('webgl', { depth: true, stencil: false }) ||
        (probeCanvas.getContext('experimental-webgl') as WebGLRenderingContext | null);
    }
    if (!gl) return { ...fallback, isSoftware: true, gpuScore: 5 };

    const dbgExt = gl.getExtension('WEBGL_debug_renderer_info');
    const rendererString = String(
      gl.getParameter(dbgExt ? dbgExt.UNMASKED_RENDERER_WEBGL : gl.RENDERER) || 'unknown',
    );
    const vendorString = String(
      gl.getParameter(dbgExt ? dbgExt.UNMASKED_VENDOR_WEBGL : gl.VENDOR) || 'unknown',
    );
    const maxTextureSize = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)) || 2048;
    const maxVaryings = Number(gl.getParameter(gl.MAX_VARYING_VECTORS)) || 8;
    const maxFragmentUniforms = Number(gl.getParameter(gl.MAX_FRAGMENT_UNIFORM_VECTORS)) || 64;
    const depthBits = Number(gl.getParameter(gl.DEPTH_BITS)) || 16;

    const anisoExt =
      gl.getExtension('EXT_texture_filter_anisotropic') ||
      gl.getExtension('WEBKIT_EXT_texture_filter_anisotropic') ||
      gl.getExtension('MOZ_EXT_texture_filter_anisotropic');
    const maxAnisotropy = anisoExt
      ? Number(gl.getParameter(anisoExt.MAX_TEXTURE_MAX_ANISOTROPY_EXT)) || 1
      : 1;

    const supportsHalfFloat = isWebGL2
      ? Boolean(gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float'))
      : Boolean(gl.getExtension('OES_texture_half_float'));

    const isSoftware = /SwiftShader|llvmpipe|softpipe|Software|Basic Render|WARP/i.test(rendererString);

    let gpuScore = 50;
    let isTileBasedMobile = false;
    let isPowerVR = false;
    let isMaliLegacyOrBudget = false;
    let isMaliMid = false;
    let isAdrenoBudget = false;
    let isAdrenoMid = false;
    let isUnisocOrSpreadtrum = false;
    let isVivanteOrVideoCore = false;

    for (const rule of GPU_RULES) {
      if (rule.pattern.test(rendererString)) {
        gpuScore = rule.score;
        isTileBasedMobile = rule.isTileBased;
        if (rule.flag === 'powervr') isPowerVR = true;
        else if (rule.flag === 'mali_budget') isMaliLegacyOrBudget = true;
        else if (rule.flag === 'mali_mid') isMaliMid = true;
        else if (rule.flag === 'adreno_budget') isAdrenoBudget = true;
        else if (rule.flag === 'adreno_mid') isAdrenoMid = true;
        else if (rule.flag === 'unisoc') isUnisocOrSpreadtrum = true;
        else if (rule.flag === 'vivante') isVivanteOrVideoCore = true;
        break;
      }
    }

    if (maxTextureSize <= 4096 && !isSoftware && gpuScore > 36) {
      gpuScore = Math.min(gpuScore, 36);
    }

    return {
      rendererString,
      vendorString,
      isSoftware,
      isTileBasedMobile,
      maxTextureSize,
      maxAnisotropy,
      maxVaryings,
      maxFragmentUniforms,
      depthBits,
      isWebGL2,
      isPowerVR,
      isMaliLegacyOrBudget,
      isMaliMid,
      isAdrenoBudget,
      isAdrenoMid,
      isUnisocOrSpreadtrum,
      isVivanteOrVideoCore,
      supportsHalfFloat,
      gpuScore,
    };
  } catch {
    return fallback;
  } finally {
    try {
      gl?.getExtension('WEBGL_lose_context')?.loseContext();
    } catch {
      // Ignore cleanup error on restricted WebViews
    }
  }
}

let _cachedProfile: HardwareProfile | null = null;

/**
 * Detects device brand, SoC/GPU class, depth precision, and safe rendering budgets.
 * Cached so we only probe a temporary WebGL context once per session.
 */
export function detectHardwareProfile(
  initialQuality: GraphicsQualityMode = 'medium',
): HardwareProfile {
  if (_cachedProfile) return _cachedProfile;

  const ua = typeof navigator !== 'undefined' ? navigator.userAgent || '' : '';
  const nav =
    typeof navigator !== 'undefined'
      ? (navigator as Navigator & { deviceMemory?: number })
      : undefined;
  const deviceMemoryGb = Number(nav?.deviceMemory ?? 8) || 8;
  const hardwareCores =
    typeof navigator !== 'undefined' ? Number(navigator.hardwareConcurrency ?? 8) || 8 : 8;
  const screenW = typeof window !== 'undefined' ? window.screen?.width ?? 1280 : 1280;
  const screenH = typeof window !== 'undefined' ? window.screen?.height ?? 720 : 720;
  const screenMaxSide = Math.max(screenW, screenH);

  const brand = detectBrand(ua);
  const gpu = probeGpuCapabilities();

  const isAndroid =
    /Android/i.test(ua) ||
    brand.brand === 'realme' ||
    brand.brand === 'samsung' ||
    brand.brand === 'oppo' ||
    brand.brand === 'redmi' ||
    brand.brand === 'poco' ||
    brand.brand === 'xiaomi' ||
    brand.brand === 'tecno' ||
    brand.brand === 'infinix' ||
    brand.brand === 'itel' ||
    brand.brand === 'oneplus' ||
    brand.brand === 'vivo' ||
    brand.brand === 'honor' ||
    brand.brand === 'huawei';

  const isCoarsePointer =
    typeof window !== 'undefined' && Boolean(window.matchMedia?.('(pointer: coarse)').matches);
  const isMobile =
    isAndroid ||
    gpu.isTileBasedMobile ||
    brand.brand === 'apple' ||
    /Mobile|Tablet|iPhone|iPad|iPod/i.test(ua) ||
    isCoarsePointer;

  // Accurate tier classification using GPU renderer string FIRST, then brand/model/RAM
  let tier: HardwareTier;
  if (gpu.isSoftware) {
    tier = 'software_gl';
  } else if (isMobile) {
    const lowRamOrCores = deviceMemoryGb <= 4 || hardwareCores <= 6;
    const ultraBudgetSignal =
      gpu.isPowerVR ||
      gpu.isUnisocOrSpreadtrum ||
      gpu.isVivanteOrVideoCore ||
      gpu.gpuScore <= 22 ||
      deviceMemoryGb <= 3 ||
      (isAndroid && gpu.depthBits <= 16 && gpu.gpuScore <= 32);

    const budgetSignal =
      gpu.isMaliLegacyOrBudget ||
      gpu.isAdrenoBudget ||
      brand.isBudgetFamily ||
      gpu.gpuScore <= 34 ||
      lowRamOrCores ||
      initialQuality === 'low';

    if (ultraBudgetSignal) {
      tier = 'ultra_budget';
    } else if (budgetSignal) {
      tier = 'budget';
    } else if (gpu.gpuScore >= 68 && deviceMemoryGb >= 6) {
      tier = 'flagship_mobile';
    } else {
      tier = 'mid_mobile';
    }
  } else {
    tier = gpu.gpuScore >= 72 ? 'pc_high' : 'pc_standard';
  }

  const isUltraBudgetAndroid = isAndroid && tier === 'ultra_budget';
  const isBudgetAndroid = isAndroid && (tier === 'ultra_budget' || tier === 'budget');

  // Depth precision: raise camera.near and cap camera.far on 16-bit/budget mobile GPUs
  // to triple/quadruple z-buffer precision and eliminate distant ground/water/map flickering!
  const cameraNear =
    tier === 'ultra_budget'
      ? 0.44
      : tier === 'budget'
        ? 0.4
        : tier === 'mid_mobile'
          ? 0.38
          : 0.36;

  const profileMap: Record<
    HardwareTier,
    Omit<
      HardwareProfile,
      | 'tier'
      | 'brand'
      | 'gpu'
      | 'isAndroid'
      | 'isMobile'
      | 'isBudgetAndroid'
      | 'isUltraBudgetAndroid'
      | 'deviceMemoryGb'
      | 'hardwareCores'
      | 'screenMaxSide'
      | 'cameraNear'
    >
  > = {
    software_gl: {
      targetFps: 30,
      maxPixelRatioLow: 1.0,
      maxPixelRatioMed: 1.0,
      maxPixelRatioHigh: 1.0,
      minAdaptiveDpr: 1.0,
      maxAnisotropy: 1,
      allowShadowsLow: false,
      allowShadowsMed: false,
      allowShadowsHigh: false,
      shadowMapSize: 512,
      shadowUpdateEveryNFrames: 24,
      shadowDistance: 22,
      allowRimLight: false,
      allowPmremEnv: false,
      allowAntialiasHigh: false,
      maxActivePointLights: 0,
      maxWorldLanternLights: 0,
      allowExteriorNormalMaps: true,
      allowSmallPropNormalMaps: false,
      convertRoughUntexturedToLambert: false,
      enableStaticBatching: true,
      enableTextureDedupe: true,
      cameraFarLow: 460,
      cameraFarMed: 520,
      cameraFarHigh: 580,
      weatherParticleCapLow: 42,
      weatherParticleCapMed: 70,
      weatherParticleCapHigh: 100,
      ambientMotesCap: 40,
      propCullDistance: 85,
      detailCullDistance: 50,
      shadowCullDistance: 35,
      textureBudgetMb: 64,
    },
    ultra_budget: {
      targetFps: 42,
      maxPixelRatioLow: 0.62,
      maxPixelRatioMed: 0.72,
      maxPixelRatioHigh: 0.85,
      minAdaptiveDpr: 0.5,
      maxAnisotropy: 1,
      allowShadowsLow: false,
      allowShadowsMed: false,
      allowShadowsHigh: false,
      shadowMapSize: 512,
      shadowUpdateEveryNFrames: 20,
      shadowDistance: 20,
      allowRimLight: false,
      allowPmremEnv: false,
      allowAntialiasHigh: false,
      maxActivePointLights: 0,
      maxWorldLanternLights: 0,
      allowExteriorNormalMaps: false,
      allowSmallPropNormalMaps: false,
      convertRoughUntexturedToLambert: true,
      enableStaticBatching: true,
      enableTextureDedupe: true,
      cameraFarLow: 380,
      cameraFarMed: 420,
      cameraFarHigh: 460,
      weatherParticleCapLow: 28,
      weatherParticleCapMed: 44,
      weatherParticleCapHigh: 64,
      ambientMotesCap: 24,
      propCullDistance: 72,
      detailCullDistance: 38,
      shadowCullDistance: 24,
      textureBudgetMb: 32,
    },
    budget: {
      targetFps: 45,
      maxPixelRatioLow: 0.68,
      maxPixelRatioMed: 0.8,
      maxPixelRatioHigh: 0.95,
      minAdaptiveDpr: 0.52,
      maxAnisotropy: 1,
      allowShadowsLow: false,
      allowShadowsMed: false,
      allowShadowsHigh: true,
      shadowMapSize: 512,
      shadowUpdateEveryNFrames: 16,
      shadowDistance: 24,
      allowRimLight: false,
      allowPmremEnv: false,
      allowAntialiasHigh: false,
      maxActivePointLights: 0,
      maxWorldLanternLights: 0,
      allowExteriorNormalMaps: true,
      allowSmallPropNormalMaps: false,
      convertRoughUntexturedToLambert: true,
      enableStaticBatching: true,
      enableTextureDedupe: true,
      cameraFarLow: 420,
      cameraFarMed: 480,
      cameraFarHigh: 540,
      weatherParticleCapLow: 38,
      weatherParticleCapMed: 64,
      weatherParticleCapHigh: 96,
      ambientMotesCap: 40,
      propCullDistance: 92,
      detailCullDistance: 48,
      shadowCullDistance: 32,
      textureBudgetMb: 48,
    },
    mid_mobile: {
      targetFps: 50,
      maxPixelRatioLow: 0.78,
      maxPixelRatioMed: 0.92,
      maxPixelRatioHigh: 1.15,
      minAdaptiveDpr: 0.62,
      maxAnisotropy: 2,
      allowShadowsLow: false,
      allowShadowsMed: true,
      allowShadowsHigh: true,
      shadowMapSize: 512,
      shadowUpdateEveryNFrames: 12,
      shadowDistance: 26,
      allowRimLight: true,
      allowPmremEnv: false,
      allowAntialiasHigh: false,
      maxActivePointLights: 1,
      maxWorldLanternLights: 1,
      allowExteriorNormalMaps: true,
      allowSmallPropNormalMaps: false,
      convertRoughUntexturedToLambert: false,
      enableStaticBatching: true,
      enableTextureDedupe: true,
      cameraFarLow: 480,
      cameraFarMed: 560,
      cameraFarHigh: 640,
      weatherParticleCapLow: 48,
      weatherParticleCapMed: 90,
      weatherParticleCapHigh: 140,
      ambientMotesCap: 65,
      propCullDistance: 120,
      detailCullDistance: 68,
      shadowCullDistance: 42,
      textureBudgetMb: 80,
    },
    flagship_mobile: {
      targetFps: 60,
      maxPixelRatioLow: 0.9,
      maxPixelRatioMed: 1.1,
      maxPixelRatioHigh: 1.35,
      minAdaptiveDpr: 0.72,
      maxAnisotropy: 4,
      allowShadowsLow: false,
      allowShadowsMed: true,
      allowShadowsHigh: true,
      shadowMapSize: 1024,
      shadowUpdateEveryNFrames: 8,
      shadowDistance: 28,
      allowRimLight: true,
      allowPmremEnv: false,
      allowAntialiasHigh: false,
      maxActivePointLights: 2,
      maxWorldLanternLights: 2,
      allowExteriorNormalMaps: true,
      allowSmallPropNormalMaps: true,
      convertRoughUntexturedToLambert: false,
      enableStaticBatching: true,
      enableTextureDedupe: true,
      cameraFarLow: 520,
      cameraFarMed: 620,
      cameraFarHigh: 720,
      weatherParticleCapLow: 60,
      weatherParticleCapMed: 120,
      weatherParticleCapHigh: 180,
      ambientMotesCap: 90,
      propCullDistance: 150,
      detailCullDistance: 90,
      shadowCullDistance: 55,
      textureBudgetMb: 128,
    },
    pc_standard: {
      targetFps: 60,
      maxPixelRatioLow: 0.95,
      maxPixelRatioMed: 1.2,
      maxPixelRatioHigh: 1.45,
      minAdaptiveDpr: 0.72,
      maxAnisotropy: 4,
      allowShadowsLow: false,
      allowShadowsMed: true,
      allowShadowsHigh: true,
      shadowMapSize: 1024,
      shadowUpdateEveryNFrames: 8,
      shadowDistance: 28,
      allowRimLight: true,
      allowPmremEnv: true,
      allowAntialiasHigh: true,
      maxActivePointLights: 3,
      maxWorldLanternLights: 2,
      allowExteriorNormalMaps: true,
      allowSmallPropNormalMaps: true,
      convertRoughUntexturedToLambert: false,
      enableStaticBatching: true,
      enableTextureDedupe: true,
      cameraFarLow: 540,
      cameraFarMed: 680,
      cameraFarHigh: 760,
      weatherParticleCapLow: 64,
      weatherParticleCapMed: 125,
      weatherParticleCapHigh: 200,
      ambientMotesCap: 110,
      propCullDistance: 180,
      detailCullDistance: 110,
      shadowCullDistance: 64,
      textureBudgetMb: 192,
    },
    pc_high: {
      targetFps: 60,
      maxPixelRatioLow: 1.0,
      maxPixelRatioMed: 1.3,
      maxPixelRatioHigh: 1.65,
      minAdaptiveDpr: 0.75,
      maxAnisotropy: 4,
      allowShadowsLow: false,
      allowShadowsMed: true,
      allowShadowsHigh: true,
      shadowMapSize: 2048,
      shadowUpdateEveryNFrames: 6,
      shadowDistance: 32,
      allowRimLight: true,
      allowPmremEnv: true,
      allowAntialiasHigh: true,
      maxActivePointLights: 4,
      maxWorldLanternLights: 3,
      allowExteriorNormalMaps: true,
      allowSmallPropNormalMaps: true,
      convertRoughUntexturedToLambert: false,
      enableStaticBatching: true,
      enableTextureDedupe: true,
      cameraFarLow: 580,
      cameraFarMed: 720,
      cameraFarHigh: 780,
      weatherParticleCapLow: 70,
      weatherParticleCapMed: 140,
      weatherParticleCapHigh: 220,
      ambientMotesCap: 130,
      propCullDistance: 220,
      detailCullDistance: 140,
      shadowCullDistance: 72,
      textureBudgetMb: 256,
    },
  };

  const chosen = profileMap[tier];
  _cachedProfile = {
    tier,
    brand,
    gpu,
    isAndroid,
    isMobile,
    isBudgetAndroid,
    isUltraBudgetAndroid,
    deviceMemoryGb,
    hardwareCores,
    screenMaxSide,
    cameraNear,
    ...chosen,
    maxAnisotropy: Math.min(chosen.maxAnisotropy, gpu.maxAnisotropy || 1),
  };

  return _cachedProfile;
}

/**
 * Helper returning the safe camera far clip plane for the given quality & profile.
 */
export function getOptimalCameraFar(
  profile: HardwareProfile,
  quality: GraphicsQualityMode,
): number {
  if (quality === 'low') return profile.cameraFarLow;
  if (quality === 'medium') return profile.cameraFarMed;
  return profile.cameraFarHigh;
}

/**
 * Helper returning the safe base pixel ratio clamped to hardware limits.
 */
export function getOptimalBasePixelRatio(
  profile: HardwareProfile,
  quality: GraphicsQualityMode,
  windowWidth: number,
): number {
  if (profile.tier === 'software_gl') return 1;
  const nativeDpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;
  let cap =
    quality === 'low'
      ? profile.maxPixelRatioLow
      : quality === 'medium'
        ? profile.maxPixelRatioMed
        : profile.maxPixelRatioHigh;
  if (!profile.isMobile && quality === 'high' && windowWidth < 960) {
    cap = Math.min(cap, 1.25);
  }
  return Math.max(profile.minAdaptiveDpr, Math.min(nativeDpr, cap));
}

// ============================================================================
// 2. MATERIAL DEDUPLICATOR & CANONICAL SHADER CACHE
// ============================================================================

function hashColor(c: THREE.Color | undefined): string {
  if (!c) return '-';
  return `${Math.round(c.r * 255)},${Math.round(c.g * 255)},${Math.round(c.b * 255)}`;
}

function hashTexture(t: THREE.Texture | null | undefined): string {
  if (!t) return '-';
  return `${t.uuid}:${t.repeat.x.toFixed(2)},${t.repeat.y.toFixed(2)}:${t.offset.x.toFixed(2)},${t.offset.y.toFixed(2)}:${t.colorSpace}`;
}

function buildMaterialSignature(mat: THREE.Material): string | null {
  // Never merge materials with custom shader hooks or user-mutated dynamic names
  if (mat.name && /__dyn|__unique|water|sky|glass_dyn|ember|glow_dyn|bobber/i.test(mat.name)) {
    return null;
  }
  const hasCustomCompile =
    mat.onBeforeCompile &&
    mat.onBeforeCompile !== THREE.Material.prototype.onBeforeCompile;
  if (hasCustomCompile) return null;

  const base = [
    mat.type,
    mat.side,
    mat.transparent ? 1 : 0,
    mat.opacity.toFixed(2),
    mat.depthWrite ? 1 : 0,
    mat.depthTest ? 1 : 0,
    mat.alphaTest.toFixed(2),
    mat.polygonOffset ? 1 : 0,
    mat.polygonOffsetFactor,
    mat.polygonOffsetUnits,
    mat.vertexColors ? 1 : 0,
    mat.blending,
    mat.toneMapped ? 1 : 0,
  ];

  if (mat instanceof THREE.MeshStandardMaterial) {
    base.push(
      hashColor(mat.color),
      mat.roughness.toFixed(2),
      mat.metalness.toFixed(2),
      hashColor(mat.emissive),
      mat.emissiveIntensity.toFixed(2),
      mat.flatShading ? 1 : 0,
      mat.envMapIntensity.toFixed(2),
      hashTexture(mat.map),
      hashTexture(mat.normalMap),
      mat.normalScale ? `${mat.normalScale.x.toFixed(2)},${mat.normalScale.y.toFixed(2)}` : '-',
      hashTexture(mat.roughnessMap),
      hashTexture(mat.metalnessMap),
      hashTexture(mat.emissiveMap),
      hashTexture(mat.aoMap),
    );
    return base.join('|');
  }

  if (mat instanceof THREE.MeshLambertMaterial) {
    base.push(
      hashColor(mat.color),
      hashColor(mat.emissive),
      mat.emissiveIntensity.toFixed(2),
      mat.flatShading ? 1 : 0,
      hashTexture(mat.map),
      hashTexture(mat.emissiveMap),
    );
    return base.join('|');
  }

  if (mat instanceof THREE.MeshBasicMaterial) {
    base.push(
      hashColor(mat.color),
      hashTexture(mat.map),
      mat.fog ? 1 : 0,
    );
    return base.join('|');
  }

  return null;
}

/**
 * Replaces structurally identical materials inside `root` with shared canonical instances.
 * Cuts WebGL shader program switches, uniform uploads, and VRAM usage dramatically.
 */
export function deduplicateMaterials(
  root: THREE.Object3D,
  options?: {
    skipSet?: Set<THREE.Object3D>;
    skipAnimatedMaterials?: Set<THREE.Material>;
    disposeUnused?: boolean;
  },
): MaterialDedupeStats {
  const skipSet = options?.skipSet;
  const skipMats = options?.skipAnimatedMaterials;
  const canonical = new Map<string, THREE.Material>();
  const beforeSet = new Set<string>();
  const afterSet = new Set<string>();
  const unusedCandidates = new Set<THREE.Material>();

  let meshesVisited = 0;
  let materialsReplaced = 0;

  const resolveMat = (m: THREE.Material): THREE.Material => {
    beforeSet.add(m.uuid);
    if (skipMats?.has(m)) {
      afterSet.add(m.uuid);
      return m;
    }
    const sig = buildMaterialSignature(m);
    if (!sig) {
      afterSet.add(m.uuid);
      return m;
    }
    const existing = canonical.get(sig);
    if (existing) {
      if (existing !== m) {
        materialsReplaced++;
        unusedCandidates.add(m);
      }
      afterSet.add(existing.uuid);
      return existing;
    }
    canonical.set(sig, m);
    afterSet.add(m.uuid);
    return m;
  };

  const visit = (obj: THREE.Object3D) => {
    if (skipSet?.has(obj)) return;
    if ((obj as THREE.Mesh).isMesh) {
      const mesh = obj as THREE.Mesh;
      meshesVisited++;
      if (Array.isArray(mesh.material)) {
        let changed = false;
        const next = mesh.material.map((m) => {
          const r = resolveMat(m);
          if (r !== m) changed = true;
          return r;
        });
        if (changed) mesh.material = next;
      } else if (mesh.material) {
        const r = resolveMat(mesh.material);
        if (r !== mesh.material) mesh.material = r;
      }
    }
    for (let i = 0; i < obj.children.length; i++) {
      visit(obj.children[i]);
    }
  };

  visit(root);

  if (options?.disposeUnused) {
    for (const m of unusedCandidates) {
      if (!afterSet.has(m.uuid)) {
        m.dispose();
      }
    }
  }

  return {
    meshesVisited,
    uniqueMaterialsBefore: beforeSet.size,
    uniqueMaterialsAfter: afterSet.size,
    materialsReplaced,
    duplicateBytesSavedEst: materialsReplaced * 4096,
  };
}

// ============================================================================
// 3. COPLANAR Z-FIGHTING ELIMINATOR & TRANSPARENT DEPTH SORTER
// ============================================================================

const _tmpBox = new THREE.Box3();
const _tmpSize = new THREE.Vector3();
const _tmpCenter = new THREE.Vector3();

interface FlatHorizontalEntry {
  mesh: THREE.Mesh;
  topY: number;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  area: number;
  thickness: number;
}

function isFlatDecalCandidate(
  mesh: THREE.Mesh,
  size: THREE.Vector3,
): boolean {
  const mat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
  if (!mat) return false;
  // Thin horizontal sheet (rugs, shadows, decals, puddles, welcome mats, ice patches, floor plates)
  const isThinY = size.y <= 0.08 && Math.min(size.x, size.z) >= 0.28;
  // Thin vertical plane (paintings, posters, TV screens, map signs, mirrors)
  const isThinZ = size.z <= 0.09 && Math.min(size.x, size.y) >= 0.25;
  const isThinX = size.x <= 0.09 && Math.min(size.z, size.y) >= 0.25;
  if (mat.polygonOffset) return false;
  if (isThinY || isThinZ || isThinX) {
    const isShadowOrDecal =
      mat.transparent ||
      mat.depthWrite === false ||
      /rug|mat|shadow|decal|helipad|poster|paint|screen|map|dial|sign|puddle/i.test(
        `${mesh.name} ${mat.name}`,
      );
    return isShadowOrDecal || size.y <= 0.045;
  }
  return false;
}

function overlapsXZ(a: FlatHorizontalEntry, b: FlatHorizontalEntry, eps = 0.06): boolean {
  return (
    a.minX < b.maxX - eps &&
    a.maxX > b.minX + eps &&
    a.minZ < b.maxZ - eps &&
    a.maxZ > b.minZ + eps
  );
}

/**
 * Automatically detects & fixes Z-fighting hazards across worlds, boats, shops & mansion floors:
 *  - Enables safe staggered `polygonOffset` on thin rugs, decals, contact shadows, puddles & wall art
 *  - Forces `depthWrite = false` on semi-transparent glass/foam/glow/shadow overlays
 *  - Assigns deterministic `renderOrder` so overlays never flicker against floors or water
 *  - Micro-nudges truly coplanar overlapping horizontal thin slabs when their top faces match within 4mm
 */
export function fixCoplanarZFighting(
  root: THREE.Object3D,
  options?: {
    skipSet?: Set<THREE.Object3D>;
    isBudgetDepthBuffer?: boolean;
  },
): ZFightFixStats {
  const skipSet = options?.skipSet;
  const budgetDepth = options?.isBudgetDepthBuffer ?? false;
  const stats: ZFightFixStats = {
    meshesVisited: 0,
    transparentFixed: 0,
    polygonOffsetApplied: 0,
    coplanarNudged: 0,
    depthWriteDisabled: 0,
    renderOrderAssigned: 0,
  };

  root.updateMatrixWorld(true);
  const horizontalEntries: FlatHorizontalEntry[] = [];
  const clonedForOffset = new WeakSet<THREE.Material>();

  const applyOffset = (mesh: THREE.Mesh, factor: number, units: number) => {
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    let didAny = false;
    const out = mats.map((m) => {
      if (!m) return m;
      if (m.polygonOffset && m.polygonOffsetFactor <= factor) return m;
      // Avoid polluting a shared structural material (like a wall or hull) with decal offset
      if (!clonedForOffset.has(m)) {
        const clone = m.clone();
        clone.polygonOffset = true;
        clone.polygonOffsetFactor = factor;
        clone.polygonOffsetUnits = units;
        clonedForOffset.add(clone);
        didAny = true;
        return clone;
      }
      m.polygonOffset = true;
      m.polygonOffsetFactor = Math.min(m.polygonOffsetFactor, factor);
      m.polygonOffsetUnits = Math.min(m.polygonOffsetUnits, units);
      didAny = true;
      return m;
    });
    if (didAny) {
      mesh.material = Array.isArray(mesh.material) ? out : out[0];
      stats.polygonOffsetApplied++;
    }
  };

  const visit = (obj: THREE.Object3D) => {
    if (skipSet?.has(obj)) return;
    if ((obj as THREE.Mesh).isMesh && !(obj as THREE.InstancedMesh).isInstancedMesh) {
      const mesh = obj as THREE.Mesh;
      stats.meshesVisited++;
      const geo = mesh.geometry;
      if (!geo || !geo.attributes.position) return;

      if (!geo.boundingBox) geo.computeBoundingBox();
      if (!geo.boundingBox) return;

      _tmpBox.copy(geo.boundingBox).applyMatrix4(mesh.matrixWorld);
      _tmpBox.getSize(_tmpSize);
      _tmpBox.getCenter(_tmpCenter);

      const matList = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      const primary = matList[0];
      if (!primary) return;

      // 1) Ensure transparent glass, shadows, glow, foam & decals never write corrupt depth
      const isTransparentOverlay =
        primary.transparent &&
        primary.opacity < 0.96 &&
        primary.alphaTest <= 0.01 &&
        !/water/i.test(`${mesh.name} ${primary.name}`);

      if (isTransparentOverlay) {
        if (primary.depthWrite) {
          primary.depthWrite = false;
          stats.depthWriteDisabled++;
        }
        if (mesh.renderOrder === 0) {
          // Contact shadows at order 1, transparent glass at order 3
          const isShadow = primary.opacity <= 0.65 && _tmpSize.y <= 0.08;
          mesh.renderOrder = isShadow ? 1 : 3;
          stats.renderOrderAssigned++;
        }
        stats.transparentFixed++;
      }

      // 2) Thin horizontal or vertical decals get crisp negative polygonOffset
      if (isFlatDecalCandidate(mesh, _tmpSize)) {
        const factor = budgetDepth ? -2 : -1;
        const units = budgetDepth ? -3 : -1;
        applyOffset(mesh, factor, units);
      }

      // 3) Collect flat horizontal slabs for pairwise coplanar overlap inspection
      if (
        _tmpSize.y <= 0.35 &&
        _tmpSize.x >= 0.4 &&
        _tmpSize.z >= 0.4 &&
        _tmpSize.x <= 40 &&
        _tmpSize.z <= 40 &&
        mesh.matrixAutoUpdate === false
      ) {
        horizontalEntries.push({
          mesh,
          topY: _tmpBox.max.y,
          minX: _tmpBox.min.x,
          maxX: _tmpBox.max.x,
          minZ: _tmpBox.min.z,
          maxZ: _tmpBox.max.z,
          area: _tmpSize.x * _tmpSize.z,
          thickness: _tmpSize.y,
        });
      }
    }
    for (let i = 0; i < obj.children.length; i++) {
      visit(obj.children[i]);
    }
  };

  visit(root);

  // Pairwise coplanar check on static horizontal surfaces sorted by topY
  if (horizontalEntries.length > 1) {
    horizontalEntries.sort((a, b) => a.topY - b.topY);
    const yTol = budgetDepth ? 0.009 : 0.004;
    const nudgeStep = budgetDepth ? 0.012 : 0.006;

    for (let i = 0; i < horizontalEntries.length; i++) {
      const a = horizontalEntries[i];
      for (let j = i + 1; j < horizontalEntries.length; j++) {
        const b = horizontalEntries[j];
        if (b.topY - a.topY > yTol) break;
        if (!overlapsXZ(a, b)) continue;
        // Smaller overlay slab sits slightly higher than the supporting bigger slab
        const overlay = a.area <= b.area ? a : b;
        const base = a.area <= b.area ? b : a;
        if (overlay.mesh.parent === base.mesh.parent || Math.abs(overlay.topY - base.topY) <= yTol) {
          overlay.mesh.position.y += nudgeStep;
          overlay.topY += nudgeStep;
          overlay.mesh.updateMatrix();
          overlay.mesh.updateMatrixWorld(true);
          applyOffset(overlay.mesh, budgetDepth ? -2 : -1, budgetDepth ? -2 : -1);
          stats.coplanarNudged++;
        }
      }
    }
  }

  return stats;
}

// ============================================================================
// 4. BUDGET ANDROID MATERIAL DOWNGRADER (MALI-G52 / POWERVR / UNISOC / ADRENO)
// ============================================================================

const _originalMaterialMap = new WeakMap<THREE.Mesh, THREE.Material | THREE.Material[]>();
const _lambertCache = new Map<string, THREE.MeshLambertMaterial>();

function makeBudgetLambertFromStandard(
  src: THREE.MeshStandardMaterial,
): THREE.MeshLambertMaterial {
  const key = [
    hashColor(src.color),
    hashColor(src.emissive),
    src.emissiveIntensity.toFixed(2),
    src.side,
    src.transparent ? 1 : 0,
    src.opacity.toFixed(2),
    src.depthWrite ? 1 : 0,
    src.polygonOffset ? 1 : 0,
    src.polygonOffsetFactor,
    src.polygonOffsetUnits,
    src.vertexColors ? 1 : 0,
    src.flatShading ? 1 : 0,
    hashTexture(src.map),
  ].join('|');

  const cached = _lambertCache.get(key);
  if (cached) return cached;

  const lam = new THREE.MeshLambertMaterial({
    color: src.color.clone(),
    emissive: src.emissive.clone(),
    emissiveIntensity: src.emissiveIntensity,
    map: src.map,
    transparent: src.transparent,
    opacity: src.opacity,
    alphaTest: src.alphaTest,
    depthWrite: src.depthWrite,
    depthTest: src.depthTest,
    side: src.side,
    polygonOffset: src.polygonOffset,
    polygonOffsetFactor: src.polygonOffsetFactor,
    polygonOffsetUnits: src.polygonOffsetUnits,
    vertexColors: src.vertexColors,
    flatShading: src.flatShading,
    fog: src.fog,
  });
  lam.name = src.name;
  _lambertCache.set(key, lam);
  return lam;
}

/**
 * Applies hardware-calibrated fragment shader optimizations for budget Android GPUs.
 *  - Converts untextured matte MeshStandardMaterial props -> MeshLambertMaterial (~3x faster fragment shader!)
 *  - Strips normalMaps on small clutter / ultra-budget devices while keeping hero surfaces crisp
 *  - Zeroes expensive envMapIntensity lookups on mobile GPUs without PMREM
 *  - Trims unnecessary castShadow flags on tiny decorative meshes
 */
export function applyBudgetMaterialProfile(
  root: THREE.Object3D,
  profile: HardwareProfile,
  options?: {
    skipSet?: Set<THREE.Object3D>;
    preserveNormalMapMaterials?: Set<THREE.Material>;
    keepHeroShadows?: boolean;
  },
): BudgetMaterialStats {
  const skipSet = options?.skipSet;
  const preserveNormals = options?.preserveNormalMapMaterials;
  const stats: BudgetMaterialStats = {
    meshesVisited: 0,
    lambertConverted: 0,
    normalMapsStripped: 0,
    envIntensityZeroed: 0,
    shadowsTrimmed: 0,
    anisotropyClamped: 0,
  };

  if (!profile.isMobile && profile.tier !== 'software_gl') {
    return stats;
  }

  const visit = (obj: THREE.Object3D) => {
    if (skipSet?.has(obj)) return;
    if ((obj as THREE.Mesh).isMesh) {
      const mesh = obj as THREE.Mesh;
      stats.meshesVisited++;
      const geo = mesh.geometry;

      // Measure approximate world diagonal to skip shadows & normalMaps on tiny distant details
      let approxSize = 1.5;
      if (geo) {
        if (!geo.boundingSphere) geo.computeBoundingSphere();
        if (geo.boundingSphere) {
          approxSize =
            geo.boundingSphere.radius *
            2 *
            Math.max(Math.abs(mesh.scale.x), Math.abs(mesh.scale.y), Math.abs(mesh.scale.z));
        }
      }

      // Trim shadows on tiny decorative props or completely on shadow-less budget tiers
      if (mesh.castShadow) {
        if (
          profile.isUltraBudgetAndroid ||
          (!options?.keepHeroShadows && approxSize < 0.75)
        ) {
          mesh.castShadow = false;
          stats.shadowsTrimmed++;
        }
      }

      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      let replaced = false;
      const nextMats = mats.map((m) => {
        if (!(m instanceof THREE.MeshStandardMaterial)) return m;

        const hasCustomShader =
          m.onBeforeCompile &&
          m.onBeforeCompile !== THREE.Material.prototype.onBeforeCompile;
        if (hasCustomShader) return m;

        // Zero PMREM envMapIntensity lookups on mobile GPUs without environment cubemap
        if (!profile.allowPmremEnv && m.envMapIntensity > 0) {
          m.envMapIntensity = 0;
          stats.envIntensityZeroed++;
        }

        // Clamp texture anisotropy
        if (m.map && m.map.anisotropy > profile.maxAnisotropy) {
          m.map.anisotropy = profile.maxAnisotropy;
          m.map.needsUpdate = true;
          stats.anisotropyClamped++;
        }
        if (m.normalMap && m.normalMap.anisotropy > profile.maxAnisotropy) {
          m.normalMap.anisotropy = profile.maxAnisotropy;
          m.normalMap.needsUpdate = true;
        }

        // Strip expensive normalMaps on ultra-budget GPUs or small clutter meshes
        const shouldStripNormal =
          Boolean(m.normalMap) &&
          !preserveNormals?.has(m) &&
          (!profile.allowExteriorNormalMaps ||
            (!profile.allowSmallPropNormalMaps && approxSize < 1.25));

        if (shouldStripNormal) {
          m.normalMap = null;
          m.needsUpdate = true;
          stats.normalMapsStripped++;
        }

        // Convert simple matte MeshStandardMaterial props -> ultra-fast MeshLambertMaterial
        const isSimpleMatte =
          profile.convertRoughUntexturedToLambert &&
          !m.normalMap &&
          !m.roughnessMap &&
          !m.metalnessMap &&
          !m.emissiveMap &&
          !m.aoMap &&
          !m.transparent &&
          m.metalness <= 0.22 &&
          m.roughness >= 0.55;

        if (isSimpleMatte && !preserveNormals?.has(m)) {
          replaced = true;
          stats.lambertConverted++;
          return makeBudgetLambertFromStandard(m);
        }

        return m;
      });

      if (replaced) {
        if (!_originalMaterialMap.has(mesh)) {
          _originalMaterialMap.set(mesh, mesh.material);
        }
        mesh.material = Array.isArray(mesh.material) ? nextMats : nextMats[0];
      }
    }

    for (let i = 0; i < obj.children.length; i++) {
      visit(obj.children[i]);
    }
  };

  visit(root);
  return stats;
}

// ============================================================================
// 5. STATIC GEOMETRY BATCHER (SLASHES DRAW CALLS ON BUILDINGS, BOATS & SHOPS)
// ============================================================================

function normalizeGeometryForMerge(
  source: THREE.BufferGeometry,
  worldMatrix: THREE.Matrix4,
): THREE.BufferGeometry | null {
  if (!source.attributes.position || source.attributes.position.count === 0) {
    return null;
  }

  let g = source.index ? source.toNonIndexed() : source.clone();

  // Keep only core compatible attributes: position, normal, uv
  const attrNames = Object.keys(g.attributes);
  for (let i = 0; i < attrNames.length; i++) {
    const name = attrNames[i];
    if (name !== 'position' && name !== 'normal' && name !== 'uv') {
      g.deleteAttribute(name);
    }
  }

  g.applyMatrix4(worldMatrix);

  if (!g.attributes.normal) {
    g.computeVertexNormals();
  }

  if (!g.attributes.uv) {
    const count = g.attributes.position.count;
    g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(count * 2), 2));
  }

  // Reject any geometry with NaN coordinates so a single corrupt shape never poisons a batch
  const posArr = g.attributes.position.array as Float32Array;
  for (let i = 0; i < posArr.length; i++) {
    if (!Number.isFinite(posArr[i])) {
      g.dispose();
      return null;
    }
  }

  return g;
}

function getBatchBucketKey(mesh: THREE.Mesh): string | null {
  if (Array.isArray(mesh.material)) return null;
  const mat = mesh.material;
  if (!mat) return null;
  if (mat.transparent) return null; // Preserve painter's sorting order for glass/water/decals
  const hasCustomCompile =
    mat.onBeforeCompile &&
    mat.onBeforeCompile !== THREE.Material.prototype.onBeforeCompile;
  if (hasCustomCompile) return null;

  return [
    mat.uuid,
    mesh.castShadow ? 1 : 0,
    mesh.receiveShadow ? 1 : 0,
    mesh.renderOrder,
    mesh.layers.mask,
  ].join(':');
}

/**
 * Safely merges static non-transparent sibling meshes inside a `THREE.Group` that share
 * the exact same material, shadow flags, and renderOrder.
 * Ideal for railings, window mullions, baseboards, boat struts, shop posts, and fences!
 */
export function batchStaticGroupByMaterial(
  targetGroup: THREE.Group,
  options?: {
    skipSet?: Set<THREE.Object3D>;
    minMeshesPerBucket?: number;
    maxVerticesPerBatch?: number;
    disposeSourceGeometries?: boolean;
  },
): BatchGroupStats {
  const skipSet = options?.skipSet;
  const minPerBucket = options?.minMeshesPerBucket ?? 2;
  const maxVerts = options?.maxVerticesPerBatch ?? 48000;
  const disposeSource = options?.disposeSourceGeometries ?? false;

  const stats: BatchGroupStats = {
    groupsScanned: 1,
    bucketsMerged: 0,
    sourceMeshesRemoved: 0,
    mergedMeshesCreated: 0,
    drawCallsSaved: 0,
    skippedMeshes: 0,
  };

  targetGroup.updateMatrixWorld(true);
  const invRoot = new THREE.Matrix4().copy(targetGroup.matrixWorld).invert();

  const buckets = new Map<
    string,
    {
      material: THREE.Material;
      castShadow: boolean;
      receiveShadow: boolean;
      renderOrder: number;
      meshes: THREE.Mesh[];
      totalVerts: number;
    }
  >();

  const collect = (obj: THREE.Object3D) => {
    if (obj !== targetGroup && skipSet?.has(obj)) return;
    if ((obj as THREE.Mesh).isMesh) {
      const mesh = obj as THREE.Mesh;
      if (
        (mesh as THREE.InstancedMesh).isInstancedMesh ||
        (mesh as THREE.SkinnedMesh).isSkinnedMesh ||
        !mesh.visible ||
        mesh.children.length > 0 ||
        !mesh.geometry ||
        !mesh.geometry.attributes.position
      ) {
        stats.skippedMeshes++;
      } else {
        const key = getBatchBucketKey(mesh);
        if (!key) {
          stats.skippedMeshes++;
        } else {
          const verts = mesh.geometry.index
            ? mesh.geometry.index.count
            : mesh.geometry.attributes.position.count;
          if (verts > maxVerts) {
            stats.skippedMeshes++;
          } else {
            let bucket = buckets.get(key);
            if (!bucket) {
              bucket = {
                material: mesh.material as THREE.Material,
                castShadow: mesh.castShadow,
                receiveShadow: mesh.receiveShadow,
                renderOrder: mesh.renderOrder,
                meshes: [],
                totalVerts: 0,
              };
              buckets.set(key, bucket);
            }
            if (bucket.totalVerts + verts <= maxVerts) {
              bucket.meshes.push(mesh);
              bucket.totalVerts += verts;
            } else {
              stats.skippedMeshes++;
            }
          }
        }
      }
    }
    for (let i = 0; i < obj.children.length; i++) {
      collect(obj.children[i]);
    }
  };

  collect(targetGroup);

  const relMat = new THREE.Matrix4();
  for (const bucket of buckets.values()) {
    if (bucket.meshes.length < minPerBucket) continue;

    const geosToMerge: THREE.BufferGeometry[] = [];
    const mergedSourceMeshes: THREE.Mesh[] = [];

    for (let i = 0; i < bucket.meshes.length; i++) {
      const m = bucket.meshes[i];
      // Verify all ancestors up to targetGroup are currently visible
      let allVisible = true;
      let p: THREE.Object3D | null = m;
      while (p && p !== targetGroup) {
        if (!p.visible) {
          allVisible = false;
          break;
        }
        p = p.parent;
      }
      if (!allVisible) {
        stats.skippedMeshes++;
        continue;
      }
      relMat.multiplyMatrices(invRoot, m.matrixWorld);
      const norm = normalizeGeometryForMerge(m.geometry, relMat);
      if (!norm) {
        stats.skippedMeshes++;
        continue;
      }
      geosToMerge.push(norm);
      mergedSourceMeshes.push(m);
    }

    if (geosToMerge.length < minPerBucket) {
      for (const g of geosToMerge) g.dispose();
      continue;
    }

    const merged = mergeGeometries(geosToMerge, false);
    for (const g of geosToMerge) g.dispose();
    if (!merged) continue;

    merged.computeBoundingBox();
    merged.computeBoundingSphere();

    const batchMesh = new THREE.Mesh(merged, bucket.material);
    batchMesh.name = `__static_batch_${stats.bucketsMerged}`;
    batchMesh.castShadow = bucket.castShadow;
    batchMesh.receiveShadow = bucket.receiveShadow;
    batchMesh.renderOrder = bucket.renderOrder;
    batchMesh.matrixAutoUpdate = false;
    batchMesh.updateMatrix();
    targetGroup.add(batchMesh);

    for (const srcMesh of mergedSourceMeshes) {
      srcMesh.parent?.remove(srcMesh);
      if (disposeSource) {
        srcMesh.geometry?.dispose();
      }
      stats.sourceMeshesRemoved++;
    }

    stats.bucketsMerged++;
    stats.mergedMeshesCreated++;
    stats.drawCallsSaved += mergedSourceMeshes.length - 1;
  }

  return stats;
}

// ============================================================================
// 6. SHADOW FRUSTUM TEXEL SNAPPER (ZERO SHADOW SHIMMERING WHEN WALKING)
// ============================================================================

const _snapLightDir = new THREE.Vector3();
const _snapRight = new THREE.Vector3();
const _snapUp = new THREE.Vector3();
const _snapWorldUp = new THREE.Vector3(0, 1, 0);
const _snapTarget = new THREE.Vector3();

/**
 * Snaps directional sun shadow camera target to exact shadow-map texel grid steps.
 * Eliminates distracting shimmering/crawling shadow edges on terrain, docks, and roofs!
 */
export function snapShadowCameraToTexels(
  sunLight: THREE.DirectionalLight,
  focusX: number,
  focusY: number,
  focusZ: number,
  sunOffsetX: number,
  sunOffsetY: number,
  sunOffsetZ: number,
): void {
  const cam = sunLight.shadow.camera;
  const mapRes = Math.max(128, sunLight.shadow.mapSize.x || 512);
  const frustumWidth = Math.max(1, cam.right - cam.left);
  const worldUnitsPerTexel = frustumWidth / mapRes;

  _snapLightDir.set(sunOffsetX, sunOffsetY, sunOffsetZ).normalize();
  if (Math.abs(_snapLightDir.y) > 0.98) {
    _snapRight.set(1, 0, 0);
  } else {
    _snapRight.crossVectors(_snapWorldUp, _snapLightDir).normalize();
  }
  _snapUp.crossVectors(_snapLightDir, _snapRight).normalize();

  _snapTarget.set(focusX, focusY, focusZ);
  const rx = Math.round(_snapTarget.dot(_snapRight) / worldUnitsPerTexel) * worldUnitsPerTexel;
  const ry = Math.round(_snapTarget.dot(_snapUp) / worldUnitsPerTexel) * worldUnitsPerTexel;
  const rz = _snapTarget.dot(_snapLightDir);

  const snappedX = _snapRight.x * rx + _snapUp.x * ry + _snapLightDir.x * rz;
  const snappedY = _snapRight.y * rx + _snapUp.y * ry + _snapLightDir.y * rz;
  const snappedZ = _snapRight.z * rx + _snapUp.z * ry + _snapLightDir.z * rz;

  sunLight.target.position.set(snappedX, snappedY, snappedZ);
  sunLight.position.set(
    snappedX + sunOffsetX,
    snappedY + sunOffsetY,
    snappedZ + sunOffsetZ,
  );
  sunLight.target.updateMatrixWorld();
  sunLight.updateMatrixWorld();
}

// ============================================================================
// 7. ADAPTIVE FRAME PACER & THERMAL THROTTLE GOVERNOR
// ============================================================================

/**
 * Smooth, hysteresis-guarded frame pacer that stabilizes 40–60 FPS on budget Android
 * devices (Realme, Samsung, Oppo, Redmi, Tecno, Infinix, Itel, OnePlus) without
 * oscillating pixel ratio every frame.
 */
export class BudgetFrameGovernor {
  private readonly profile: HardwareProfile;
  private readonly ringMs: Float32Array;
  private readonly ringCap: number;
  private ringIdx = 0;
  private ringFilled = 0;
  private scratchSorted: Float32Array;

  private emaMs = 16.6;
  private dprScale = 1.0;
  private lastAdjustMs = 0;
  private consecutiveSlowWindows = 0;
  private consecutiveFastWindows = 0;
  private thermalThrottled = false;

  private shadowStride: number;
  private particleFactor = 1.0;
  private cullDistanceFactor = 1.0;

  constructor(profile: HardwareProfile) {
    this.profile = profile;
    this.ringCap = profile.isBudgetAndroid ? 28 : profile.isMobile ? 36 : 48;
    this.ringMs = new Float32Array(this.ringCap);
    this.scratchSorted = new Float32Array(this.ringCap);
    this.shadowStride = profile.shadowUpdateEveryNFrames;
  }

  reset(): void {
    this.ringIdx = 0;
    this.ringFilled = 0;
    this.emaMs = 16.6;
    this.dprScale = 1.0;
    this.consecutiveSlowWindows = 0;
    this.consecutiveFastWindows = 0;
    this.thermalThrottled = false;
    this.shadowStride = this.profile.shadowUpdateEveryNFrames;
    this.particleFactor = 1.0;
    this.cullDistanceFactor = 1.0;
  }

  /**
   * Feed raw frame delta in milliseconds. Returns `true` if caller should re-apply DPR.
   */
  recordFrame(dtMs: number, nowMs: number): boolean {
    if (dtMs <= 0 || dtMs > 250 || !Number.isFinite(dtMs)) return false;

    this.ringMs[this.ringIdx] = dtMs;
    this.ringIdx = (this.ringIdx + 1) % this.ringCap;
    if (this.ringFilled < this.ringCap) this.ringFilled++;

    // Fast EMA for responsive thermal spike detection
    const alpha = dtMs > this.emaMs ? 0.14 : 0.06;
    this.emaMs += (dtMs - this.emaMs) * alpha;

    if (this.ringFilled < this.ringCap) return false;
    // Cooldown prevents rapid DPR thrashing & screen flicker
    const cooldownMs = this.profile.isBudgetAndroid ? 850 : 1200;
    if (nowMs - this.lastAdjustMs < cooldownMs) return false;

    let sum = 0;
    for (let i = 0; i < this.ringCap; i++) {
      const v = this.ringMs[i];
      sum += v;
      this.scratchSorted[i] = v;
    }
    this.scratchSorted.sort();
    const avgMs = sum / this.ringCap;
    const p95Ms = this.scratchSorted[Math.min(this.ringCap - 1, Math.floor(this.ringCap * 0.95))];

    // Target 40+ FPS budget (25.0ms/frame); react at 22.8ms on mobile so we stay ABOVE 40 FPS!
    const targetBudgetMs = 1000 / Math.max(30, this.profile.targetFps);
    const dropThresholdMs = this.profile.isBudgetAndroid
      ? Math.max(21.5, targetBudgetMs - 0.8)
      : this.profile.isMobile
        ? 22.0
        : 27.5;
    const recoverThresholdMs = this.profile.isBudgetAndroid ? 16.5 : 17.5;

    let dprChanged = false;
    const prevScale = this.dprScale;

    if (avgMs > dropThresholdMs || p95Ms > dropThresholdMs + 10.5) {
      this.consecutiveSlowWindows++;
      this.consecutiveFastWindows = 0;
      const step = avgMs > 34 ? 0.14 : avgMs > 27 ? 0.09 : 0.06;
      const minScale = this.profile.isBudgetAndroid ? 0.62 : this.profile.isMobile ? 0.68 : 0.75;
      this.dprScale = Math.max(minScale, this.dprScale - step);

      if (this.consecutiveSlowWindows >= 2) {
        this.thermalThrottled = true;
        this.shadowStride = Math.min(30, this.profile.shadowUpdateEveryNFrames + 8);
        this.particleFactor = Math.max(0.45, this.particleFactor - 0.18);
        this.cullDistanceFactor = Math.max(0.68, this.cullDistanceFactor - 0.1);
      }
      this.lastAdjustMs = nowMs;
      dprChanged = Math.abs(this.dprScale - prevScale) >= 0.02;
    } else if (avgMs < recoverThresholdMs && p95Ms < recoverThresholdMs + 5.5) {
      this.consecutiveFastWindows++;
      this.consecutiveSlowWindows = 0;
      if (this.consecutiveFastWindows >= 2) {
        this.dprScale = Math.min(1.0, this.dprScale + 0.045);
        this.particleFactor = Math.min(1.0, this.particleFactor + 0.1);
        this.cullDistanceFactor = Math.min(1.0, this.cullDistanceFactor + 0.06);
        if (this.consecutiveFastWindows >= 4) {
          this.thermalThrottled = false;
          this.shadowStride = this.profile.shadowUpdateEveryNFrames;
        }
        this.lastAdjustMs = nowMs;
        dprChanged = Math.abs(this.dprScale - prevScale) >= 0.02;
      }
    } else {
      this.consecutiveSlowWindows = 0;
      this.consecutiveFastWindows = 0;
    }

    return dprChanged;
  }

  getDprScale(): number {
    return this.dprScale;
  }

  getShadowStride(): number {
    return this.shadowStride;
  }

  getParticleFactor(): number {
    return this.particleFactor;
  }

  getCullDistanceFactor(): number {
    return this.cullDistanceFactor;
  }

  getState(): FrameGovernorState {
    const avgMs = this.ringFilled > 0 ? this.emaMs : 16.6;
    return {
      avgFrameMs: avgMs,
      p95FrameMs: this.scratchSorted[Math.max(0, Math.floor(this.ringFilled * 0.95))] || avgMs,
      instantFps: Math.round(1000 / Math.max(1, avgMs)),
      avgFps: Math.round(1000 / Math.max(1, this.emaMs)),
      dprScale: this.dprScale,
      thermalThrottled: this.thermalThrottled,
      shadowStride: this.shadowStride,
      particleFactor: this.particleFactor,
      cullDistanceFactor: this.cullDistanceFactor,
      lastAdjustTimeMs: this.lastAdjustMs,
    };
  }
}

// ============================================================================
// 8. ZERO-GC SPATIAL DISTANCE CULLER (WITH HYSTERESIS TO PREVENT POP-IN FLICKER)
// ============================================================================

interface CullEntry {
  object: THREE.Object3D;
  x: number;
  z: number;
  hideDistSq: number;
  showDistSq: number;
  baseVisible: boolean;
  isShadowOnly?: boolean;
}

/**
 * Lightweight zero-allocation distance culler for outdoor world props, lanterns,
 * buildings, and shadows. Hysteresis band keeps objects from flickering on borders.
 */
export class DistanceCuller {
  private entries: CullEntry[] = [];
  private cursor = 0;

  clear(): void {
    this.entries.length = 0;
    this.cursor = 0;
  }

  register(
    object: THREE.Object3D,
    x: number,
    z: number,
    cullDistance: number,
    hysteresisRatio = 0.12,
  ): void {
    const showD = Math.max(6, cullDistance * (1 - hysteresisRatio));
    const hideD = Math.max(showD + 2, cullDistance);
    this.entries.push({
      object,
      x,
      z,
      hideDistSq: hideD * hideD,
      showDistSq: showD * showD,
      baseVisible: object.visible,
    });
  }

  /**
   * Updates all or a sliced chunk of registered objects against camera/player (px, pz).
   * Zero object allocations!
   */
  update(
    px: number,
    pz: number,
    distanceFactor = 1.0,
    maxPerTick = 64,
  ): void {
    const len = this.entries.length;
    if (len === 0) return;

    const scaleSq = distanceFactor * distanceFactor;
    const count = Math.min(len, maxPerTick);

    for (let k = 0; k < count; k++) {
      const e = this.entries[this.cursor];
      this.cursor = (this.cursor + 1) % len;
      if (!e.baseVisible) continue;

      const dx = e.x - px;
      const dz = e.z - pz;
      const dSq = dx * dx + dz * dz;

      if (e.object.visible) {
        if (dSq > e.hideDistSq * scaleSq) {
          e.object.visible = false;
        }
      } else {
        if (dSq < e.showDistSq * scaleSq) {
          e.object.visible = true;
        }
      }
    }
  }

  count(): number {
    return this.entries.length;
  }
}

// ============================================================================
// 9. POINT LIGHT BUDGET MANAGER (PREVENTS MOBILE FRAGMENT-LOOP STALLS)
// ============================================================================

interface TrackedPointLight {
  light: THREE.PointLight;
  baseIntensity: number;
  x: number;
  y: number;
  z: number;
  priority: number;
}

/**
 * Keeps only the closest N dynamic PointLights enabled per hardware tier so
 * budget Android Mali/PowerVR/Adreno GPUs never run multi-light PBR loops on every pixel.
 */
export function applyPointLightBudget(
  lights: THREE.PointLight[],
  maxActive: number,
  px: number,
  pz: number,
): number {
  if (lights.length === 0) return 0;
  if (maxActive <= 0) {
    for (let i = 0; i < lights.length; i++) {
      lights[i].intensity = 0;
      lights[i].visible = false;
    }
    return 0;
  }

  const scored: { idx: number; distSq: number }[] = [];
  for (let i = 0; i < lights.length; i++) {
    const l = lights[i];
    const dx = l.position.x - px;
    const dz = l.position.z - pz;
    scored.push({ idx: i, distSq: dx * dx + dz * dz });
  }
  scored.sort((a, b) => a.distSq - b.distSq);

  let enabled = 0;
  for (let r = 0; r < scored.length; r++) {
    const l = lights[scored[r].idx];
    const on = r < maxActive;
    l.visible = on;
    if (on) enabled++;
  }
  return enabled;
}

/**
 * Tracks PointLights with their intended intensity so toggling them dynamically
 * (day/night or interior/exterior) never loses baseline brightness.
 */
export class LightBudgetController {
  private tracked: TrackedPointLight[] = [];

  register(light: THREE.PointLight, priority = 1): void {
    this.tracked.push({
      light,
      baseIntensity: light.intensity,
      x: light.position.x,
      y: light.position.y,
      z: light.position.z,
      priority,
    });
  }

  clear(): void {
    this.tracked.length = 0;
  }

  enforce(maxActive: number, px: number, pz: number, intensityMultiplier = 1): void {
    if (this.tracked.length === 0) return;
    if (maxActive <= 0 || intensityMultiplier <= 0.01) {
      for (let i = 0; i < this.tracked.length; i++) {
        this.tracked[i].light.visible = false;
        this.tracked[i].light.intensity = 0;
      }
      return;
    }

    // Score by weighted distance (higher priority counts as closer)
    const scores: { entry: TrackedPointLight; score: number }[] = [];
    for (let i = 0; i < this.tracked.length; i++) {
      const e = this.tracked[i];
      const dx = e.x - px;
      const dz = e.z - pz;
      const score = (dx * dx + dz * dz) / Math.max(0.25, e.priority);
      scores.push({ entry: e, score });
    }
    scores.sort((a, b) => a.score - b.score);

    for (let i = 0; i < scores.length; i++) {
      const e = scores[i].entry;
      if (i < maxActive) {
        e.light.visible = true;
        e.light.intensity = e.baseIntensity * intensityMultiplier;
      } else {
        e.light.visible = false;
        e.light.intensity = 0;
      }
    }
  }
}

// ============================================================================
// 10. TEXTURE & VRAM HYGIENE OPTIMIZER
// ============================================================================

function estimateTextureBytes(tex: THREE.Texture): number {
  const img = tex.image as
    | { width?: number; height?: number; naturalWidth?: number; naturalHeight?: number }
    | null
    | undefined;
  const w = Number(img?.width || img?.naturalWidth || 0);
  const h = Number(img?.height || img?.naturalHeight || 0);
  if (w <= 0 || h <= 0) return 0;
  // RGBA8 = 4 bytes/pixel; with mipmaps ~1.333x
  const mipFactor = tex.generateMipmaps ? 1.333 : 1.0;
  return w * h * 4 * mipFactor;
}

/**
 * Ensures proper sRGB/linear color spaces, caps anisotropy for budget mobile GPUs,
 * enforces bilinear mipmap filtering where trilinear hurts Mali/PowerVR bandwidth,
 * and reports estimated VRAM usage.
 */
export function optimizeTexturesInRoot(
  root: THREE.Object3D,
  profile: HardwareProfile,
): TextureOptimizeStats {
  const visited = new Set<string>();
  const stats: TextureOptimizeStats = {
    texturesVisited: 0,
    colorSpaceCorrected: 0,
    anisotropyUpdated: 0,
    filterAdjusted: 0,
    estimatedVramMb: 0,
  };

  let totalBytes = 0;

  const inspectTex = (tex: THREE.Texture | null | undefined, isColorMap: boolean) => {
    if (!tex || visited.has(tex.uuid)) return;
    visited.add(tex.uuid);
    stats.texturesVisited++;

    // Enforce exact color space per Three.js r152+ pipeline
    const expectedCs = isColorMap ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    if (tex.colorSpace !== expectedCs) {
      tex.colorSpace = expectedCs;
      tex.needsUpdate = true;
      stats.colorSpaceCorrected++;
    }

    // Clamp anisotropy to hardware profile limit
    if (tex.anisotropy > profile.maxAnisotropy) {
      tex.anisotropy = profile.maxAnisotropy;
      tex.needsUpdate = true;
      stats.anisotropyUpdated++;
    }

    // On ultra-budget tile GPUs, switch heavy trilinear to crisp bilinear mipmap filter
    if (
      profile.isUltraBudgetAndroid &&
      tex.minFilter === THREE.LinearMipmapLinearFilter
    ) {
      tex.minFilter = THREE.LinearMipmapNearestFilter;
      tex.needsUpdate = true;
      stats.filterAdjusted++;
    }

    totalBytes += estimateTextureBytes(tex);
  };

  root.traverse((obj) => {
    const anyObj = obj as THREE.Mesh & THREE.Sprite;
    const rawMats = anyObj.material;
    if (!rawMats) return;
    const list = Array.isArray(rawMats) ? rawMats : [rawMats];

    for (let i = 0; i < list.length; i++) {
      const m = list[i];
      if (!m) continue;
      if (m instanceof THREE.MeshStandardMaterial) {
        inspectTex(m.map, true);
        inspectTex(m.emissiveMap, true);
        inspectTex(m.normalMap, false);
        inspectTex(m.roughnessMap, false);
        inspectTex(m.metalnessMap, false);
        inspectTex(m.aoMap, false);
        inspectTex(m.bumpMap, false);
      } else if (m instanceof THREE.MeshLambertMaterial) {
        inspectTex(m.map, true);
        inspectTex(m.emissiveMap, true);
      } else if (m instanceof THREE.MeshBasicMaterial) {
        inspectTex(m.map, true);
      } else if (m instanceof THREE.SpriteMaterial) {
        inspectTex(m.map, true);
      }
    }
  });

  stats.estimatedVramMb = Math.round((totalBytes / (1024 * 1024)) * 100) / 100;
  return stats;
}

// ============================================================================
// 11. SCENE & GEOMETRY INTEGRITY AUDITOR (NAN / UV / SCALE / BOUNDS GUARD)
// ============================================================================

/**
 * Validates every mesh inside `root` for corrupt vertices, missing UVs on mapped materials,
 * degenerate zero scales, and invalid bounding spheres that could cause objects to vanish
 * or flicker randomly on mobile drivers.
 */
export function auditSceneIntegrity(
  root: THREE.Object3D,
  autoRepair = true,
): SceneIntegrityReport {
  const geoSet = new Set<string>();
  const matSet = new Set<string>();
  const warnings: string[] = [];

  let totalMeshes = 0;
  let totalInstancedMeshes = 0;
  let totalSprites = 0;
  let totalLights = 0;
  let totalTriangles = 0;
  let nanPositionsFound = 0;
  let nanNormalsFound = 0;
  let zeroScaleObjects = 0;
  let missingUvTexturedMeshes = 0;
  let fixedIssues = 0;

  root.traverse((obj) => {
    if ((obj as THREE.Light).isLight) {
      totalLights++;
      return;
    }

    if ((obj as THREE.Sprite).isSprite) {
      totalSprites++;
      return;
    }

    if (
      Math.abs(obj.scale.x) < 1e-5 ||
      Math.abs(obj.scale.y) < 1e-5 ||
      Math.abs(obj.scale.z) < 1e-5
    ) {
      zeroScaleObjects++;
      if (autoRepair) {
        if (Math.abs(obj.scale.x) < 1e-5) obj.scale.x = 0.001;
        if (Math.abs(obj.scale.y) < 1e-5) obj.scale.y = 0.001;
        if (Math.abs(obj.scale.z) < 1e-5) obj.scale.z = 0.001;
        fixedIssues++;
      }
    }

    if ((obj as THREE.InstancedMesh).isInstancedMesh) {
      const im = obj as THREE.InstancedMesh;
      totalInstancedMeshes++;
      if (im.geometry) {
        geoSet.add(im.geometry.uuid);
        const triCount = im.geometry.index
          ? im.geometry.index.count / 3
          : (im.geometry.attributes.position?.count ?? 0) / 3;
        totalTriangles += triCount * im.count;
      }
      return;
    }

    if (!(obj as THREE.Mesh).isMesh) return;
    const mesh = obj as THREE.Mesh;
    totalMeshes++;

    const geo = mesh.geometry;
    if (geo) {
      if (!geoSet.has(geo.uuid)) {
        geoSet.add(geo.uuid);
        const pos = geo.attributes.position;
        if (pos) {
          let badPos = false;
          const pa = pos.array as Float32Array;
          for (let i = 0; i < pa.length; i++) {
            if (!Number.isFinite(pa[i])) {
              badPos = true;
              nanPositionsFound++;
              if (autoRepair) {
                pa[i] = 0;
                fixedIssues++;
              }
            }
          }
          if (badPos && autoRepair) {
            pos.needsUpdate = true;
            geo.computeBoundingBox();
            geo.computeBoundingSphere();
          }
        }
        const nrm = geo.attributes.normal;
        if (nrm) {
          let badNrm = false;
          const na = nrm.array as Float32Array;
          for (let i = 0; i < na.length; i++) {
            if (!Number.isFinite(na[i])) {
              badNrm = true;
              nanNormalsFound++;
              if (autoRepair) {
                na[i] = i % 3 === 1 ? 1 : 0;
                fixedIssues++;
              }
            }
          }
          if (badNrm && autoRepair) nrm.needsUpdate = true;
        }
      }

      const triCount = geo.index
        ? geo.index.count / 3
        : (geo.attributes.position?.count ?? 0) / 3;
      totalTriangles += triCount;

      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const m of mats) {
        if (!m) continue;
        matSet.add(m.uuid);
        const mapped =
          (m instanceof THREE.MeshStandardMaterial && Boolean(m.map || m.normalMap)) ||
          (m instanceof THREE.MeshLambertMaterial && Boolean(m.map)) ||
          (m instanceof THREE.MeshBasicMaterial && Boolean(m.map));
        if (mapped && !geo.attributes.uv) {
          missingUvTexturedMeshes++;
          if (autoRepair && geo.attributes.position) {
            const c = geo.attributes.position.count;
            geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(c * 2), 2));
            fixedIssues++;
          }
        }
      }
    }
  });

  if (nanPositionsFound > 0) warnings.push(`NaN positions repaired: ${nanPositionsFound}`);
  if (nanNormalsFound > 0) warnings.push(`NaN normals repaired: ${nanNormalsFound}`);
  if (zeroScaleObjects > 0) warnings.push(`Zero-scale objects clamped: ${zeroScaleObjects}`);
  if (missingUvTexturedMeshes > 0) warnings.push(`Missing UV attributes synthesized: ${missingUvTexturedMeshes}`);

  return {
    totalMeshes,
    totalInstancedMeshes,
    totalSprites,
    totalLights,
    totalTriangles: Math.round(totalTriangles),
    uniqueGeometries: geoSet.size,
    uniqueMaterials: matSet.size,
    nanPositionsFound,
    nanNormalsFound,
    zeroScaleObjects,
    missingUvTexturedMeshes,
    fixedIssues,
    warnings,
  };
}

// ============================================================================
// 12. ONE-CALL FULL OPTIMIZATION PIPELINE FOR WORLDS, BOATS & INTERIORS
// ============================================================================

export interface FullOptimizationReport {
  zFight: ZFightFixStats;
  dedupe: MaterialDedupeStats;
  budgetMats: BudgetMaterialStats;
  textures: TextureOptimizeStats;
  batching: BatchGroupStats;
  integrity: SceneIntegrityReport;
}

/**
 * Runs our complete anti-flicker & mobile GPU optimization pass on any built subtree:
 *   1. Integrity & NaN validation
 *   2. Z-fighting & transparent depthWrite/renderOrder elimination
 *   3. Material canonicalization / deduplication
 *   4. Budget GPU material fast-path (Lambert conversion & normalMap trimming)
 *   5. Texture colorSpace, anisotropy & mipmap hygiene
 *   6. Optional static geometry batching for draw-call reduction
 */
export function runFullOptimizationPipeline(
  root: THREE.Object3D,
  profile: HardwareProfile,
  options?: {
    skipSet?: Set<THREE.Object3D>;
    batchTargets?: THREE.Group[];
    preserveNormalMapMaterials?: Set<THREE.Material>;
    keepHeroShadows?: boolean;
  },
): FullOptimizationReport {
  const skipSet = options?.skipSet;
  const integrity = auditSceneIntegrity(root, true);

  const zFight = fixCoplanarZFighting(root, {
    skipSet,
    isBudgetDepthBuffer: profile.isBudgetAndroid || profile.gpu.depthBits <= 16,
  });

  const budgetMats = applyBudgetMaterialProfile(root, profile, {
    skipSet,
    preserveNormalMapMaterials: options?.preserveNormalMapMaterials,
    keepHeroShadows: options?.keepHeroShadows,
  });

  const dedupe = profile.enableTextureDedupe
    ? deduplicateMaterials(root, { skipSet, disposeUnused: false })
    : {
        meshesVisited: 0,
        uniqueMaterialsBefore: 0,
        uniqueMaterialsAfter: 0,
        materialsReplaced: 0,
        duplicateBytesSavedEst: 0,
      };

  const textures = optimizeTexturesInRoot(root, profile);

  const batching: BatchGroupStats = {
    groupsScanned: 0,
    bucketsMerged: 0,
    sourceMeshesRemoved: 0,
    mergedMeshesCreated: 0,
    drawCallsSaved: 0,
    skippedMeshes: 0,
  };

  if (profile.enableStaticBatching && options?.batchTargets) {
    for (const grp of options.batchTargets) {
      const b = batchStaticGroupByMaterial(grp, {
        skipSet,
        minMeshesPerBucket: 2,
      });
      batching.groupsScanned += b.groupsScanned;
      batching.bucketsMerged += b.bucketsMerged;
      batching.sourceMeshesRemoved += b.sourceMeshesRemoved;
      batching.mergedMeshesCreated += b.mergedMeshesCreated;
      batching.drawCallsSaved += b.drawCallsSaved;
      batching.skippedMeshes += b.skippedMeshes;
    }
  }

  return {
    zFight,
    dedupe,
    budgetMats,
    textures,
    batching,
    integrity,
  };
}

/**
 * Safely freezes matrixAutoUpdate recursively for static subtrees while honoring skipSet.
 */
export function freezeStaticHierarchy(
  root: THREE.Object3D,
  skipSet?: Set<THREE.Object3D>,
): number {
  let frozen = 0;
  const walk = (obj: THREE.Object3D) => {
    if (skipSet?.has(obj)) return;
    obj.updateMatrix();
    if (obj !== root) {
      obj.matrixAutoUpdate = false;
      frozen++;
    }
    for (let i = 0; i < obj.children.length; i++) {
      walk(obj.children[i]);
    }
  };
  root.updateMatrixWorld(true);
  walk(root);
  return frozen;
}

/**
 * Attaches safe WebGL context-lost / context-restored listeners so low-RAM Android
 * phones switching apps or encountering OS memory pressure recover cleanly without a black screen.
 */
export function bindWebGLContextGuard(
  canvas: HTMLCanvasElement,
  onLost?: () => void,
  onRestored?: () => void,
): () => void {
  const handleLost = (e: Event) => {
    e.preventDefault();
    onLost?.();
  };
  const handleRestored = () => {
    onRestored?.();
  };
  canvas.addEventListener('webglcontextlost', handleLost, false);
  canvas.addEventListener('webglcontextrestored', handleRestored, false);
  return () => {
    canvas.removeEventListener('webglcontextlost', handleLost, false);
    canvas.removeEventListener('webglcontextrestored', handleRestored, false);
  };
}
