import type { AlgoKey, BenchmarkRecord, HardwareInfo } from '../types';

export interface RunStats {
  runs: number;
  mean: number;
  minTime: number;
  maxTime: number;
  variance: number;
  stddev: number;
  cvPct: number;
  gflopsStd: number;
}

export function computeRunStats(runTimes: number[], flops: number): RunStats {
  const valid = runTimes.filter((t) => Number.isFinite(t) && t > 0);
  const n = valid.length;
  if (n === 0) {
    return { runs: 1, mean: 0, minTime: 0, maxTime: 0, variance: 0, stddev: 0, cvPct: 0, gflopsStd: 0 };
  }
  const mean = valid.reduce((a, b) => a + b, 0) / n;
  const minTime = Math.min(...valid);
  const maxTime = Math.max(...valid);
  let variance = 0;
  let gflopsStd = 0;
  if (n > 1) {
    const sq = valid.reduce((acc, t) => acc + (t - mean) ** 2, 0);
    variance = sq / (n - 1);
    const gVals = valid.map((t) => flops / (t * 1e9));
    const gMean = gVals.reduce((a, b) => a + b, 0) / n;
    const gSq = gVals.reduce((acc, g) => acc + (g - gMean) ** 2, 0);
    gflopsStd = Math.sqrt(Math.max(0, gSq / (n - 1)));
  }
  const stddev = Math.sqrt(Math.max(0, variance));
  const cvPct = mean > 0 ? (stddev / mean) * 100 : 0;
  return { runs: n, mean, minTime, maxTime, variance, stddev, cvPct, gflopsStd };
}

export interface PowerLawFit {
  a: number;
  b: number;
  r2: number;
  pointsCount: number;
  formula: string;
  predict: (x: number) => number;
}

/** Ordinary least squares on ln(y) = ln(a) + b*ln(x) -> y = a * x^b */
export function fitPowerLaw(points: { x: number; y: number }[]): PowerLawFit | null {
  const valid = points.filter((p) => p.x > 0 && p.y > 0 && Number.isFinite(p.x) && Number.isFinite(p.y));
  if (valid.length < 2) return null;

  let sx = 0;
  let sy = 0;
  let sxx = 0;
  let sxy = 0;
  const m = valid.length;

  for (const p of valid) {
    const lx = Math.log(p.x);
    const ly = Math.log(p.y);
    sx += lx;
    sy += ly;
    sxx += lx * lx;
    sxy += lx * ly;
  }

  const denom = m * sxx - sx * sx;
  if (Math.abs(denom) < 1e-12) return null;

  const b = (m * sxy - sx * sy) / denom;
  const lnA = (sy - b * sx) / m;
  const a = Math.exp(lnA);

  const meanY = sy / m;
  let ssTot = 0;
  let ssRes = 0;
  for (const p of valid) {
    const lx = Math.log(p.x);
    const ly = Math.log(p.y);
    const pred = lnA + b * lx;
    ssTot += (ly - meanY) ** 2;
    ssRes += (ly - pred) ** 2;
  }
  const r2 = ssTot > 1e-12 ? Math.max(0, 1 - ssRes / ssTot) : 1;

  return {
    a,
    b,
    r2,
    pointsCount: m,
    formula: `${a.toExponential(2)} · N^${b.toFixed(3)}`,
    predict: (x: number) => a * Math.pow(x, b),
  };
}

export interface AmdahlFit {
  p: number;
  sMax: number;
  r2: number;
  predict: (q: number) => number;
}

export function fitAmdahlLaw(points: { q: number; speedup: number }[]): AmdahlFit | null {
  const valid = points.filter((pt) => pt.q >= 1 && pt.speedup > 0);
  if (valid.length < 2) return null;

  let bestP = 0.9;
  let bestErr = Infinity;
  for (let p = 0.05; p <= 0.999; p += 0.002) {
    let err = 0;
    for (const pt of valid) {
      const pred = 1 / ((1 - p) + p / pt.q);
      err += (pt.speedup - pred) ** 2;
    }
    if (err < bestErr) {
      bestErr = err;
      bestP = p;
    }
  }

  const meanS = valid.reduce((acc, pt) => acc + pt.speedup, 0) / valid.length;
  const ssTot = valid.reduce((acc, pt) => acc + (pt.speedup - meanS) ** 2, 0);
  const r2 = ssTot > 1e-12 ? Math.max(0, 1 - bestErr / ssTot) : 1;

  return {
    p: bestP,
    sMax: 1 / (1 - bestP),
    r2,
    predict: (q: number) => 1 / ((1 - bestP) + bestP / q),
  };
}

export interface HardwareThresholdItem {
  id: string;
  layer: string;
  capacityLabel: string;
  maxN: number;
  memoryMbAtMax: number;
  consequence: string;
  severity: 'info' | 'warn' | 'danger';
}

export interface ThresholdAnalysis {
  items: HardwareThresholdItem[];
  pcieCrossoverN: number | null;
  saturationThread: number | null;
  errorRecords: BenchmarkRecord[];
}

export function maxNForBytes(bytes: number, matricesCount: number): number {
  if (bytes <= 0 || matricesCount <= 0) return 0;
  return Math.floor(Math.sqrt(bytes / (matricesCount * 8)));
}

export function computeHardwareThresholds(
  hw: HardwareInfo | null,
  records: BenchmarkRecord[]
): ThresholdAnalysis {
  const l1Kb = hw?.l1d_cache_kb || 32;
  const l2Kb = hw?.l2_cache_kb || 512;
  const l3Kb = hw?.l3_cache_kb || 16384;
  const ramGb = hw?.free_ram_gb && hw.free_ram_gb > 0 ? hw.free_ram_gb : hw?.ram_gb || 16;
  const vramMb = hw?.vram_mb && hw.vram_mb > 0 ? hw.vram_mb : 4096;

  const nL1 = maxNForBytes(l1Kb * 1024, 3);
  const nL2 = maxNForBytes(l2Kb * 1024, 3);
  const nL3 = maxNForBytes(l3Kb * 1024, 3);
  const nVram = maxNForBytes(vramMb * 1024 * 1024 * 0.9, 3);
  const nRam = maxNForBytes(ramGb * 1024 * 1024 * 1024, 4);

  const items: HardwareThresholdItem[] = [
    {
      id: 'l1',
      layer: 'L1 Data Cache (3 ma trận FP64)',
      capacityLabel: `${l1Kb} KB / core`,
      maxN: nL1,
      memoryMbAtMax: (3 * nL1 * nL1 * 8) / (1024 * 1024),
      consequence: 'Vượt ngưỡng bắt đầu tràn L1d, tăng trễ truy xuất xuống L2.',
      severity: 'info',
    },
    {
      id: 'l2',
      layer: 'L2 Cache (3 ma trận FP64)',
      capacityLabel: `${l2Kb} KB / core`,
      maxN: nL2,
      memoryMbAtMax: (3 * nL2 * nL2 * 8) / (1024 * 1024),
      consequence: 'Tràn L2 Cache; các thuật toán không Tiling giảm hiệu năng rõ rệt.',
      severity: 'info',
    },
    {
      id: 'l3',
      layer: 'L3 Shared Cache (3 ma trận FP64)',
      capacityLabel: `${(l3Kb / 1024).toFixed(0)} MB Shared`,
      maxN: nL3,
      memoryMbAtMax: (3 * nL3 * nL3 * 8) / (1024 * 1024),
      consequence: 'Ngưỡng nghẽn băng thông RAM DDR — OpenMP cơ bản chạm trần GFLOPS.',
      severity: 'warn',
    },
    {
      id: 'vram',
      layer: 'GPU VRAM (3 ma trận + 10% CUDA context)',
      capacityLabel: `${vramMb} MB (${(vramMb / 1024).toFixed(2)} GB)`,
      maxN: nVram,
      memoryMbAtMax: (3 * nVram * nVram * 8) / (1024 * 1024),
      consequence: 'Quá tải VRAM — phát sinh lỗi cudaMalloc Out-of-Memory (OOM_VRAM).',
      severity: 'danger',
    },
    {
      id: 'ram',
      layer: 'Host RAM (4 ma trận A, B, C_ref, C_test)',
      capacityLabel: `${ramGb.toFixed(2)} GB`,
      maxN: nRam,
      memoryMbAtMax: (4 * nRam * nRam * 8) / (1024 * 1024),
      consequence: 'Quá tải bộ nhớ hệ thống — tràn swap / lỗi cấp phát OOM_RAM.',
      severity: 'danger',
    },
  ];

  // Detect empirical crossover N where CUDA beats best CPU
  const valid = records.filter((r) => !r.isError && r.time > 0);
  const ns = [...new Set(valid.map((r) => r.n))].sort((a, b) => a - b);
  let pcieCrossoverN: number | null = null;
  for (const n of ns) {
    const atN = valid.filter((r) => r.n === n);
    const cpus = atN.filter((r) => r.key !== 'hybrid' && r.key !== 'cuda_global' && r.key !== 'cuda_shared');
    const gpus = atN.filter((r) => r.key === 'cuda_global' || r.key === 'cuda_shared');
    if (cpus.length && gpus.length) {
      const bCpu = cpus.reduce((a, b) => (b.gflops > a.gflops ? b : a));
      const bGpu = gpus.reduce((a, b) => (b.gflops > a.gflops ? b : a));
      if (bGpu.gflops > bCpu.gflops) {
        pcieCrossoverN = n;
        break;
      }
    }
  }

  // Detect thread saturation (where adding more threads gives < 10% gain on omp_basic/omp_l2_l3)
  let saturationThread: number | null = null;
  const largestCpuN = [...ns].reverse().find((n) => valid.filter((r) => r.n === n && r.key === 'omp_basic').length >= 2);
  if (largestCpuN) {
    const pts = valid
      .filter((r) => r.n === largestCpuN && r.key === 'omp_basic')
      .sort((a, b) => a.threads - b.threads);
    for (let i = 1; i < pts.length; i++) {
      const gain = (pts[i].gflops - pts[i - 1].gflops) / Math.max(1e-9, pts[i - 1].gflops);
      if (gain < 0.12 && pts[i].threads >= 8) {
        saturationThread = pts[i - 1].threads;
        break;
      }
    }
  }

  const errorRecords = records.filter((r) => r.isError || !r.verified);
  return { items, pcieCrossoverN, saturationThread, errorRecords };
}

export function getBestRecordPerN(records: BenchmarkRecord[], n: number, key: AlgoKey): BenchmarkRecord | null {
  const matches = records.filter((r) => r.n === n && r.key === key && !r.isError && r.time > 0);
  if (!matches.length) return null;
  return matches.reduce((a, b) => (b.gflops > a.gflops ? b : a));
}
