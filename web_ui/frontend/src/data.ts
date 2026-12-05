import type { AlgoKey, AlgoMeta, BenchmarkRecord, HybridState } from './types';
import { computeRunStats } from './utils/statistics';

/**
 * 3 Semantic Color Families + Dual Encoding (Zero Violet, Zero Error-Red):
 * - CPU: Slate / Blue / Cyan-Teal + distinct dash styles & marker shapes
 * - Hybrid: Amber + diamond marker
 * - GPU: Teal & Emerald + bold 3px hero stroke
 */
export const ALGO_META: Record<AlgoKey, AlgoMeta> = {
  seq: {
    key: 'seq',
    name: 'Tuần tự Baseline',
    shortName: 'Tuần tự',
    csvName: '1. Tuan tu (Baseline)',
    color: '#64748b',
    group: 'cpu',
    lineStyle: 'dotted',
    symbol: 'circle',
    lineWidth: 2,
  },
  omp_basic: {
    key: 'omp_basic',
    name: 'OpenMP Cơ bản',
    shortName: 'OMP Cơ bản',
    csvName: '2. Song song OpenMP Co ban',
    color: '#2563eb',
    group: 'cpu',
    lineStyle: 'solid',
    symbol: 'circle',
    lineWidth: 2,
  },
  omp_l2_l3: {
    key: 'omp_l2_l3',
    name: 'OpenMP Tiled L2+L3',
    shortName: 'OMP Tiled',
    csvName: '3. Song song Tiled L2+L3',
    color: '#0e7490',
    group: 'cpu',
    lineStyle: 'dashed',
    symbol: 'rect',
    lineWidth: 2,
  },
  omp_bypass: {
    key: 'omp_bypass',
    name: 'OpenMP Bypass L2',
    shortName: 'OMP Bypass',
    csvName: '4. Song song Bypass L2',
    color: '#334155',
    group: 'cpu',
    lineStyle: 'dotted',
    symbol: 'triangle',
    lineWidth: 2,
  },
  hybrid: {
    key: 'hybrid',
    name: 'Hybrid CPU + CUDA',
    shortName: 'Hybrid α*',
    csvName: '5. Ket hop CPU + CUDA GPU',
    color: '#d97706',
    group: 'hybrid',
    lineStyle: 'solid',
    symbol: 'diamond',
    lineWidth: 2.8,
  },
  cuda_global: {
    key: 'cuda_global',
    name: 'CUDA Global Memory',
    shortName: 'CUDA Global',
    csvName: 'CUDA Global Memory',
    color: '#14b8a6',
    group: 'gpu',
    lineStyle: 'dashed',
    symbol: 'rect',
    lineWidth: 2.5,
  },
  cuda_shared: {
    key: 'cuda_shared',
    name: 'CUDA Shared Tiling',
    shortName: 'CUDA Shared',
    csvName: 'CUDA Shared Memory Tiling',
    color: '#059669',
    group: 'gpu',
    lineStyle: 'solid',
    symbol: 'circle',
    lineWidth: 3.2,
  },
};

export const ALGO_ORDER: AlgoKey[] = [
  'seq',
  'omp_basic',
  'omp_l2_l3',
  'omp_bypass',
  'hybrid',
  'cuda_global',
  'cuda_shared',
];

export const PRESETS = {
  quick: {
    id: 'quick' as const,
    label: 'Demo chuẩn (r=3)',
    sizes: [256, 512, 1024],
    threads: [1, 4, 8],
    runs: 3,
    cudaTile: 16 as const,
    algos: [...ALGO_ORDER] as AlgoKey[],
  },
  gpu: {
    id: 'gpu' as const,
    label: 'GPU & Hybrid (r=3)',
    sizes: [1024, 2048, 4096],
    threads: [8],
    runs: 3,
    cudaTile: 16 as const,
    algos: ['hybrid', 'cuda_global', 'cuda_shared'] as AlgoKey[],
  },
  full: {
    id: 'full' as const,
    label: 'Full Benchmark (r=3)',
    sizes: [256, 512, 1024, 2048],
    threads: [1, 2, 4, 8],
    runs: 3,
    cudaTile: 16 as const,
    algos: [...ALGO_ORDER] as AlgoKey[],
  },
};

export const DEFAULT_HYBRID: HybridState = {
  calib_n: 1024,
  perf_cpu: 15.1,
  t_cpu_cal: 0.1422,
  perf_gpu: 103.1,
  t_gpu_cal: 0.0208,
  alpha0: 0.8722,
  alpha_star: 0.875,
  imbalance: 1.032,
  from_cache: false,
  iterations: [
    { round: 1, m_gpu: 1792, m_cpu: 256, t_gpu: 0.1412, t_cpu: 0.1505, imbalance: 1.032 },
  ],
};

export function computeMetrics(
  records: (Omit<BenchmarkRecord, 'gflops' | 'speedup'> | BenchmarkRecord)[]
): BenchmarkRecord[] {
  const enriched = records.map((r) => {
    const flops = 2.0 * r.n * r.n * r.n;
    const memMb = r.memMb ?? (3.0 * r.n * r.n * 8) / (1024 * 1024);
    if (r.runTimes && r.runTimes.length > 0 && !r.isError) {
      const st = computeRunStats(r.runTimes, flops);
      return {
        ...r,
        time: st.mean,
        runs: st.runs,
        minTime: st.minTime,
        maxTime: st.maxTime,
        variance: st.variance,
        stddev: st.stddev,
        cvPct: st.cvPct,
        gflopsStd: st.gflopsStd,
        memMb,
      };
    }
    return {
      ...r,
      runs: r.runs ?? 1,
      minTime: r.minTime ?? r.time,
      maxTime: r.maxTime ?? r.time,
      variance: r.variance ?? 0,
      stddev: r.stddev ?? 0,
      cvPct: r.cvPct ?? 0,
      gflopsStd: r.gflopsStd ?? 0,
      memMb,
    };
  });

  const seqMap = new Map<number, number>();
  for (const r of enriched) {
    if (r.key === 'seq' && r.time > 0 && !r.isError) seqMap.set(r.n, r.time);
  }

  return enriched.map((r) => {
    if (r.isError || r.time <= 0) {
      return {
        ...r,
        gflops: 0,
        speedup: 0,
        verified: false,
      };
    }
    const flops = 2.0 * r.n * r.n * r.n;
    const gflops = 'gflops' in r && r.gflops > 0 ? r.gflops : flops / (r.time * 1e9);
    const tSeq = seqMap.has(r.n) ? seqMap.get(r.n)! : flops / (6.2 * 1e9);
    const speedup = 'speedup' in r && r.speedup > 0 ? r.speedup : tSeq / r.time;
    return { ...r, gflops, speedup };
  });
}

export function detectAlgoKey(name: string): AlgoKey {
  const s = (name || '').toLowerCase();
  if (s.includes('tuan tu') || s.includes('baseline') || s.includes('seq')) return 'seq';
  if (s.includes('co ban') || s.includes('basic')) return 'omp_basic';
  if (s.includes('bypass')) return 'omp_bypass';
  if (s.includes('tiled') && !s.includes('cuda')) return 'omp_l2_l3';
  if (s.includes('ket hop') || s.includes('hybrid') || s.includes('cpu + cuda')) return 'hybrid';
  if (s.includes('global')) return 'cuda_global';
  if (s.includes('shared')) return 'cuda_shared';
  return 'omp_basic';
}

// Helper tạo 3 lần đo mô phỏng nhất quán xung quanh thời gian trung bình mẫu (r=3)
const tri = (t: number, spread: number): number[] => [
  Number((t * (1 - spread)).toFixed(6)),
  Number((t * (1 + spread * 0.15)).toFixed(6)),
  Number((t * (1 + spread * 0.85)).toFixed(6)),
];

export const SAMPLE_RECORDS: BenchmarkRecord[] = computeMetrics([
  // N = 256 (3 lần chạy — thể hiện rõ dao động CV% cao ở N nhỏ do chi phí khởi tạo luồng / PCIe)
  { id: 1, n: 256, threads: 1, key: 'seq', time: 0.00538, runTimes: tri(0.00538, 0.032), verified: true },
  { id: 2, n: 256, threads: 4, key: 'omp_basic', time: 0.00412, runTimes: tri(0.00412, 0.055), verified: true },
  { id: 3, n: 256, threads: 8, key: 'omp_basic', time: 0.00315, runTimes: tri(0.00315, 0.068), verified: true },
  { id: 4, n: 256, threads: 8, key: 'omp_l2_l3', time: 0.00495, runTimes: tri(0.00495, 0.049), verified: true },
  { id: 5, n: 256, threads: 8, key: 'omp_bypass', time: 0.00478, runTimes: tri(0.00478, 0.051), verified: true },
  { id: 6, n: 256, threads: 8, key: 'hybrid', time: 0.00215, runTimes: tri(0.00215, 0.095), verified: true },
  { id: 7, n: 256, threads: 2560, key: 'cuda_global', time: 0.00148, runTimes: tri(0.00148, 0.088), verified: true },
  { id: 8, n: 256, threads: 2560, key: 'cuda_shared', time: 0.00141, runTimes: tri(0.00141, 0.082), verified: true },

  // N = 512 (3 lần chạy)
  { id: 9, n: 512, threads: 1, key: 'seq', time: 0.043037, runTimes: tri(0.043037, 0.022), verified: true },
  { id: 10, n: 512, threads: 4, key: 'omp_basic', time: 0.042987, runTimes: tri(0.042987, 0.038), verified: true },
  { id: 11, n: 512, threads: 8, key: 'omp_basic', time: 0.032513, runTimes: tri(0.032513, 0.041), verified: true },
  { id: 12, n: 512, threads: 16, key: 'omp_basic', time: 0.028423, runTimes: tri(0.028423, 0.044), verified: true },
  { id: 13, n: 512, threads: 8, key: 'omp_l2_l3', time: 0.066385, runTimes: tri(0.066385, 0.029), verified: true },
  { id: 14, n: 512, threads: 8, key: 'omp_bypass', time: 0.065263, runTimes: tri(0.065263, 0.031), verified: true },
  { id: 15, n: 512, threads: 8, key: 'hybrid', time: 0.006867, runTimes: tri(0.006867, 0.052), verified: true },
  { id: 16, n: 512, threads: 16, key: 'hybrid', time: 0.006663, runTimes: tri(0.006663, 0.048), verified: true },
  { id: 17, n: 512, threads: 2560, key: 'cuda_global', time: 0.004652, runTimes: tri(0.004652, 0.045), verified: true },
  { id: 18, n: 512, threads: 2560, key: 'cuda_shared', time: 0.004423, runTimes: tri(0.004423, 0.042), verified: true },

  // N = 1024 (3 lần chạy)
  { id: 19, n: 1024, threads: 1, key: 'seq', time: 0.404824, runTimes: tri(0.404824, 0.015), verified: true },
  { id: 20, n: 1024, threads: 2, key: 'omp_basic', time: 0.445326, runTimes: tri(0.445326, 0.024), verified: true },
  { id: 21, n: 1024, threads: 4, key: 'omp_basic', time: 0.300551, runTimes: tri(0.300551, 0.028), verified: true },
  { id: 22, n: 1024, threads: 8, key: 'omp_basic', time: 0.226992, runTimes: tri(0.226992, 0.032), verified: true },
  { id: 23, n: 1024, threads: 16, key: 'omp_basic', time: 0.141951, runTimes: tri(0.141951, 0.036), verified: true },
  { id: 24, n: 1024, threads: 8, key: 'omp_l2_l3', time: 0.408417, runTimes: tri(0.408417, 0.019), verified: true },
  { id: 25, n: 1024, threads: 8, key: 'omp_bypass', time: 0.383927, runTimes: tri(0.383927, 0.021), verified: true },
  { id: 26, n: 1024, threads: 8, key: 'hybrid', time: 0.068812, runTimes: tri(0.068812, 0.033), verified: true },
  { id: 27, n: 1024, threads: 16, key: 'hybrid', time: 0.054814, runTimes: tri(0.054814, 0.031), verified: true },
  { id: 28, n: 1024, threads: 2560, key: 'cuda_global', time: 0.021556, runTimes: tri(0.021556, 0.024), verified: true },
  { id: 29, n: 1024, threads: 2560, key: 'cuda_shared', time: 0.020835, runTimes: tri(0.020835, 0.022), verified: true },

  // N = 2048 (3 lần chạy)
  { id: 30, n: 2048, threads: 8, key: 'omp_basic', time: 1.480612, runTimes: tri(1.480612, 0.018), verified: true },
  { id: 31, n: 2048, threads: 16, key: 'omp_basic', time: 1.331741, runTimes: tri(1.331741, 0.022), verified: true },
  { id: 32, n: 2048, threads: 8, key: 'omp_l2_l3', time: 1.818611, runTimes: tri(1.818611, 0.014), verified: true },
  { id: 33, n: 2048, threads: 16, key: 'omp_l2_l3', time: 1.804818, runTimes: tri(1.804818, 0.016), verified: true },
  { id: 34, n: 2048, threads: 8, key: 'omp_bypass', time: 1.976217, runTimes: tri(1.976217, 0.017), verified: true },
  { id: 35, n: 2048, threads: 16, key: 'omp_bypass', time: 2.050059, runTimes: tri(2.050059, 0.019), verified: true },
  { id: 36, n: 2048, threads: 8, key: 'hybrid', time: 0.408985, runTimes: tri(0.408985, 0.025), verified: true },
  { id: 37, n: 2048, threads: 16, key: 'hybrid', time: 0.312442, runTimes: tri(0.312442, 0.024), verified: true },
  { id: 38, n: 2048, threads: 2560, key: 'cuda_global', time: 0.131862, runTimes: tri(0.131862, 0.013), verified: true },
  { id: 39, n: 2048, threads: 2560, key: 'cuda_shared', time: 0.128934, runTimes: tri(0.128934, 0.012), verified: true },

  // N = 4096 (3 lần chạy)
  { id: 40, n: 4096, threads: 8, key: 'omp_basic', time: 12.298708, runTimes: tri(12.298708, 0.015), verified: true },
  { id: 41, n: 4096, threads: 16, key: 'omp_basic', time: 10.673928, runTimes: tri(10.673928, 0.018), verified: true },
  { id: 42, n: 4096, threads: 16, key: 'omp_l2_l3', time: 13.145053, runTimes: tri(13.145053, 0.012), verified: true },
  { id: 43, n: 4096, threads: 16, key: 'omp_bypass', time: 12.733192, runTimes: tri(12.733192, 0.013), verified: true },
  { id: 44, n: 4096, threads: 8, key: 'hybrid', time: 3.175659, runTimes: tri(3.175659, 0.019), verified: true },
  { id: 45, n: 4096, threads: 16, key: 'hybrid', time: 2.55372, runTimes: tri(2.55372, 0.017), verified: true },
  { id: 46, n: 4096, threads: 2560, key: 'cuda_global', time: 1.015614, runTimes: tri(1.015614, 0.009), verified: true },
  { id: 47, n: 4096, threads: 2560, key: 'cuda_shared', time: 0.979826, runTimes: tri(0.979826, 0.008), verified: true },
]);
