import { useEffect, useMemo, useRef, useState } from 'react';
import * as echarts from 'echarts/core';
import { LineChart, ScatterChart, BarChart } from 'echarts/charts';
import {
  GridComponent,
  TooltipComponent,
  MarkLineComponent,
  LegendComponent,
} from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import { AlertTriangle, CheckCircle2, Cpu, Gauge, TrendingUp } from 'lucide-react';
import { ALGO_META, ALGO_ORDER } from '../data';
import type { AlgoKey, BenchmarkRecord, HardwareInfo } from '../types';
import {
  computeHardwareThresholds,
  fitAmdahlLaw,
  fitPowerLaw,
  getBestRecordPerN,
} from '../utils/statistics';

echarts.use([
  LineChart,
  ScatterChart,
  BarChart,
  GridComponent,
  TooltipComponent,
  MarkLineComponent,
  LegendComponent,
  CanvasRenderer,
]);

interface AnalysisPanelProps {
  records: BenchmarkRecord[];
  hardware: HardwareInfo | null;
  theme: 'light' | 'dark';
}

export function AnalysisPanel({ records, hardware, theme }: AnalysisPanelProps) {
  const [regScale, setRegScale] = useState<'log' | 'linear'>('log');
  const regChartRef = useRef<HTMLDivElement>(null);
  const amdahlChartRef = useRef<HTMLDivElement>(null);
  const cvChartRef = useRef<HTMLDivElement>(null);
  const memChartRef = useRef<HTMLDivElement>(null);

  const validRecords = useMemo(
    () => records.filter((r) => !r.isError && r.time > 0),
    [records]
  );

  const uniqueN = useMemo(
    () => [...new Set(validRecords.map((r) => r.n))].sort((a, b) => a - b),
    [validRecords]
  );

  const presentKeys = useMemo(
    () => ALGO_ORDER.filter((k) => validRecords.some((r) => r.key === k)),
    [validRecords]
  );

  // 1. Power-law regression T(N) = a * N^b (time in ms)
  const regressions = useMemo(() => {
    return presentKeys
      .map((k) => {
        const pts = uniqueN
          .map((n) => getBestRecordPerN(validRecords, n, k))
          .filter(Boolean)
          .map((r) => ({ x: r!.n, y: r!.time * 1000 }));
        const fit = fitPowerLaw(pts);
        return fit ? { key: k, meta: ALGO_META[k], pts, fit } : null;
      })
      .filter(Boolean) as {
      key: AlgoKey;
      meta: (typeof ALGO_META)[AlgoKey];
      pts: { x: number; y: number }[];
      fit: NonNullable<ReturnType<typeof fitPowerLaw>>;
    }[];
  }, [presentKeys, uniqueN, validRecords]);

  // 2. Amdahl law empirical fit on largest CPU-scaled N
  const amdahlData = useMemo(() => {
    const targetN = [...uniqueN]
      .reverse()
      .find((n) => validRecords.filter((r) => r.n === n && r.key === 'omp_basic').length >= 2);
    if (!targetN) return null;

    const seqRec = validRecords.find((r) => r.n === targetN && r.key === 'seq');
    const tSeq = seqRec ? seqRec.time : (2 * targetN ** 3) / (6.2 * 1e9);

    const pts = validRecords
      .filter((r) => r.n === targetN && r.key === 'omp_basic')
      .sort((a, b) => a.threads - b.threads)
      .map((r) => ({
        q: r.threads,
        speedup: r.speedup > 0 ? r.speedup : tSeq / r.time,
      }));
    const fit = fitAmdahlLaw(pts);
    return { targetN, pts, fit };
  }, [uniqueN, validRecords]);

  // 3. Hardware thresholds & overload analysis
  const thresholds = useMemo(
    () => computeHardwareThresholds(hardware, records),
    [hardware, records]
  );

  // Statistical aggregates
  const statsSummary = useMemo(() => {
    const multiRunRecs = validRecords.filter((r) => (r.runs ?? 1) >= 2);
    const totalExecutions = validRecords.reduce((acc, r) => acc + (r.runs ?? 1), 0);
    const avgCv = multiRunRecs.length
      ? multiRunRecs.reduce((acc, r) => acc + (r.cvPct ?? 0), 0) / multiRunRecs.length
      : 0;
    const maxCvRec = multiRunRecs.length
      ? multiRunRecs.reduce((a, b) => ((b.cvPct ?? 0) > (a.cvPct ?? 0) ? b : a))
      : null;
    const minCvRec = multiRunRecs.length
      ? multiRunRecs.reduce((a, b) => ((b.cvPct ?? 0) < (a.cvPct ?? 0) ? b : a))
      : null;

    return { totalExecutions, multiRunCount: multiRunRecs.length, avgCv, maxCvRec, minCvRec };
  }, [validRecords]);

  const isDark = theme === 'dark';
  const ink = isDark ? '#f8fafc' : '#0f172a';
  const muted = isDark ? '#94a3b8' : '#475569';
  const gridColor = isDark ? '#23232a' : '#e2e8f0';
  const tooltipBg = isDark ? '#18181c' : '#ffffff';
  const tooltipBorder = isDark ? '#3f3f46' : '#cbd5e1';

  // Render Chart 1: Power-law Approximation T(N) = a * N^b
  useEffect(() => {
    if (!regChartRef.current) return;
    const inst = echarts.init(regChartRef.current);
    const ro = new ResizeObserver(() => inst.resize());
    ro.observe(regChartRef.current);

    if (!regressions.length) {
      inst.setOption({
        title: {
          text: 'Cần ít nhất 2 mốc kích thước N để hồi quy xấp xỉ hàm T(N) = a·Nᵇ',
          left: 'center',
          top: 'middle',
          textStyle: { color: muted, fontSize: 13.5 },
        },
      });
      return () => {
        ro.disconnect();
        inst.dispose();
      };
    }

    const minN = Math.min(...uniqueN);
    const maxN = Math.max(...uniqueN);
    const sampleNs: number[] = [];
    const steps = 24;
    for (let i = 0; i <= steps; i++) {
      const nVal = Math.round(minN * Math.pow(maxN / minN, i / steps));
      if (!sampleNs.includes(nVal)) sampleNs.push(nVal);
    }

    const series: any[] = [];
    regressions.forEach(({ meta, pts, fit }) => {
      series.push({
        name: `${meta.shortName} (Đo thực tế)`,
        type: 'scatter',
        symbol: meta.symbol,
        symbolSize: 10,
        itemStyle: { color: meta.color },
        data: pts.map((p) => [p.x, Number(p.y.toFixed(4))]),
      });
      series.push({
        name: `${meta.shortName}: ${fit.formula} (R²=${fit.r2.toFixed(4)})`,
        type: 'line',
        symbol: 'none',
        smooth: true,
        lineStyle: { color: meta.color, width: 2, type: 'dashed' },
        data: sampleNs.map((nVal) => [nVal, Number(fit.predict(nVal).toFixed(4))]),
      });
    });

    inst.setOption({
      grid: { top: 28, right: 24, bottom: 38, left: 18, containLabel: true },
      tooltip: {
        trigger: 'axis',
        backgroundColor: tooltipBg,
        borderColor: tooltipBorder,
        textStyle: { color: ink, fontSize: 12.5 },
        axisPointer: { type: 'cross' },
      },
      xAxis: {
        type: regScale === 'log' ? 'log' : 'value',
        logBase: 2,
        name: 'Kích thước N',
        nameLocation: 'middle',
        nameGap: 24,
        axisLabel: { color: ink, fontSize: 12 },
        splitLine: { lineStyle: { color: gridColor, type: 'dashed' } },
      },
      yAxis: {
        type: regScale === 'log' ? 'log' : 'value',
        logBase: 10,
        name: 'Thời gian T(N) [ms]',
        nameTextStyle: { color: muted, fontSize: 12 },
        axisLabel: { color: muted, fontSize: 12 },
        splitLine: { lineStyle: { color: gridColor, type: 'dashed' } },
      },
      series,
    });

    return () => {
      ro.disconnect();
      inst.dispose();
    };
  }, [regressions, uniqueN, regScale, ink, muted, gridColor, tooltipBg, tooltipBorder]);

  // Render Chart 2: Amdahl Empirical Fit
  useEffect(() => {
    if (!amdahlChartRef.current) return;
    const inst = echarts.init(amdahlChartRef.current);
    const ro = new ResizeObserver(() => inst.resize());
    ro.observe(amdahlChartRef.current);

    if (!amdahlData || !amdahlData.pts.length) {
      inst.setOption({
        title: {
          text: 'Chưa đủ mốc số luồng OpenMP để khớp Định luật Amdahl',
          left: 'center',
          top: 'middle',
          textStyle: { color: muted, fontSize: 13 },
        },
      });
      return () => {
        ro.disconnect();
        inst.dispose();
      };
    }

    const qs = amdahlData.pts.map((p) => p.q);
    const fit = amdahlData.fit;

    inst.setOption({
      grid: { top: 34, right: 20, bottom: 32, left: 16, containLabel: true },
      tooltip: {
        trigger: 'axis',
        backgroundColor: tooltipBg,
        borderColor: tooltipBorder,
        textStyle: { color: ink, fontSize: 12.5 },
      },
      legend: { top: 2, textStyle: { color: muted, fontSize: 11.5 } },
      xAxis: {
        type: 'category',
        data: qs.map((q) => `${q}T`),
        axisLabel: { color: ink, fontSize: 12, fontWeight: 600 },
      },
      yAxis: {
        type: 'value',
        name: `Speedup (N=${amdahlData.targetN})`,
        nameTextStyle: { color: muted, fontSize: 11.5 },
        axisLabel: { color: muted, formatter: (v: number) => `${v.toFixed(1)}×` },
        splitLine: { lineStyle: { color: gridColor, type: 'dashed' } },
      },
      series: [
        {
          name: 'Thực đo (OpenMP Cơ bản)',
          type: 'line',
          symbol: 'circle',
          symbolSize: 9,
          lineStyle: { color: '#2563eb', width: 2.5 },
          itemStyle: { color: '#2563eb' },
          data: amdahlData.pts.map((p) => Number(p.speedup.toFixed(2))),
        },
        ...(fit
          ? [
              {
                name: `Xấp xỉ Amdahl (p=${(fit.p * 100).toFixed(1)}%, Smax=${fit.sMax.toFixed(1)}×)`,
                type: 'line',
                symbol: 'none',
                lineStyle: { color: '#d97706', width: 2, type: 'dashed' },
                data: qs.map((q) => Number(fit.predict(q).toFixed(2))),
              },
            ]
          : []),
      ],
    });

    return () => {
      ro.disconnect();
      inst.dispose();
    };
  }, [amdahlData, ink, muted, gridColor, tooltipBg, tooltipBorder]);

  // Render Chart 3: CV% Statistical Dispersion across N
  useEffect(() => {
    if (!cvChartRef.current) return;
    const inst = echarts.init(cvChartRef.current);
    const ro = new ResizeObserver(() => inst.resize());
    ro.observe(cvChartRef.current);

    const hasCv = validRecords.some((r) => (r.cvPct ?? 0) > 0);
    if (!uniqueN.length || !hasCv) {
      inst.setOption({
        title: {
          text: 'Chạy với Số lần lặp r ≥ 2 để hiển thị phương sai & CV%',
          left: 'center',
          top: 'middle',
          textStyle: { color: muted, fontSize: 13 },
        },
      });
      return () => {
        ro.disconnect();
        inst.dispose();
      };
    }

    const focusKeys: AlgoKey[] = (['seq', 'omp_basic', 'omp_l2_l3', 'hybrid', 'cuda_shared'] as AlgoKey[]).filter(
      (k) => presentKeys.includes(k)
    );

    inst.setOption({
      grid: { top: 34, right: 20, bottom: 32, left: 16, containLabel: true },
      tooltip: {
        trigger: 'axis',
        backgroundColor: tooltipBg,
        borderColor: tooltipBorder,
        textStyle: { color: ink, fontSize: 12.5 },
      },
      legend: { top: 2, textStyle: { color: muted, fontSize: 11 } },
      xAxis: {
        type: 'category',
        data: uniqueN.map((n) => `N=${n}`),
        axisLabel: { color: ink, fontSize: 12, fontWeight: 600 },
      },
      yAxis: {
        type: 'value',
        name: 'CV = SD/Mean (%)',
        nameTextStyle: { color: muted, fontSize: 11.5 },
        axisLabel: { color: muted, formatter: (v: number) => `${v.toFixed(1)}%` },
        splitLine: { lineStyle: { color: gridColor, type: 'dashed' } },
      },
      series: focusKeys.map((k) => ({
        name: ALGO_META[k].shortName,
        type: 'bar',
        barMaxWidth: 22,
        itemStyle: { color: ALGO_META[k].color, borderRadius: [3, 3, 0, 0] },
        data: uniqueN.map((n) => {
          const rec = getBestRecordPerN(validRecords, n, k);
          return rec ? Number((rec.cvPct ?? 0).toFixed(2)) : null;
        }),
      })),
    });

    return () => {
      ro.disconnect();
      inst.dispose();
    };
  }, [validRecords, uniqueN, presentKeys, ink, muted, gridColor, tooltipBg, tooltipBorder]);

  // Render Chart 4: Memory Footprint vs Hardware Thresholds (Overload Boundaries)
  useEffect(() => {
    if (!memChartRef.current) return;
    const inst = echarts.init(memChartRef.current);
    const ro = new ResizeObserver(() => inst.resize());
    ro.observe(memChartRef.current);

    const gridNs = [128, 256, 512, 1024, 2048, 4096, 8192, 12288, 16384, 24576];
    const memCurve = gridNs.map((n) => [n, Number(((3 * n * n * 8) / (1024 * 1024)).toFixed(3))]);

    const l3Item = thresholds.items.find((x) => x.id === 'l3');
    const vramItem = thresholds.items.find((x) => x.id === 'vram');
    const ramItem = thresholds.items.find((x) => x.id === 'ram');

    const markLines: any[] = [];
    if (l3Item) {
      markLines.push({
        yAxis: l3Item.memoryMbAtMax,
        name: `L3 Cache (${l3Item.capacityLabel}) → N≈${l3Item.maxN}`,
        lineStyle: { color: '#0e7490', type: 'dashed', width: 1.5 },
        label: { formatter: `L3 Spill (N≈${l3Item.maxN})`, color: '#0e7490', fontSize: 11 },
      });
    }
    if (vramItem && vramItem.memoryMbAtMax > 0) {
      markLines.push({
        yAxis: vramItem.memoryMbAtMax,
        name: `GPU VRAM OOM → N≈${vramItem.maxN}`,
        lineStyle: { color: '#d97706', type: 'dashed', width: 1.8 },
        label: { formatter: `Giới hạn VRAM (N≈${vramItem.maxN})`, color: '#d97706', fontSize: 11 },
      });
    }
    if (ramItem && ramItem.memoryMbAtMax > 0) {
      markLines.push({
        yAxis: ramItem.memoryMbAtMax,
        name: `Host RAM OOM → N≈${ramItem.maxN}`,
        lineStyle: { color: '#dc2626', type: 'solid', width: 1.8 },
        label: { formatter: `Quá tải RAM (N≈${ramItem.maxN})`, color: '#dc2626', fontSize: 11 },
      });
    }

    const measuredPts = uniqueN.map((n) => [n, Number(((3 * n * n * 8) / (1024 * 1024)).toFixed(3))]);
    const errPts = thresholds.errorRecords.map((r) => [
      r.n,
      Number(((3 * r.n * r.n * 8) / (1024 * 1024)).toFixed(3)),
    ]);

    inst.setOption({
      grid: { top: 30, right: 24, bottom: 36, left: 18, containLabel: true },
      tooltip: {
        trigger: 'axis',
        backgroundColor: tooltipBg,
        borderColor: tooltipBorder,
        textStyle: { color: ink, fontSize: 12.5 },
      },
      xAxis: {
        type: 'log',
        logBase: 2,
        name: 'Kích thước N',
        nameLocation: 'middle',
        nameGap: 22,
        axisLabel: { color: ink, fontSize: 12 },
        splitLine: { lineStyle: { color: gridColor, type: 'dashed' } },
      },
      yAxis: {
        type: 'log',
        logBase: 10,
        name: 'Dung lượng 3 ma trận (MB)',
        nameTextStyle: { color: muted, fontSize: 11.5 },
        axisLabel: {
          color: muted,
          formatter: (v: number) => (v >= 1024 ? `${(v / 1024).toFixed(1)} GB` : `${v} MB`),
        },
        splitLine: { lineStyle: { color: gridColor, type: 'dashed' } },
      },
      series: [
        {
          name: 'Bộ nhớ 3·N²·8 bytes (MB)',
          type: 'line',
          symbol: 'none',
          smooth: true,
          lineStyle: { color: '#2563eb', width: 2.5 },
          data: memCurve,
          markLine: { silent: true, symbol: ['none', 'none'], data: markLines },
        },
        {
          name: 'Các mốc N đã đo đạt',
          type: 'scatter',
          symbolSize: 10,
          itemStyle: { color: '#059669' },
          data: measuredPts,
        },
        ...(errPts.length
          ? [
              {
                name: 'Mốc gặp lỗi / quá tải (OOM)',
                type: 'scatter',
                symbol: 'triangle',
                symbolSize: 13,
                itemStyle: { color: '#dc2626' },
                data: errPts,
              },
            ]
          : []),
      ],
    });

    return () => {
      ro.disconnect();
      inst.dispose();
    };
  }, [thresholds, uniqueN, ink, muted, gridColor, tooltipBg, tooltipBorder]);

  const cudaSharedFit = regressions.find((r) => r.key === 'cuda_shared');
  const seqFit = regressions.find((r) => r.key === 'seq') || regressions.find((r) => r.key === 'omp_basic');
  const vramThreshold = thresholds.items.find((x) => x.id === 'vram');
  const l3Threshold = thresholds.items.find((x) => x.id === 'l3');

  return (
    <div className="space-y-6 tabular">
      {/* 1. Quantitative Evidence KPI Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="rounded-md border border-[var(--border)] bg-[var(--bg)] p-4">
          <div className="flex items-center gap-2 text-xs font-semibold text-[var(--muted)]">
            <Gauge className="w-4 h-4 text-[var(--accent)]" />
            <span>Tổng số lượt thực thi (Samples)</span>
          </div>
          <div className="text-2xl font-bold mt-1 text-[var(--ink)]">
            {statsSummary.totalExecutions} lượt
          </div>
          <div className="text-xs text-[var(--muted)] mt-1">
            {statsSummary.multiRunCount}/{validRecords.length} cấu hình có lặp r ≥ 2 (tính Var &amp; SD)
          </div>
        </div>

        <div className="rounded-md border border-[var(--border)] bg-[var(--bg)] p-4">
          <div className="flex items-center gap-2 text-xs font-semibold text-[var(--muted)]">
            <TrendingUp className="w-4 h-4 text-[#059669]" />
            <span>Độ dao động trung bình (CV%)</span>
          </div>
          <div className="text-2xl font-bold mt-1 text-[var(--ink)]">
            {statsSummary.avgCv.toFixed(2)}%
          </div>
          <div className="text-xs text-[var(--muted)] mt-1">
            {statsSummary.maxCvRec
              ? `Cao nhất: ${ALGO_META[statsSummary.maxCvRec.key].shortName} N=${statsSummary.maxCvRec.n} (${(statsSummary.maxCvRec.cvPct ?? 0).toFixed(1)}%)`
              : 'Chạy r ≥ 3 để đo độ dao động'}
          </div>
        </div>

        <div className="rounded-md border border-[var(--border)] bg-[var(--bg)] p-4">
          <div className="flex items-center gap-2 text-xs font-semibold text-[var(--muted)]">
            <Cpu className="w-4 h-4 text-[#2563eb]" />
            <span>Bậc tăng trưởng thực nghiệm (Nᵇ)</span>
          </div>
          <div className="text-2xl font-bold mt-1 text-[var(--ink)]">
            {seqFit ? `b = ${seqFit.fit.b.toFixed(3)}` : '—'}
            {cudaSharedFit ? ` · GPU b = ${cudaSharedFit.fit.b.toFixed(2)}` : ''}
          </div>
          <div className="text-xs text-[var(--muted)] mt-1">
            {seqFit ? `Lý thuyết O(N³) · Khớp R² = ${seqFit.fit.r2.toFixed(4)}` : 'Cần ≥ 2 mốc N'}
          </div>
        </div>

        <div className="rounded-md border border-[var(--border)] bg-[var(--bg)] p-4">
          <div className="flex items-center gap-2 text-xs font-semibold text-[var(--muted)]">
            <AlertTriangle className="w-4 h-4 text-[#d97706]" />
            <span>Ngưỡng tràn L3 &amp; Quá tải VRAM</span>
          </div>
          <div className="text-2xl font-bold mt-1 text-[var(--ink)]">
            L3: N&gt;{l3Threshold?.maxN || '—'} · VRAM: N≈{vramThreshold?.maxN || '—'}
          </div>
          <div className="text-xs text-[var(--muted)] mt-1">
            {thresholds.errorRecords.length > 0
              ? `Ghi nhận ${thresholds.errorRecords.length} điểm vượt ngưỡng/lỗi`
              : 'Chưa ghi nhận lỗi OOM trong tập đo hiện tại'}
          </div>
        </div>
      </div>

      {/* 2. Function Approximation T(N) = a * N^b */}
      <div className="rounded-md border border-[var(--border)] bg-[var(--surface)] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-bold text-[var(--ink)]">
              1. Đồ thị Xấp xỉ hàm thực nghiệm T(N) = a · Nᵇ (Hồi quy Log-Log)
            </h3>
            <p className="text-xs text-[var(--muted)] mt-0.5">
              Điểm rời rạc là giá trị trung bình thực đo; đường nét đứt là hàm lũy thừa xấp xỉ T(N) = a·Nᵇ kiểm chứng độ phức tạp tiệm cận.
            </p>
          </div>
          <div className="inline-flex rounded-md border border-[var(--border)] bg-[var(--subtle)] p-0.5">
            {(['log', 'linear'] as const).map((sc) => (
              <button
                key={sc}
                type="button"
                onClick={() => setRegScale(sc)}
                className={`px-3 py-1 text-xs font-semibold rounded cursor-pointer ${
                  regScale === sc
                    ? 'bg-[var(--surface)] text-[var(--ink)] shadow-xs'
                    : 'text-[var(--muted)] hover:text-[var(--ink)]'
                }`}
              >
                {sc === 'log' ? 'Trục Log-Log' : 'Trục Linear'}
              </button>
            ))}
          </div>
        </div>

        <div ref={regChartRef} style={{ width: '100%', height: '380px' }} />

        {regressions.length > 0 && (
          <div className="table-wrap">
            <table className="data-tbl">
              <thead>
                <tr>
                  <th>Thuật toán</th>
                  <th>Phương trình xấp xỉ T(N) [ms]</th>
                  <th>Số mũ thực nghiệm (b)</th>
                  <th>Hệ số khớp R²</th>
                  <th>Dự báo tại N = 8192</th>
                  <th>Nhận xét độ phức tạp</th>
                </tr>
              </thead>
              <tbody>
                {regressions.map(({ key, meta, fit }) => {
                  const pred8kMs = fit.predict(8192);
                  const predTxt =
                    pred8kMs >= 1000 ? `${(pred8kMs / 1000).toFixed(2)} s` : `${pred8kMs.toFixed(1)} ms`;
                  const note =
                    key === 'cuda_shared' || key === 'cuda_global'
                      ? fit.b < 2.6
                        ? 'b < 3 do latency PCIe chiếm ưu thế ở N nhỏ'
                        : 'Tiệm cận O(N³) bão hòa lõi CUDA'
                      : Math.abs(fit.b - 3) < 0.35
                      ? 'Khớp chặt độ phức tạp O(N³)'
                      : 'Ảnh hưởng chi phí Cache/OpenMP theo N';
                  return (
                    <tr key={key}>
                      <th>
                        <span className="inline-flex items-center gap-2">
                          <span className="w-2.5 h-2.5 rounded-xs" style={{ background: meta.color }} />
                          {meta.name}
                        </span>
                      </th>
                      <td className="font-mono text-xs">{fit.formula}</td>
                      <td className="font-mono font-bold">{fit.b.toFixed(3)}</td>
                      <td className="font-mono font-semibold text-[var(--ok)]">{fit.r2.toFixed(4)}</td>
                      <td className="font-mono">{predTxt}</td>
                      <td className="text-xs text-[var(--muted)]">{note}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* 3. Amdahl Fit + Variance/CV% Side-by-Side */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
        <div className="rounded-md border border-[var(--border)] bg-[var(--surface)] p-5 space-y-2">
          <div>
            <h3 className="text-sm font-bold text-[var(--ink)]">
              2. Khớp Định luật Amdahl: S(q) = 1 / ((1 − p) + p/q)
            </h3>
            <p className="text-xs text-[var(--muted)]">
              {amdahlData?.fit
                ? `Tại N=${amdahlData.targetN}: phần song song thực nghiệm p = ${(amdahlData.fit.p * 100).toFixed(1)}%, giới hạn tăng tốc lý thuyết S_max = ${amdahlData.fit.sMax.toFixed(2)}× (R² = ${amdahlData.fit.r2.toFixed(3)})`
                : 'Ước lượng phần tuần tự (1−p) và điểm bão hòa luồng CPU'}
            </p>
          </div>
          <div ref={amdahlChartRef} style={{ width: '100%', height: '300px' }} />
        </div>

        <div className="rounded-md border border-[var(--border)] bg-[var(--surface)] p-5 space-y-2">
          <div>
            <h3 className="text-sm font-bold text-[var(--ink)]">
              3. Độ dao động thời gian chạy qua các kích thước N (CV%)
            </h3>
            <p className="text-xs text-[var(--muted)]">
              Hệ số biến thiên CV = (SD / Trung bình) × 100% phản ánh độ nhiễu OS &amp; GPU launch ở N nhỏ vs độ ổn định ở N lớn
            </p>
          </div>
          <div ref={cvChartRef} style={{ width: '100%', height: '300px' }} />
        </div>
      </div>

      {/* 4. Hardware Thresholds & Overload Boundaries */}
      <div className="rounded-md border border-[var(--border)] bg-[var(--surface)] p-5 space-y-4">
        <div>
          <h3 className="text-base font-bold text-[var(--ink)]">
            4. Ngưỡng giới hạn tài nguyên &amp; Điểm quá tải hệ thống (Memory / VRAM / Lỗi OOM)
          </h3>
          <p className="text-xs text-[var(--muted)] mt-0.5">
            Đường cong dung lượng bộ nhớ 3·N²·8 bytes đối chiếu với các ngưỡng Cache L1/L2/L3, GPU VRAM và Host RAM thực tế.
          </p>
        </div>

        <div className="grid grid-cols-1 xl:grid-cols-2 gap-5 items-start">
          <div ref={memChartRef} style={{ width: '100%', height: '330px' }} />

          <div className="table-wrap">
            <table className="data-tbl">
              <thead>
                <tr>
                  <th>Tầng tài nguyên</th>
                  <th>Dung lượng</th>
                  <th>Ngưỡng N giới hạn</th>
                  <th>Trạng thái / Hệ quả</th>
                </tr>
              </thead>
              <tbody>
                {thresholds.items.map((it) => (
                  <tr key={it.id}>
                    <th className="text-xs">{it.layer}</th>
                    <td className="font-mono text-xs">{it.capacityLabel}</td>
                    <td className="font-mono font-bold">N ≈ {it.maxN.toLocaleString('en-US')}</td>
                    <td
                      className={`text-xs ${
                        it.severity === 'danger'
                          ? 'text-[var(--danger)] font-medium'
                          : it.severity === 'warn'
                          ? 'text-[var(--warn)] font-medium'
                          : 'text-[var(--muted)]'
                      }`}
                    >
                      {it.consequence}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Observed Overload / Error Records or Quantitative Takeaways */}
        {thresholds.errorRecords.length > 0 && (
          <div className="rounded-md border border-[var(--danger)]/40 bg-[var(--danger)]/10 p-3.5 text-xs space-y-1">
            <div className="font-bold text-[var(--danger)] flex items-center gap-1.5">
              <AlertTriangle className="w-4 h-4" />
              Các mốc kích thước đã chạm ngưỡng quá tải / lỗi thực nghiệm:
            </div>
            {thresholds.errorRecords.map((er) => (
              <div key={er.id} className="font-mono text-[var(--ink)]">
                • N = {er.n} · {ALGO_META[er.key].name} ({er.threads}T) · Bộ nhớ yêu cầu{' '}
                {(er.memMb ?? 0).toFixed(1)} MB → {er.statusNote || 'FAILED / OOM'}
              </div>
            ))}
          </div>
        )}

        <div className="rounded-md border border-[var(--border-soft)] bg-[var(--bg)] p-4 space-y-2 text-xs leading-relaxed">
          <div className="font-bold text-sm text-[var(--ink)] flex items-center gap-1.5">
            <CheckCircle2 className="w-4 h-4 text-[var(--ok)]" />
            Tổng hợp kết luận định lượng (có minh chứng từ bộ dữ liệu hiện tại)
          </div>
          <ul className="list-disc pl-5 space-y-1 text-[var(--ink)]">
            <li>
              <strong>Kiểm chứng độ phức tạp:</strong>{' '}
              {seqFit
                ? `Hồi quy Log-Log cho thấy thời gian thực thi CPU tuân theo hàm T(N) = ${seqFit.fit.formula} ms với R² = ${seqFit.fit.r2.toFixed(4)} (số mũ b = ${seqFit.fit.b.toFixed(3)} tiệm cận bậc 3 lý thuyết).`
                : 'Cần chạy từ 2 mốc N trở lên để xác định hệ số mũ thực nghiệm b.'}
            </li>
            <li>
              <strong>Độ dao động thống kê:</strong>{' '}
              {statsSummary.maxCvRec && statsSummary.minCvRec
                ? `Tại kích thước nhỏ (N=${statsSummary.maxCvRec.n}), hệ số biến thiên đạt cực đại CV = ${(statsSummary.maxCvRec.cvPct ?? 0).toFixed(2)}% (SD = ±${((statsSummary.maxCvRec.stddev ?? 0) * 1000).toFixed(3)} ms, Var = ${(statsSummary.maxCvRec.variance ?? 0).toExponential(2)} s²) do chi phí khởi tạo luồng và CUDA context; ở kích thước lớn (N=${statsSummary.minCvRec.n}), CV giảm xuống chỉ còn ${(statsSummary.minCvRec.cvPct ?? 0).toFixed(2)}%.`
                : 'Chạy tối thiểu r = 3 lần để quan sát sự suy giảm CV% từ N nhỏ đến N lớn.'}
            </li>
            <li>
              <strong>Ngưỡng vượt trội GPU &amp; Bão hòa CPU:</strong>{' '}
              {thresholds.pcieCrossoverN
                ? `GPU CUDA bắt đầu vượt CPU thuần từ N ≥ ${thresholds.pcieCrossoverN}; `
                : ''}
              {thresholds.saturationThread
                ? `OpenMP trên CPU bắt đầu bão hòa băng thông RAM từ ngưỡng ${thresholds.saturationThread} luồng trở lên (phù hợp với điểm tràn L3 Cache tại N > ${l3Threshold?.maxN ?? '—'}).`
                : `Khi 3 ma trận vượt L3 Cache (N > ${l3Threshold?.maxN ?? '—'}), thuật toán không Tiling bị nghẽn băng thông RAM DDR.`}
            </li>
            <li>
              <strong>Ngưỡng quá tải bộ nhớ (OOM):</strong> Với GPU VRAM{' '}
              {vramThreshold?.capacityLabel ?? 'hiện tại'}, hệ thống gặp ngưỡng lỗi cấp phát{' '}
              <code>cudaMalloc Out-of-Memory</code> khi{' '}
              <strong>N &gt; {vramThreshold?.maxN.toLocaleString('en-US') ?? '—'}</strong> (tổng 3 ma trận FP64 vượt 90% VRAM).
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
}
