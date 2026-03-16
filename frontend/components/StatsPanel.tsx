"use client";

import type { JobResult } from "@/lib/types";

const TREND_CONFIG = {
  increasing: { icon: "↑", color: "text-scan", label: "VEGETATION GAIN" },
  decreasing: { icon: "↓", color: "text-red-400", label: "VEGETATION LOSS" },
  stable:     { icon: "→", color: "text-sand-300", label: "STABLE" },
};

interface Props {
  result: JobResult;
  yearA: number;
  yearB: number;
}

export default function StatsPanel({ result, yearA, yearB }: Props) {
  const trend = TREND_CONFIG[result.trend] || TREND_CONFIG.stable;
  const ndviPct = ((result.meanNdvi + 1) / 2 * 100).toFixed(0);

  return (
    <div className="border-b border-earth-700/30 bg-terminal/50 px-4 py-4 animate-slide-up">
      <div className="flex items-center gap-2 mb-3">
        <div className="w-1 h-4 bg-scan" />
        <span className="font-mono text-xs tracking-widest text-earth-500">
          ANALYSIS RESULTS — {yearA}→{yearB}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        {/* Changed area */}
        <div className="stat-card p-3">
          <div className="font-mono text-xs text-earth-600 mb-1">AREA CHANGED</div>
          <div className="font-display text-2xl font-bold text-scan tabular-nums">
            {result.changedPct.toFixed(1)}
            <span className="text-sm text-earth-400">%</span>
          </div>
        </div>

        {/* NDVI */}
        <div className="stat-card p-3">
          <div className="font-mono text-xs text-earth-600 mb-1">PRED. NDVI</div>
          <div className="font-display text-2xl font-bold text-sand-200 tabular-nums">
            {result.meanNdvi.toFixed(3)}
          </div>
          <div className="mt-1 h-0.5 bg-earth-800">
            <div
              className="h-full bg-earth-400"
              style={{ width: `${Math.max(0, Math.min(100, Number(ndviPct)))}%` }}
            />
          </div>
        </div>

        {/* Trend */}
        <div className="stat-card p-3">
          <div className="font-mono text-xs text-earth-600 mb-1">VEGETATION</div>
          <div className={`font-display text-2xl font-bold ${trend.color} flex items-center gap-1`}>
            <span>{trend.icon}</span>
          </div>
          <div className={`font-mono text-xs mt-1 ${trend.color}`}>
            {trend.label}
          </div>
        </div>

        {/* Predicted year */}
        <div className="stat-card p-3">
          <div className="font-mono text-xs text-earth-600 mb-1">PREDICTION</div>
          <div className="font-display text-2xl font-bold text-sand-300 tabular-nums">
            {result.predictedYear}
          </div>
          <div className="font-mono text-xs text-earth-600 mt-1">FORECAST YEAR</div>
        </div>
      </div>
    </div>
  );
}