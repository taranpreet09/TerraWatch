"use client";

import type { JobResult } from "@/lib/types";
import type { AnalysisCategory } from "@/components/CategorySelector";

const CATEGORY_CONFIG: Record<AnalysisCategory, {
  areaLabel:    string;
  trendUp:      { label: string; color: string; bg: string; border: string };
  trendDown:    { label: string; color: string; bg: string; border: string };
  trendStable:  { label: string; color: string; bg: string; border: string };
  metric2Label: string;
  accentColor:  string;
}> = {
  vegetation: {
    areaLabel:    "Area Changed",
    trendUp:      { label: "Vegetation Gain",  color: "text-green-700",  bg: "bg-green-50",  border: "border-green-200"  },
    trendDown:    { label: "Vegetation Loss",   color: "text-red-600",    bg: "bg-red-50",    border: "border-red-200"    },
    trendStable:  { label: "Stable",            color: "text-amber-600",  bg: "bg-amber-50",  border: "border-amber-200"  },
    metric2Label: "Pred. NDVI",
    accentColor:  "#2d7a3a",
  },
  deforestation: {
    areaLabel:    "Forest Lost",
    trendUp:      { label: "Regrowth",          color: "text-green-700",  bg: "bg-green-50",  border: "border-green-200"  },
    trendDown:    { label: "Active Clearing",    color: "text-red-700",    bg: "bg-red-50",    border: "border-red-200"    },
    trendStable:  { label: "Stable Cover",       color: "text-amber-600",  bg: "bg-amber-50",  border: "border-amber-200"  },
    metric2Label: "Canopy NDVI",
    accentColor:  "#b06000",
  },
  water: {
    areaLabel:    "Surface Change",
    trendUp:      { label: "Water Expanding",   color: "text-blue-700",   bg: "bg-blue-50",   border: "border-blue-200"   },
    trendDown:    { label: "Water Receding",     color: "text-red-600",    bg: "bg-red-50",    border: "border-red-200"    },
    trendStable:  { label: "Stable Levels",      color: "text-slate-600",  bg: "bg-slate-50",  border: "border-slate-200"  },
    metric2Label: "NDWI Index",
    accentColor:  "#1565c0",
  },
  urban: {
    areaLabel:    "Built-up Growth",
    trendUp:      { label: "Rapid Expansion",   color: "text-purple-700", bg: "bg-purple-50", border: "border-purple-200" },
    trendDown:    { label: "Shrinkage",          color: "text-red-600",    bg: "bg-red-50",    border: "border-red-200"    },
    trendStable:  { label: "Stable Footprint",   color: "text-slate-600",  bg: "bg-slate-50",  border: "border-slate-200"  },
    metric2Label: "Surface Index",
    accentColor:  "#6a1b9a",
  },
  landuse: {
    areaLabel:    "Cover Changed",
    trendUp:      { label: "Intensifying",       color: "text-green-700",  bg: "bg-green-50",  border: "border-green-200"  },
    trendDown:    { label: "Degrading",           color: "text-red-600",    bg: "bg-red-50",    border: "border-red-200"    },
    trendStable:  { label: "Stable",              color: "text-amber-600",  bg: "bg-amber-50",  border: "border-amber-200"  },
    metric2Label: "NDVI Index",
    accentColor:  "#4a6250",
  },
};

interface Props {
  result:   JobResult;
  yearA:    number;
  yearB:    number;
  category: AnalysisCategory;
}

export default function StatsPanel({ result, yearA, yearB, category }: Props) {
  const cfg   = CATEGORY_CONFIG[category] ?? CATEGORY_CONFIG.vegetation;
  const trend = result.trend === "increasing" ? cfg.trendUp
              : result.trend === "decreasing" ? cfg.trendDown
              : cfg.trendStable;

  const ndviPct = Math.max(0, Math.min(100, ((result.meanNdvi + 1) / 2) * 100));

  return (
    <div className="border-b border-[var(--border)] bg-[var(--bg-surface)] px-4 py-4 animate-slide-up">

      {/* Header row */}
      <div className="flex items-center gap-2 mb-3">
        <span
          className="font-mono text-[10px] font-bold tracking-widest uppercase px-2 py-0.5 rounded"
          style={{ color: cfg.accentColor, background: `${cfg.accentColor}18` }}
        >
          {category}
        </span>
        <span className="font-mono text-[10px] text-[var(--text-muted)]">
          {yearA} → {yearB}
        </span>
        <div className="flex-1 h-px bg-[var(--border)]" />
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">

        {/* Changed area (global %) */}
        <div className="stat-card p-3">
          <div className="font-mono text-[10px] text-[var(--text-muted)] mb-1.5 uppercase tracking-wide">
            {cfg.areaLabel}
          </div>
          <div className="font-display text-2xl font-bold leading-none tabular-nums"
               style={{ color: cfg.accentColor }}>
            {result.changedPct.toFixed(1)}
            <span className="text-sm font-normal text-[var(--text-muted)] ml-0.5">%</span>
          </div>
          <div className="mt-2 h-1 bg-[var(--border)] rounded-full overflow-hidden">
            <div className="h-full rounded-full transition-all duration-700"
                 style={{ width: `${Math.min(100, result.changedPct)}%`, background: cfg.accentColor }} />
          </div>
          {result.tileGrid && (
            <div className="font-mono text-[9px] text-[var(--text-muted)] mt-1.5">
              Grid {result.tileGrid[0]}×{result.tileGrid[1]} • 10 m native
            </div>
          )}
        </div>

        {/* Secondary index */}
        <div className="stat-card p-3">
          <div className="font-mono text-[10px] text-[var(--text-muted)] mb-1.5 uppercase tracking-wide">
            {cfg.metric2Label}
          </div>
          <div className="font-display text-2xl font-bold text-[var(--text-primary)] leading-none tabular-nums">
            {result.meanNdvi.toFixed(3)}
          </div>
          <div className="mt-2 h-1 bg-[var(--border)] rounded-full overflow-hidden">
            <div className="h-full rounded-full transition-all duration-700"
                 style={{ width: `${ndviPct}%`, background: `hsl(${Math.round(ndviPct * 1.2)}, 55%, 42%)` }} />
          </div>
        </div>

        {/* Trend */}
        <div className={`stat-card p-3 ${trend.bg} ${trend.border}`}>
          <div className="font-mono text-[10px] text-[var(--text-muted)] mb-1.5 uppercase tracking-wide">Trend</div>
          <div className={`font-display text-2xl font-bold leading-none ${trend.color}`}>
            {result.trend === "increasing" ? "↑" : result.trend === "decreasing" ? "↓" : "→"}
          </div>
          <div className={`font-mono text-[10px] mt-1.5 font-semibold ${trend.color}`}>{trend.label}</div>
        </div>

        {/* Forecast year */}
        <div className="stat-card p-3">
          <div className="font-mono text-[10px] text-[var(--text-muted)] mb-1.5 uppercase tracking-wide">Forecast</div>
          <div className="font-display text-2xl font-bold text-[var(--text-primary)] leading-none tabular-nums">
            {result.predictedYear}
          </div>
          <div className="font-mono text-[10px] text-[var(--text-muted)] mt-1.5">Predicted year</div>
        </div>

      </div>

      {/* Hotspot row — solves the "% of tile changed hides local severity" problem */}
      {result.hotspot && result.hotspot.area_hectares > 0 && (
        <div className="mt-3 border rounded p-3"
             style={{ borderColor: `${cfg.accentColor}55`, background: `${cfg.accentColor}0a` }}>
          <div className="flex items-start gap-4 flex-wrap">
            <div>
              <div className="font-mono text-[10px] text-[var(--text-muted)] uppercase tracking-wide mb-0.5">
                Densest Cluster
              </div>
              <div className="font-display text-xl font-bold tabular-nums" style={{ color: cfg.accentColor }}>
                {result.hotspot.area_hectares.toFixed(1)}
                <span className="text-xs font-normal text-[var(--text-muted)] ml-1">ha</span>
              </div>
              <div className="font-mono text-[10px] text-[var(--text-muted)] mt-0.5">
                {result.hotspot.area_pixels.toLocaleString()} px @ 10 m
              </div>
            </div>

            <div>
              <div className="font-mono text-[10px] text-[var(--text-muted)] uppercase tracking-wide mb-0.5">
                Cluster Density
              </div>
              <div className="font-display text-xl font-bold tabular-nums text-[var(--text-primary)]">
                {result.hotspot.changed_pct.toFixed(0)}
                <span className="text-xs font-normal text-[var(--text-muted)] ml-0.5">%</span>
              </div>
              <div className="font-mono text-[10px] text-[var(--text-muted)] mt-0.5">
                inside hotspot bbox
              </div>
            </div>

            <div>
              <div className="font-mono text-[10px] text-[var(--text-muted)] uppercase tracking-wide mb-0.5">
                Location
              </div>
              <div className="font-mono text-[12px] tabular-nums text-[var(--text-primary)]">
                {result.hotspot.center_lat.toFixed(4)}, {result.hotspot.center_lon.toFixed(4)}
              </div>
              <div className="font-mono text-[10px] text-[var(--text-muted)] mt-0.5">
                {result.hotspots && result.hotspots.length > 1
                  ? `+ ${result.hotspots.length - 1} more cluster${result.hotspots.length - 1 > 1 ? 's' : ''}`
                  : 'single dominant cluster'}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}