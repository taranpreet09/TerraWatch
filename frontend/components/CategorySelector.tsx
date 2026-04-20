"use client";

export type AnalysisCategory =
  | "vegetation"
  | "deforestation"
  | "water"
  | "urban"
  | "landuse";

export const CATEGORIES: {
  id:          AnalysisCategory;
  label:       string;
  icon:        string;
  description: string;
  color:       string;
  bgColor:     string;
  borderColor: string;
}[] = [
  {
    id:          "vegetation",
    label:       "Vegetation",
    icon:        "🌿",
    description: "NDVI-based greenness & biomass change",
    color:       "#2d7a3a",
    bgColor:     "#e8f5e9",
    borderColor: "#a5d6a7",
  },
  {
    id:          "deforestation",
    label:       "Deforestation",
    icon:        "🌳",
    description: "Forest cover loss & fragmentation",
    color:       "#b06000",
    bgColor:     "#fff3e0",
    borderColor: "#ffcc80",
  },
  {
    id:          "water",
    label:       "Water Bodies",
    icon:        "💧",
    description: "Lake, river & wetland area changes",
    color:       "#1565c0",
    bgColor:     "#e3f2fd",
    borderColor: "#90caf9",
  },
  {
    id:          "urban",
    label:       "Urban Expansion",
    icon:        "🏙️",
    description: "Built-up area growth & sprawl",
    color:       "#6a1b9a",
    bgColor:     "#f3e5f5",
    borderColor: "#ce93d8",
  },
  {
    id:          "landuse",
    label:       "Land Use",
    icon:        "🗺️",
    description: "General land cover classification",
    color:       "#4a6250",
    bgColor:     "#f1f8e9",
    borderColor: "#c5e1a5",
  },
];

interface Props {
  selected:  AnalysisCategory;
  onChange:  (cat: AnalysisCategory) => void;
  disabled?: boolean;
}

export default function CategorySelector({ selected, onChange, disabled }: Props) {
  return (
    <div className="flex flex-col gap-1.5">
      <span className="font-mono text-[10px] font-semibold tracking-widest text-[var(--text-muted)] uppercase">
        Analysis Type
      </span>

      <div className="grid grid-cols-5 gap-1.5">
        {CATEGORIES.map(cat => {
          const isActive = selected === cat.id;
          return (
            <button
              key={cat.id}
              onClick={() => !disabled && onChange(cat.id)}
              disabled={disabled}
              title={cat.description}
              className="flex flex-col items-center gap-1 p-2 rounded-md border text-center transition-all"
              style={{
                background:   isActive ? cat.bgColor    : "var(--bg-surface)",
                borderColor:  isActive ? cat.color      : "var(--border)",
                cursor:       disabled ? "not-allowed"  : "pointer",
                opacity:      disabled ? 0.6            : 1,
                boxShadow:    isActive ? `0 0 0 2px ${cat.color}22` : "none",
              }}
            >
              <span className="text-base leading-none">{cat.icon}</span>
              <span
                className="font-mono text-[9px] font-semibold leading-tight"
                style={{ color: isActive ? cat.color : "var(--text-muted)" }}
              >
                {cat.label}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}