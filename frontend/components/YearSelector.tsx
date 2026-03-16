"use client";

const YEARS = Array.from({ length: 10 }, (_, i) => 2015 + i);

interface Props {
  yearA: number;
  yearB: number;
  onChangeA: (y: number) => void;
  onChangeB: (y: number) => void;
}

export default function YearSelector({ yearA, yearB, onChangeA, onChangeB }: Props) {
  return (
    <div className="flex items-center gap-4">
      <span className="font-mono text-xs text-earth-500 flex-shrink-0">PERIOD</span>

      <div className="flex items-center gap-2 flex-1">
        <div className="flex items-center gap-2">
          <label className="font-mono text-xs text-earth-600">FROM</label>
          <select
            value={yearA}
            onChange={(e) => onChangeA(Number(e.target.value))}
            className="bg-void border border-earth-700/50 text-sand-200 font-mono text-xs px-2 py-1 focus:outline-none focus:border-scan transition-colors"
          >
            {YEARS.filter((y) => y < yearB).map((y) => (
              <option key={y} value={y}>{y}</option>
            ))}
          </select>
        </div>

        <div className="flex-1 h-px bg-earth-700/40 relative">
          <div className="absolute inset-0 flex items-center justify-center">
            <div className="w-2 h-2 rotate-45 border-r border-t border-earth-600" />
          </div>
        </div>

        <div className="flex items-center gap-2">
          <label className="font-mono text-xs text-earth-600">TO</label>
          <select
            value={yearB}
            onChange={(e) => onChangeB(Number(e.target.value))}
            className="bg-void border border-earth-700/50 text-scan font-mono text-xs px-2 py-1 focus:outline-none focus:border-scan transition-colors"
          >
            {YEARS.filter((y) => y > yearA).map((y) => (
              <option key={y} value={y}>{y}</option>
            ))}
          </select>
        </div>
      </div>

      <div className="font-mono text-xs text-earth-600">
        Δ {yearB - yearA}yr
      </div>
    </div>
  );
}