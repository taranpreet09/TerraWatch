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
    <div className="flex items-center gap-3 flex-wrap">
      <span className="font-mono text-[10px] font-semibold tracking-widest text-[var(--text-muted)] uppercase flex-shrink-0">
        Period
      </span>

      <div className="flex items-center gap-2">
        <label className="font-mono text-[11px] text-[var(--text-secondary)]">From</label>
        <select
          value={yearA}
          onChange={e => onChangeA(Number(e.target.value))}
          className="tw-select"
        >
          {YEARS.filter(y => y < yearB).map(y => (
            <option key={y} value={y}>{y}</option>
          ))}
        </select>
      </div>

      {/* Arrow */}
      <svg width="16" height="10" viewBox="0 0 16 10" fill="none" className="text-[var(--text-muted)] flex-shrink-0">
        <path d="M0 5h14M10 1l4 4-4 4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/>
      </svg>

      <div className="flex items-center gap-2">
        <label className="font-mono text-[11px] text-[var(--text-secondary)]">To</label>
        <select
          value={yearB}
          onChange={e => onChangeB(Number(e.target.value))}
          className="tw-select font-semibold text-[var(--accent)]"
        >
          {YEARS.filter(y => y > yearA).map(y => (
            <option key={y} value={y}>{y}</option>
          ))}
        </select>
      </div>

      <div className="font-mono text-[11px] text-[var(--text-muted)] bg-[var(--accent-light)] border border-[var(--border-strong)] rounded px-2 py-0.5">
        Δ {yearB - yearA} yr
      </div>
    </div>
  );
}