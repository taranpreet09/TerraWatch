"use client";

import type { ProgressEvent } from "@/lib/types";

const STATUS_LABELS: Record<string, string> = {
  queued:     "Queued",
  fetching:   "Fetching Satellite Data",
  detecting:  "Running Change Detection",
  predicting: "Predicting Future State",
  complete:   "Complete",
  failed:     "Failed",
};

const STATUS_COLORS: Record<string, string> = {
  queued:     "text-amber-600",
  fetching:   "text-blue-600",
  detecting:  "text-purple-600",
  predicting: "text-[var(--accent)]",
  complete:   "text-[var(--accent)]",
  failed:     "text-red-600",
};

const DOT_COLORS: Record<string, string> = {
  queued:     "bg-amber-400",
  fetching:   "bg-blue-500 animate-pulse",
  detecting:  "bg-purple-500 animate-pulse",
  predicting: "bg-[var(--accent)] animate-pulse",
  complete:   "bg-[var(--accent)]",
  failed:     "bg-red-500",
};

interface Props { event: ProgressEvent }

export default function ProgressBar({ event }: Props) {
  const isFailed = event.status === "failed";
  const isDone   = event.status === "complete";

  return (
    <div className="space-y-2 p-3 bg-[var(--bg-panel)] border border-[var(--border)] rounded-md">
      {/* Status row */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <div className={`w-2 h-2 rounded-full flex-shrink-0 ${DOT_COLORS[event.status] ?? "bg-gray-400"}`} />
          <span className={`font-mono text-xs font-semibold ${STATUS_COLORS[event.status] ?? "text-[var(--text-secondary)]"}`}>
            {STATUS_LABELS[event.status] ?? event.status}
          </span>
        </div>
        <span className="font-mono text-xs tabular-nums text-[var(--text-muted)] font-medium">
          {event.progress}%
        </span>
      </div>

      {/* Bar track */}
      <div className="h-1.5 bg-[var(--border)] rounded-full overflow-hidden">
        <div
          className={`h-full rounded-full progress-bar-inner ${isFailed ? "!bg-red-400" : ""}`}
          style={{ width: `${event.progress}%` }}
        />
      </div>

      {/* Message */}
      <p className="font-mono text-[11px] text-[var(--text-muted)] truncate">
        {isFailed
          ? `⚠ ${event.error || "Analysis failed — check worker logs"}`
          : event.message}
      </p>
    </div>
  );
}