"use client";

import type { ProgressEvent } from "@/lib/types";

const STATUS_LABELS: Record<string, string> = {
  queued:     "QUEUED",
  fetching:   "FETCHING GEE DATA",
  detecting:  "CHANGE DETECTION",
  predicting: "FUTURE PREDICTION",
  complete:   "COMPLETE",
  failed:     "FAILED",
};

interface Props {
  event: ProgressEvent;
}

export default function ProgressBar({ event }: Props) {
  const isFailed = event.status === "failed";
  const isDone   = event.status === "complete";

  return (
    <div className="space-y-1.5">
      {/* Status row */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          {!isDone && !isFailed && (
            <div className="w-1.5 h-1.5 rounded-full bg-scan animate-pulse" />
          )}
          {isDone && <div className="w-1.5 h-1.5 rounded-full bg-earth-400" />}
          {isFailed && <div className="w-1.5 h-1.5 rounded-full bg-red-500" />}

          <span className="font-mono text-xs text-earth-400">
            {STATUS_LABELS[event.status] || event.status.toUpperCase()}
          </span>
        </div>
        <span className="font-mono text-xs tabular-nums text-earth-600">
          {event.progress}%
        </span>
      </div>

      {/* Bar track */}
      <div className="h-1 bg-earth-900 border border-earth-800 overflow-hidden">
        <div
          className={`h-full progress-bar-inner ${
            isFailed ? "!bg-red-700 !shadow-none" : ""
          }`}
          style={{ width: `${event.progress}%` }}
        />
      </div>

      {/* Message */}
      <p className="font-mono text-xs text-earth-600 truncate">
        {isFailed ? `⚠ ${event.error || "Unknown error"}` : event.message}
      </p>
    </div>
  );
}