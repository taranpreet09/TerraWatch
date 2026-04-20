"use client";

import { useState, useEffect } from "react";
import { listJobs } from "@/lib/api";
import type { Job } from "@/lib/types";

const STATUS_DOT: Record<string, string> = {
  complete:   "dot-complete",
  failed:     "dot-failed",
  queued:     "dot-queued",
  fetching:   "dot-fetching",
  detecting:  "dot-detecting",
  predicting: "dot-predicting",
};

const STATUS_LABEL: Record<string, string> = {
  complete:   "Complete",
  failed:     "Failed",
  queued:     "Queued",
  fetching:   "Fetching",
  detecting:  "Detecting",
  predicting: "Predicting",
};

interface Props {
  onSelectJob:  (jobId: string) => void;
  activeJobId:  string | null;
}

export default function JobTimeline({ onSelectJob, activeJobId }: Props) {
  const [jobs, setJobs]         = useState<Job[]>([]);
  const [expanded, setExpanded] = useState(true);

  useEffect(() => {
    const load = () => listJobs().then(setJobs).catch(() => {});
    load();
    const interval = setInterval(load, 5000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="flex flex-col flex-1 bg-[var(--bg-surface)]">
      {/* Header */}
      <div
        className="tw-panel-header cursor-pointer select-none hover:bg-[var(--accent-light)] transition-colors"
        onClick={() => setExpanded(!expanded)}
      >
        <svg width="12" height="12" viewBox="0 0 12 12" fill="none" className="text-[var(--text-muted)]">
          <rect x="0" y="0" width="5" height="5" rx="1" fill="currentColor" opacity="0.6"/>
          <rect x="7" y="0" width="5" height="5" rx="1" fill="currentColor" opacity="0.4"/>
          <rect x="0" y="7" width="5" height="5" rx="1" fill="currentColor" opacity="0.4"/>
          <rect x="7" y="7" width="5" height="5" rx="1" fill="currentColor" opacity="0.6"/>
        </svg>
        <span className="tw-panel-header-label">Job History</span>
        <span className="font-mono text-[10px] text-[var(--text-muted)] bg-[var(--border)] px-1.5 py-0.5 rounded mr-1">
          {jobs.length}
        </span>
        <span className="text-[var(--text-muted)] text-xs">{expanded ? "▾" : "▸"}</span>
      </div>

      {expanded && (
        <div className="overflow-y-auto flex-1">
          {jobs.length === 0 && (
            <div className="px-4 py-10 text-center">
              <div className="text-2xl mb-2 opacity-30">📡</div>
              <p className="font-mono text-xs text-[var(--text-muted)]">No jobs yet</p>
              <p className="font-mono text-[10px] text-[var(--border-strong)] mt-1">Draw a region and run an analysis</p>
            </div>
          )}

          {jobs.map(job => (
            <div
              key={job.jobId}
              onClick={() => job.status === "complete" && onSelectJob(job.jobId)}
              className={`job-row ${job.status === "complete" ? "clickable" : ""} ${activeJobId === job.jobId ? "active" : ""}`}
            >
              {/* Status dot */}
              <div className={`w-2 h-2 rounded-full flex-shrink-0 ${STATUS_DOT[job.status] ?? "bg-gray-400"}`} />

              {/* Year range */}
              <span className="font-mono text-xs font-semibold text-[var(--text-primary)] flex-shrink-0 w-16">
                {job.yearA}–{job.yearB}
              </span>

              {/* Changed % */}
              {job.results?.changedPct !== undefined ? (
                <span className="font-mono text-xs text-[var(--accent)] font-semibold w-14 flex-shrink-0">
                  {job.results.changedPct.toFixed(1)}%
                </span>
              ) : (
                <span className="w-14 flex-shrink-0" />
              )}

              {/* Status label */}
              <span className="font-mono text-[11px] text-[var(--text-muted)] flex-1 truncate">
                {STATUS_LABEL[job.status] ?? job.status}
              </span>

              {/* Date */}
              <span className="font-mono text-[10px] text-[var(--border-strong)] flex-shrink-0">
                {new Date(job.createdAt).toLocaleDateString(undefined, { month: "short", day: "numeric" })}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}