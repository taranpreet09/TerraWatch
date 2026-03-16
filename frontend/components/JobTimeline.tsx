"use client";

import { useState, useEffect } from "react";
import { listJobs } from "@/lib/api";
import type { Job } from "@/lib/types";

const STATUS_DOT: Record<string, string> = {
  complete:   "bg-scan",
  failed:     "bg-red-500",
  queued:     "bg-yellow-500",
  fetching:   "bg-blue-400 animate-pulse",
  detecting:  "bg-purple-400 animate-pulse",
  predicting: "bg-earth-400 animate-pulse",
};

interface Props {
  onSelectJob: (jobId: string) => void;
  activeJobId: string | null;
}

export default function JobTimeline({ onSelectJob, activeJobId }: Props) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [expanded, setExpanded] = useState(true);

  useEffect(() => {
    const load = () => listJobs().then(setJobs);
    load();
    const interval = setInterval(load, 5000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="flex flex-col flex-1">
      {/* Header */}
      <div
        className="flex items-center gap-2 px-4 py-3 border-b border-earth-700/30 cursor-pointer select-none hover:bg-earth-900/20 transition-colors"
        onClick={() => setExpanded(!expanded)}
      >
        <div className="w-1 h-4 bg-sand-300/60" />
        <span className="font-mono text-xs tracking-widest text-earth-500 flex-1">
          JOB HISTORY
        </span>
        <span className="font-mono text-xs text-earth-700 mr-2">{jobs.length}</span>
        <span className="font-mono text-xs text-earth-700">{expanded ? "▼" : "▶"}</span>
      </div>

      {expanded && (
        <div className="overflow-y-auto flex-1">
          {jobs.length === 0 && (
            <div className="px-4 py-8 text-center font-mono text-xs text-earth-800">
              NO JOBS FOUND
            </div>
          )}

          {jobs.map((job) => (
            <div
              key={job.jobId}
              onClick={() => job.status === "complete" && onSelectJob(job.jobId)}
              className={`
                flex items-center gap-3 px-4 py-3 border-b border-earth-900/50
                transition-colors
                ${job.status === "complete" ? "cursor-pointer hover:bg-earth-900/30" : "cursor-default"}
                ${activeJobId === job.jobId ? "bg-earth-900/40 border-l-2 border-l-scan" : "border-l-2 border-l-transparent"}
              `}
            >
              {/* Status dot */}
              <div className={`w-2 h-2 rounded-full flex-shrink-0 ${STATUS_DOT[job.status] || "bg-earth-700"}`} />

              {/* Years */}
              <span className="font-mono text-xs text-sand-200 flex-shrink-0 w-16">
                {job.yearA}→{job.yearB}
              </span>

              {/* Changed pct */}
              {job.results?.changedPct !== undefined && (
                <span className="font-mono text-xs text-scan w-14 flex-shrink-0">
                  {job.results.changedPct.toFixed(1)}%
                </span>
              )}

              {/* Status label */}
              <span className="font-mono text-xs text-earth-600 flex-1 truncate">
                {job.status.toUpperCase()}
              </span>

              {/* Date */}
              <span className="font-mono text-xs text-earth-700 flex-shrink-0">
                {new Date(job.createdAt).toLocaleDateString()}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}