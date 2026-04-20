"use client";

import { useState, useEffect } from "react";
import dynamic from "next/dynamic";
import AnalysisPanel               from "@/components/AnalysisPanel";
import JobTimeline                 from "@/components/JobTimeline";
import ProgressBar                 from "@/components/ProgressBar";
import Header                      from "@/components/Header";
import YearSelector                from "@/components/YearSelector";
import StatsPanel                  from "@/components/StatsPanel";
import CategorySelector            from "@/components/CategorySelector";
import type { AnalysisCategory }   from "@/components/CategorySelector";
import { useSocket }               from "@/lib/useSocket";
import { submitJob, getJob }       from "@/lib/api";
import type { JobResult, ProgressEvent } from "@/lib/types";

const MapPanel = dynamic(() => import("@/components/MapPanel"), { ssr: false });

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:3001";

export default function Home() {
  const [region, setRegion]         = useState<any>(null);
  const [yearA, setYearA]           = useState(2016);
  const [yearB, setYearB]           = useState(2024);
  const [category, setCategory]     = useState<AnalysisCategory>("vegetation");
  const [jobId, setJobId]           = useState<string | null>(null);
  const [progress, setProgress]     = useState<ProgressEvent | null>(null);
  const [result, setResult]         = useState<JobResult | null>(null);
  const [isRunning, setIsRunning]   = useState(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);

  const { subscribeToJob } = useSocket(API_URL);

  useEffect(() => {
    if (!jobId) return;
    const unsub = subscribeToJob(jobId, (event: ProgressEvent) => {
      setProgress(event);
      if (event.status === "complete") {
        setIsRunning(false);
        getJob(jobId).then(job => {
          if (job.results) setResult({ ...job.results, analysisType: category });
        });
      } else if (event.status === "failed") {
        setIsRunning(false);
      }
    });
    return unsub;
  }, [jobId]);

  const handleRunAnalysis = async () => {
    if (!region) return;
    setIsRunning(true);
    setProgress(null);
    setResult(null);

    try {
      const { jobId: newJobId } = await submitJob({ region, yearA, yearB, analysisType: category });
      setJobId(newJobId);
      setActiveJobId(newJobId);
      setProgress({ status: "queued", progress: 0, message: "Job queued..." });
    } catch (err: any) {
      console.error("Job submission failed:", err);
      setIsRunning(false);
    }
  };

  const handleSelectJob = async (id: string) => {
    setActiveJobId(id);
    setProgress(null);
    const job = await getJob(id);
    if (job.results) {
      setResult(job.results);
      setYearA(job.yearA);
      setYearB(job.yearB);
      setJobId(id);
      if (job.results.analysisType) setCategory(job.results.analysisType as AnalysisCategory);
    }
  };

  return (
    <div className="min-h-screen bg-[var(--bg-base)] flex flex-col">
      <Header />

      <main className="flex-1 flex flex-col lg:flex-row overflow-hidden"
            style={{ height: "calc(100vh - 56px)" }}>

        {/* ── Left: Map + Controls ─────────────────────────────────────── */}
        <div className="flex flex-col lg:w-[58%] border-r border-[var(--border)]">

          {/* Map */}
          <div className="relative flex-1 min-h-[400px]">
            <div className="scan-overlay" />
            <MapPanel
              onRegionSelect={setRegion}
              result={result}
              yearA={yearA}
              yearB={yearB}
            />
            {region && (
              <div className="absolute top-3 left-3 z-[500] region-badge flex items-center gap-1.5">
                <div className="w-1.5 h-1.5 rounded-full bg-[var(--accent)]" />
                Region Selected
              </div>
            )}
          </div>

          {/* Controls bar */}
          <div className="border-t border-[var(--border)] bg-[var(--bg-surface)] px-4 py-3 flex flex-col gap-3">

            {/* Row 1: Year selector */}
            <YearSelector
              yearA={yearA} yearB={yearB}
              onChangeA={setYearA} onChangeB={setYearB}
            />

            {/* Row 2: Category selector */}
            <CategorySelector
              selected={category}
              onChange={setCategory}
              disabled={isRunning}
            />

            {/* Row 3: Run button */}
            <div className="flex items-center gap-3">
              <button
                onClick={handleRunAnalysis}
                disabled={!region || isRunning}
                className="btn-primary flex-1 py-2.5"
              >
                {isRunning ? (
                  <>
                    <svg className="animate-spin w-3.5 h-3.5" viewBox="0 0 24 24" fill="none">
                      <circle cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="3" opacity="0.3"/>
                      <path d="M12 2a10 10 0 0 1 10 10" stroke="currentColor" strokeWidth="3" strokeLinecap="round"/>
                    </svg>
                    Analyzing...
                  </>
                ) : (
                  <>
                    <svg width="13" height="13" viewBox="0 0 13 13" fill="none">
                      <polygon points="3,1 12,6.5 3,12" fill="currentColor"/>
                    </svg>
                    Run Analysis
                  </>
                )}
              </button>

              {!region && (
                <span className="text-xs font-mono text-[var(--text-muted)]">
                  ← Draw a region on the map first
                </span>
              )}
            </div>

            {/* Progress bar */}
            {progress && <ProgressBar event={progress} />}
          </div>
        </div>

        {/* ── Right: Results + AI + Timeline ───────────────────────────── */}
        <div className="flex flex-col lg:w-[42%] overflow-y-auto bg-[var(--bg-surface)]">

          {result && (
            <StatsPanel
              result={result}
              yearA={yearA}
              yearB={yearB}
              category={category}
            />
          )}

          <AnalysisPanel
            result={result}
            yearA={yearA}
            yearB={yearB}
            region={region}
            jobId={activeJobId}
            category={category}
          />

          <JobTimeline
            onSelectJob={handleSelectJob}
            activeJobId={activeJobId}
          />

        </div>
      </main>
    </div>
  );
}