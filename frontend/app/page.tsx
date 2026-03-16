"use client";

import { useState, useEffect } from "react";
import dynamic from "next/dynamic";
import AnalysisPanel from "@/components/AnalysisPanel";
import JobTimeline from "@/components/JobTimeline";
import ProgressBar from "@/components/ProgressBar";
import Header from "@/components/Header";
import YearSelector from "@/components/YearSelector";
import StatsPanel from "@/components/StatsPanel";
import { useSocket } from "@/lib/useSocket";
import { submitJob, getJob } from "@/lib/api";
import type { JobResult, ProgressEvent } from "@/lib/types";

// Leaflet must be client-side only
const MapPanel = dynamic(() => import("@/components/MapPanel"), { ssr: false });

export default function Home() {
  const [region, setRegion]         = useState<any>(null);
  const [yearA, setYearA]           = useState(2016);
  const [yearB, setYearB]           = useState(2024);
  const [jobId, setJobId]           = useState<string | null>(null);
  const [progress, setProgress]     = useState<ProgressEvent | null>(null);
  const [result, setResult]         = useState<JobResult | null>(null);
  const [isRunning, setIsRunning]   = useState(false);
  const [activeJob, setActiveJob]   = useState<string | null>(null);  // for timeline drill-down

  // WebSocket progress
  const { subscribeToJob } = useSocket("http://localhost:3001");

  useEffect(() => {
    if (!jobId) return;

    const unsub = subscribeToJob(jobId, (event: ProgressEvent) => {
      setProgress(event);

      if (event.status === "complete") {
        setIsRunning(false);
        // Fetch full result
        getJob(jobId).then((job) => {
          if (job.results) setResult(job.results);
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
      const { jobId: newJobId } = await submitJob({ region, yearA, yearB });
      setJobId(newJobId);
      setProgress({ status: "queued", progress: 0, message: "Job queued..." });
    } catch (err: any) {
      console.error("Job submission failed:", err);
      setIsRunning(false);
    }
  };

  const handleSelectJob = async (id: string) => {
    setActiveJob(id);
    const job = await getJob(id);
    if (job.results) {
      setResult(job.results);
      setYearA(job.yearA);
      setYearB(job.yearB);
    }
  };

  return (
    <div className="min-h-screen bg-void flex flex-col" style={{ animation: "crt-flicker 8s ease infinite" }}>
      <Header />

      <main className="flex-1 flex flex-col lg:flex-row gap-0 overflow-hidden" style={{ height: "calc(100vh - 56px)" }}>

        {/* ── Left Panel: Map + Controls ── */}
        <div className="flex flex-col lg:w-[58%] border-r border-earth-700/30">
          {/* Map */}
          <div className="relative flex-1 min-h-[400px]">
            <div className="scan-overlay" />
            <MapPanel onRegionSelect={setRegion} result={result} yearA={yearA} yearB={yearB} />

            {/* Region drawn badge */}
            {region && (
              <div className="absolute top-3 left-3 z-[500] bg-void/90 border border-scan/40 px-3 py-1 text-xs font-mono text-scan">
                ◉ REGION LOCKED
              </div>
            )}
          </div>

          {/* Controls bar */}
          <div className="border-t border-earth-700/30 bg-terminal px-4 py-3 flex flex-col gap-3">
            <YearSelector yearA={yearA} yearB={yearB} onChangeA={setYearA} onChangeB={setYearB} />

            <div className="flex items-center gap-3">
              <button
                onClick={handleRunAnalysis}
                disabled={!region || isRunning}
                className="btn-neon px-6 py-2 text-xs flex-1"
              >
                {isRunning ? "◌ ANALYZING..." : "▶ RUN ANALYSIS"}
              </button>

              {!region && (
                <span className="text-xs font-mono text-earth-500">
                  ← Draw a region on the map
                </span>
              )}
            </div>

            {/* Progress */}
            {progress && (
              <ProgressBar event={progress} />
            )}
          </div>
        </div>

        {/* ── Right Panel: Results + AI + Timeline ── */}
        <div className="flex flex-col lg:w-[42%] overflow-y-auto">

          {/* Stats */}
          {result && (
            <StatsPanel result={result} yearA={yearA} yearB={yearB} />
          )}

          {/* AI Analysis Panel */}
          <AnalysisPanel result={result} yearA={yearA} yearB={yearB} region={region} />

          {/* Job Timeline */}
          <JobTimeline onSelectJob={handleSelectJob} activeJobId={activeJob || jobId} />
        </div>

      </main>
    </div>
  );
}