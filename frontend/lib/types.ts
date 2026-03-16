export interface ProgressEvent {
  status: "queued" | "fetching" | "detecting" | "predicting" | "complete" | "failed";
  progress: number;
  message: string;
  error?: string;
  results?: JobResult;
}

export interface JobResult {
  changedPct: number;
  trend: "increasing" | "decreasing" | "stable";
  meanNdvi: number;
  predictedYear: number;
  changeMaskPath?: string;
  changeProbPath?: string;
  predictedPath?: string;
}

export interface Job {
  jobId: string;
  status: string;
  progress: number;
  yearA: number;
  yearB: number;
  createdAt: string;
  completedAt?: string;
  results?: JobResult;
}