export interface ProgressEvent {
  status: "queued" | "fetching" | "detecting" | "predicting" | "complete" | "failed";
  progress: number;
  message: string;
  error?: string;
  results?: JobResult;
}

export interface Hotspot {
  area_hectares: number;
  area_pixels:   number;
  changed_pct:   number;      // density inside the hotspot's bbox
  center_lat:    number;
  center_lon:    number;
  bbox:          [number, number, number, number];   // [lonMin, latMin, lonMax, latMax]
}

export interface JobResult {
  changedPct:        number;
  trend:             "increasing" | "decreasing" | "stable";
  meanNdvi:          number;
  predictedYear:     number;
  analysisType?:     string;   // e.g. "deforestation", "water", "urban", "landuse"
  changeMaskPath?:   string;
  changeProbPath?:   string;
  predictedPath?:    string;
  changeHeatmapUrl?: string;

  // Tiled-detection additions
  tileGrid?:         [number, number];               // [n_rows, n_cols]
  aoiBbox?:          [number, number, number, number];
  hotspot?:          Hotspot | null;
  hotspots?:         Hotspot[];
}

export interface Job {
  jobId:        string;
  status:       string;
  progress:     number;
  yearA:        number;
  yearB:        number;
  createdAt:    string;
  completedAt?: string;
  results?:     JobResult;
}