const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:3001";

export async function submitJob(body: {
  region:       any;
  yearA:        number;
  yearB:        number;
  analysisType: string;
}): Promise<{ jobId: string; status: string; analysisType: string }> {
  const res = await fetch(`${API}/api/jobs`, {
    method:  "POST",
    headers: { "Content-Type": "application/json" },
    body:    JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.error || "Failed to submit job");
  }
  return res.json();
}

export async function getJob(jobId: string) {
  const res = await fetch(`${API}/api/jobs/${jobId}`);
  if (!res.ok) throw new Error("Failed to fetch job");
  return res.json();
}

export async function listJobs() {
  const res = await fetch(`${API}/api/jobs`);
  if (!res.ok) return [];
  return res.json();
}