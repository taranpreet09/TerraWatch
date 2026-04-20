"use client";

import { useState, useEffect } from "react";

const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:3001";

export default function Header() {
  const [time, setTime]         = useState("");
  const [apiStatus, setApiStatus] = useState<"ok" | "err" | "checking">("checking");

  useEffect(() => {
    const tick = () => setTime(new Date().toISOString().replace("T", " ").slice(0, 19));
    tick();
    const interval = setInterval(tick, 1000);
    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    fetch(`${API}/health`)
      .then(r => setApiStatus(r.ok ? "ok" : "err"))
      .catch(() => setApiStatus("err"));
  }, []);

  return (
    <header className="tw-header h-14 flex items-center px-5 gap-5 flex-shrink-0">
      {/* Logo */}
      <div className="flex items-center gap-2.5">
        {/* Icon: simple satellite dish shape */}
        <div className="w-7 h-7 rounded-md bg-accent/20 border border-accent/40 flex items-center justify-center flex-shrink-0">
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
            <circle cx="8" cy="8" r="2.5" fill="#4caf50"/>
            <path d="M8 1v2M8 13v2M1 8h2M13 8h2" stroke="#4caf50" strokeWidth="1.5" strokeLinecap="round"/>
            <path d="M3.5 3.5l1.4 1.4M11.1 11.1l1.4 1.4M11.1 4.9l-1.4 1.4M4.9 11.1l-1.4 1.4" stroke="#4caf50" strokeWidth="1" strokeLinecap="round" opacity="0.6"/>
          </svg>
        </div>

        <div>
          <div className="font-display font-bold text-sm tracking-wide text-white leading-none">
            Terra<span className="text-accent-glow">Watch</span>
          </div>
          <div className="font-mono text-[9px] text-white/40 tracking-widest uppercase leading-none mt-0.5">
            Satellite Intelligence
          </div>
        </div>
      </div>

      <div className="h-5 w-px bg-white/10" />

      {/* Nav label */}
      <span className="font-mono text-xs text-white/40 hidden md:block tracking-wide">
        Environmental Change Detection
      </span>

      <div className="flex-1" />

      {/* Status + time */}
      <div className="flex items-center gap-4">
        {/* API status */}
        <div className="flex items-center gap-1.5">
          <div className={`w-1.5 h-1.5 rounded-full ${
            apiStatus === "ok"       ? "bg-accent-glow" :
            apiStatus === "err"      ? "bg-red-400" :
                                       "bg-yellow-400"
          }`} />
          <span className="font-mono text-[11px] text-white/50">
            {apiStatus === "ok" ? "API ONLINE" : apiStatus === "err" ? "API OFFLINE" : "CONNECTING"}
          </span>
        </div>

        <div className="h-4 w-px bg-white/10" />

        {/* Clock */}
        <span className="font-mono text-[11px] text-white/35 tabular-nums hidden sm:block">
          {time} UTC
        </span>
      </div>
    </header>
  );
}