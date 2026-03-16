"use client";

import { useState, useEffect } from "react";

export default function Header() {
  const [time, setTime] = useState("");
  const [apiStatus, setApiStatus] = useState<"ok" | "err" | "checking">("checking");

  useEffect(() => {
    const tick = () => setTime(new Date().toISOString().replace("T", " ").slice(0, 19));
    tick();
    const interval = setInterval(tick, 1000);
    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    fetch("http://localhost:3001/health")
      .then((r) => setApiStatus(r.ok ? "ok" : "err"))
      .catch(() => setApiStatus("err"));
  }, []);

  return (
    <header className="h-14 border-b border-earth-700/40 bg-terminal flex items-center px-6 gap-6 flex-shrink-0">
      {/* Logo */}
      <div className="flex items-center gap-3">
        <div className="w-7 h-7 relative">
          <div className="absolute inset-0 border border-scan rounded-sm opacity-60" />
          <div className="absolute inset-1 border border-scan/40 rounded-sm" />
          <div className="absolute inset-0 flex items-center justify-center">
            <div className="w-1.5 h-1.5 bg-scan rounded-full animate-pulse" />
          </div>
        </div>
        <span className="font-display font-800 text-sm tracking-[0.3em] text-sand-200 uppercase">
          Terra<span className="text-scan">Watch</span>
        </span>
      </div>

      <div className="h-4 w-px bg-earth-700/50" />

      {/* Subtitle */}
      <span className="font-mono text-xs text-earth-500 hidden md:block">
        SATELLITE ENVIRONMENTAL INTELLIGENCE
      </span>

      <div className="flex-1" />

      {/* Status indicators */}
      <div className="flex items-center gap-4">
        <div className="flex items-center gap-2">
          <div
            className={`w-1.5 h-1.5 rounded-full ${
              apiStatus === "ok"
                ? "bg-scan animate-pulse"
                : apiStatus === "err"
                ? "bg-red-500"
                : "bg-yellow-500"
            }`}
          />
          <span className="font-mono text-xs text-earth-500">
            {apiStatus === "ok" ? "CONNECTED" : apiStatus === "err" ? "OFFLINE" : "..."}
          </span>
        </div>

        <div className="h-4 w-px bg-earth-700/50" />

        <span className="font-mono text-xs text-earth-600 tabular-nums hidden sm:block">
          {time} UTC
        </span>
      </div>
    </header>
  );
}