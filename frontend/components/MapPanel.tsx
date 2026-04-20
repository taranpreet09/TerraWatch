"use client";

import { useEffect, useRef, useState, useCallback } from "react";
import type { JobResult } from "@/lib/types";

interface Props {
  onRegionSelect: (region: any) => void;
  result: JobResult | null;
  yearA: number;
  yearB: number;
}

const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:3001";

export default function MapPanel({ onRegionSelect, result, yearA, yearB }: Props) {
  const mapRef         = useRef<HTMLDivElement>(null);
  const leafletRef     = useRef<any>(null);
  const drawnRef       = useRef<any>(null);
  const heatmapRef     = useRef<any>(null);
  const drawnBoundsRef = useRef<any>(null);

  const [sliderVal, setSliderVal]     = useState(50);
  const [showSlider, setShowSlider]   = useState(false);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [coords, setCoords]           = useState("");
  const [heatmapError, setHeatmapError] = useState(false);

  // ── Add heatmap overlay — extracted so it can be called from two places ──
  const addHeatmap = useCallback(async (result: JobResult) => {
    const map    = leafletRef.current;
    const bounds = drawnBoundsRef.current;
    if (!map || !bounds || !result.changeHeatmapUrl) return;

    const L = (await import("leaflet")).default;

    // Remove previous overlay
    if (heatmapRef.current) {
      map.removeLayer(heatmapRef.current);
      heatmapRef.current = null;
    }

    const url = result.changeHeatmapUrl.startsWith("http")
      ? result.changeHeatmapUrl
      : `${API}${result.changeHeatmapUrl}`;

    console.log("🗺️ Loading heatmap from:", url);

    // Test the URL is reachable before adding overlay
    try {
      const check = await fetch(url, { method: "HEAD" });
      if (!check.ok) {
        console.warn("Heatmap URL not reachable:", check.status, url);
        setHeatmapError(true);
        return;
      }
    } catch (e) {
      console.warn("Heatmap fetch check failed:", e);
      setHeatmapError(true);
      return;
    }

    setHeatmapError(false);

    const overlay = L.imageOverlay(url, bounds, {
      opacity:     0.75,
      interactive: false,
      className:   "tw-heatmap-overlay",
    });

    overlay.addTo(map);
    heatmapRef.current = overlay;
    setShowHeatmap(true);
    setShowSlider(true);
    map.fitBounds(bounds, { padding: [40, 40] });
  }, []);

  // ── Init map ───────────────────────────────────────────────────────────
  useEffect(() => {
    if (!mapRef.current || (mapRef.current as any)._leaflet_id) return;

    let isMounted = true;

    (async () => {
      const L = (await import("leaflet")).default;
      await import("leaflet-draw");

      if (!isMounted || !mapRef.current || (mapRef.current as any)._leaflet_id) return;

      delete (L.Icon.Default.prototype as any)._getIconUrl;
      L.Icon.Default.mergeOptions({
        iconRetinaUrl: "https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/images/marker-icon-2x.png",
        iconUrl:       "https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/images/marker-icon.png",
        shadowUrl:     "https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/images/marker-shadow.png",
      });

      const map = L.map(mapRef.current, {
        center:      [-3.5, -60],
        zoom:        6,
        zoomControl: false,
      });

      // Light tile layer
      L.tileLayer(
        "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
        {
          attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> &copy; <a href="https://carto.com/">CARTO</a>',
          subdomains: "abcd",
          maxZoom: 19,
        }
      ).addTo(map);

      L.control.zoom({ position: "bottomright" }).addTo(map);

      const drawnItems = new L.FeatureGroup();
      map.addLayer(drawnItems);
      drawnRef.current = drawnItems;

      const drawControl = new (L as any).Control.Draw({
        draw: {
          rectangle: {
            shapeOptions: { color: "#2d7a3a", weight: 2, opacity: 1, fillOpacity: 0.08, dashArray: "6 4" },
          },
          polygon: {
            shapeOptions: { color: "#2d7a3a", weight: 2, opacity: 1, fillOpacity: 0.08, dashArray: "6 4" },
          },
          circle:       false,
          circlemarker: false,
          marker:       false,
          polyline:     false,
        },
        edit:     { featureGroup: drawnItems },
        position: "topright",
      });
      map.addControl(drawControl);

      map.on((L as any).Draw.Event.CREATED, (e: any) => {
        drawnItems.clearLayers();
        drawnItems.addLayer(e.layer);
        drawnBoundsRef.current = e.layer.getBounds();
        const geojson = e.layer.toGeoJSON();
        onRegionSelect(geojson.geometry);
        setShowSlider(false);
        setHeatmapError(false);
      });

      map.on("mousemove", (e: any) => {
        setCoords(`${e.latlng.lat.toFixed(4)}, ${e.latlng.lng.toFixed(4)}`);
      });

      leafletRef.current = map;
    })();

    return () => {
      isMounted = false;
      if (leafletRef.current) {
        leafletRef.current.remove();
        leafletRef.current = null;
      }
    };
  }, []);

  // ── Load heatmap whenever result changes ───────────────────────────────
  useEffect(() => {
    if (!result?.changeHeatmapUrl) return;

    // If bounds aren't ready yet (race condition), poll briefly
    if (!drawnBoundsRef.current) {
      const timer = setTimeout(() => {
        if (result?.changeHeatmapUrl) addHeatmap(result);
      }, 500);
      return () => clearTimeout(timer);
    }

    addHeatmap(result);
  }, [result, addHeatmap]);

  // ── Toggle heatmap opacity ─────────────────────────────────────────────
  useEffect(() => {
    if (!heatmapRef.current) return;
    heatmapRef.current.setOpacity(showHeatmap ? 0.75 : 0);
  }, [showHeatmap]);

  return (
    <div className="relative w-full h-full overflow-hidden">
      <div ref={mapRef} className="absolute inset-0" />

      {/* Year slider divider */}
      {showSlider && result && (
        <div className="absolute inset-0 z-[400] pointer-events-none">
          <div
            className="absolute top-0 bottom-0 w-0.5 z-[420]"
            style={{ left: `${sliderVal}%`, background: "var(--accent)", boxShadow: "0 0 6px rgba(45,122,58,0.6)" }}
          />
          <div
            className="absolute top-3 z-[420] pointer-events-none"
            style={{ left: `${Math.max(2, sliderVal - 2)}%`, transform: "translateX(-100%)" }}
          >
            <div className="bg-white/90 border border-[var(--border-strong)] rounded px-2 py-1 font-mono text-[11px] text-[var(--text-secondary)] shadow-sm">
              {yearA}
            </div>
          </div>
          <div
            className="absolute top-3 z-[420] pointer-events-none"
            style={{ left: `${Math.min(98, sliderVal + 2)}%` }}
          >
            <div className="bg-white/90 border border-[var(--accent)] rounded px-2 py-1 font-mono text-[11px] text-[var(--accent)] font-semibold shadow-sm">
              {yearB}
            </div>
          </div>
          <input
            type="range" min={0} max={100} value={sliderVal}
            onChange={e => setSliderVal(Number(e.target.value))}
            className="slider-thumb absolute pointer-events-auto"
            style={{ top: "50%", left: 0, width: "100%", transform: "translateY(-50%)" }}
          />
        </div>
      )}

      {/* Coordinate readout */}
      <div className="absolute bottom-3 left-3 z-[500] font-mono text-[11px] text-[var(--text-secondary)] bg-white/90 border border-[var(--border)] rounded px-2 py-1 pointer-events-none shadow-sm">
        {coords || "Move cursor over map"}
      </div>

      {/* Heatmap error badge */}
      {heatmapError && result && (
        <div className="absolute top-3 right-3 z-[500] bg-amber-50 border border-amber-300 rounded px-3 py-1.5 font-mono text-[11px] text-amber-700 shadow-sm">
          ⚠ Heatmap unavailable — check /results is served by Node backend
        </div>
      )}

      {/* Map controls */}
      {result && (
        <div className="absolute bottom-3 right-14 z-[500] flex gap-1.5">
          <button
            onClick={() => setShowHeatmap(h => !h)}
            className={`font-mono text-[11px] px-3 py-1.5 rounded border transition-all shadow-sm ${
              showHeatmap
                ? "bg-[var(--accent)] text-white border-[var(--accent)]"
                : "bg-white text-[var(--text-secondary)] border-[var(--border-strong)] hover:border-[var(--accent)]"
            }`}
          >
            {showHeatmap ? "Hide Heatmap" : "Show Heatmap"}
          </button>
          <button
            onClick={() => setShowSlider(s => !s)}
            className={`font-mono text-[11px] px-3 py-1.5 rounded border transition-all shadow-sm ${
              showSlider
                ? "bg-[var(--accent)] text-white border-[var(--accent)]"
                : "bg-white text-[var(--text-secondary)] border-[var(--border-strong)] hover:border-[var(--accent)]"
            }`}
          >
            {showSlider ? "Hide Slider" : "Year Slider"}
          </button>
        </div>
      )}
    </div>
  );
}