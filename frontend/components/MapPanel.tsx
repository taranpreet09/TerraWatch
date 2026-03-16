"use client";

import { useEffect, useRef, useState } from "react";
import type { JobResult } from "@/lib/types";

interface Props {
  onRegionSelect: (region: any) => void;
  result: JobResult | null;
  yearA: number;
  yearB: number;
}

export default function MapPanel({ onRegionSelect, result, yearA, yearB }: Props) {
  const mapRef     = useRef<HTMLDivElement>(null);
  const leafletRef = useRef<any>(null);
  const drawnRef   = useRef<any>(null);
  const [sliderVal, setSliderVal]   = useState(50);
  const [showSlider, setShowSlider] = useState(false);
  const [coords, setCoords]         = useState<string>("");

  useEffect(() => {
    if (!mapRef.current || leafletRef.current) return;

    (async () => {
      const L = (await import("leaflet")).default;
      await import("leaflet-draw");

      // Fix default icon paths
      delete (L.Icon.Default.prototype as any)._getIconUrl;
      L.Icon.Default.mergeOptions({
        iconRetinaUrl: "https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/images/marker-icon-2x.png",
        iconUrl:       "https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/images/marker-icon.png",
        shadowUrl:     "https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/images/marker-shadow.png",
      });

      const map = L.map(mapRef.current!, {
        center:      [-3.5, -60],
        zoom:        6,
        zoomControl: false,
      });

      L.tileLayer(
        "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        { attribution: "© OpenStreetMap © CARTO", subdomains: "abcd", maxZoom: 19 }
      ).addTo(map);

      L.control.zoom({ position: "bottomright" }).addTo(map);

      const drawnItems = new L.FeatureGroup();
      map.addLayer(drawnItems);
      drawnRef.current = drawnItems;

      const drawControl = new (L as any).Control.Draw({
        draw: {
          rectangle: {
            shapeOptions: { color: "#39ff14", weight: 2, opacity: 0.9, fillOpacity: 0.08 },
          },
          polygon: {
            shapeOptions: { color: "#39ff14", weight: 2, opacity: 0.9, fillOpacity: 0.08 },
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
        const geojson = e.layer.toGeoJSON();
        onRegionSelect(geojson.geometry);
        setShowSlider(false);
      });

      map.on("mousemove", (e: any) => {
        setCoords(`${e.latlng.lat.toFixed(4)}, ${e.latlng.lng.toFixed(4)}`);
      });

      leafletRef.current = map;
    })();

    return () => {
      leafletRef.current?.remove();
      leafletRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (result) setShowSlider(true);
  }, [result]);

  return (
    // ✅ Fixed: overflow-hidden keeps all overlays clipped inside the map bounds
    <div className="relative w-full h-full overflow-hidden">

      {/* Leaflet map */}
      <div ref={mapRef} className="absolute inset-0" />

      {/* Before/After slider — only shown after analysis */}
      {showSlider && (
        <div className="absolute inset-0 z-[400] pointer-events-none">
          {/* Neon divider line */}
          <div
            className="absolute top-0 bottom-0 w-px bg-scan z-[420]"
            style={{ left: `${sliderVal}%`, boxShadow: "0 0 8px #39ff14" }}
          />

          {/* Year label — left of divider */}
          <div
            className="absolute top-3 font-mono text-xs bg-void/90 px-2 py-1 border border-earth-700/60 text-earth-300 z-[420] pointer-events-none"
            style={{ left: `${Math.max(2, sliderVal - 10)}%`, transform: "translateX(-50%)" }}
          >
            {yearA}
          </div>

          {/* Year label — right of divider */}
          <div
            className="absolute top-3 font-mono text-xs bg-void/90 px-2 py-1 border border-earth-700/60 text-scan z-[420] pointer-events-none"
            style={{ left: `${Math.min(98, sliderVal + 10)}%`, transform: "translateX(-50%)" }}
          >
            {yearB}
          </div>

          {/* Drag handle */}
          <input
            type="range"
            min={0}
            max={100}
            value={sliderVal}
            onChange={(e) => setSliderVal(Number(e.target.value))}
            className="slider-thumb absolute pointer-events-auto"
            style={{
              top:   "50%",
              left:  0,
              right: 0,
              width: "100%",
              transform: "translateY(-50%)",
            }}
          />
        </div>
      )}

      {/* Coordinate readout */}
      <div className="absolute bottom-3 left-3 z-[500] font-mono text-xs text-earth-600 bg-void/70 px-2 py-1 pointer-events-none">
        {coords || "–, –"}
      </div>

      {/* Toggle slider button */}
      {result && (
        <button
          onClick={() => setShowSlider(!showSlider)}
          className="btn-neon absolute bottom-3 right-14 z-[500] text-xs px-3 py-1.5"
        >
          {showSlider ? "HIDE" : "SHOW"} SLIDER
        </button>
      )}
    </div>
  );
}