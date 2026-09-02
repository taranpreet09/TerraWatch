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

  // ── Search ──
  interface SearchHit {
    place_id:    number;
    display_name: string;
    lat:         string;
    lon:         string;
    boundingbox: [string, string, string, string]; // [south, north, west, east]
  }
  const [searchQuery,   setSearchQuery]   = useState("");
  const [searchResults, setSearchResults] = useState<SearchHit[]>([]);
  const [searchLoading, setSearchLoading] = useState(false);
  const [searchOpen,    setSearchOpen]    = useState(false);
  const searchMarkerRef = useRef<any>(null);

  // ── AOI size hint (tiling preview) ──
  const [aoiInfo, setAoiInfo] = useState<{
    widthKm:  number;
    heightKm: number;
    nRows:    number;
    nCols:    number;
  } | null>(null);

  // ── Hotspot marker (drops on the densest cluster when a result arrives) ──
  const hotspotMarkerRef = useRef<any>(null);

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

        // ── Compute rough km² and tile grid so we can warn on huge AOIs ──
        //    (must match gee_fetch.py: TILE_KM ≈ 2.56, 256 px @ 10 m native)
        const TILE_KM = 2.56;
        const b       = e.layer.getBounds();
        const latC    = (b.getNorth() + b.getSouth()) / 2;
        const kmPerDegLat = 111.32;
        const kmPerDegLon = 111.32 * Math.cos((latC * Math.PI) / 180);
        const widthKm  = (b.getEast()  - b.getWest())  * kmPerDegLon;
        const heightKm = (b.getNorth() - b.getSouth()) * kmPerDegLat;
        const nCols = Math.max(1, Math.ceil(widthKm  / TILE_KM));
        const nRows = Math.max(1, Math.ceil(heightKm / TILE_KM));
        setAoiInfo({ widthKm, heightKm, nRows, nCols });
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

  // ── Debounced Nominatim search (India-biased, no API key) ───────────────
  useEffect(() => {
    const q = searchQuery.trim();
    if (q.length < 3) {
      setSearchResults([]);
      setSearchLoading(false);
      return;
    }

    setSearchLoading(true);
    const controller = new AbortController();

    const timer = setTimeout(async () => {
      try {
        const url =
          "https://nominatim.openstreetmap.org/search" +
          "?format=json" +
          "&addressdetails=0" +
          "&limit=6" +
          "&countrycodes=in" +          // India-first; drop this line for global
          `&q=${encodeURIComponent(q)}`;

        const res  = await fetch(url, {
          signal:  controller.signal,
          headers: { "Accept-Language": "en" },
        });
        if (!res.ok) throw new Error(`Nominatim ${res.status}`);
        const data: SearchHit[] = await res.json();
        setSearchResults(data);
        setSearchOpen(true);
      } catch (e: any) {
        if (e?.name !== "AbortError") {
          console.warn("Search failed:", e);
          setSearchResults([]);
        }
      } finally {
        setSearchLoading(false);
      }
    }, 400);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [searchQuery]);

  // ── Fly to a selected result and drop a temp marker ─────────────────────
  const selectSearchResult = useCallback(async (hit: SearchHit) => {
    const map = leafletRef.current;
    if (!map) return;

    const L = (await import("leaflet")).default;

    const lat = parseFloat(hit.lat);
    const lon = parseFloat(hit.lon);
    const [s, n, w, e] = hit.boundingbox.map(parseFloat);

    // Clear any previous search marker
    if (searchMarkerRef.current) {
      map.removeLayer(searchMarkerRef.current);
      searchMarkerRef.current = null;
    }

    // If the place has a real footprint, fit its bounds; else zoom to a point
    const looksLikePoint = Math.abs(n - s) < 0.005 && Math.abs(e - w) < 0.005;
    if (!looksLikePoint) {
      map.fitBounds([[s, w], [n, e]], { padding: [40, 40], maxZoom: 13 });
    } else {
      map.flyTo([lat, lon], 12, { duration: 0.8 });
    }

    // Drop a lightweight pin so the user sees exactly where they landed
    const marker = L.circleMarker([lat, lon], {
      radius:      7,
      color:       "#2d7a3a",
      weight:      2,
      fillColor:   "#2d7a3a",
      fillOpacity: 0.55,
    }).addTo(map);
    marker.bindTooltip(hit.display_name.split(",")[0], {
      permanent: false,
      direction: "top",
      offset:    [0, -8],
    });
    searchMarkerRef.current = marker;

    // Collapse dropdown, keep query in the input for context
    setSearchOpen(false);
  }, []);

  // ── Clear the search marker whenever the user actually draws an AOI ─────
  useEffect(() => {
    const map = leafletRef.current;
    if (!map) return;
    const clearSearch = () => {
      if (searchMarkerRef.current) {
        map.removeLayer(searchMarkerRef.current);
        searchMarkerRef.current = null;
      }
    };
    const clearHotspot = () => {
      if (hotspotMarkerRef.current) {
        map.removeLayer(hotspotMarkerRef.current);
        hotspotMarkerRef.current = null;
      }
    };
    map.on("draw:drawstart", clearSearch);
    map.on("draw:drawstart", clearHotspot);
    map.on("draw:created",   clearSearch);
    return () => {
      map.off("draw:drawstart", clearSearch);
      map.off("draw:drawstart", clearHotspot);
      map.off("draw:created",   clearSearch);
    };
  }, []);

  // ── Drop a marker on the densest change hotspot (from /detect_tiled) ────
  useEffect(() => {
    const map = leafletRef.current;
    if (!map) return;

    let cancelled = false;
    (async () => {
      const L = (await import("leaflet")).default;
      if (cancelled) return;

      // Clear any previous hotspot pin
      if (hotspotMarkerRef.current) {
        map.removeLayer(hotspotMarkerRef.current);
        hotspotMarkerRef.current = null;
      }

      const h = result?.hotspot;
      if (!h || !h.area_hectares) return;

      const marker = L.circleMarker([h.center_lat, h.center_lon], {
        radius:      9,
        color:       "#b06000",
        weight:      2.5,
        fillColor:   "#b06000",
        fillOpacity: 0.65,
      }).addTo(map);
      marker.bindTooltip(
        `Densest cluster · ${h.area_hectares.toFixed(1)} ha · ${h.changed_pct.toFixed(0)}% density`,
        { permanent: false, direction: "top", offset: [0, -10] }
      );
      hotspotMarkerRef.current = marker;
    })();

    return () => { cancelled = true; };
  }, [result]);

  return (
    <div className="relative w-full h-full overflow-hidden">
      <div ref={mapRef} className="absolute inset-0" />

      {/* Search bar (top-left, so it doesn't collide with the draw toolbar) */}
      <div className="absolute top-3 left-3 z-[500] w-[300px]">
        <div className="relative">
          <input
            type="text"
            value={searchQuery}
            onChange={e => setSearchQuery(e.target.value)}
            onFocus={()  => { if (searchResults.length) setSearchOpen(true); }}
            onKeyDown={e => {
              if (e.key === "Escape") { setSearchOpen(false); (e.target as HTMLInputElement).blur(); }
              if (e.key === "Enter"  && searchResults[0]) selectSearchResult(searchResults[0]);
            }}
            placeholder="Search a place — e.g. Hasdeo Arand, Jaintia Hills…"
            className="w-full pl-8 pr-8 py-2 rounded border border-[var(--border-strong)] bg-white/95 backdrop-blur-sm font-mono text-[12px] text-[var(--text-primary)] shadow-sm outline-none focus:border-[var(--accent)] focus:ring-1 focus:ring-[var(--accent)]"
          />
          {/* magnifier icon */}
          <svg
            className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-[var(--text-secondary)]"
            fill="none" stroke="currentColor" strokeWidth="2" viewBox="0 0 24 24"
          >
            <circle cx="11" cy="11" r="7" />
            <line x1="21" y1="21" x2="16.65" y2="16.65" />
          </svg>
          {/* clear button */}
          {searchQuery && (
            <button
              type="button"
              onClick={() => { setSearchQuery(""); setSearchResults([]); setSearchOpen(false); }}
              aria-label="Clear search"
              className="absolute right-2 top-1/2 -translate-y-1/2 w-4 h-4 flex items-center justify-center rounded-full text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-black/5"
            >
              ×
            </button>
          )}
        </div>

        {/* Result dropdown — opens for any 3+ char query so empty state is visible */}
        {searchOpen && searchQuery.trim().length >= 3 && (
          <div className="mt-1.5 bg-white/98 backdrop-blur-sm border border-[var(--border-strong)] rounded shadow-lg max-h-72 overflow-auto">
            {searchLoading && (
              <div className="px-3 py-2 font-mono text-[11px] text-[var(--text-secondary)]">
                Searching…
              </div>
            )}
            {!searchLoading && searchResults.length === 0 && (
              <div className="px-3 py-2 font-mono text-[11px] text-[var(--text-secondary)]">
                No matches in India for &ldquo;{searchQuery}&rdquo;. Try a shorter or simpler term.
              </div>
            )}
            {!searchLoading && searchResults.map(hit => {
              const parts = hit.display_name.split(",");
              const head  = parts[0]?.trim() ?? hit.display_name;
              const tail  = parts.slice(1).join(",").trim();
              return (
                <button
                  key={hit.place_id}
                  onClick={() => selectSearchResult(hit)}
                  className="w-full text-left px-3 py-2 hover:bg-[var(--accent)]/8 border-b border-[var(--border)] last:border-b-0 transition-colors"
                >
                  <div className="font-mono text-[12px] text-[var(--text-primary)]">{head}</div>
                  {tail && (
                    <div className="font-mono text-[10px] text-[var(--text-secondary)] truncate">{tail}</div>
                  )}
                </button>
              );
            })}
            <div className="px-3 py-1.5 border-t border-[var(--border)] font-mono text-[9px] text-[var(--text-secondary)]">
              Geocoding: © OpenStreetMap contributors (Nominatim)
            </div>
          </div>
        )}
      </div>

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

      {/* AOI size / tile-count preview — appears after a rectangle is drawn */}
      {aoiInfo && !result && (
        <div
          className={`absolute bottom-3 left-1/2 -translate-x-1/2 z-[500] rounded px-3 py-1.5 font-mono text-[11px] shadow-sm border ${
            aoiInfo.nRows * aoiInfo.nCols > 25
              ? "bg-amber-50 border-amber-300 text-amber-800"
              : aoiInfo.nRows * aoiInfo.nCols > 1
              ? "bg-white/95 border-[var(--border-strong)] text-[var(--text-secondary)]"
              : "bg-white/95 border-[var(--border-strong)] text-[var(--text-secondary)]"
          }`}
        >
          AOI ≈ {aoiInfo.widthKm.toFixed(1)} × {aoiInfo.heightKm.toFixed(1)} km
          {" · "}
          <span className="font-semibold">
            {aoiInfo.nRows}×{aoiInfo.nCols} tile{aoiInfo.nRows * aoiInfo.nCols > 1 ? "s" : ""}
          </span>
          {" @ 10 m native"}
          {aoiInfo.nRows * aoiInfo.nCols > 25 && " · large AOI, this will take a minute"}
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