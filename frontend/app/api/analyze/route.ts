import { NextRequest } from "next/server";

export const runtime = "edge";

const CATEGORY_CONTEXT: Record<string, string> = {
  vegetation:    "Focus on NDVI trends, biomass changes, greenness health, and what the vegetation shift means ecologically.",
  deforestation: "Focus on forest cover loss rates, likely drivers (agriculture, logging, fires), fragmentation effects, and carbon implications. When a densest-cluster / hotspot is provided, anchor the discussion around it rather than the global percentage.",
  water:         "Focus on water body extent changes, NDWI trends, potential causes (drought, flooding, damming, climate), and downstream effects.",
  urban:         "Focus on built-up area expansion, impervious surface growth, urban heat island risks, and land consumption rates.",
  landuse:       "Focus on overall land cover transitions, which classes are gaining or losing, and the socio-environmental implications.",
};

interface ChatMessage { role: "user" | "assistant"; content: string }

export async function POST(req: NextRequest) {
  const { messages, context } = await req.json();
  const { result, yearA, yearB, region, category = "vegetation" } = context;

  const categoryGuidance = CATEGORY_CONTEXT[category] ?? CATEGORY_CONTEXT.vegetation;

  // ── System prompt ──────────────────────────────────────────────────────
  const systemPrompt = `You are TerraWatch's AI Environmental Analyst specializing in satellite change detection.
Analysis category: ${category.toUpperCase()}.
${categoryGuidance}
Be scientific but accessible. Always reference the actual numbers provided. Write in flowing prose, 3-4 paragraphs.
Cover: what changed, likely causes, environmental significance, and what the future prediction implies.
Do not assume a specific region — work with whatever the user has selected.`;

  // ── Data context — includes the new tiled-detection hotspot info ───────
  const hotspot = result?.hotspot;
  const hotspotBlock = hotspot && hotspot.area_hectares > 0
    ? `- Densest change cluster: ${hotspot.area_hectares} hectares (${hotspot.area_pixels} pixels at 10 m native)
- Cluster density: ${hotspot.changed_pct}% of its bounding box
- Cluster center: ${hotspot.center_lat.toFixed(4)}, ${hotspot.center_lon.toFixed(4)}
${result.hotspots && result.hotspots.length > 1 ? `- Additional clusters: ${result.hotspots.length - 1}` : ""}`
    : "- No dominant change cluster detected";

  const gridBlock = result?.tileGrid
    ? `- Native-resolution tiling: ${result.tileGrid[0]}×${result.tileGrid[1]} tiles at 10 m`
    : "";

  const contextBlock = result
    ? `Satellite analysis results:
- Category: ${category}
- Period: ${yearA} → ${yearB}
- Area changed globally: ${result.changedPct?.toFixed(2)}%
- Trend: ${result.trend}
- Predicted index value for ${result.predictedYear}: ${result.meanNdvi?.toFixed(4)}
${gridBlock}
${hotspotBlock}
${region ? "- Region GeoJSON: provided" : "- Region: not specified"}
Please analyze these results.`
    : "No analysis results are available yet.";

  // ── OpenAI-compatible message array (Groq speaks this shape) ───────────
  const chatMessages = [
    { role: "system",    content: systemPrompt },
    { role: "user",      content: contextBlock },
    { role: "assistant", content: "Understood — I have the satellite analysis data loaded. What would you like to know?" },
    ...messages.map((m: ChatMessage) => ({ role: m.role, content: m.content })),
  ];

  // ── Groq call — OpenAI-compatible /chat/completions with SSE stream ────
  const groqRes = await fetch("https://api.groq.com/openai/v1/chat/completions", {
    method: "POST",
    headers: {
      "Content-Type":  "application/json",
      "Authorization": `Bearer ${process.env.GROQ_API_KEY}`,
    },
    body: JSON.stringify({
      model:       process.env.GROQ_MODEL || "llama-3.3-70b-versatile",
      messages:    chatMessages,
      temperature: 0.7,
      max_tokens:  1024,
      stream:      true,
    }),
  });

  if (!groqRes.ok || !groqRes.body) {
    const errText = await groqRes.text().catch(() => "(no body)");
    const msg     = `⚠ Groq API error (${groqRes.status}): ${errText}. Check GROQ_API_KEY (and GROQ_MODEL if you changed it) in .env.local`;
    return new Response(
      `data: ${JSON.stringify({ delta: { text: msg } })}\n\ndata: [DONE]\n\n`,
      { headers: { "Content-Type": "text/event-stream", "Cache-Control": "no-cache" } }
    );
  }

  // ── Passthrough stream: repackage OpenAI-style SSE into the frontend's
  //    existing {delta:{text}} envelope so AnalysisPanel doesn't need to change.
  const encoder = new TextEncoder();
  const stream  = new ReadableStream({
    async start(controller) {
      const reader  = groqRes.body!.getReader();
      const decoder = new TextDecoder();
      let buffer    = "";
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });

          // Groq SSE frames end with a blank line. Split on that boundary.
          const frames = buffer.split("\n\n");
          buffer = frames.pop() ?? "";

          for (const frame of frames) {
            for (const line of frame.split("\n")) {
              if (!line.startsWith("data: ")) continue;
              const raw = line.slice(6).trim();
              if (raw === "[DONE]" || !raw) continue;
              try {
                const json = JSON.parse(raw);
                const text = json.choices?.[0]?.delta?.content ?? "";
                if (text) {
                  controller.enqueue(encoder.encode(
                    `data: ${JSON.stringify({ delta: { text } })}\n\n`
                  ));
                }
              } catch {
                // malformed / partial chunk — safe to skip
              }
            }
          }
        }
      } finally {
        controller.enqueue(encoder.encode("data: [DONE]\n\n"));
        controller.close();
      }
    },
  });

  return new Response(stream, {
    headers: { "Content-Type": "text/event-stream", "Cache-Control": "no-cache" },
  });
}
