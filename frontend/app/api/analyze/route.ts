import { NextRequest } from "next/server";

export const runtime = "edge";

const CATEGORY_CONTEXT: Record<string, string> = {
  vegetation:    "Focus on NDVI trends, biomass changes, greenness health, and what the vegetation shift means ecologically.",
  deforestation: "Focus on forest cover loss rates, likely drivers (agriculture, logging, fires), fragmentation effects, and carbon implications.",
  water:         "Focus on water body extent changes, NDWI trends, potential causes (drought, flooding, damming, climate), and downstream effects.",
  urban:         "Focus on built-up area expansion, impervious surface growth, urban heat island risks, and land consumption rates.",
  landuse:       "Focus on overall land cover transitions, which classes are gaining or losing, and the socio-environmental implications.",
};

export async function POST(req: NextRequest) {
  const { messages, context } = await req.json();
  const { result, yearA, yearB, region, category = "vegetation" } = context;

  const categoryGuidance = CATEGORY_CONTEXT[category] ?? CATEGORY_CONTEXT.vegetation;

  // ── System instruction ─────────────────────────────────────────────────
  const systemInstruction = `You are TerraWatch's AI Environmental Analyst specializing in satellite change detection.
Analysis category: ${category.toUpperCase()}.
${categoryGuidance}
Be scientific but accessible. Always reference the actual numbers provided. Write in flowing prose, 3-4 paragraphs.
Cover: what changed, likely causes, environmental significance, and what the future prediction implies.
Do not assume a specific region — work with whatever the user has selected.`;

  // ── Data context seed ──────────────────────────────────────────────────
  const contextBlock = result
    ? `Satellite analysis results:
- Category: ${category}
- Period: ${yearA} → ${yearB}
- Area changed: ${result.changedPct?.toFixed(2)}%
- Trend: ${result.trend}
- Predicted index value for ${result.predictedYear}: ${result.meanNdvi?.toFixed(4)}
${region ? "- Region GeoJSON: provided" : "- Region: not specified"}
Please analyze these results.`
    : "No analysis results are available yet.";

  // ── Multi-turn contents ────────────────────────────────────────────────
  const contents = [
    { role: "user",  parts: [{ text: contextBlock }] },
    { role: "model", parts: [{ text: "Understood — I have the satellite analysis data loaded. What would you like to know?" }] },
    ...messages.map((m: { role: string; content: string }) => ({
      role:  m.role === "assistant" ? "model" : "user",
      parts: [{ text: m.content }],
    })),
  ];

  // ── Gemini call ────────────────────────────────────────────────────────
  const geminiRes = await fetch(
    `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash-lite:streamGenerateContent?alt=sse&key=${process.env.GEMINI_API_KEY}`,
    {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        system_instruction: { parts: [{ text: systemInstruction }] },
        contents,
        generationConfig: { temperature: 0.7, maxOutputTokens: 1024 },
      }),
    }
  );

  if (!geminiRes.ok) {
    const errText = await geminiRes.text();
    return new Response(
      `data: ${JSON.stringify({ delta: { text: `⚠ Gemini API error (${geminiRes.status}): ${errText}. Check GEMINI_API_KEY in .env.local` } })}\n\ndata: [DONE]\n\n`,
      { headers: { "Content-Type": "text/event-stream", "Cache-Control": "no-cache" } }
    );
  }

  // ── Stream transform ───────────────────────────────────────────────────
  const encoder = new TextEncoder();
  const stream  = new ReadableStream({
    async start(controller) {
      const reader  = geminiRes.body!.getReader();
      const decoder = new TextDecoder();
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          const chunk = decoder.decode(value, { stream: true });
          for (const line of chunk.split("\n").filter(l => l.startsWith("data: "))) {
            const raw = line.slice(6).trim();
            if (raw === "[DONE]") continue;
            try {
              const json = JSON.parse(raw);
              const text = json.candidates?.[0]?.content?.parts?.[0]?.text ?? "";
              if (text) controller.enqueue(encoder.encode(`data: ${JSON.stringify({ delta: { text } })}\n\n`));
            } catch { /* malformed chunk */ }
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