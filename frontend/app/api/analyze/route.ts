import { NextRequest } from "next/server";

export const runtime = "edge";

const SYSTEM = `You are TerraWatch's AI Environmental Analyst. Analyze satellite change detection results from the Amazon Basin. Be scientific but concise. Reference the actual numbers provided. Write in flowing prose, 3-4 paragraphs.`;

export async function POST(req: NextRequest) {
  const { messages, context } = await req.json();
  const { result, yearA, yearB } = context;

  const contextBlock = result
    ? `Analysis: ${yearA}→${yearB}. Changed area: ${result.changedPct?.toFixed(2)}%. Predicted NDVI (${result.predictedYear}): ${result.meanNdvi?.toFixed(4)}. Trend: ${result.trend}.`
    : "";

  const lastUserMessage = messages[messages.length - 1]?.content || "";
  const prompt = `${SYSTEM}\n\n${contextBlock}\n\nUser: ${lastUserMessage}`;

  const res = await fetch(
    `https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:streamGenerateContent?alt=sse&key=${process.env.GEMINI_API_KEY}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        contents: [{ role: "user", parts: [{ text: prompt }] }],
      }),
    }
  );

  // Transform Gemini SSE → format AnalysisPanel expects
  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    async start(controller) {
      const reader = res.body!.getReader();
      const decoder = new TextDecoder();
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        const chunk = decoder.decode(value);
        const lines = chunk.split("\n").filter(l => l.startsWith("data: "));
        for (const line of lines) {
          try {
            const json = JSON.parse(line.slice(6));
            const text = json.candidates?.[0]?.content?.parts?.[0]?.text || "";
            if (text) {
              controller.enqueue(encoder.encode(
                `data: ${JSON.stringify({ delta: { text } })}\n\n`
              ));
            }
          } catch {}
        }
      }
      controller.enqueue(encoder.encode("data: [DONE]\n\n"));
      controller.close();
    },
  });

  return new Response(stream, {
    headers: { "Content-Type": "text/event-stream", "Cache-Control": "no-cache" },
  });
}