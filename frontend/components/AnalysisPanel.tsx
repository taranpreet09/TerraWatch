"use client";

import { useState, useRef, useEffect } from "react";
import type { JobResult } from "@/lib/types";

interface Props {
  result: JobResult | null;
  yearA: number;
  yearB: number;
  region: any;
}

interface Message {
  role: "user" | "assistant";
  content: string;
}

export default function AnalysisPanel({ result, yearA, yearB, region }: Props) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput]       = useState("");
  const [loading, setLoading]   = useState(false);
  const [expanded, setExpanded] = useState(true);
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages]);

  // Auto-trigger analysis when result arrives
  useEffect(() => {
    if (result && messages.length === 0) {
      sendMessage("Analyze these satellite results and explain what environmental changes occurred and what the future prediction means.", true);
    }
  }, [result]);

  async function sendMessage(text: string, auto = false) {
    if (!text.trim()) return;

    const userMsg: Message = { role: "user", content: text };
    const newMessages = [...messages, userMsg];
    setMessages(newMessages);
    if (!auto) setInput("");
    setLoading(true);

    try {
      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: newMessages,
          context: { result, yearA, yearB, region },
        }),
      });

      if (!res.ok) throw new Error("API error");
      if (!res.body) throw new Error("No stream");

      // Stream response
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let assistantText = "";
      setMessages((prev) => [...prev, { role: "assistant", content: "" }]);

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value);
        const lines = chunk.split("\n").filter((l) => l.startsWith("data: "));

        for (const line of lines) {
          const data = line.slice(6);
          if (data === "[DONE]") break;
          try {
            const parsed = JSON.parse(data);
            const delta = parsed.delta?.text || "";
            assistantText += delta;
            setMessages((prev) => {
              const updated = [...prev];
              updated[updated.length - 1] = { role: "assistant", content: assistantText };
              return updated;
            });
          } catch {}
        }
      }
    } catch (err: any) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: `⚠ Error: ${err.message}. Check your ANTHROPIC_API_KEY in .env.local` },
      ]);
    } finally {
      setLoading(false);
    }
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage(input);
    }
  };

  return (
    <div className="border-b border-earth-700/30 flex flex-col" style={{ minHeight: "280px", maxHeight: "420px" }}>
      {/* Header */}
      <div
        className="flex items-center gap-2 px-4 py-3 border-b border-earth-700/30 cursor-pointer select-none hover:bg-earth-900/20 transition-colors"
        onClick={() => setExpanded(!expanded)}
      >
        <div className="w-1 h-4 bg-earth-400" />
        <span className="font-mono text-xs tracking-widest text-earth-500 flex-1">
          AI ENVIRONMENTAL ANALYST
        </span>
        <span className="font-mono text-xs text-earth-700">{expanded ? "▼" : "▶"}</span>
      </div>

      {expanded && (
        <>
          {/* Messages */}
          <div
            ref={scrollRef}
            className="flex-1 overflow-y-auto px-4 py-3 space-y-3"
            style={{ minHeight: 0 }}
          >
            {messages.length === 0 && !result && (
              <div className="text-center py-8">
                <div className="font-mono text-xs text-earth-700 mb-2">NO ANALYSIS LOADED</div>
                <div className="font-mono text-xs text-earth-800">
                  Run an analysis to activate AI insights
                </div>
              </div>
            )}

            {messages.length === 0 && result && (
              <div className="flex items-center gap-2 text-earth-600 font-mono text-xs">
                <div className="w-1.5 h-1.5 bg-scan rounded-full animate-pulse" />
                Initializing analysis...
              </div>
            )}

            {messages.map((msg, i) => (
              <div key={i} className={`${msg.role === "user" ? "pl-4 border-l-2 border-earth-700" : ""}`}>
                {msg.role === "user" ? (
                  <p className="font-mono text-xs text-earth-500">{msg.content}</p>
                ) : (
                  <div className="font-body text-sm text-sand-200 leading-relaxed whitespace-pre-wrap">
                    {msg.content}
                    {loading && i === messages.length - 1 && !msg.content && (
                      <span className="cursor" />
                    )}
                  </div>
                )}
              </div>
            ))}

            {loading && messages[messages.length - 1]?.role === "user" && (
              <div className="flex items-center gap-2 text-earth-600 font-mono text-xs">
                <div className="w-1.5 h-1.5 bg-earth-400 rounded-full animate-pulse" />
                <div className="w-1.5 h-1.5 bg-earth-400 rounded-full animate-pulse" style={{ animationDelay: "0.2s" }} />
                <div className="w-1.5 h-1.5 bg-earth-400 rounded-full animate-pulse" style={{ animationDelay: "0.4s" }} />
              </div>
            )}
          </div>

          {/* Input */}
          <div className="px-4 py-3 border-t border-earth-700/30 flex gap-2">
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={result ? "Ask about the analysis..." : "Run analysis first..."}
              disabled={!result || loading}
              className="flex-1 bg-void border border-earth-700/50 text-sand-200 font-mono text-xs px-3 py-2 placeholder:text-earth-800 focus:outline-none focus:border-scan transition-colors disabled:opacity-40"
            />
            <button
              onClick={() => sendMessage(input)}
              disabled={!result || loading || !input.trim()}
              className="btn-neon px-3 py-2 text-xs"
            >
              ↵
            </button>
          </div>
        </>
      )}
    </div>
  );
}