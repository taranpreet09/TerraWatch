"use client";

import { useState, useRef, useEffect } from "react";
import type { JobResult } from "@/lib/types";
import type { AnalysisCategory } from "@/components/CategorySelector";

interface Props {
  result:    JobResult | null;
  yearA:     number;
  yearB:     number;
  region:    any;
  jobId?:    string | null;
  category?: AnalysisCategory;
}

interface Message {
  role:    "user" | "assistant";
  content: string;
}

export default function AnalysisPanel({ result, yearA, yearB, region, jobId, category = "vegetation" }: Props) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput]       = useState("");
  const [loading, setLoading]   = useState(false);
  const [expanded, setExpanded] = useState(true);

  const scrollRef    = useRef<HTMLDivElement>(null);
  const triggeredRef = useRef<string | null>(null);

  useEffect(() => {
    if (scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
  }, [messages]);

  // Reset + auto-trigger when a new job result arrives
  useEffect(() => {
    if (!result || !jobId) return;
    if (triggeredRef.current === jobId) return;

    triggeredRef.current = jobId;
    setMessages([]);

    const timer = setTimeout(() => {
      sendMessage(
        `Analyze these ${category} satellite results and explain what environmental changes occurred and what the future prediction means.`,
        true
      );
    }, 100);
    return () => clearTimeout(timer);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [result, jobId]);

  async function doFetch(currentMessages: Message[]) {
    setLoading(true);
    try {
      const res = await fetch("/api/analyze", {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: currentMessages,
          context:  { result, yearA, yearB, region, category },
        }),
      });

      if (!res.ok)   throw new Error(`HTTP ${res.status}`);
      if (!res.body) throw new Error("No response body");

      const reader  = res.body.getReader();
      const decoder = new TextDecoder();
      let assistantText = "";

      setMessages(prev => [...prev, { role: "assistant", content: "" }]);

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        const chunk = decoder.decode(value, { stream: true });
        for (const line of chunk.split("\n").filter(l => l.startsWith("data: "))) {
          const data = line.slice(6).trim();
          if (data === "[DONE]") break;
          try {
            const delta = JSON.parse(data).delta?.text ?? "";
            assistantText += delta;
            setMessages(prev => {
              const updated = [...prev];
              updated[updated.length - 1] = { role: "assistant", content: assistantText };
              return updated;
            });
          } catch { /* malformed */ }
        }
      }
    } catch (err: any) {
      setMessages(prev => [
        ...prev,
        { role: "assistant", content: `⚠ Error: ${err.message}. Check GEMINI_API_KEY in .env.local` },
      ]);
    } finally {
      setLoading(false);
    }
  }

  function sendMessage(text: string, auto = false) {
    if (!text.trim()) return;
    if (!auto) setInput("");
    setMessages(prev => {
      const updated = [...prev, { role: "user" as const, content: text }];
      doFetch(updated);
      return updated;
    });
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(input); }
  };

  return (
    <div className="flex flex-col border-b border-[var(--border)] bg-[var(--bg-surface)]"
         style={{ minHeight: "280px", maxHeight: "420px" }}>

      {/* Header */}
      <div
        className="tw-panel-header cursor-pointer hover:bg-[var(--accent-light)] transition-colors"
        onClick={() => setExpanded(e => !e)}
      >
        <div className="w-2 h-2 rounded-full bg-[var(--accent)]" />
        <span className="tw-panel-header-label">AI Environmental Analyst</span>
        {category && (
          <span className="font-mono text-[9px] bg-[var(--border)] text-[var(--text-muted)] px-1.5 py-0.5 rounded uppercase mr-1">
            {category}
          </span>
        )}
        <span className="text-[var(--text-muted)] text-xs">{expanded ? "▾" : "▸"}</span>
      </div>

      {expanded && (
        <>
          {/* Messages */}
          <div ref={scrollRef}
               className="flex-1 overflow-y-auto px-4 py-3 space-y-3 bg-[var(--bg-panel)]"
               style={{ minHeight: 0 }}>

            {messages.length === 0 && !result && (
              <div className="text-center py-10">
                <div className="text-3xl mb-2">🛰️</div>
                <p className="text-[var(--text-muted)] text-sm">No analysis loaded</p>
                <p className="text-[var(--border-strong)] text-xs mt-1">Run an analysis to activate AI insights</p>
              </div>
            )}

            {messages.length === 0 && result && (
              <div className="flex items-center gap-2 text-[var(--text-muted)] text-xs py-2">
                <div className="w-2 h-2 bg-[var(--accent)] rounded-full animate-pulse" />
                Preparing {category} analysis...
              </div>
            )}

            {messages.map((msg, i) => (
              <div key={i}>
                {msg.role === "user" ? (
                  <div className="flex justify-end">
                    <div className="bg-[var(--accent-light)] border border-[var(--border-strong)] rounded-lg px-3 py-2 max-w-[85%]">
                      <p className="text-xs text-[var(--accent)] font-mono">{msg.content}</p>
                    </div>
                  </div>
                ) : (
                  <div className="text-sm text-[var(--text-primary)] leading-relaxed whitespace-pre-wrap font-body">
                    {msg.content}
                    {loading && i === messages.length - 1 && msg.content && (
                      <span className="inline-block w-1.5 h-4 bg-[var(--accent)] ml-0.5 animate-pulse align-middle" />
                    )}
                  </div>
                )}
              </div>
            ))}

            {loading && messages[messages.length - 1]?.role === "user" && (
              <div className="flex items-center gap-1.5 py-1">
                {[0, 150, 300].map((delay, i) => (
                  <div key={i} className="w-2 h-2 bg-[var(--accent)] rounded-full animate-bounce"
                       style={{ animationDelay: `${delay}ms` }} />
                ))}
              </div>
            )}
          </div>

          {/* Input */}
          <div className="px-4 py-3 border-t border-[var(--border)] flex gap-2 bg-[var(--bg-surface)]">
            <input
              value={input}
              onChange={e => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={result ? `Ask about the ${category} analysis...` : "Run an analysis first..."}
              disabled={!result || loading}
              className="tw-input flex-1"
            />
            <button
              onClick={() => sendMessage(input)}
              disabled={!result || loading || !input.trim()}
              className="btn-primary px-4 py-2 text-xs"
            >
              Send
            </button>
          </div>
        </>
      )}
    </div>
  );
}