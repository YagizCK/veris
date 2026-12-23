"use client";

import { useEffect, useState } from "react";
import {
  Bookmark,
  Check,
  Copy,
  ExternalLink,
  Microscope,
  Search,
  X,
} from "lucide-react";
import { fetchSavedCards } from "@/lib/api";
import { formatRelativeTimeTr } from "@/lib/format";
import type { FeedCard } from "@/lib/types";

interface SavedTabProps {
  refreshTrigger: number;
  onOpenDeepDive: (card: FeedCard) => void;
  onOpenSources: (card: FeedCard) => void;
  onUnsave: (card: FeedCard) => Promise<void>;
  onSavedCountChange: (count: number) => void;
}

export function SavedTab({
  refreshTrigger,
  onOpenDeepDive,
  onOpenSources,
  onUnsave,
  onSavedCountChange,
}: SavedTabProps) {
  const [query, setQuery] = useState("");
  const [debouncedQuery, setDebouncedQuery] = useState("");
  const [cards, setCards] = useState<FeedCard[]>([]);
  const [filterMode, setFilterMode] = useState<"all" | "deep_dive">("all");
  const [copiedMd, setCopiedMd] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const id = setTimeout(() => setDebouncedQuery(query), 280);
    return () => clearTimeout(id);
  }, [query]);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const res = await fetchSavedCards(debouncedQuery);
        if (!cancelled) {
          setCards(res.cards);
          if (!debouncedQuery.trim()) {
            onSavedCountChange(res.total);
          }
        }
      } catch (e) {
        if (!cancelled) {
          setError(
            e instanceof Error ? e.message : "Kaydedilenler yüklenemedi."
          );
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    load();
    return () => {
      cancelled = true;
    };
  }, [debouncedQuery, refreshTrigger, onSavedCountChange]);

  async function handleRemove(card: FeedCard) {
    await onUnsave(card);
    setCards((prev) => {
      const next = prev.filter((c) => c.cluster_id !== card.cluster_id);
      if (!debouncedQuery.trim()) {
        onSavedCountChange(next.length);
      }
      return next;
    });
  }

  const visibleCards =
    filterMode === "deep_dive"
      ? cards.filter((c) => Boolean(c.deep_dive_text))
      : cards;

  async function handleCopyMarkdown() {
    if (visibleCards.length === 0) return;
    const md = visibleCards
      .map((c) => {
        const bullets = c.claims.map((cl) => `- ${cl.claim_text}`).join("\n");
        const src = c.sources
          .map((s) => `[${s.source_name}](${s.url})`)
          .join(" · ");
        const deep = c.deep_dive_text ? `\n\n${c.deep_dive_text}` : "";
        return `## ${c.headline}\n\n${bullets}\n\nKaynak: ${src}${deep}`;
      })
      .join("\n\n---\n\n");
    try {
      await navigator.clipboard.writeText(md);
      setCopiedMd(true);
      setTimeout(() => setCopiedMd(false), 2000);
    } catch {
      // ignore
    }
  }

  return (
    <div className="mx-auto min-h-[100dvh] w-full max-w-[580px] px-4 pt-[68px] pb-[78px]">
      <div className="mb-4 flex items-center justify-between gap-2">
        <div className="flex items-baseline gap-2.5">
          <h1 className="text-[20px] font-semibold tracking-[-0.015em]">
            Kaydedilenler
          </h1>
          {!loading && (
            <span
              className="tabular-nums text-[13px]"
              style={{ color: "var(--muted)" }}
            >
              {visibleCards.length} kart
            </span>
          )}
        </div>

        {!loading && visibleCards.length > 0 && (
          <button
            type="button"
            onClick={handleCopyMarkdown}
            className="inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-[12.5px] font-medium transition-colors hover:bg-[var(--raised)]"
            style={{
              backgroundColor: "var(--surface)",
              borderColor: "var(--border)",
              color: "var(--text)",
            }}
          >
            {copiedMd ? (
              <>
                <Check className="h-3.5 w-3.5" />
                Kopyalandı
              </>
            ) : (
              <>
                <Copy className="h-3.5 w-3.5" />
                Markdown
              </>
            )}
          </button>
        )}
      </div>

      <div
        className="mb-3 flex items-center gap-2 rounded-lg border px-3 py-2.5"
        style={{
          backgroundColor: "var(--surface)",
          borderColor: "var(--border)",
        }}
      >
        <Search
          className="h-4 w-4 shrink-0"
          style={{ color: "var(--muted)" }}
        />
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Kaydedilenlerde ara..."
          aria-label="Kaydedilen kartlarda ara"
          className="w-full bg-transparent text-[14px] outline-none placeholder:text-[var(--muted)]"
        />
        {query && (
          <button
            type="button"
            onClick={() => setQuery("")}
            aria-label="Temizle"
            className="rounded p-0.5 hover:opacity-75"
            style={{ color: "var(--muted)" }}
          >
            <X className="h-4 w-4" />
          </button>
        )}
      </div>

      {/* Sade filtre anahtarı */}
      <div className="mb-4 flex items-center gap-2">
        {(
          [
            { id: "all", label: "Tümü" },
            { id: "deep_dive", label: "Derinleştirmeli" },
          ] as const
        ).map((tab) => {
          const active = filterMode === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setFilterMode(tab.id)}
              className="rounded-full border px-3 py-1 text-[12.5px] font-medium transition-colors"
              style={{
                backgroundColor: active ? "var(--ink-btn)" : "var(--surface)",
                color: active ? "var(--ink-btn-text)" : "var(--text-secondary)",
                borderColor: active ? "var(--ink-btn)" : "var(--border)",
              }}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      {error && (
        <div
          className="mb-4 rounded-lg border p-3.5 text-[13px]"
          style={{
            backgroundColor: "var(--trust-warn-bg)",
            borderColor: "var(--trust-warn-border)",
            color: "var(--trust-warn-ink)",
          }}
        >
          {error}
        </div>
      )}

      {loading ? (
        <div className="space-y-3">
          {[1, 2].map((k) => (
            <div
              key={k}
              className="h-32 rounded-lg border"
              style={{
                backgroundColor: "var(--surface)",
                borderColor: "var(--border)",
              }}
            />
          ))}
        </div>
      ) : visibleCards.length === 0 ? (
        <div
          className="rounded-lg border px-5 py-10 text-center"
          style={{
            backgroundColor: "var(--surface)",
            borderColor: "var(--border)",
          }}
        >
          <Bookmark
            className="mx-auto h-6 w-6"
            style={{ color: "var(--muted)" }}
          />
          <p className="mt-2.5 text-[14px] font-medium">
            {filterMode === "deep_dive"
              ? "Derinleştirilmiş kayıtlı kart yok"
              : debouncedQuery.trim()
                ? "Sonuç bulunamadı"
                : "Henüz kaydedilmiş kart yok"}
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          {visibleCards.map((card) => (
            <article
              key={card.cluster_id}
              className="rounded-xl border p-4"
              style={{
                backgroundColor: "var(--surface)",
                borderColor: "var(--border)",
              }}
            >
              <div
                className="flex items-center gap-2 text-[12.5px]"
                style={{ color: "var(--muted)" }}
              >
                <span className="tabular-nums">{formatRelativeTimeTr(card.latest_at)}</span>
                <span>·</span>
                <span>
                  {card.source_count > 1
                    ? `${card.source_count} kaynak`
                    : card.sources[0]?.source_name || "Kaynak"}
                </span>
              </div>

              <h2 className="mt-1.5 text-[16.5px] font-semibold leading-snug">
                {card.headline}
              </h2>

              <ul className="mt-2.5 space-y-1.5">
                {card.claims.slice(0, 3).map((cl) => (
                  <li key={cl.id} className="flex items-start gap-2 text-[14px] leading-relaxed">
                    <span
                      className="mt-[8px] h-1.5 w-1.5 shrink-0 rounded-full"
                      style={{ backgroundColor: "var(--muted)" }}
                    />
                    <span style={{ color: "var(--text-secondary)" }}>
                      {cl.claim_text}
                    </span>
                  </li>
                ))}
              </ul>

              <div
                className="mt-3 flex items-center justify-between border-t pt-2.5 text-[13px]"
                style={{ borderColor: "var(--rule)" }}
              >
                <div className="flex items-center gap-4">
                  <button
                    type="button"
                    onClick={() => onOpenDeepDive(card)}
                    className="inline-flex items-center gap-1 font-medium hover:underline"
                    style={{ color: "var(--ai-accent)" }}
                  >
                    <Microscope className="h-3.5 w-3.5" />
                    Derinleştir
                  </button>
                  <button
                    type="button"
                    onClick={() => onOpenSources(card)}
                    className="inline-flex items-center gap-1 hover:underline"
                    style={{ color: "var(--muted)" }}
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                    Kaynak
                  </button>
                </div>

                <button
                  type="button"
                  onClick={() => handleRemove(card)}
                  className="text-[13px] hover:underline"
                  style={{ color: "var(--muted)" }}
                >
                  Kaldır
                </button>
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
