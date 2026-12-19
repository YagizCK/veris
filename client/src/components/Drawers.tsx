"use client";

import { useState } from "react";
import { ExternalLink, Flag, RefreshCw, X } from "lucide-react";
import { extractDomain } from "@/lib/format";
import type { FeedCard } from "@/lib/types";

interface DrawerShellProps {
  open: boolean;
  onClose: () => void;
  title: string;
  subtitle?: string;
  children: React.ReactNode;
}

function DrawerShell({
  open,
  onClose,
  title,
  subtitle,
  children,
}: DrawerShellProps) {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-end justify-center sm:items-center sm:p-4"
      role="dialog"
      aria-modal="true"
      aria-label={title}
    >
      <div
        className="fixed inset-0 bg-black/50"
        onClick={onClose}
        aria-hidden="true"
      />
      <div
        className="relative z-10 flex max-h-[85dvh] w-full max-w-[560px] flex-col rounded-t-xl border shadow-xl sm:rounded-xl"
        style={{
          backgroundColor: "var(--surface)",
          borderColor: "var(--border)",
          color: "var(--text)",
        }}
      >
        <div
          className="flex items-start justify-between gap-3 border-b px-4 py-3.5"
          style={{ borderColor: "var(--border)" }}
        >
          <div className="min-w-0">
            <h2 className="text-[15px] font-semibold leading-snug">{title}</h2>
            {subtitle && (
              <p
                className="mt-0.5 truncate text-[12px]"
                style={{ color: "var(--muted)" }}
              >
                {subtitle}
              </p>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Kapat"
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border transition-colors hover:opacity-80"
            style={{
              borderColor: "var(--border)",
              backgroundColor: "var(--ground)",
            }}
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="veris-scroll-thin flex-1 overflow-y-auto px-4 py-4">
          {children}
        </div>
      </div>
    </div>
  );
}

/* ============================================================================
 * 1. DERİNLEŞTİRME ÇEKMECESİ
 * ============================================================================ */

interface DeepDiveDrawerProps {
  card: FeedCard | null;
  loading: boolean;
  error: string | null;
  onClose: () => void;
  onRegenerate: (clusterId: number) => void;
  onOpenSourceUrl: (clusterId: number, url: string) => void;
}

export function DeepDiveDrawer({
  card,
  loading,
  error,
  onClose,
  onRegenerate,
  onOpenSourceUrl,
}: DeepDiveDrawerProps) {
  if (!card) return null;

  const lines = (card.deep_dive_text || "").split("\n");

  return (
    <DrawerShell
      open={Boolean(card)}
      onClose={onClose}
      title="Derinleştir"
      subtitle={card.headline}
    >
      {!loading && card.deep_dive_text && (
        <div className="mb-3 flex justify-end">
          <button
            type="button"
            onClick={() => onRegenerate(card.cluster_id)}
            className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11.5px] hover:opacity-80"
            style={{
              backgroundColor: "var(--raised)",
              color: "var(--text)",
            }}
          >
            <RefreshCw className="h-3 w-3" />
            Yenile
          </button>
        </div>
      )}

      {loading ? (
        <div className="space-y-3 py-4">
          <div
            className="flex items-center gap-2 text-[13px]"
            style={{ color: "var(--muted)" }}
          >
            <RefreshCw className="h-4 w-4 animate-spin" />
            <span>Hazırlanıyor...</span>
          </div>
          <div
            className="h-3.5 w-3/4 rounded"
            style={{ backgroundColor: "var(--raised)" }}
          />
          <div
            className="h-3.5 w-full rounded"
            style={{ backgroundColor: "var(--raised)" }}
          />
          <div
            className="h-3.5 w-5/6 rounded"
            style={{ backgroundColor: "var(--raised)" }}
          />
        </div>
      ) : error ? (
        <div
          className="rounded-lg border p-3.5 text-[13px]"
          style={{
            backgroundColor: "var(--ground)",
            borderColor: "var(--border)",
            color: "var(--text-secondary)",
          }}
        >
          {error}
        </div>
      ) : (
        <div className="space-y-2.5 text-[14px] leading-relaxed">
          {lines.map((line, i) => {
            const trimmed = line.trim();
            if (!trimmed) return null;
            if (trimmed.startsWith("### ")) {
              return (
                <h3
                  key={i}
                  className="pt-2 text-[14px] font-semibold"
                  style={{ color: "var(--text)" }}
                >
                  {trimmed.replace(/^###\s+/, "")}
                </h3>
              );
            }
            if (trimmed.startsWith("- ")) {
              return (
                <div key={i} className="flex items-start gap-2 pl-1">
                  <span
                    className="mt-2 h-1 w-1 shrink-0 rounded-full"
                    style={{ backgroundColor: "var(--muted)" }}
                  />
                  <p style={{ color: "var(--text-secondary)" }}>
                    {trimmed.replace(/^-\s+/, "")}
                  </p>
                </div>
              );
            }
            return (
              <p key={i} style={{ color: "var(--text-secondary)" }}>
                {trimmed}
              </p>
            );
          })}
        </div>
      )}

      {card.sources.length > 0 && (
        <div
          className="mt-5 border-t pt-3.5"
          style={{ borderColor: "var(--border)" }}
        >
          <div className="space-y-2">
            {card.sources.map((src) => (
              <button
                key={src.id}
                type="button"
                onClick={() => onOpenSourceUrl(card.cluster_id, src.url)}
                className="flex w-full items-center justify-between gap-2 rounded-md border px-3 py-2 text-left text-[12.5px] transition-colors hover:opacity-85"
                style={{
                  borderColor: "var(--border)",
                  backgroundColor: "var(--ground)",
                }}
              >
                <div className="min-w-0">
                  <div className="truncate font-medium">{src.title}</div>
                  <div className="text-[11px]" style={{ color: "var(--muted)" }}>
                    {src.source_name} · {extractDomain(src.url)}
                  </div>
                </div>
                <ExternalLink
                  className="h-3.5 w-3.5 shrink-0"
                  style={{ color: "var(--muted)" }}
                />
              </button>
            ))}
          </div>
        </div>
      )}
    </DrawerShell>
  );
}

/* ============================================================================
 * 2. KAYNAK SEÇİCİ ÇEKMECESİ
 * ============================================================================ */

interface SourcesDrawerProps {
  card: FeedCard | null;
  onClose: () => void;
  onOpenSourceUrl: (clusterId: number, url: string) => void;
}

export function SourcesDrawer({
  card,
  onClose,
  onOpenSourceUrl,
}: SourcesDrawerProps) {
  if (!card) return null;

  return (
    <DrawerShell
      open={Boolean(card)}
      onClose={onClose}
      title={`Kaynaklar (${card.sources.length})`}
    >
      <div className="space-y-2.5">
        {card.sources.map((src) => (
          <button
            key={src.id}
            type="button"
            onClick={() => {
              onOpenSourceUrl(card.cluster_id, src.url);
              onClose();
            }}
            className="flex w-full items-start justify-between gap-3 rounded-lg border p-3.5 text-left transition-colors hover:opacity-85"
            style={{
              backgroundColor: "var(--ground)",
              borderColor: "var(--border)",
            }}
          >
            <div className="min-w-0">
              <div
                className="text-[11.5px] font-medium"
                style={{ color: "var(--muted)" }}
              >
                {src.source_name} · {extractDomain(src.url)}
              </div>
              <div className="mt-0.5 text-[14px] font-medium leading-snug">
                {src.title}
              </div>
            </div>
            <ExternalLink
              className="mt-1 h-4 w-4 shrink-0"
              style={{ color: "var(--muted)" }}
            />
          </button>
        ))}
      </div>
    </DrawerShell>
  );
}

/* ============================================================================
 * 3. SORUN BİLDİR ÇEKMECESİ
 * ============================================================================ */

interface ReportDrawerProps {
  card: FeedCard | null;
  onClose: () => void;
  onSubmit: (
    clusterId: number,
    claimId: number | null,
    reason: string
  ) => Promise<void>;
}

const PRESET_REASONS = [
  "Bilgi hatalı",
  "Sayısal veri yanlış",
  "Yanlış bağlam",
  "Başlık yanıltıcı",
];

export function ReportDrawer({ card, onClose, onSubmit }: ReportDrawerProps) {
  const [selectedClaimId, setSelectedClaimId] = useState<number | null>(null);
  const [reason, setReason] = useState("");
  const [submitting, setSubmitting] = useState(false);

  if (!card) return null;

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!card || reason.trim().length < 3) return;
    setSubmitting(true);
    try {
      await onSubmit(card.cluster_id, selectedClaimId, reason.trim());
      setReason("");
      setSelectedClaimId(null);
      onClose();
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <DrawerShell open={Boolean(card)} onClose={onClose} title="Sorun Bildir">
      <form onSubmit={handleSubmit} className="space-y-4">
        <div>
          <label
            className="mb-1.5 block text-[12.5px] font-medium"
            style={{ color: "var(--text)" }}
          >
            Kısım
          </label>
          <select
            value={selectedClaimId === null ? "" : String(selectedClaimId)}
            onChange={(e) =>
              setSelectedClaimId(e.target.value ? Number(e.target.value) : null)
            }
            className="w-full rounded-md border px-3 py-2 text-[13px]"
            style={{
              backgroundColor: "var(--ground)",
              borderColor: "var(--border)",
              color: "var(--text)",
            }}
          >
            <option value="">Genel özet</option>
            {card.claims.map((c, idx) => (
              <option key={c.id} value={c.id}>
                Madde {idx + 1}: {c.claim_text.slice(0, 68)}
                {c.claim_text.length > 68 ? "…" : ""}
              </option>
            ))}
          </select>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {PRESET_REASONS.map((preset) => (
            <button
              key={preset}
              type="button"
              onClick={() => setReason(preset)}
              className="rounded-md border px-2.5 py-1 text-[12px] transition-colors"
              style={{
                borderColor:
                  reason === preset ? "var(--text)" : "var(--border)",
                backgroundColor:
                  reason === preset ? "var(--raised)" : "var(--ground)",
                color: "var(--text)",
              }}
            >
              {preset}
            </button>
          ))}
        </div>

        <textarea
          rows={3}
          required
          minLength={3}
          placeholder="Kısa açıklama..."
          value={reason}
          onChange={(e) => setReason(e.target.value)}
          className="w-full rounded-md border px-3 py-2 text-[13px] outline-none"
          style={{
            backgroundColor: "var(--ground)",
            borderColor: "var(--border)",
            color: "var(--text)",
          }}
        />

        <div className="flex items-center justify-end gap-2">
          <button
            type="button"
            onClick={onClose}
            className="rounded-md border px-3.5 py-2 text-[13px] font-medium"
            style={{
              borderColor: "var(--border)",
              backgroundColor: "var(--ground)",
            }}
          >
            Vazgeç
          </button>
          <button
            type="submit"
            disabled={submitting || reason.trim().length < 3}
            className="inline-flex items-center gap-1.5 rounded-md px-4 py-2 text-[13px] font-medium disabled:opacity-40"
            style={{
              backgroundColor: "var(--ink-btn)",
              color: "var(--ink-btn-text)",
            }}
          >
            <Flag className="h-3.5 w-3.5" />
            {submitting ? "Gönderiliyor..." : "Gönder"}
          </button>
        </div>
      </form>
    </DrawerShell>
  );
}
