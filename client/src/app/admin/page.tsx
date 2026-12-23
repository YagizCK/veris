"use client";

import { useCallback, useEffect, useState } from "react";
import {
  ExternalLink,
  Plus,
  RefreshCw,
  ShieldAlert,
  Trash2,
  X,
} from "lucide-react";

const STATUS_LABELS: Record<string, string> = {
  idle: "Hazır",
  queued: "Sırada",
  running: "Taranıyor",
  completed: "Tamamlandı",
  failed: "Hata",
};

function formatPipelineStatusTr(raw?: string): string {
  if (!raw) return "Hazır";
  return STATUS_LABELS[raw.toLowerCase()] || raw;
}

interface AdminSource {
  id: number;
  name: string;
  type: "rss" | "hn_algolia";
  url: string;
  is_active: boolean;
}

interface AdminSourceHealth {
  source_name?: string;
  http_status?: number | null;
  elapsed_sec?: number | null;
  kept?: number;
  skipped?: number;
  error?: string | null;
  checked_at?: string;
}

interface AdminEvalSummary {
  precision: number;
  recall: number;
  f1: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  samples_count?: number;
}

interface AdminReport {
  id: number;
  cluster_id: number;
  headline: string;
  reason: string;
  trust_score_at_report: number | null;
  created_at: string;
}

interface AdminCluster {
  id: number;
  headline: string;
  trust_score: number;
  trust_badge: string;
  support_ratio: string;
  repair_applied: boolean;
  visible_in_feed: boolean;
  source_count: number;
  latest_at: string;
}

interface AdminClusterDetail {
  id: number;
  headline: string;
  headline_verified: boolean;
  trust_score: number;
  trust_badge: string;
  support_ratio: string;
  repair_applied: boolean;
  visible_in_feed: boolean;
  entities: string[];
  latest_at: string;
  synthesized_at: string | null;
  verification_meta: {
    llm_model?: string;
    facts_elapsed_sec?: number;
    verification_elapsed_sec?: number;
    repair_triggered_by?: string[] | null;
    initial_trust_score?: number | null;
    headline_check?: {
      supported?: boolean;
      entailment?: number;
      effective_contradiction?: number;
      best_evidence_text?: string;
      unverified_numbers?: string[];
    };
  };
  claims: {
    id: number;
    claim_text: string;
    source_name: string;
    source_url: string;
    evidence_sentence: string;
    entailment: number;
    effective_contradiction: number;
    unverified_numbers: string[];
    supported: boolean;
  }[];
  sources: {
    id: number;
    source_name: string;
    title: string;
    url: string;
    published_at: string;
    fetch_status: string | null;
  }[];
}

interface AdminOverview {
  stats: {
    raw_items: number;
    event_clusters: number;
    visible_cards: number;
    hidden_low_trust_cards: number;
    total_users: number;
    active_devices: number;
    interactions: number;
    open_reports: number;
    llm_provider: string;
    llm_model: string;
    min_feed_trust_score: number;
    enable_clustering: boolean;
    enable_verification: boolean;
  };
  pipeline_status: {
    status?: string;
    message?: string;
    mode?: string;
  };
  sources: AdminSource[];
  source_health?: Record<string, AdminSourceHealth>;
  latest_eval?: AdminEvalSummary | null;
  reports: AdminReport[];
  recent_clusters: AdminCluster[];
}

export default function AdminPage() {
  const [data, setData] = useState<AdminOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [forbidden, setForbidden] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [runningPipeline, setRunningPipeline] = useState(false);

  const [newName, setNewName] = useState("");
  const [newUrl, setNewUrl] = useState("");
  const [newType, setNewType] = useState<"rss" | "hn_algolia">("rss");

  // Kanıt & kümeleme detay çekmecesi
  const [selectedClusterId, setSelectedClusterId] = useState<number | null>(
    null
  );
  const [detail, setDetail] = useState<AdminClusterDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);

  const loadOverview = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/admin/overview", { cache: "no-store" });
      if (res.status === 403) {
        setForbidden(true);
        setLoading(false);
        return;
      }
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const json = (await res.json()) as AdminOverview;
      setData(json);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Yüklenemedi.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadOverview();
  }, [loadOverview]);

  async function openClusterDetail(clusterId: number) {
    setSelectedClusterId(clusterId);
    setDetail(null);
    setDetailLoading(true);
    try {
      const res = await fetch(`/api/admin/clusters/${clusterId}`, {
        cache: "no-store",
      });
      if (res.ok) {
        const json = (await res.json()) as AdminClusterDetail;
        setDetail(json);
      }
    } finally {
      setDetailLoading(false);
    }
  }

  async function handleRunPipeline() {
    setRunningPipeline(true);
    try {
      await fetch("/api/admin/pipeline/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      await loadOverview();
    } finally {
      setRunningPipeline(false);
    }
  }

  async function handleAddSource(e: React.FormEvent) {
    e.preventDefault();
    if (!newName.trim() || !newUrl.trim()) return;
    const res = await fetch("/api/admin/sources", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: newName.trim(),
        type: newType,
        url: newUrl.trim(),
      }),
    });
    if (res.ok) {
      setNewName("");
      setNewUrl("");
      await loadOverview();
    }
  }

  async function handleToggleSource(id: number, nextActive: boolean) {
    await fetch(`/api/admin/sources/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ is_active: nextActive }),
    });
    await loadOverview();
  }

  async function handleDeleteSource(id: number) {
    await fetch(`/api/admin/sources/${id}`, { method: "DELETE" });
    await loadOverview();
  }

  async function handleResolveReport(id: number) {
    await fetch(`/api/admin/reports/${id}`, { method: "DELETE" });
    await loadOverview();
  }

  async function handleDeleteCluster(id: number) {
    await fetch(`/api/admin/clusters/${id}`, { method: "DELETE" });
    if (selectedClusterId === id) {
      setSelectedClusterId(null);
      setDetail(null);
    }
    await loadOverview();
  }

  if (forbidden) {
    return (
      <main className="mx-auto flex min-h-[100dvh] max-w-[480px] flex-col justify-center px-6 text-center">
        <div
          className="rounded-xl border p-8"
          style={{
            backgroundColor: "var(--surface)",
            borderColor: "var(--border)",
          }}
        >
          <ShieldAlert
            className="mx-auto h-8 w-8"
            style={{ color: "var(--muted)" }}
          />
          <h1 className="mt-3 text-[18px] font-semibold">
            403 — Erişim Reddedildi
          </h1>
          <p className="mt-1.5 text-[13.5px]" style={{ color: "var(--muted)" }}>
            Yönetici paneline yalnızca sunucu IP adresinden erişilebilir.
          </p>
        </div>
      </main>
    );
  }

  if (loading && !data) {
    return (
      <main className="mx-auto max-w-[960px] px-4 py-10">
        <p className="text-[14px]" style={{ color: "var(--muted)" }}>
          Yönetici paneli yükleniyor...
        </p>
      </main>
    );
  }

  if (error && !data) {
    return (
      <main className="mx-auto max-w-[960px] px-4 py-10">
        <p className="text-[14px]">{error}</p>
      </main>
    );
  }

  if (!data) return null;

  const healthMap = data.source_health || {};
  const ev = data.latest_eval;

  return (
    <main className="mx-auto max-w-[1040px] space-y-6 px-4 py-8 sm:px-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-[24px] font-semibold tracking-tight">
            VERIS Yönetici Paneli
          </h1>
          <p className="mt-1 text-[13.5px]" style={{ color: "var(--muted)" }}>
            LLM: {data.stats.llm_provider} / {data.stats.llm_model} · Kümeleme:{" "}
            {data.stats.enable_clustering ? "Açık" : "Kapalı"} · Doğrulama:{" "}
            {data.stats.enable_verification ? "Açık" : "Kapalı"}
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={loadOverview}
            className="inline-flex items-center gap-1.5 rounded-md border px-3 py-2 text-[13.5px] font-medium"
            style={{
              borderColor: "var(--border)",
              backgroundColor: "var(--surface)",
            }}
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Yenile
          </button>
          <button
            type="button"
            disabled={runningPipeline}
            onClick={handleRunPipeline}
            className="inline-flex items-center gap-1.5 rounded-md px-3.5 py-2 text-[13.5px] font-medium disabled:opacity-50"
            style={{
              backgroundColor: "var(--ink-btn)",
              color: "var(--ink-btn-text)",
            }}
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${runningPipeline ? "animate-spin" : ""}`}
            />
            Şimdi Tara & Üret
          </button>
        </div>
      </header>

      {/* İstatistikler: tek bölünmüş KPI şeridi */}
      <section
        className="overflow-hidden rounded-xl border"
        style={{
          borderColor: "var(--border)",
          backgroundColor: "var(--border)",
        }}
      >
        <div className="grid grid-cols-2 gap-px sm:grid-cols-4">
          <MetricCell label="Yayında Kart" value={data.stats.visible_cards} />
          <MetricCell
            label="Elenen Düşük Güvenli"
            value={data.stats.hidden_low_trust_cards}
          />
          <MetricCell label="Cihaz Oturumu" value={data.stats.active_devices} />
          <MetricCell label="Açık Rapor" value={data.stats.open_reports} />
          <MetricCell label="Ham Haber" value={data.stats.raw_items} />
          <MetricCell label="Olay Kümesi" value={data.stats.event_clusters} />
          <MetricCell label="Etkileşim" value={data.stats.interactions} />
          <MetricCell
            label="Durum"
            value={formatPipelineStatusTr(data.pipeline_status?.status)}
            isText
          />
        </div>
      </section>

      {/* Halüsinasyon Değerlendirme Özeti (eval/run_eval.py) */}
      {ev && (
        <section
          className="rounded-xl border p-4 sm:p-5"
          style={{
            backgroundColor: "var(--surface)",
            borderColor: "var(--border)",
          }}
        >
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-[16px] font-semibold">
              Sentetik Halüsinasyon Değerlendirmesi
            </h2>
            <span
              className="tabular-nums text-[13px]"
              style={{ color: "var(--muted)" }}
            >
              TP={ev.tp} · FP={ev.fp} · TN={ev.tn} · FN={ev.fn}
            </span>
          </div>
          <div className="mt-3 grid grid-cols-3 gap-3">
            <div>
              <div className="text-[13px]" style={{ color: "var(--muted)" }}>
                Precision
              </div>
              <div className="tabular-nums text-[22px] font-semibold">
                {Number(ev.precision).toFixed(3)}
              </div>
            </div>
            <div>
              <div className="text-[13px]" style={{ color: "var(--muted)" }}>
                Recall
              </div>
              <div className="tabular-nums text-[22px] font-semibold">
                {Number(ev.recall).toFixed(3)}
              </div>
            </div>
            <div>
              <div className="text-[13px]" style={{ color: "var(--muted)" }}>
                F1 Skoru
              </div>
              <div className="tabular-nums text-[22px] font-semibold">
                {Number(ev.f1).toFixed(3)}
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Geri Bildirim Raporları */}
      <section
        className="rounded-xl border p-4 sm:p-5"
        style={{
          backgroundColor: "var(--surface)",
          borderColor: "var(--border)",
        }}
      >
        <h2 className="text-[16px] font-semibold">
          Kullanıcı Sorun Bildirimleri ({data.reports.length})
        </h2>
        {data.reports.length === 0 ? (
          <p className="mt-2 text-[13.5px]" style={{ color: "var(--muted)" }}>
            Açık bildirim yok.
          </p>
        ) : (
          <div className="mt-3 divide-y" style={{ borderColor: "var(--rule)" }}>
            {data.reports.map((rep) => (
              <div
                key={rep.id}
                className="flex flex-wrap items-center justify-between gap-2 py-3 text-[13.5px]"
                style={{ borderColor: "var(--rule)" }}
              >
                <div className="min-w-0 flex-1">
                  <button
                    type="button"
                    onClick={() => openClusterDetail(rep.cluster_id)}
                    className="text-left font-medium hover:underline"
                  >
                    {rep.headline}
                  </button>
                  <div
                    className="tabular-nums mt-0.5 text-[13px]"
                    style={{ color: "var(--muted)" }}
                  >
                    {rep.reason} · Skor:{" "}
                    {rep.trust_score_at_report !== null
                      ? rep.trust_score_at_report.toFixed(2)
                      : "-"}
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => handleResolveReport(rep.id)}
                    className="rounded border px-2.5 py-1 text-[13px]"
                    style={{ borderColor: "var(--border)" }}
                  >
                    Çözüldü
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDeleteCluster(rep.cluster_id)}
                    className="rounded border px-2.5 py-1 text-[13px]"
                    style={{
                      borderColor: "var(--trust-warn-border)",
                      color: "var(--trust-warn-ink)",
                    }}
                  >
                    Kartı Sil
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Kaynak Yönetimi ve Sağlık Durumu */}
      <section
        className="rounded-xl border p-4 sm:p-5"
        style={{
          backgroundColor: "var(--surface)",
          borderColor: "var(--border)",
        }}
      >
        <h2 className="text-[16px] font-semibold">
          Kaynaklar ({data.sources.filter((s) => s.is_active).length}/
          {data.sources.length} aktif)
        </h2>

        <div className="mt-3 divide-y" style={{ borderColor: "var(--rule)" }}>
          {data.sources.map((src) => {
            const h = healthMap[src.url] || healthMap[src.name];
            const httpOk =
              h && typeof h.http_status === "number" && h.http_status < 400;
            return (
              <div
                key={src.id}
                className="flex items-center justify-between gap-3 py-2.5 text-[14px]"
                style={{ borderColor: "var(--rule)" }}
              >
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-medium">{src.name}</span>
                    <span
                      className="text-[12px]"
                      style={{ color: "var(--muted)" }}
                    >
                      {src.type}
                    </span>
                    {h && (
                      <span
                        className="tabular-nums rounded px-1.5 py-0.5 text-[11.5px] font-medium"
                        style={{
                          backgroundColor: httpOk
                            ? "var(--trust-high-bg)"
                            : "var(--trust-warn-bg)",
                          color: httpOk
                            ? "var(--trust-high-ink)"
                            : "var(--trust-warn-ink)",
                        }}
                      >
                        {h.http_status ? `HTTP ${h.http_status}` : "Hata"}
                        {typeof h.kept === "number" ? ` · ${h.kept} yeni` : ""}
                      </span>
                    )}
                  </div>
                  <div
                    className="truncate text-[13px]"
                    style={{ color: "var(--muted)" }}
                  >
                    {src.url}
                  </div>
                </div>
                <div className="flex shrink-0 items-center gap-2.5">
                  <button
                    type="button"
                    role="switch"
                    aria-checked={src.is_active}
                    aria-label={`${src.name} kaynağını ${src.is_active ? "kapat" : "aç"}`}
                    onClick={() => handleToggleSource(src.id, !src.is_active)}
                    className="inline-flex h-5 w-9 items-center rounded-full p-0.5 transition-colors"
                    style={{
                      backgroundColor: src.is_active
                        ? "var(--toggle-on)"
                        : "var(--control)",
                    }}
                  >
                    <span
                      className={`h-4 w-4 rounded-full bg-white transition-transform ${
                        src.is_active ? "translate-x-4" : "translate-x-0"
                      }`}
                    />
                  </button>
                  <button
                    type="button"
                    aria-label={`${src.name} kaynağını sil`}
                    onClick={() => handleDeleteSource(src.id)}
                    className="rounded p-1.5 transition-colors hover:bg-[var(--raised)]"
                    style={{ color: "var(--muted)" }}
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              </div>
            );
          })}
        </div>

        <form
          onSubmit={handleAddSource}
          className="mt-3 flex flex-wrap gap-2 border-t pt-3.5"
          style={{ borderColor: "var(--rule)" }}
        >
          <input
            type="text"
            required
            placeholder="Kaynak adı"
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            className="rounded-md border px-3 py-2 text-[13.5px]"
            style={{
              backgroundColor: "var(--ground)",
              borderColor: "var(--border)",
            }}
          />
          <select
            value={newType}
            onChange={(e) =>
              setNewType(e.target.value as "rss" | "hn_algolia")
            }
            aria-label="Kaynak türü"
            className="rounded-md border px-2.5 py-2 text-[13.5px]"
            style={{
              backgroundColor: "var(--ground)",
              borderColor: "var(--border)",
            }}
          >
            <option value="rss">RSS</option>
            <option value="hn_algolia">HN Algolia</option>
          </select>
          <input
            type="url"
            required
            placeholder="https://..."
            value={newUrl}
            onChange={(e) => setNewUrl(e.target.value)}
            className="min-w-[220px] flex-1 rounded-md border px-3 py-2 text-[13.5px]"
            style={{
              backgroundColor: "var(--ground)",
              borderColor: "var(--border)",
            }}
          />
          <button
            type="submit"
            className="inline-flex items-center gap-1 rounded-md px-3.5 py-2 text-[13.5px] font-medium"
            style={{
              backgroundColor: "var(--ink-btn)",
              color: "var(--ink-btn-text)",
            }}
          >
            <Plus className="h-4 w-4" />
            Ekle
          </button>
        </form>
      </section>

      {/* Son Kartlar & Kalite Denetimi */}
      <section
        className="rounded-xl border p-4 sm:p-5"
        style={{
          backgroundColor: "var(--surface)",
          borderColor: "var(--border)",
        }}
      >
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-[16px] font-semibold">
            Son Kartlar ve Doğrulama Durumu ({data.recent_clusters.length})
          </h2>
          <span className="text-[13px]" style={{ color: "var(--muted)" }}>
            Kanıtları görmek için başlığa tıkla
          </span>
        </div>

        {/* Masaüstü & Tablet: hizalı tablo */}
        <div className="mt-3 hidden overflow-x-auto sm:block">
          <table className="w-full text-left text-[13.5px]">
            <thead>
              <tr
                className="border-b text-[12.5px]"
                style={{ borderColor: "var(--border)", color: "var(--muted)" }}
              >
                <th className="py-2.5 pr-4 font-medium">Başlık</th>
                <th className="py-2.5 px-3 text-right font-medium">Kaynak</th>
                <th className="py-2.5 px-3 text-right font-medium">Skor</th>
                <th className="py-2.5 px-3 text-right font-medium">Destek</th>
                <th className="py-2.5 px-3 font-medium">Yayın</th>
                <th className="py-2.5 pl-3 text-right font-medium">İşlem</th>
              </tr>
            </thead>
            <tbody className="divide-y" style={{ borderColor: "var(--rule)" }}>
              {data.recent_clusters.map((cl) => (
                <tr key={cl.id} style={{ borderColor: "var(--rule)" }}>
                  <td className="py-3 pr-4 leading-snug">
                    <button
                      type="button"
                      onClick={() => openClusterDetail(cl.id)}
                      className="text-left font-medium hover:underline"
                    >
                      {cl.headline}
                    </button>
                  </td>
                  <td
                    className="tabular-nums py-3 px-3 text-right"
                    style={{ color: "var(--muted)" }}
                  >
                    {cl.source_count}
                  </td>
                  <td className="tabular-nums py-3 px-3 text-right">
                    {cl.trust_score.toFixed(2)}
                  </td>
                  <td className="tabular-nums py-3 px-3 text-right">
                    {cl.support_ratio}
                  </td>
                  <td className="py-3 px-3">
                    <span
                      className="inline-block whitespace-nowrap rounded px-2 py-0.5 text-[12px] font-medium"
                      style={{
                        backgroundColor: cl.visible_in_feed
                          ? "var(--trust-high-bg)"
                          : "var(--trust-warn-bg)",
                        color: cl.visible_in_feed
                          ? "var(--trust-high-ink)"
                          : "var(--trust-warn-ink)",
                      }}
                    >
                      {cl.visible_in_feed ? "Yayında" : "Elendi"}
                    </span>
                  </td>
                  <td className="py-3 pl-3 text-right">
                    <button
                      type="button"
                      onClick={() => handleDeleteCluster(cl.id)}
                      className="text-[13px] hover:underline"
                      style={{ color: "var(--muted)" }}
                    >
                      Sil
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Mobil (<640px): 2 satırlı okunaklı liste */}
        <div
          className="mt-3 divide-y sm:hidden"
          style={{ borderColor: "var(--rule)" }}
        >
          {data.recent_clusters.map((cl) => (
            <div
              key={cl.id}
              className="py-3"
              style={{ borderColor: "var(--rule)" }}
            >
              <div className="flex items-start justify-between gap-2.5">
                <button
                  type="button"
                  onClick={() => openClusterDetail(cl.id)}
                  className="text-left text-[14px] font-medium leading-snug hover:underline"
                >
                  {cl.headline}
                </button>
                <span
                  className="shrink-0 whitespace-nowrap rounded px-2 py-0.5 text-[12px] font-medium"
                  style={{
                    backgroundColor: cl.visible_in_feed
                      ? "var(--trust-high-bg)"
                      : "var(--trust-warn-bg)",
                    color: cl.visible_in_feed
                      ? "var(--trust-high-ink)"
                      : "var(--trust-warn-ink)",
                  }}
                >
                  {cl.visible_in_feed ? "Yayında" : "Elendi"}
                </span>
              </div>
              <div
                className="mt-2 flex items-center justify-between text-[13px]"
                style={{ color: "var(--muted)" }}
              >
                <span className="tabular-nums">
                  {cl.source_count} kaynak · Skor {cl.trust_score.toFixed(2)} ·{" "}
                  Destek {cl.support_ratio}
                </span>
                <button
                  type="button"
                  onClick={() => handleDeleteCluster(cl.id)}
                  className="font-medium hover:underline"
                  style={{ color: "var(--text-secondary)" }}
                >
                  Sil
                </button>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Kanıt & Kümeleme Detay Çekmecesi (Sunum / Denetim) */}
      {selectedClusterId !== null && (
        <div
          className="fixed inset-0 z-50 flex items-end justify-center sm:items-center sm:p-4"
          role="dialog"
          aria-modal="true"
          aria-label="Kart doğrulama detayları"
        >
          <div
            className="fixed inset-0 bg-black/50"
            onClick={() => {
              setSelectedClusterId(null);
              setDetail(null);
            }}
            aria-hidden="true"
          />
          <div
            className="relative z-10 flex max-h-[88dvh] w-full max-w-[700px] flex-col rounded-t-xl border shadow-xl sm:rounded-xl"
            style={{
              backgroundColor: "var(--surface)",
              borderColor: "var(--border)",
              color: "var(--text)",
            }}
          >
            <div
              className="flex items-start justify-between gap-3 border-b px-5 py-4"
              style={{ borderColor: "var(--border)" }}
            >
              <div className="min-w-0">
                <h2 className="text-[16px] font-semibold leading-snug">
                  {detail ? detail.headline : `Küme #${selectedClusterId}`}
                </h2>
                {detail && (
                  <p
                    className="tabular-nums mt-1 text-[13px]"
                    style={{ color: "var(--muted)" }}
                  >
                    Güven Skoru: {detail.trust_score.toFixed(2)} · Destek:{" "}
                    {detail.support_ratio} ·{" "}
                    {detail.repair_applied ? "Onarım uygulandı" : "İlk geçiş"}
                    {detail.verification_meta?.facts_elapsed_sec
                      ? ` · LLM ${detail.verification_meta.facts_elapsed_sec}s`
                      : ""}
                    {detail.verification_meta?.verification_elapsed_sec
                      ? ` · NLI ${detail.verification_meta.verification_elapsed_sec}s`
                      : ""}
                  </p>
                )}
              </div>
              <button
                type="button"
                aria-label="Kapat"
                onClick={() => {
                  setSelectedClusterId(null);
                  setDetail(null);
                }}
                className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border"
                style={{
                  borderColor: "var(--border)",
                  backgroundColor: "var(--ground)",
                }}
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="veris-scroll-thin flex-1 space-y-5 overflow-y-auto px-5 py-4">
              {detailLoading || !detail ? (
                <p className="text-[14px]" style={{ color: "var(--muted)" }}>
                  Kanıtlar yükleniyor...
                </p>
              ) : (
                <>
                  {/* Birleştirilen Kaynaklar */}
                  <div>
                    <h3 className="text-[14px] font-semibold">
                      Birleştirilen Kaynaklar ({detail.sources.length})
                    </h3>
                    <div className="mt-2 space-y-2">
                      {detail.sources.map((s) => (
                        <a
                          key={s.id}
                          href={s.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="flex items-center justify-between gap-2 rounded-lg border px-3 py-2.5 text-[13.5px] hover:bg-[var(--raised)]"
                          style={{
                            borderColor: "var(--border)",
                            backgroundColor: "var(--ground)",
                          }}
                        >
                          <div className="min-w-0">
                            <div className="truncate font-medium">
                              {s.title}
                            </div>
                            <div
                              className="text-[12.5px]"
                              style={{ color: "var(--muted)" }}
                            >
                              {s.source_name}
                              {s.fetch_status ? ` · ${s.fetch_status}` : ""}
                            </div>
                          </div>
                          <ExternalLink
                            className="h-4 w-4 shrink-0"
                            style={{ color: "var(--muted)" }}
                          />
                        </a>
                      ))}
                    </div>
                  </div>

                  {/* Onarım Bilgisi (varsa) */}
                  {detail.repair_applied &&
                    detail.verification_meta?.repair_triggered_by && (
                      <div
                        className="rounded-lg border p-3.5 text-[13px]"
                        style={{
                          borderColor: "var(--border)",
                          backgroundColor: "var(--ground)",
                        }}
                      >
                        <div className="font-semibold">
                          Otomatik Düzeltme (1 tekrar hakkı)
                          {typeof detail.verification_meta
                            .initial_trust_score === "number"
                            ? ` · ${detail.verification_meta.initial_trust_score.toFixed(2)} → ${detail.trust_score.toFixed(2)}`
                            : ""}
                        </div>
                        <ul
                          className="mt-1.5 space-y-1"
                          style={{ color: "var(--muted)" }}
                        >
                          {detail.verification_meta.repair_triggered_by.map(
                            (msg, i) => (
                              <li key={i}>{msg}</li>
                            )
                          )}
                        </ul>
                      </div>
                    )}

                  {/* İddialar ve Orijinal Kanıt Cümleleri */}
                  <div>
                    <h3 className="text-[14px] font-semibold">
                      İddialar ve Kanıt Cümleleri ({detail.claims.length})
                    </h3>
                    <div className="mt-2 space-y-3">
                      {detail.claims.map((cl) => (
                        <div
                          key={cl.id}
                          className="rounded-lg border p-3.5"
                          style={{
                            borderColor: "var(--border)",
                            backgroundColor: "var(--ground)",
                          }}
                        >
                          <div className="flex items-start justify-between gap-2">
                            <p className="text-[14px] font-medium leading-snug">
                              {cl.claim_text}
                            </p>
                            <span
                              className="shrink-0 whitespace-nowrap rounded px-2 py-0.5 text-[12px] font-medium"
                              style={{
                                backgroundColor: cl.supported
                                  ? "var(--trust-high-bg)"
                                  : "var(--trust-warn-bg)",
                                color: cl.supported
                                  ? "var(--trust-high-ink)"
                                  : "var(--trust-warn-ink)",
                              }}
                            >
                              {cl.supported ? "Destekli" : "Şüpheli"}
                            </span>
                          </div>
                          <div
                            className="tabular-nums mt-1.5 text-[12.5px]"
                            style={{ color: "var(--muted)" }}
                          >
                            {cl.source_name} · entail:{" "}
                            {cl.entailment.toFixed(2)} · contra:{" "}
                            {cl.effective_contradiction.toFixed(2)}
                            {cl.unverified_numbers.length > 0
                              ? ` · eksik sayı: ${cl.unverified_numbers.join(", ")}`
                              : ""}
                          </div>
                          {cl.evidence_sentence && (
                            <blockquote
                              className="mt-2 border-l-2 pl-3 text-[13px] leading-relaxed"
                              style={{
                                borderColor: "var(--control)",
                                color: "var(--text-secondary)",
                              }}
                            >
                              {cl.evidence_sentence}
                            </blockquote>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </main>
  );
}

function MetricCell({
  label,
  value,
  isText = false,
}: {
  label: string;
  value: number | string;
  isText?: boolean;
}) {
  return (
    <div
      className="px-4 py-3.5"
      style={{
        backgroundColor: "var(--surface)",
      }}
    >
      <div className="text-[13px]" style={{ color: "var(--muted)" }}>
        {label}
      </div>
      <div
        className={`mt-1 font-semibold ${
          isText
            ? "text-[18px] leading-[1.6]"
            : "tabular-nums text-[24px] leading-tight"
        }`}
      >
        {value}
      </div>
    </div>
  );
}
