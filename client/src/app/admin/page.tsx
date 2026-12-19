"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Check,
  Plus,
  RefreshCw,
  ShieldAlert,
  Trash2,
} from "lucide-react";

interface AdminSource {
  id: number;
  name: string;
  type: "rss" | "hn_algolia";
  url: string;
  is_active: boolean;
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
          <h1 className="mt-3 text-[18px] font-semibold">403 — Erişim Reddedildi</h1>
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

  return (
    <main className="mx-auto max-w-[980px] space-y-6 px-4 py-8">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-[22px] font-semibold tracking-tight">
            VERIS Yönetici Paneli
          </h1>
          <p className="mt-0.5 text-[12.5px]" style={{ color: "var(--muted)" }}>
            LLM: {data.stats.llm_provider} / {data.stats.llm_model} · Kümeleme:{" "}
            {data.stats.enable_clustering ? "Açık" : "Kapalı"} · Doğrulama:{" "}
            {data.stats.enable_verification ? "Açık" : "Kapalı"}
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={loadOverview}
            className="inline-flex items-center gap-1.5 rounded-md border px-3 py-2 text-[13px] font-medium"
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
            className="inline-flex items-center gap-1.5 rounded-md px-3.5 py-2 text-[13px] font-medium disabled:opacity-50"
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

      {/* İstatistikler */}
      <section className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <MetricBox label="Yayında Kart" value={data.stats.visible_cards} />
        <MetricBox
          label="Elenen Düşük Güvenli"
          value={data.stats.hidden_low_trust_cards}
        />
        <MetricBox label="Cihaz Oturumu" value={data.stats.active_devices} />
        <MetricBox label="Açık Rapor" value={data.stats.open_reports} />
        <MetricBox label="Ham Haber" value={data.stats.raw_items} />
        <MetricBox label="Olay Kümesi" value={data.stats.event_clusters} />
        <MetricBox label="Etkileşim" value={data.stats.interactions} />
        <MetricBox
          label="Durum"
          value={data.pipeline_status?.status || "idle"}
        />
      </section>

      {/* Geri Bildirim Raporları */}
      <section
        className="rounded-xl border p-4"
        style={{
          backgroundColor: "var(--surface)",
          borderColor: "var(--border)",
        }}
      >
        <h2 className="text-[15px] font-semibold">
          Kullanıcı Sorun Bildirimleri ({data.reports.length})
        </h2>
        {data.reports.length === 0 ? (
          <p className="mt-2 text-[13px]" style={{ color: "var(--muted)" }}>
            Açık bildirim yok.
          </p>
        ) : (
          <div className="mt-3 divide-y" style={{ borderColor: "var(--rule)" }}>
            {data.reports.map((rep) => (
              <div
                key={rep.id}
                className="flex flex-wrap items-center justify-between gap-2 py-2.5 text-[13px]"
                style={{ borderColor: "var(--rule)" }}
              >
                <div className="min-w-0 flex-1">
                  <div className="font-medium">{rep.headline}</div>
                  <div style={{ color: "var(--muted)" }}>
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
                    className="rounded border px-2.5 py-1 text-[12px]"
                    style={{ borderColor: "var(--border)" }}
                  >
                    Çözüldü
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDeleteCluster(rep.cluster_id)}
                    className="rounded border px-2.5 py-1 text-[12px]"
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

      {/* Kaynak Yönetimi */}
      <section
        className="rounded-xl border p-4"
        style={{
          backgroundColor: "var(--surface)",
          borderColor: "var(--border)",
        }}
      >
        <h2 className="text-[15px] font-semibold">
          Kaynaklar ({data.sources.filter((s) => s.is_active).length}/
          {data.sources.length} aktif)
        </h2>

        <div className="mt-3 divide-y" style={{ borderColor: "var(--rule)" }}>
          {data.sources.map((src) => (
            <div
              key={src.id}
              className="flex items-center justify-between gap-3 py-2 text-[13px]"
              style={{ borderColor: "var(--rule)" }}
            >
              <div className="min-w-0 flex-1">
                <span className="font-medium">{src.name}</span>{" "}
                <span className="text-[11px]" style={{ color: "var(--muted)" }}>
                  ({src.type})
                </span>
                <div
                  className="truncate text-[11.5px]"
                  style={{ color: "var(--muted)" }}
                >
                  {src.url}
                </div>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => handleToggleSource(src.id, !src.is_active)}
                  className="inline-flex h-6 w-11 items-center rounded-full p-0.5"
                  style={{
                    backgroundColor: src.is_active
                      ? "var(--trust-high-dot)"
                      : "var(--control)",
                  }}
                >
                  <span
                    className={`flex h-5 w-5 items-center justify-center rounded-full bg-white transition-transform ${
                      src.is_active ? "translate-x-5" : "translate-x-0"
                    }`}
                  >
                    {src.is_active && (
                      <Check className="h-3 w-3 text-[#064e3b]" />
                    )}
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => handleDeleteSource(src.id)}
                  className="p-1.5"
                  style={{ color: "var(--muted)" }}
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            </div>
          ))}
        </div>

        <form
          onSubmit={handleAddSource}
          className="mt-3 flex flex-wrap gap-2 border-t pt-3"
          style={{ borderColor: "var(--rule)" }}
        >
          <input
            type="text"
            required
            placeholder="Kaynak adı"
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            className="rounded-md border px-3 py-1.5 text-[13px]"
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
            className="rounded-md border px-2.5 py-1.5 text-[13px]"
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
            className="min-w-[240px] flex-1 rounded-md border px-3 py-1.5 text-[13px]"
            style={{
              backgroundColor: "var(--ground)",
              borderColor: "var(--border)",
            }}
          />
          <button
            type="submit"
            className="inline-flex items-center gap-1 rounded-md px-3 py-1.5 text-[13px] font-medium"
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
        className="rounded-xl border p-4"
        style={{
          backgroundColor: "var(--surface)",
          borderColor: "var(--border)",
        }}
      >
        <h2 className="text-[15px] font-semibold">
          Son Kartlar ve Doğrulama Durumu ({data.recent_clusters.length})
        </h2>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-left text-[12.5px]">
            <thead>
              <tr
                className="border-b"
                style={{ borderColor: "var(--border)", color: "var(--muted)" }}
              >
                <th className="py-2 pr-3 font-medium">Başlık</th>
                <th className="py-2 px-2 font-medium">Skor</th>
                <th className="py-2 px-2 font-medium">Destek</th>
                <th className="py-2 px-2 font-medium">Yayın</th>
                <th className="py-2 pl-2 font-medium text-right">İşlem</th>
              </tr>
            </thead>
            <tbody className="divide-y" style={{ borderColor: "var(--rule)" }}>
              {data.recent_clusters.map((cl) => (
                <tr key={cl.id} style={{ borderColor: "var(--rule)" }}>
                  <td className="py-2 pr-3 font-medium">{cl.headline}</td>
                  <td className="font-mono-num py-2 px-2">
                    {cl.trust_score.toFixed(2)}
                  </td>
                  <td className="font-mono-num py-2 px-2">{cl.support_ratio}</td>
                  <td className="py-2 px-2">
                    <span
                      className="rounded px-1.5 py-0.5 text-[11px] font-medium"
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
                  <td className="py-2 pl-2 text-right">
                    <button
                      type="button"
                      onClick={() => handleDeleteCluster(cl.id)}
                      className="text-[11.5px] hover:underline"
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
      </section>
    </main>
  );
}

function MetricBox({ label, value }: { label: string; value: number | string }) {
  return (
    <div
      className="rounded-xl border p-3.5"
      style={{
        backgroundColor: "var(--surface)",
        borderColor: "var(--border)",
      }}
    >
      <div className="text-[11.5px]" style={{ color: "var(--muted)" }}>
        {label}
      </div>
      <div className="font-mono-num mt-1 text-[22px] font-semibold">
        {value}
      </div>
    </div>
  );
}
