"use client";

import { useCallback, useEffect, useState } from "react";
import { RefreshCw, Save } from "lucide-react";
import {
  fetchPipelineStatus,
  fetchProfile,
  triggerPipelineRun,
  updateProfile,
} from "@/lib/api";
import type { PipelineStatus, ProfileData } from "@/lib/types";

interface ProfileTabProps {
  onProfileSaved: (newFocusRatio: number) => void;
  onPipelineStarted?: () => void;
  onPipelineProgress?: () => void;
  onPipelineCompleted: () => void;
  onToast: (message: string) => void;
}

export function ProfileTab({
  onProfileSaved,
  onPipelineStarted,
  onPipelineProgress,
  onPipelineCompleted,
  onToast,
}: ProfileTabProps) {
  const [profile, setProfile] = useState<ProfileData | null>(null);
  const [focusProfile, setFocusProfile] = useState("");
  const [focusRatio, setFocusRatio] = useState(0.8);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const [pipelineStatus, setPipelineStatus] = useState<PipelineStatus | null>(
    null
  );
  const [triggering, setTriggering] = useState(false);

  const loadData = useCallback(async () => {
    setLoading(true);
    setLoadError(null);
    try {
      const [prof, pStatus] = await Promise.all([
        fetchProfile(),
        fetchPipelineStatus().catch(() => null),
      ]);
      setProfile(prof);
      setFocusProfile(prof.focus_profile);
      setFocusRatio(prof.focus_ratio);
      if (pStatus) setPipelineStatus(pStatus);
    } catch (e) {
      const msg = e instanceof Error ? e.message : "Ayarlar yüklenemedi.";
      setLoadError(msg);
      onToast(msg);
    } finally {
      setLoading(false);
    }
  }, [onToast]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  useEffect(() => {
    if (
      !pipelineStatus ||
      (pipelineStatus.status !== "running" && pipelineStatus.status !== "queued")
    ) {
      return;
    }
    const timer = setInterval(async () => {
      try {
        const [next, refreshed] = await Promise.all([
          fetchPipelineStatus(),
          fetchProfile().catch(() => null),
        ]);
        setPipelineStatus(next);
        if (refreshed) setProfile(refreshed);
        onPipelineProgress?.();
        if (next.status === "completed") {
          onToast("Akış güncellendi.");
          onPipelineCompleted();
        } else if (next.status === "failed") {
          onToast(next.message || "Güncelleme başarısız.");
        }
      } catch {
        // ignore
      }
    }, 3000);

    return () => clearInterval(timer);
  }, [pipelineStatus, onToast, onPipelineProgress, onPipelineCompleted]);

  async function handleSaveProfile(e: React.FormEvent) {
    e.preventDefault();
    if (focusProfile.trim().length < 3) return;
    setSaving(true);
    try {
      const updated = await updateProfile({
        focus_profile: focusProfile.trim(),
        focus_ratio: focusRatio,
      });
      setProfile(updated);
      onProfileSaved(updated.focus_ratio);
      onToast("Odak profili kaydedildi.");
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Kaydedilemedi.");
    } finally {
      setSaving(false);
    }
  }

  async function handleTriggerPipeline() {
    setTriggering(true);
    try {
      const status = await triggerPipelineRun();
      setPipelineStatus(status);
      onPipelineStarted?.();
      onToast("Yeni haberler taranıyor...");
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Başlatılamadı.");
    } finally {
      setTriggering(false);
    }
  }

  const isPipelineBusy =
    triggering ||
    pipelineStatus?.status === "running" ||
    pipelineStatus?.status === "queued";

  if (loading) {
    return (
      <div className="mx-auto min-h-[100dvh] w-full max-w-[580px] space-y-4 px-4 pt-[68px] pb-[78px]">
        <div
          className="h-44 rounded-xl border"
          style={{
            backgroundColor: "var(--surface)",
            borderColor: "var(--border)",
          }}
        />
        <div
          className="h-24 rounded-xl border"
          style={{
            backgroundColor: "var(--surface)",
            borderColor: "var(--border)",
          }}
        />
      </div>
    );
  }

  if (loadError && !profile) {
    return (
      <div className="mx-auto flex min-h-[100dvh] w-full max-w-[580px] flex-col justify-center px-4 pt-[68px] pb-[78px]">
        <div
          className="rounded-xl border p-6 text-center"
          style={{
            backgroundColor: "var(--surface)",
            borderColor: "var(--border)",
          }}
        >
          <p className="text-[15px] font-semibold">Yüklenemedi</p>
          <p className="mt-1.5 text-[13px]" style={{ color: "var(--muted)" }}>
            {loadError}
          </p>
          <button
            type="button"
            onClick={loadData}
            className="mt-4 inline-flex items-center gap-1.5 rounded-md px-4 py-2 text-[13px] font-medium"
            style={{
              backgroundColor: "var(--ink-btn)",
              color: "var(--ink-btn-text)",
            }}
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Tekrar Dene
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto min-h-[100dvh] w-full max-w-[580px] space-y-4 px-4 pt-[68px] pb-[84px]">
      {/* 1. TEK ALANLI ODAK PROFİLİ */}
      <form
        onSubmit={handleSaveProfile}
        className="rounded-xl border p-4 sm:p-5"
        style={{
          backgroundColor: "var(--surface)",
          borderColor: "var(--border)",
        }}
      >
        <h1 className="text-[20px] font-semibold tracking-[-0.015em]">
          Odak Profili
        </h1>
        <p className="mt-1 text-[13px]" style={{ color: "var(--muted)" }}>
          Hangi konuları takip etmek istediğini kısaca yaz.
        </p>

        <textarea
          id="focus-profile"
          aria-label="Odak Profili"
          rows={4}
          required
          minLength={3}
          value={focusProfile}
          onChange={(e) => setFocusProfile(e.target.value)}
          placeholder="Örn: Yapay zeka modelleri, açık kaynak yazılımlar, donanım ve geliştirici araçları..."
          className="mt-3 w-full resize-none rounded-lg border px-3.5 py-2.5 text-[14px] leading-relaxed outline-none"
          style={{
            backgroundColor: "var(--ground)",
            borderColor: "var(--border)",
            color: "var(--text)",
          }}
        />

        <div className="mt-4">
          <div className="mb-1.5 flex items-center justify-between text-[13px]">
            <span style={{ color: "var(--muted)" }}>Keşif</span>
            <span className="font-medium">Odak</span>
          </div>
          <input
            type="range"
            aria-label="Odak ve Keşif oranı"
            min={0.5}
            max={1.0}
            step={0.05}
            value={focusRatio}
            onChange={(e) => setFocusRatio(parseFloat(e.target.value))}
            className="veris-slider w-full"
          />
        </div>

        <div className="mt-4 flex justify-end">
          <button
            type="submit"
            disabled={saving || focusProfile.trim().length < 3}
            className="inline-flex items-center gap-1.5 rounded-md px-4 py-2 text-[13px] font-medium disabled:opacity-50"
            style={{
              backgroundColor: "var(--ink-btn)",
              color: "var(--ink-btn-text)",
            }}
          >
            <Save className="h-3.5 w-3.5" />
            {saving ? "Kaydediliyor..." : "Kaydet"}
          </button>
        </div>
      </form>

      {/* 2. AKIŞ GÜNCELLEME */}
      <section
        className="rounded-xl border p-4 sm:p-5"
        style={{
          backgroundColor: "var(--surface)",
          borderColor: "var(--border)",
        }}
      >
        <div className="flex items-center justify-between gap-3">
          <div>
            <h2 className="text-[16px] font-semibold">Akış Güncelleme</h2>
            {profile && (
              <p
                className="tabular-nums mt-0.5 text-[13px]"
                style={{ color: "var(--muted)" }}
              >
                {profile.stats.synthesized_cards} kart hazır
              </p>
            )}
          </div>
          <button
            type="button"
            disabled={isPipelineBusy}
            onClick={handleTriggerPipeline}
            className="inline-flex shrink-0 items-center gap-1.5 rounded-md px-3.5 py-2 text-[13px] font-medium disabled:opacity-50"
            style={{
              backgroundColor: "var(--ink-btn)",
              color: "var(--ink-btn-text)",
            }}
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${isPipelineBusy ? "animate-spin" : ""}`}
            />
            {isPipelineBusy ? "Taranıyor..." : "Şimdi Güncelle"}
          </button>
        </div>

        {pipelineStatus && pipelineStatus.status !== "idle" && (
          <div
            className="mt-3 rounded-md border px-3 py-2 text-[12px]"
            style={{
              backgroundColor: "var(--ground)",
              borderColor: "var(--border)",
              color: "var(--text-secondary)",
            }}
          >
            {pipelineStatus.message || pipelineStatus.status}
          </div>
        )}
      </section>
    </div>
  );
}
