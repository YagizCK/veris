"use client";

import { useState } from "react";
import { ArrowRight, Check } from "lucide-react";

const PRESET_TOPICS = [
  "Yapay Zekâ",
  "Yazılım & Geliştirme",
  "Açık Kaynak",
  "Donanım & GPU",
  "Bilim & Uzay",
  "Siber Güvenlik",
  "Robotik",
  "Girişim & Teknoloji",
];

interface OnboardingViewProps {
  isDark: boolean;
  onComplete: (focusProfile: string) => Promise<void>;
}

export function OnboardingView({ isDark, onComplete }: OnboardingViewProps) {
  const [selected, setSelected] = useState<string[]>([]);
  const [customText, setCustomText] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function toggleTopic(topic: string) {
    setSelected((prev) =>
      prev.includes(topic) ? prev.filter((t) => t !== topic) : [...prev, topic]
    );
  }

  const combinedProfile = [
    selected.join(", "),
    customText.trim(),
  ]
    .filter(Boolean)
    .join(". ");

  const canSubmit = combinedProfile.trim().length >= 3 && !submitting;

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!canSubmit) return;
    setSubmitting(true);
    setError(null);
    try {
      await onComplete(combinedProfile.trim());
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Kaydedilemedi. Lütfen tekrar dene."
      );
      setSubmitting(false);
    }
  }

  return (
    <main
      className="mx-auto flex min-h-[100dvh] w-full max-w-[520px] flex-col justify-center px-5 py-10"
      style={{ backgroundColor: "var(--ground)" }}
    >
      <form
        onSubmit={handleSubmit}
        className="rounded-2xl border p-6 sm:p-7"
        style={{
          backgroundColor: "var(--surface)",
          borderColor: "var(--border)",
        }}
      >
        <div className="flex items-center gap-2.5">
          <svg
            width="24"
            height="24"
            viewBox="0 0 64 64"
            fill="none"
            aria-hidden="true"
          >
            <rect
              width="64"
              height="64"
              rx="14"
              fill={isDark ? "#f3f5f8" : "#14171c"}
            />
            <path
              d="M16 18L30 48L48 16"
              stroke={isDark ? "#0d0f12" : "#ffffff"}
              strokeWidth="6"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <circle cx="48" cy="16" r="5" fill="var(--ai-accent)" />
          </svg>
          <span className="text-[15px] font-semibold tracking-tight">
            VERIS
          </span>
        </div>

        <h1 className="mt-5 text-[22px] font-semibold leading-snug tracking-[-0.015em]">
          Neleri takip etmek istersin?
        </h1>
        <p className="mt-1.5 text-[13.5px]" style={{ color: "var(--muted)" }}>
          Akışını ilgi alanlarına göre şekillendirmek için en az bir konu seç
          veya kendi alanını yaz.
        </p>

        {/* Hazır konu seçenekleri */}
        <div className="mt-5 flex flex-wrap gap-2">
          {PRESET_TOPICS.map((topic) => {
            const active = selected.includes(topic);
            return (
              <button
                key={topic}
                type="button"
                onClick={() => toggleTopic(topic)}
                className="inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1.5 text-[13px] font-medium transition-colors"
                style={{
                  backgroundColor: active ? "var(--ink-btn)" : "var(--ground)",
                  color: active ? "var(--ink-btn-text)" : "var(--text)",
                  borderColor: active ? "var(--ink-btn)" : "var(--border)",
                }}
              >
                {active && <Check className="h-3.5 w-3.5" />}
                <span>{topic}</span>
              </button>
            );
          })}
        </div>

        {/* Serbest odak alanı */}
        <div className="mt-4">
          <textarea
            rows={3}
            value={customText}
            onChange={(e) => setCustomText(e.target.value)}
            placeholder="İstersen ek ilgi alanları yaz (ör. yerel çalışan modeller, web performansı, biyoteknoloji)..."
            aria-label="Ek ilgi alanları"
            className="w-full resize-none rounded-lg border px-3.5 py-2.5 text-[13.5px] leading-relaxed outline-none"
            style={{
              backgroundColor: "var(--ground)",
              borderColor: "var(--border)",
              color: "var(--text)",
            }}
          />
        </div>

        {error && (
          <p
            className="mt-2.5 text-[12.5px]"
            style={{ color: "var(--trust-warn-ink)" }}
          >
            {error}
          </p>
        )}

        <button
          type="submit"
          disabled={!canSubmit}
          className="mt-5 flex w-full items-center justify-center gap-2 rounded-lg border py-2.5 text-[14px] font-medium transition-colors disabled:cursor-not-allowed"
          style={{
            backgroundColor: canSubmit ? "var(--ink-btn)" : "var(--raised)",
            color: canSubmit ? "var(--ink-btn-text)" : "var(--muted)",
            borderColor: canSubmit ? "var(--ink-btn)" : "var(--border)",
          }}
        >
          <span>{submitting ? "Hazırlanıyor..." : "Akışı Başlat"}</span>
          {!submitting && <ArrowRight className="h-4 w-4" />}
        </button>
      </form>
    </main>
  );
}
