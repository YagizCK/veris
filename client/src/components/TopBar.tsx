"use client";

import { Moon, Sun } from "lucide-react";

interface TopBarProps {
  activeTab: "feed" | "saved" | "profile";
  focusRatio: number;
  onFocusRatioChange: (value: number) => void;
  isDark: boolean;
  onToggleTheme: () => void;
  cardCounter?: string;
}

export function TopBar({
  activeTab,
  focusRatio,
  onFocusRatioChange,
  isDark,
  onToggleTheme,
}: TopBarProps) {
  return (
    <header
      className="fixed top-0 left-0 right-0 z-30 h-[52px] border-b"
      style={{
        backgroundColor: "var(--surface)",
        borderColor: "var(--border)",
      }}
    >
      <div className="mx-auto flex h-full max-w-[640px] items-center justify-between gap-3 px-4">
        {/* Logo */}
        <div className="flex shrink-0 items-center gap-2">
          <svg
            width="20"
            height="20"
            viewBox="0 0 64 64"
            fill="none"
            aria-hidden="true"
            className="shrink-0"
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
          <span className="text-[14.5px] font-semibold tracking-tight">
            VERIS
          </span>
        </div>

        {/* Sade Odak ↔ Keşif sürgüsü */}
        {activeTab === "feed" ? (
          <div className="flex min-w-0 flex-1 items-center justify-center gap-2.5 max-w-[210px]">
            <span
              className="shrink-0 text-[11px]"
              style={{ color: "var(--muted)" }}
            >
              Keşif
            </span>
            <input
              type="range"
              aria-label="Odak ve Keşif oranı"
              min={0.5}
              max={1.0}
              step={0.05}
              value={focusRatio}
              onChange={(e) => onFocusRatioChange(parseFloat(e.target.value))}
              className="veris-slider w-full min-w-[72px]"
            />
            <span
              className="shrink-0 text-[11px] font-medium"
              style={{ color: "var(--text)" }}
            >
              Odak
            </span>
          </div>
        ) : (
          <div
            className="text-[13px] font-medium"
            style={{ color: "var(--muted)" }}
          >
            {activeTab === "saved" ? "Kaydedilenler" : "Odak"}
          </div>
        )}

        {/* Tema düğmesi */}
        <button
          type="button"
          onClick={onToggleTheme}
          aria-label={isDark ? "Açık temaya geç" : "Koyu temaya geç"}
          className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border transition-colors hover:opacity-80"
          style={{
            borderColor: "var(--border)",
            backgroundColor: "var(--ground)",
            color: "var(--text)",
          }}
        >
          {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </button>
      </div>
    </header>
  );
}
