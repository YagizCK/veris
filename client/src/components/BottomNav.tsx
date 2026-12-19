"use client";

import { Bookmark, Layers, SlidersHorizontal } from "lucide-react";

interface BottomNavProps {
  activeTab: "feed" | "saved" | "profile";
  onChangeTab: (tab: "feed" | "saved" | "profile") => void;
  savedCount?: number;
}

export function BottomNav({
  activeTab,
  onChangeTab,
  savedCount,
}: BottomNavProps) {
  const tabs: {
    id: "feed" | "saved" | "profile";
    label: string;
    icon: typeof Layers;
    badge?: number;
  }[] = [
    { id: "feed", label: "Akış", icon: Layers },
    {
      id: "saved",
      label: "Kaydedilenler",
      icon: Bookmark,
      badge: savedCount && savedCount > 0 ? savedCount : undefined,
    },
    { id: "profile", label: "Odak", icon: SlidersHorizontal },
  ];

  return (
    <nav
      aria-label="Ana gezinme"
      className="fixed bottom-0 left-0 right-0 z-30 border-t"
      style={{
        backgroundColor: "var(--surface)",
        borderColor: "var(--border)",
        paddingBottom: "env(safe-area-inset-bottom, 0px)",
      }}
    >
      <div className="mx-auto grid h-[58px] max-w-[680px] grid-cols-3">
        {tabs.map((tab) => {
          const Icon = tab.icon;
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => onChangeTab(tab.id)}
              aria-current={active ? "page" : undefined}
              className="relative flex flex-col items-center justify-center gap-1 transition-colors"
              style={{
                color: active ? "var(--text)" : "var(--muted)",
              }}
            >
              {active && (
                <span
                  className="absolute top-0 left-1/2 h-[2px] w-10 -translate-x-1/2 rounded-full"
                  style={{ backgroundColor: "var(--text)" }}
                />
              )}
              <div className="relative flex items-center justify-center">
                <Icon
                  className="h-[18px] w-[18px]"
                  strokeWidth={active ? 2.1 : 1.7}
                />
                {tab.badge !== undefined && (
                  <span
                    className="font-mono-num absolute -top-1.5 -right-3.5 min-w-[16px] rounded-full px-1 text-center text-[11px] font-medium leading-[16px]"
                    style={{
                      backgroundColor: "var(--raised)",
                      color: "var(--text)",
                    }}
                  >
                    {tab.badge}
                  </span>
                )}
              </div>
              <span
                className={`text-[11px] leading-none ${
                  active ? "font-semibold" : "font-normal"
                }`}
              >
                {tab.label}
              </span>
            </button>
          );
        })}
      </div>
    </nav>
  );
}
