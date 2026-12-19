"use client";

import {
  Bookmark,
  ChevronUp,
  ExternalLink,
  Flag,
  Heart,
  Microscope,
  ThumbsDown,
} from "lucide-react";
import { formatRelativeTimeTr } from "@/lib/format";
import type { FeedCard } from "@/lib/types";

interface FeedCardViewProps {
  card: FeedCard;
  isLeadCard?: boolean;
  showSwipeHint?: boolean;
  onOpenDeepDive: (card: FeedCard) => void;
  onOpenSources: (card: FeedCard) => void;
  onOpenReport: (card: FeedCard) => void;
  onToggleLike: (card: FeedCard) => void;
  onToggleSave: (card: FeedCard) => void;
  onShowLess: (card: FeedCard) => void;
}

export function FeedCardView({
  card,
  isLeadCard = false,
  showSwipeHint = false,
  onOpenDeepDive,
  onOpenSources,
  onOpenReport,
  onToggleLike,
  onToggleSave,
  onShowLess,
}: FeedCardViewProps) {
  const sourceLabel =
    card.source_count > 1
      ? `${card.source_count} kaynak`
      : card.sources[0]?.source_name || "Kaynak";
  const HeadlineTag = isLeadCard ? "h1" : "h2";

  return (
    <article
      className="relative flex h-full w-full overflow-hidden rounded-2xl border"
      style={{
        backgroundColor: "var(--surface)",
        borderColor: "var(--border)",
      }}
      aria-label={card.headline}
    >
      {/* Ana Okuma Alanı */}
      <div className="veris-scroll-thin flex h-full min-w-0 flex-1 flex-col overflow-y-auto px-5 pt-5 pb-6 pr-[70px] sm:px-6 sm:pt-6 sm:pr-[78px]">
        {/* Üst meta satırı: yalnızca zaman ve kaynak */}
        <div
          className="flex items-center gap-2 text-[12px]"
          style={{ color: "var(--muted)" }}
        >
          <time dateTime={card.latest_at} className="tabular-nums shrink-0">
            {formatRelativeTimeTr(card.latest_at)}
          </time>
          <span style={{ color: "var(--control)" }}>·</span>
          <button
            type="button"
            onClick={() => onOpenSources(card)}
            className="truncate font-medium hover:underline"
            style={{ color: "var(--text-secondary)" }}
          >
            {sourceLabel}
          </button>
        </div>

        {/* Başlık ve sade maddeler */}
        <div className="my-auto py-4">
          <HeadlineTag className="text-[21px] font-semibold leading-[1.28] tracking-[-0.015em] sm:text-[24px]">
            {card.headline}
          </HeadlineTag>

          <ul className="mt-5 space-y-3.5 sm:mt-6 sm:space-y-4">
            {card.claims.map((claim) => (
              <li
                key={claim.id}
                className="flex items-start gap-2.5 text-[15px] leading-[1.58] sm:text-[15.5px]"
                style={{ color: "var(--text-secondary)" }}
              >
                <span
                  className="mt-[10px] h-1 w-1 shrink-0 rounded-full"
                  style={{ backgroundColor: "var(--muted)" }}
                  aria-hidden="true"
                />
                <span>{claim.claim_text}</span>
              </li>
            ))}
          </ul>
        </div>

        {/* İlk kartta ilk kaydırmaya kadar sade kaydırma ipucu */}
        {showSwipeHint && (
          <div
            className="mt-auto flex items-center justify-center gap-1 pt-2 text-[11.5px]"
            style={{ color: "var(--muted)" }}
          >
            <ChevronUp className="h-3.5 w-3.5" />
            <span>Yukarı kaydır</span>
          </div>
        )}
      </div>

      {/* Sağ Kenar Dikey Etkileşim Şeridi (Reels / TikTok ergonomisi) */}
      <aside
        aria-label="Kart eylemleri"
        className="absolute right-2.5 bottom-5 flex flex-col items-center gap-2.5 sm:right-3"
      >
        <RailButton
          icon={Heart}
          label="Beğen"
          active={card.is_liked}
          activeColor="#dc2626"
          filled={card.is_liked}
          onClick={() => onToggleLike(card)}
        />
        <RailButton
          icon={Bookmark}
          label="Kaydet"
          active={card.is_saved}
          activeColor="var(--ai-accent)"
          filled={card.is_saved}
          onClick={() => onToggleSave(card)}
        />
        <RailButton
          icon={ExternalLink}
          label="Kaynak"
          onClick={() => onOpenSources(card)}
        />
        <RailButton
          icon={Microscope}
          label="Derinleştir"
          active={Boolean(card.deep_dive_text)}
          activeColor="var(--ai-accent)"
          onClick={() => onOpenDeepDive(card)}
        />
        <RailButton
          icon={ThumbsDown}
          label="Daha Az"
          onClick={() => onShowLess(card)}
        />
        <RailButton
          icon={Flag}
          label="Bildir"
          onClick={() => onOpenReport(card)}
        />
      </aside>
    </article>
  );
}

interface RailButtonProps {
  icon: typeof Heart;
  label: string;
  active?: boolean;
  activeColor?: string;
  filled?: boolean;
  onClick: () => void;
}

function RailButton({
  icon: Icon,
  label,
  active,
  activeColor,
  filled,
  onClick,
}: RailButtonProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-label={label}
      className="group flex flex-col items-center gap-1 transition-transform active:scale-95"
      style={{
        color: active ? activeColor || "var(--text)" : "var(--muted)",
      }}
    >
      <span
        className="flex h-10 w-10 items-center justify-center rounded-full border transition-colors group-hover:bg-[var(--raised)]"
        style={{
          backgroundColor: "var(--ground)",
          borderColor: "var(--border)",
        }}
      >
        <Icon
          className="h-[18px] w-[18px]"
          strokeWidth={active ? 2.1 : 1.75}
          fill={filled ? "currentColor" : "none"}
        />
      </span>
      <span className="text-[11px] font-medium leading-none">{label}</span>
    </button>
  );
}
