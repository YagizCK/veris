"use client";

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  Bookmark,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  ExternalLink,
  Flag,
  Heart,
  Share2,
  ThumbsDown,
} from "lucide-react";
import { formatRelativeTimeTr } from "@/lib/format";
import type { FeedCard } from "@/lib/types";

interface FeedCardViewProps {
  card: FeedCard;
  isLeadCard?: boolean;
  showSwipeHint?: boolean;
  onOpenSources: (card: FeedCard) => void;
  onOpenReport: (card: FeedCard) => void;
  onToggleLike: (card: FeedCard) => void;
  onToggleSave: (card: FeedCard) => void;
  onShare: (card: FeedCard) => void;
  onShowLess: (card: FeedCard) => void;
}

interface CardPage {
  showHeadline: boolean;
  claimIndices: number[];
}

const HEADLINE_CLAIMS_GAP = 22;
const CLAIM_GAP = 14;
const SAFETY_PADDING = 8;

export function FeedCardView({
  card,
  isLeadCard = false,
  showSwipeHint = false,
  onOpenSources,
  onOpenReport,
  onToggleLike,
  onToggleSave,
  onShare,
  onShowLess,
}: FeedCardViewProps) {
  const sourceLabel = card.source_count > 1 ? `${card.source_count} kaynak` : card.sources[0]?.source_name || "Kaynak";
  const HeadlineTag = isLeadCard ? "h1" : "h2";

  const viewportRef = useRef<HTMLDivElement>(null);
  const carouselRef = useRef<HTMLDivElement>(null);
  const probeRef = useRef<HTMLDivElement>(null);

  const [pages, setPages] = useState<CardPage[]>(() => [
    { showHeadline: true, claimIndices: card.claims.map((_, i) => i) },
  ]);
  const [activePage, setActivePage] = useState(0);

  const recomputePages = useCallback(() => {
    const viewport = viewportRef.current;
    const probe = probeRef.current;
    if (!viewport || !probe) return;

    const maxHeight = viewport.clientHeight - SAFETY_PADDING;
    if (maxHeight <= 0) return;

    const headlineEl = probe.querySelector<HTMLElement>("[data-probe='headline']");
    const claimEls = Array.from(probe.querySelectorAll<HTMLElement>("[data-probe='claim']"));
    const headlineH = headlineEl ? headlineEl.getBoundingClientRect().height : 0;
    const claimHeights = claimEls.map((el) => el.getBoundingClientRect().height);

    const nextPages: CardPage[] = [];
    let current: CardPage = { showHeadline: true, claimIndices: [] };
    let used = headlineH;

    for (let i = 0; i < claimHeights.length; i++) {
      const h = claimHeights[i];
      const gap = current.claimIndices.length > 0 ? CLAIM_GAP : current.showHeadline ? HEADLINE_CLAIMS_GAP : 0;
      const canFit = used + gap + h <= maxHeight;
      const pageHasContent = current.claimIndices.length > 0 || (current.showHeadline && headlineH > 0);

      if (canFit || !pageHasContent) {
        current.claimIndices.push(i);
        used += gap + h;
      } else {
        nextPages.push(current);
        current = { showHeadline: false, claimIndices: [i] };
        used = h;
      }
    }
    nextPages.push(current);

    setPages((prev) => {
      if (
        prev.length === nextPages.length &&
        prev.every(
          (p, idx) =>
            p.showHeadline === nextPages[idx].showHeadline &&
            p.claimIndices.length === nextPages[idx].claimIndices.length &&
            p.claimIndices.every((cIdx, j) => cIdx === nextPages[idx].claimIndices[j]),
        )
      ) {
        return prev;
      }
      return nextPages;
    });
  }, []);

  useLayoutEffect(() => {
    recomputePages();
  }, [card.cluster_id, card.headline, card.claims, recomputePages]);

  useEffect(() => {
    const viewport = viewportRef.current;
    if (!viewport) return;

    const ro = new ResizeObserver(() => recomputePages());
    ro.observe(viewport);

    let cancelled = false;
    document.fonts?.ready.then(() => {
      if (!cancelled) recomputePages();
    });

    return () => {
      cancelled = true;
      ro.disconnect();
    };
  }, [recomputePages]);

  useEffect(() => {
    setActivePage(0);
    if (carouselRef.current) {
      carouselRef.current.scrollLeft = 0;
    }
  }, [card.cluster_id]);

  function handleCarouselScroll() {
    const el = carouselRef.current;
    if (!el || el.clientWidth <= 0) return;
    const idx = Math.round(el.scrollLeft / el.clientWidth);
    if (idx !== activePage && idx >= 0 && idx < pages.length) {
      setActivePage(idx);
    }
  }

  function goToPage(index: number) {
    const el = carouselRef.current;
    if (!el) return;
    const clamped = Math.max(0, Math.min(pages.length - 1, index));
    el.scrollTo({ left: clamped * el.clientWidth, behavior: "smooth" });
    setActivePage(clamped);
  }

  const hasMultiplePages = pages.length > 1;

  return (
    <article
      className="relative flex h-full w-full overflow-hidden rounded-2xl border"
      style={{
        backgroundColor: "var(--surface)",
        borderColor: "var(--border)",
      }}
      aria-label={card.headline}
    >
      {/* Ana Okuma Alanı (dikey scroll yok; taşarsa yatay sayfalı karusel) */}
      <div className="relative flex h-full min-w-0 flex-1 flex-col px-5 pt-5 pb-4 pr-[70px] sm:px-6 sm:pt-6 sm:pb-5 sm:pr-[78px]">
        {/* Üst meta satırı: yalnızca zaman ve kaynak */}
        <div className="flex shrink-0 items-center justify-between gap-2 text-[12px]" style={{ color: "var(--muted)" }}>
          <div className="flex min-w-0 items-center gap-2">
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

          {hasMultiplePages && (
            <span className="tabular-nums shrink-0 text-[11px] font-medium" style={{ color: "var(--muted)" }}>
              {activePage + 1}/{pages.length}
            </span>
          )}
        </div>

        {/* Sayfalı okuma penceresi */}
        <div ref={viewportRef} className="relative mt-3 min-h-0 flex-1 overflow-hidden">
          <div
            ref={carouselRef}
            onScroll={handleCarouselScroll}
            role={hasMultiplePages ? "region" : undefined}
            aria-label={hasMultiplePages ? "Kart sayfaları" : undefined}
            className="veris-card-carousel"
          >
            {pages.map((page, pageIdx) => (
              <div key={pageIdx} className="veris-card-page flex flex-col justify-center">
                {page.showHeadline && (
                  <HeadlineTag className="text-[21px] font-semibold leading-[1.28] tracking-[-0.015em] sm:text-[24px]">
                    {card.headline}
                  </HeadlineTag>
                )}

                {page.claimIndices.length > 0 && (
                  <ul className={page.showHeadline ? "mt-[22px] space-y-[14px]" : "space-y-[14px]"}>
                    {page.claimIndices.map((claimIdx) => {
                      const claim = card.claims[claimIdx];
                      if (!claim) return null;
                      return (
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
                      );
                    })}
                  </ul>
                )}
              </div>
            ))}
          </div>

          {/* Görünmez ölçüm kopyası: aynı genişlik ve tipografiyle sayfalama hesabı */}
          <div
            ref={probeRef}
            aria-hidden="true"
            className="pointer-events-none invisible absolute inset-x-0 top-0 -z-10"
          >
            <div
              data-probe="headline"
              className="text-[21px] font-semibold leading-[1.28] tracking-[-0.015em] sm:text-[24px]"
            >
              {card.headline}
            </div>
            {card.claims.map((claim) => (
              <div
                key={claim.id}
                data-probe="claim"
                className="flex items-start gap-2.5 text-[15px] leading-[1.58] sm:text-[15.5px]"
              >
                <span className="mt-[10px] h-1 w-1 shrink-0 rounded-full" />
                <span>{claim.claim_text}</span>
              </div>
            ))}
          </div>
        </div>

        {/* Alt alan: çoklu sayfa noktaları / ilk kartta kaydırma ipucu */}
        <div className="flex shrink-0 items-center justify-center pt-3">
          {hasMultiplePages ? (
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => goToPage(activePage - 1)}
                disabled={activePage === 0}
                aria-label="Önceki sayfa"
                className="flex h-6 w-6 items-center justify-center rounded-full transition-opacity disabled:opacity-25 hover:bg-[var(--raised)]"
                style={{ color: "var(--muted)" }}
              >
                <ChevronLeft className="h-4 w-4" />
              </button>

              <div className="flex items-center gap-1.5" role="tablist" aria-label="Sayfa seçimi">
                {pages.map((_, idx) => (
                  <button
                    key={idx}
                    type="button"
                    role="tab"
                    aria-selected={idx === activePage}
                    aria-label={`Sayfa ${idx + 1}`}
                    onClick={() => goToPage(idx)}
                    className="h-1.5 rounded-full transition-all"
                    style={{
                      width: idx === activePage ? "16px" : "6px",
                      backgroundColor: idx === activePage ? "var(--text)" : "var(--control)",
                    }}
                  />
                ))}
              </div>

              <button
                type="button"
                onClick={() => goToPage(activePage + 1)}
                disabled={activePage === pages.length - 1}
                aria-label="Sonraki sayfa"
                className="flex h-6 w-6 items-center justify-center rounded-full transition-opacity disabled:opacity-25 hover:bg-[var(--raised)]"
                style={{ color: "var(--muted)" }}
              >
                <ChevronRight className="h-4 w-4" />
              </button>
            </div>
          ) : showSwipeHint ? (
            <div className="flex items-center gap-1 text-[12px]" style={{ color: "var(--muted)" }}>
              <ChevronUp className="h-3.5 w-3.5" />
              <span>Yukarı kaydır</span>
            </div>
          ) : null}
        </div>
      </div>

      {/* Sağ Kenar Dikey Etkileşim Şeridi (Reels / TikTok ergonomisi) */}
      <aside
        aria-label="Kart eylemleri"
        className="absolute right-2 bottom-4 flex flex-col items-center gap-2 sm:right-2.5 sm:bottom-5"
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
        <RailButton icon={ExternalLink} label="Kaynak" onClick={() => onOpenSources(card)} />
        <RailButton icon={Share2} label="Paylaş" onClick={() => onShare(card)} />
        <RailButton icon={ThumbsDown} label="Daha Az" onClick={() => onShowLess(card)} />
        <RailButton icon={Flag} label="Bildir" onClick={() => onOpenReport(card)} />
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

function RailButton({ icon: Icon, label, active, activeColor, filled, onClick }: RailButtonProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-label={label}
      className="group flex w-12 flex-col items-center gap-0.5 rounded-lg py-1.5 transition-colors hover:bg-[var(--raised)] active:scale-95"
      style={{
        color: active ? activeColor || "var(--text)" : "var(--muted)",
      }}
    >
      <Icon
        className="h-[20px] w-[20px] transition-colors group-hover:text-[var(--text)]"
        strokeWidth={active ? 2.1 : 1.7}
        fill={filled ? "currentColor" : "none"}
      />
      <span className="text-[11px] font-medium leading-tight">{label}</span>
    </button>
  );
}
