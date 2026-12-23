"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { RefreshCw, RotateCcw } from "lucide-react";
import {
  fetchDeepDive,
  fetchFeed,
  fetchProfile,
  fetchSavedCards,
  reportCardIssue,
  sendInteraction,
  triggerPipelineRun,
  updateProfile,
} from "@/lib/api";
import type { FeedCard } from "@/lib/types";
import { BottomNav } from "./BottomNav";
import {
  DeepDiveDrawer,
  ReportDrawer,
  SourcesDrawer,
} from "./Drawers";
import { FeedCardView } from "./FeedCardView";
import { OnboardingView } from "./OnboardingView";
import { ProfileTab } from "./ProfileTab";
import { SavedTab } from "./SavedTab";
import { TopBar } from "./TopBar";

const LONG_READ_THRESHOLD_MS = 8000;
const FEED_BATCH_SIZE = 50;
const PREFETCH_REMAINING_THRESHOLD = 12;

export function VerisApp() {
  const [activeTab, setActiveTab] = useState<"feed" | "saved" | "profile">(
    "feed"
  );
  const [isDark, setIsDark] = useState(false);
  const [needsOnboarding, setNeedsOnboarding] = useState<boolean | null>(null);

  // Akış durumu
  const [focusRatio, setFocusRatio] = useState(0.8);
  const [cards, setCards] = useState<FeedCard[]>([]);
  const [feedLoading, setFeedLoading] = useState(true);
  const [feedError, setFeedError] = useState<string | null>(null);
  const [totalSynthesized, setTotalSynthesized] = useState(0);
  const [pipelineRunning, setPipelineRunning] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [activeIndex, setActiveIndex] = useState(0);
  const [hasScrolled, setHasScrolled] = useState(false);
  const loadingMoreRef = useRef(false);
  const cardsRef = useRef<FeedCard[]>([]);
  cardsRef.current = cards;
  const [savedCount, setSavedCount] = useState(0);
  const [savedRefreshTick, setSavedRefreshTick] = useState(0);

  // Çekmece durumları
  const [deepDiveCard, setDeepDiveCard] = useState<FeedCard | null>(null);
  const [deepDiveLoading, setDeepDiveLoading] = useState(false);
  const [deepDiveError, setDeepDiveError] = useState<string | null>(null);
  const [sourcesCard, setSourcesCard] = useState<FeedCard | null>(null);
  const [reportCard, setReportCard] = useState<FeedCard | null>(null);

  // Bildirim şeridi (toast + isteğe bağlı Geri Al)
  const [toast, setToast] = useState<{
    message: string;
    onUndo?: () => void;
  } | null>(null);
  const toastTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const pendingShowLessTimersRef = useRef<
    Map<number, ReturnType<typeof setTimeout>>
  >(new Map());

  // Dikey kaydırma ve okuma süresi (dwell_ms) takibi
  const feedContainerRef = useRef<HTMLDivElement | null>(null);
  const currentCardEntryRef = useRef<{
    clusterId: number;
    enteredAt: number;
  } | null>(null);
  const interactedCardsRef = useRef<Set<number>>(new Set());

  const showToast = useCallback(
    (message: string, options?: { onUndo?: () => void; durationMs?: number }) => {
      setToast({ message, onUndo: options?.onUndo });
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
      toastTimerRef.current = setTimeout(
        () => setToast(null),
        options?.durationMs ?? 3200
      );
    },
    []
  );

  // Tema senkronizasyonu
  useEffect(() => {
    const darkNow = document.documentElement.classList.contains("dark");
    setIsDark(darkNow);
  }, []);

  function toggleTheme() {
    setIsDark((prev) => {
      const next = !prev;
      document.documentElement.classList.toggle("dark", next);
      try {
        localStorage.setItem("veris-theme", next ? "dark" : "light");
      } catch {
        // ignore
      }
      return next;
    });
  }

  // İlk açılışta veya odak oranı değişince 50'lik paket yükle
  const loadFeed = useCallback(
    async (ratio: number, includeSeen = false) => {
      setFeedLoading(true);
      setFeedError(null);
      try {
        const res = await fetchFeed({
          limit: FEED_BATCH_SIZE,
          focusRatio: ratio,
          includeSeen,
        });
        setCards(res.cards);
        setTotalSynthesized(res.total_synthesized);
        setPipelineRunning(Boolean(res.pipeline_running || res.refill_triggered));
        setActiveIndex(0);
        if (feedContainerRef.current) {
          feedContainerRef.current.scrollTop = 0;
        }
      } catch (e) {
        setFeedError(
          e instanceof Error ? e.message : "Akış sunucusuna bağlanılamadı."
        );
      } finally {
        setFeedLoading(false);
      }
    },
    []
  );

  // Son 12 karta yaklaşılınca veya arka planda yeni kartlar üretilince mevcut akışın sonuna sessizce ekle
  const fetchMoreCards = useCallback(
    async (ratio: number) => {
      if (loadingMoreRef.current) return;
      loadingMoreRef.current = true;
      setLoadingMore(true);
      try {
        const loadedIds = cardsRef.current.map((c) => c.cluster_id);
        const res = await fetchFeed({
          limit: FEED_BATCH_SIZE,
          focusRatio: ratio,
          includeSeen: false,
          excludeIds: loadedIds,
        });
        setTotalSynthesized(res.total_synthesized);
        setPipelineRunning(Boolean(res.pipeline_running || res.refill_triggered));

        if (res.cards.length > 0) {
          setCards((prev) => {
            const existing = new Set(prev.map((c) => c.cluster_id));
            const fresh = res.cards.filter((c) => !existing.has(c.cluster_id));
            return fresh.length > 0 ? [...prev, ...fresh] : prev;
          });
        }
      } catch {
        // sessiz geç, sonraki kaydırmada tekrar dener
      } finally {
        loadingMoreRef.current = false;
        setLoadingMore(false);
      }
    },
    []
  );

  // Açılışta cihaz oturumunun odak seçimini kontrol et; hazırsa akışı paralel başlat
  useEffect(() => {
    let cancelled = false;

    fetchProfile()
      .then((prof) => {
        if (cancelled) return;
        setFocusRatio(prof.focus_ratio);
        if (!prof.onboarded) {
          setNeedsOnboarding(true);
          setFeedLoading(false);
          return;
        }
        setNeedsOnboarding(false);
        loadFeed(prof.focus_ratio, false);
        fetchSavedCards("")
          .then((saved) => {
            if (!cancelled) setSavedCount(saved.total);
          })
          .catch(() => {});
      })
      .catch(() => {
        if (cancelled) return;
        setNeedsOnboarding(false);
        loadFeed(0.8, false);
      });

    return () => {
      cancelled = true;
    };
  }, [loadFeed]);

  async function handleCompleteOnboarding(focusProfileText: string) {
    const updated = await updateProfile({ focus_profile: focusProfileText });
    setFocusRatio(updated.focus_ratio);
    setNeedsOnboarding(false);
    loadFeed(updated.focus_ratio, false);
  }

  // Odak ↔ Keşif sürgüsü değişince akışı yumuşak debounce ile yeniden sırala
  const ratioDebounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  function handleFocusRatioChange(nextRatio: number) {
    setFocusRatio(nextRatio);
    if (ratioDebounceRef.current) clearTimeout(ratioDebounceRef.current);
    ratioDebounceRef.current = setTimeout(() => {
      loadFeed(nextRatio, false);
    }, 350);
  }

  // Aktif kart değiştikçe dwell kaydı (long_read / swipe_skip) + otomatik yenileme
  useEffect(() => {
    if (activeTab !== "feed" || cards.length === 0) return;
    const activeCard = cards[activeIndex];
    if (!activeCard) return;

    const prevEntry = currentCardEntryRef.current;
    if (prevEntry && prevEntry.clusterId !== activeCard.cluster_id) {
      const dwellMs = Date.now() - prevEntry.enteredAt;
      if (!interactedCardsRef.current.has(prevEntry.clusterId) && dwellMs > 800) {
        const action =
          dwellMs >= LONG_READ_THRESHOLD_MS ? "long_read" : "swipe_skip";
        sendInteraction({
          cluster_id: prevEntry.clusterId,
          action,
          dwell_ms: dwellMs,
        }).catch(() => {});
      }
    }

    currentCardEntryRef.current = {
      clusterId: activeCard.cluster_id,
      enteredAt: Date.now(),
    };

    // Bitmeye yaklaşınca (son 12 kart) otomatik yeni 50'lik paket çek / üretimi tetikle
    const remaining = cards.length - 1 - activeIndex;
    if (remaining <= PREFETCH_REMAINING_THRESHOLD) {
      fetchMoreCards(focusRatio);
    }
  }, [activeIndex, activeTab, cards, focusRatio, fetchMoreCards]);

  // Arka planda yeni kartlar üretiliyorsa (veya henüz 50 karta ulaşmadıysa) F5 atmadan
  // her kart DB'ye düştüğü anda sessizce akışın sonuna ekle
  useEffect(() => {
    if (activeTab !== "feed" || needsOnboarding !== false) return;
    const fastMode = pipelineRunning || cards.length === 0;
    const shouldPoll = fastMode || cards.length < FEED_BATCH_SIZE;
    if (!shouldPoll) return;

    const intervalMs = fastMode ? 3000 : 12000;
    const timer = setInterval(() => {
      fetchMoreCards(focusRatio);
    }, intervalMs);
    return () => clearInterval(timer);
  }, [activeTab, needsOnboarding, pipelineRunning, cards.length, focusRatio, fetchMoreCards]);

  // Akış sekmesine geri dönüldüğünde arka planda eklenen yeni kartları hemen çek (scroll bozmadan)
  useEffect(() => {
    if (activeTab === "feed" && needsOnboarding === false && !feedLoading) {
      fetchMoreCards(focusRatio);
    }
  }, [activeTab, needsOnboarding, feedLoading, focusRatio, fetchMoreCards]);

  // IntersectionObserver ile ekrandaki tam kartı algıla
  useEffect(() => {
    const container = feedContainerRef.current;
    if (!container || activeTab !== "feed" || cards.length === 0) return;

    const slides = Array.from(
      container.querySelectorAll<HTMLElement>("[data-slide-index]")
    );
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting && entry.intersectionRatio >= 0.6) {
            const idx = Number(
              (entry.target as HTMLElement).dataset.slideIndex
            );
            if (!Number.isNaN(idx)) {
              setActiveIndex(idx);
            }
          }
        }
      },
      { root: container, threshold: [0.6] }
    );

    slides.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, [cards, activeTab]);

  // Masaüstü klavye kısayolları (ArrowUp / ArrowDown / j / k)
  useEffect(() => {
    if (activeTab !== "feed") return;
    function onKeyDown(e: KeyboardEvent) {
      if (deepDiveCard || sourcesCard || reportCard) return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT")
      ) {
        return;
      }
      const container = feedContainerRef.current;
      if (!container) return;
      const slideEl = container.querySelector<HTMLElement>("[data-slide-index]");
      const step = slideEl ? slideEl.offsetHeight + 12 : container.clientHeight;
      if (e.key === "ArrowDown" || e.key === "j") {
        e.preventDefault();
        setHasScrolled(true);
        container.scrollBy({ top: step, behavior: "smooth" });
      } else if (e.key === "ArrowUp" || e.key === "k") {
        e.preventDefault();
        setHasScrolled(true);
        container.scrollBy({ top: -step, behavior: "smooth" });
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeTab, deepDiveCard, sourcesCard, reportCard]);

  // Etkileşim işleyicileri
  async function handleToggleLike(card: FeedCard) {
    const nextLiked = !card.is_liked;
    interactedCardsRef.current.add(card.cluster_id);
    setCards((prev) =>
      prev.map((c) =>
        c.cluster_id === card.cluster_id ? { ...c, is_liked: nextLiked } : c
      )
    );
    try {
      await sendInteraction({
        cluster_id: card.cluster_id,
        action: nextLiked ? "like" : "unlike",
      });
    } catch {
      showToast("Beğeni kaydedilemedi.");
    }
  }

  async function handleToggleSave(card: FeedCard) {
    const nextSaved = !card.is_saved;
    interactedCardsRef.current.add(card.cluster_id);
    setCards((prev) =>
      prev.map((c) =>
        c.cluster_id === card.cluster_id ? { ...c, is_saved: nextSaved } : c
      )
    );
    setSavedCount((c) => Math.max(0, c + (nextSaved ? 1 : -1)));
    try {
      await sendInteraction({
        cluster_id: card.cluster_id,
        action: nextSaved ? "save" : "unsave",
      });
      setSavedRefreshTick((t) => t + 1);
      showToast(
        nextSaved ? "Kaydedilenlere eklendi." : "Kaydedilenlerden çıkarıldı."
      );
    } catch {
      showToast("Kaydetme işlemi başarısız.");
    }
  }

  async function handleOpenSourceUrl(clusterId: number, url: string) {
    interactedCardsRef.current.add(clusterId);
    window.open(url, "_blank", "noopener,noreferrer");
    sendInteraction({ cluster_id: clusterId, action: "open_source" }).catch(
      () => {}
    );
  }

  function handleOpenSources(card: FeedCard) {
    if (card.sources.length === 1) {
      handleOpenSourceUrl(card.cluster_id, card.sources[0].url);
    } else {
      setSourcesCard(card);
    }
  }

  async function handleOpenDeepDive(card: FeedCard, force = false) {
    setDeepDiveCard(card);
    setDeepDiveError(null);
    if (card.deep_dive_text && !force) {
      return;
    }
    setDeepDiveLoading(true);
    try {
      const res = await fetchDeepDive(card.cluster_id, force);
      setCards((prev) =>
        prev.map((c) =>
          c.cluster_id === card.cluster_id
            ? { ...c, deep_dive_text: res.deep_dive_text }
            : c
        )
      );
      setDeepDiveCard((prev) =>
        prev && prev.cluster_id === card.cluster_id
          ? { ...prev, deep_dive_text: res.deep_dive_text }
          : prev
      );
    } catch (e) {
      setDeepDiveError(
        e instanceof Error ? e.message : "Derinleştirme üretilemedi."
      );
    } finally {
      setDeepDiveLoading(false);
    }
  }

  async function handleShare(card: FeedCard) {
    const primaryUrl = card.sources[0]?.url || window.location.href;
    const shareText = `${card.headline}\n${primaryUrl}`;
    try {
      if (typeof navigator !== "undefined" && navigator.share) {
        await navigator.share({
          title: card.headline,
          text: card.headline,
          url: primaryUrl,
        });
        return;
      }
      if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(shareText);
        showToast("Bağlantı kopyalandı.");
        return;
      }
    } catch {
      // kullanıcı paylaşım penceresini kapattıysa sessiz geç
      return;
    }
    showToast("Paylaşım desteklenmiyor.");
  }

  function handleShowLess(card: FeedCard) {
    const prevIdx = cardsRef.current.findIndex(
      (c) => c.cluster_id === card.cluster_id
    );
    interactedCardsRef.current.add(card.cluster_id);
    setCards((prev) => prev.filter((c) => c.cluster_id !== card.cluster_id));

    const existingTimer = pendingShowLessTimersRef.current.get(card.cluster_id);
    if (existingTimer) clearTimeout(existingTimer);

    const timer = setTimeout(() => {
      pendingShowLessTimersRef.current.delete(card.cluster_id);
      sendInteraction({
        cluster_id: card.cluster_id,
        action: "show_less",
      }).catch(() => {});
    }, 4200);
    pendingShowLessTimersRef.current.set(card.cluster_id, timer);

    showToast("Benzer konular daha az gösterilecek.", {
      durationMs: 4200,
      onUndo: () => {
        const t = pendingShowLessTimersRef.current.get(card.cluster_id);
        if (t) clearTimeout(t);
        pendingShowLessTimersRef.current.delete(card.cluster_id);
        interactedCardsRef.current.delete(card.cluster_id);
        setCards((prev) => {
          if (prev.some((c) => c.cluster_id === card.cluster_id)) return prev;
          const next = [...prev];
          const insertAt = prevIdx >= 0 && prevIdx <= next.length ? prevIdx : 0;
          next.splice(insertAt, 0, card);
          return next;
        });
        setToast(null);
      },
    });
  }

  async function handleSubmitReport(
    clusterId: number,
    claimId: number | null,
    reason: string
  ) {
    await reportCardIssue(clusterId, { claim_id: claimId, reason });
    showToast("Bildiriminiz kaydedildi. Teşekkürler.");
  }

  async function handleQuickRunFromEmpty() {
    try {
      const status = await triggerPipelineRun();
      showToast(status.message || "Yeni haberler taranıyor...");
      setActiveTab("profile");
    } catch (e) {
      showToast(
        e instanceof Error ? e.message : "Boru hattı başlatılamadı."
      );
    }
  }

  if (needsOnboarding === true) {
    return (
      <OnboardingView
        isDark={isDark}
        onComplete={handleCompleteOnboarding}
      />
    );
  }

  return (
    <div className="min-h-[100dvh]" style={{ backgroundColor: "var(--ground)" }}>
      <TopBar
        activeTab={activeTab}
        focusRatio={focusRatio}
        onFocusRatioChange={handleFocusRatioChange}
        isDark={isDark}
        onToggleTheme={toggleTheme}
      />

      {/* SEKME 1: DİKEY KAYDIRMALI AKIŞ (100dvh snap-mandatory) */}
      {activeTab === "feed" && (
        <main className="w-full">
          {feedLoading ? (
            <div className="mx-auto flex h-[100dvh] max-w-[580px] flex-col justify-center px-4">
              <div
                className="flex flex-col items-center gap-3 rounded-lg border p-8 text-center"
                style={{
                  backgroundColor: "var(--surface)",
                  borderColor: "var(--border)",
                }}
              >
                <RefreshCw
                  className="h-5 w-5 animate-spin"
                  style={{ color: "var(--muted)" }}
                />
                <p className="text-[14px] font-medium">
                  Akış yükleniyor...
                </p>
              </div>
            </div>
          ) : feedError ? (
            <div className="mx-auto flex h-[100dvh] max-w-[580px] flex-col justify-center px-4">
              <div
                className="rounded-lg border p-6 text-center"
                style={{
                  backgroundColor: "var(--surface)",
                  borderColor: "var(--border)",
                }}
              >
                <h1 className="text-[16px] font-semibold">
                  Sunucuya bağlanılamadı
                </h1>
                <p
                  className="mt-1.5 text-[13px]"
                  style={{ color: "var(--muted)" }}
                >
                  {feedError}
                </p>
                <button
                  type="button"
                  onClick={() => loadFeed(focusRatio, false)}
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
          ) : cards.length === 0 ? (
            <div className="mx-auto flex h-[100dvh] max-w-[580px] flex-col justify-center px-4">
              <div
                className="rounded-lg border p-6 text-center"
                style={{
                  backgroundColor: "var(--surface)",
                  borderColor: "var(--border)",
                }}
              >
                <h1 className="text-[17px] font-semibold">
                  {pipelineRunning
                    ? "Yeni kartlar hazırlanıyor..."
                    : totalSynthesized > 0
                      ? "Yeni kartlar bekleniyor"
                      : "İlk kartlar hazırlanıyor"}
                </h1>
                <p
                  className="mt-1.5 text-[13.5px] leading-relaxed"
                  style={{ color: "var(--muted)" }}
                >
                  {pipelineRunning
                    ? "Yeni haberler arka planda taranıyor; hazır olan kartlar otomatik görünecek."
                    : totalSynthesized > 0
                      ? "Yeni haberleri hemen tarayabilir veya önceki kartlara göz atabilirsin."
                      : "Kaynaklardan güncel haberleri toplayıp ilk kartları oluştur."}
                </p>
                <div className="mt-5 flex flex-wrap items-center justify-center gap-2.5">
                  <button
                    type="button"
                    disabled={pipelineRunning}
                    onClick={handleQuickRunFromEmpty}
                    className="inline-flex items-center gap-1.5 rounded-md px-4 py-2 text-[13px] font-medium disabled:opacity-60"
                    style={{
                      backgroundColor: "var(--ink-btn)",
                      color: "var(--ink-btn-text)",
                    }}
                  >
                    <RefreshCw
                      className={`h-3.5 w-3.5 ${pipelineRunning ? "animate-spin" : ""}`}
                    />
                    {pipelineRunning ? "Hazırlanıyor..." : "Şimdi Güncelle"}
                  </button>
                  {totalSynthesized > 0 && (
                    <button
                      type="button"
                      onClick={() => loadFeed(focusRatio, true)}
                      className="inline-flex items-center gap-1.5 rounded-md border px-4 py-2 text-[13px] font-medium"
                      style={{
                        borderColor: "var(--border)",
                        backgroundColor: "var(--ground)",
                      }}
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      Önceki Kartları Göster
                    </button>
                  )}
                </div>
              </div>
            </div>
          ) : (
            <div
              ref={feedContainerRef}
              onScroll={() => {
                if (!hasScrolled) setHasScrolled(true);
              }}
              className="veris-snap-feed"
            >
              <div className="mx-auto flex w-full max-w-[580px] flex-col gap-3 px-3 pt-[60px] pb-[70px] sm:px-4">
                {cards.map((card, idx) => (
                  <div
                    key={card.cluster_id}
                    data-slide-index={idx}
                    className="veris-snap-slide"
                  >
                    <FeedCardView
                      card={card}
                      isLeadCard={idx === 0}
                      showSwipeHint={idx === 0 && !hasScrolled && cards.length > 1}
                      onOpenDeepDive={(c) => handleOpenDeepDive(c, false)}
                      onOpenSources={handleOpenSources}
                      onOpenReport={(c) => setReportCard(c)}
                      onToggleLike={handleToggleLike}
                      onToggleSave={handleToggleSave}
                      onShare={handleShare}
                      onShowLess={handleShowLess}
                    />
                  </div>
                ))}
                {(pipelineRunning || loadingMore) && (
                  <div className="veris-snap-slide flex items-center justify-center">
                    <div
                      className="flex items-center gap-2.5 rounded-xl border px-5 py-4 text-[13.5px]"
                      style={{
                        backgroundColor: "var(--surface)",
                        borderColor: "var(--border)",
                        color: "var(--muted)",
                      }}
                    >
                      <RefreshCw className="h-4 w-4 animate-spin" />
                      <span>Yeni haberler hazırlanıyor...</span>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </main>
      )}

      {/* SEKME 2: KAYDEDİLENLER */}
      {activeTab === "saved" && (
        <SavedTab
          refreshTrigger={savedRefreshTick}
          onOpenDeepDive={(c) => handleOpenDeepDive(c, false)}
          onOpenSources={handleOpenSources}
          onUnsave={handleToggleSave}
          onSavedCountChange={setSavedCount}
        />
      )}

      {/* SEKME 3: ODAK & KAYNAKLAR */}
      {activeTab === "profile" && (
        <ProfileTab
          onProfileSaved={(newRatio) => {
            setFocusRatio(newRatio);
            loadFeed(newRatio, false);
          }}
          onPipelineStarted={() => {
            setPipelineRunning(true);
          }}
          onPipelineProgress={() => {
            fetchMoreCards(focusRatio);
          }}
          onPipelineCompleted={() => {
            setPipelineRunning(false);
            fetchMoreCards(focusRatio);
          }}
          onToast={showToast}
        />
      )}

      <BottomNav
        activeTab={activeTab}
        onChangeTab={setActiveTab}
        savedCount={savedCount}
      />

      {/* ÇEKMECELER */}
      <DeepDiveDrawer
        card={deepDiveCard}
        loading={deepDiveLoading}
        error={deepDiveError}
        onClose={() => setDeepDiveCard(null)}
        onRegenerate={(cid) => {
          const target =
            cards.find((c) => c.cluster_id === cid) || deepDiveCard;
          if (target) handleOpenDeepDive(target, true);
        }}
        onOpenSourceUrl={handleOpenSourceUrl}
      />

      <SourcesDrawer
        card={sourcesCard}
        onClose={() => setSourcesCard(null)}
        onOpenSourceUrl={handleOpenSourceUrl}
      />

      <ReportDrawer
        card={reportCard}
        onClose={() => setReportCard(null)}
        onSubmit={handleSubmitReport}
      />

      {/* Sakin Alt Bildirim Şeridi (isteğe bağlı Geri Al) */}
      {toast && (
        <div
          role="status"
          aria-live="polite"
          className="fixed bottom-[70px] left-1/2 z-40 flex max-w-[92vw] -translate-x-1/2 items-center gap-3 rounded-md border px-3.5 py-2 text-[12.5px] font-medium shadow-md"
          style={{
            backgroundColor: "var(--ink-btn)",
            color: "var(--ink-btn-text)",
            borderColor: "var(--border)",
          }}
        >
          <span>{toast.message}</span>
          {toast.onUndo && (
            <button
              type="button"
              onClick={toast.onUndo}
              className="shrink-0 underline underline-offset-2 opacity-90 hover:opacity-100"
            >
              Geri Al
            </button>
          )}
        </div>
      )}
    </div>
  );
}
