import { getOrCreateDeviceId } from "./device";
import type {
  FeedResponse,
  InteractionAction,
  PipelineStatus,
  ProfileData,
  SavedResponse,
} from "./types";

function getApiBase(): string {
  const configured = process.env.NEXT_PUBLIC_API_URL?.trim().replace(/\/$/, "");
  if (!configured) return "";
  if (
    typeof window !== "undefined" &&
    window.location.hostname !== "localhost" &&
    window.location.hostname !== "127.0.0.1" &&
    /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/i.test(configured)
  ) {
    return "";
  }
  return configured;
}

async function apiFetch<T>(
  path: string,
  init?: RequestInit & { timeoutMs?: number }
): Promise<T> {
  const { timeoutMs = 15000, signal: externalSignal, ...restInit } = init || {};
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      clearTimeout(timer);
      controller.abort();
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  let res: Response;
  try {
    const deviceId = getOrCreateDeviceId();
    res = await fetch(`${getApiBase()}${path}`, {
      ...restInit,
      signal: controller.signal,
      headers: {
        "Content-Type": "application/json",
        ...(deviceId ? { "X-Device-Id": deviceId } : {}),
        ...(restInit.headers || {}),
      },
      cache: "no-store",
    });
  } catch (err) {
    if (err instanceof Error && err.name === "AbortError") {
      if (externalSignal?.aborted) throw err;
      throw new Error("Sunucu yanıt vermedi. Lütfen tekrar dene.");
    }
    throw new Error("Sunucuya bağlanılamadı.");
  } finally {
    clearTimeout(timer);
    externalSignal?.removeEventListener("abort", onExternalAbort);
  }

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) detail = String(errBody.detail);
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function fetchFeed(params: {
  limit?: number;
  focusRatio?: number;
  includeSeen?: boolean;
  excludeIds?: number[];
}): Promise<FeedResponse> {
  const qs = new URLSearchParams();
  if (params.limit) qs.set("limit", String(params.limit));
  if (params.focusRatio !== undefined)
    qs.set("focus_ratio", params.focusRatio.toFixed(2));
  if (params.includeSeen) qs.set("include_seen", "true");
  if (params.excludeIds && params.excludeIds.length > 0) {
    qs.set("exclude_ids", params.excludeIds.join(","));
  }
  return apiFetch<FeedResponse>(`/api/feed?${qs.toString()}`);
}

export async function fetchDeepDive(
  clusterId: number,
  force = false
): Promise<{ cluster_id: number; deep_dive_text: string; cached: boolean }> {
  return apiFetch(`/api/cards/${clusterId}/deep-dive`, {
    method: "POST",
    body: JSON.stringify({ force }),
    timeoutMs: 90000,
  });
}

export async function sendInteraction(params: {
  cluster_id: number;
  action: InteractionAction;
  dwell_ms?: number;
}): Promise<{
  id: number;
  cluster_id: number;
  action: string;
  weight_applied: number;
  profile_updated: boolean;
}> {
  return apiFetch("/api/interactions", {
    method: "POST",
    body: JSON.stringify(params),
  });
}

export async function fetchSavedCards(query = ""): Promise<SavedResponse> {
  const qs = new URLSearchParams();
  if (query.trim()) qs.set("q", query.trim());
  return apiFetch<SavedResponse>(`/api/saved?${qs.toString()}`);
}

export async function reportCardIssue(
  clusterId: number,
  payload: { claim_id?: number | null; reason: string }
): Promise<{ id: number; cluster_id: number; reason: string }> {
  return apiFetch(`/api/cards/${clusterId}/report`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function fetchProfile(): Promise<ProfileData> {
  return apiFetch<ProfileData>("/api/profile");
}

export async function updateProfile(payload: {
  focus_profile?: string;
  focus_ratio?: number;
}): Promise<ProfileData> {
  return apiFetch<ProfileData>("/api/profile", {
    method: "PUT",
    body: JSON.stringify(payload),
  });
}

export async function triggerPipelineRun(
  maxSynthesize?: number
): Promise<PipelineStatus> {
  return apiFetch<PipelineStatus>("/api/pipeline/run", {
    method: "POST",
    body: JSON.stringify(
      maxSynthesize ? { max_synthesize: maxSynthesize } : {}
    ),
  });
}

export async function fetchPipelineStatus(): Promise<PipelineStatus> {
  return apiFetch<PipelineStatus>("/api/pipeline/status");
}
