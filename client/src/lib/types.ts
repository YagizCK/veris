export type InteractionAction =
  | "save"
  | "like"
  | "open_source"
  | "long_read"
  | "swipe_skip"
  | "show_less"
  | "unsave"
  | "unlike";

export interface ClaimItem {
  id: number;
  claim_text: string;
  source_name: string;
  source_url: string;
}

export interface SourceItem {
  id: number;
  source_name: string;
  title: string;
  url: string;
  published_at: string;
}

export interface FeedCard {
  cluster_id: number;
  headline: string;
  latest_at: string;
  source_count: number;
  claims: ClaimItem[];
  sources: SourceItem[];
  deep_dive_text: string | null;
  is_liked: boolean;
  is_saved: boolean;
}

export interface FeedResponse {
  cards: FeedCard[];
  focus_ratio: number;
  total_unseen: number;
  total_synthesized: number;
  refill_triggered?: boolean;
  pipeline_running?: boolean;
}

export interface SavedResponse {
  query: string;
  total: number;
  cards: FeedCard[];
}

export interface ProfileData {
  user_id: number;
  onboarded: boolean;
  focus_profile: string;
  focus_ratio: number;
  stats: {
    synthesized_cards: number;
    interactions: number;
  };
}

export interface PipelineStatus {
  status: string;
  job_id?: string | null;
  mode?: string | null;
  message?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
  error?: string | null;
}
