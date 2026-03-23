// AgriSarthi AI — TypeScript Type Definitions
// Mirrors the Python Pydantic schemas exactly

export type Language = "hindi" | "marathi" | "english";
export type Severity = "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
export type PipelineStatus = "success" | "low_confidence" | "no_kb_match" | "error";
export type PipelineStage = "image_analysis" | "rag_retrieval" | "llm_advisory";

// ─── Request ──────────────────────────────────────────────────
export interface DiagnoseRequest {
  request_id: string;
  images: string[]; // base64 encoded
  crop?: string | null;
  growth_stage?: string | null;
  language?: Language | null;
  location?: string | null;
  query: string;
}

// ─── Advisory Response ────────────────────────────────────────
export interface ProductRecommendation {
  product_name: string;
  active_ingredient: string;
  dose_per_acre: string;
  water_volume: string;
  timing: string;
  safety_waiting_period: string;
  application_method: string;
}

export interface SprayCalendarEntry {
  day: number;
  product: string;
  dose: string;
  purpose: string;
}

export interface TreatmentPlan {
  immediate_action: string;
  products: ProductRecommendation[];
  spray_calendar: SprayCalendarEntry[];
  spray_reminder: string;
}

export interface YieldImpact {
  if_untreated: string;
  if_treated: string;
}

export interface AdvisoryResponse {
  request_id: string;
  language_detected: string;
  crop: string;
  growth_stage: string;
  disease_name: string;
  severity: Severity;
  severity_reason: string;
  identification_confidence: number;
  treatment: TreatmentPlan;
  yield_impact: YieldImpact;
  prevention?: string;
  safety_warnings: string[];
  missing_context: string[];
  advisory_text: string;
  kvk_referral?: string;
}

// ─── Full API Response ────────────────────────────────────────
export interface DiagnoseResponse {
  request_id: string;
  status: PipelineStatus;
  pipeline_stage_reached: PipelineStage;
  advisory?: AdvisoryResponse;
  action_required?: string;
  debug?: {
    image_analysis?: Record<string, unknown>;
    rag_result?: Record<string, unknown>;
    retrieval_strategy_used?: string;
    retrieval_confidence?: number;
    latency_ms?: Record<string, number>;
  };
}

// ─── UI State ─────────────────────────────────────────────────
export interface DiagnosisFormState {
  images: File[];
  crop: string;
  growth_stage: string;
  language: Language;
  location: string;
  query: string;
}

export interface AppState {
  isLoading: boolean;
  result: DiagnoseResponse | null;
  error: string | null;
  formState: DiagnosisFormState;
}
