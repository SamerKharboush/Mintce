export type ServiceStatus = {
  ok: boolean;
  detail: string;
};

export type ModelAvailability = {
  model: string;
  model_version: string;
  available: boolean;
  reason: string;
};

export type Health = {
  status: string;
  scope: string;
  persistence: string;
  workers: string;
  inference: string;
  libraries: number;
  jobs: number;
  screenings: number;
  benchmarks: number;
};

export type Library = {
  id: string;
  name: string;
  compound_count: number;
};

export type ScreeningJob = {
  screening_id: string;
  job_id: string;
  state: string;
};

export type JobRecord = ScreeningJob & {
  checkpoint: { stages: Record<string, unknown> };
  warnings: Array<{ stage: string; reason: string; tier?: string; model?: string }>;
  created_at: string;
  updated_at: string;
  started_at: string | null;
  finished_at: string | null;
};

export type Uncertainty = {
  method: string;
  interval: [number, number];
  coverage: number;
};

export type Abstention = {
  verdict: "predict" | "caution" | "abstain" | "invalid";
  reasons: string[];
};

export type Traceability = {
  screening_id: string;
  dataset_version: string;
  curation_version: string;
  split_protocol: string;
  model_version: string;
  model_hash: string;
  protein_structure_version: string;
  docking_protocol_version: string;
  software_environment: string;
  timestamp: string;
};

export type Dossier = {
  compound_id: string;
  target_variant: string;
  assay_type: string;
  prediction: number | null;
  admet: string;
  target: string;
  structure: string;
  overall_verdict: string;
  docking_score: number | null;
  cofolding_score: number | null;
  uncertainty: Uncertainty;
  abstention: Abstention;
  applicability_domain: { status: string; similarity: number } | null;
  training_provenance: string;
  experimental_evidence: boolean;
  safe: boolean;
  promising: boolean;
  traceability: Traceability;
  admet_axis_reason?: string;
  structure_axis_reason?: string;
  screening_id?: string;
};

export type RejectedCompound = {
  compound_id: string;
  original_smiles: string;
  reason: string;
  position: number;
  verdict: "invalid";
};

export type ScreeningResults = {
  screening_id: string;
  results: Dossier[];
  rejected: RejectedCompound[];
};

export type ReviewQueue = {
  screening_id: string;
  candidates: Dossier[];
};

export type InitialState = {
  library: Library | null;
  job: JobRecord | null;
  results: ScreeningResults | null;
  reviewQueue: ReviewQueue | null;
  dossier: Dossier | null;
};
