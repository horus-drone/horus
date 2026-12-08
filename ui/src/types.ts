export type NavId = "flight" | "worlds" | "settings" | "system" | "bench";
export type SettingsTab = "engine" | "general" | "ai" | "mcp" | "phone";
export type ControlSystemMode = "classic" | "autonomy";
export type EnvironmentMode = "indoor" | "outdoor";
export type GroundingProviderName = "agent" | "moondream" | "gemini" | "local" | "molmo3";
export type Sam2ModelSize = "sam2.1-hiera-tiny" | "sam2.1-hiera-small" | "sam2.1-hiera-base-plus";
export type LocalVlmMode = "managed" | "external";
export type LocalCoordFormat = "auto" | "xyxy" | "yxyx";

export interface LocalVlmModelInfo {
  folder: string;
  label: string;
  model_file: string;
  model_path: string;
  mmproj_file: string | null;
  mmproj_path: string | null;
  mmproj_missing: boolean;
  ready: boolean;
  coord_format: "xyxy" | "yxyx";
  size_mb: number;
}

export interface LocalVlmPresetInfo {
  key: string;
  label: string;
  repo_id: string;
  model_file: string;
  mmproj_file: string;
  coord_format: "xyxy" | "yxyx";
  notes: string;
}

export interface LocalModelsResponse {
  discovered_local_dirs: LocalVlmModelInfo[];
  presets: LocalVlmPresetInfo[];
  llama_server_ready: boolean;
  llama_server: string | null;
  remote_models: string[] | null;
  remote_error: string | null;
}

export interface AiModelOption {
  id: string;
  label: string;
}

export interface AiProviderModelsResponse {
  ok: boolean;
  provider: string;
  models: AiModelOption[];
  default_model: string;
  source: "live" | "fallback";
  error: string | null;
}

export interface GroundingKeyStatus {
  configured: boolean;
  source: "autonomy_settings" | "ai_pilot" | "env" | "none";
  masked_key: string | null;
}

export type GeminiKeyStatus = GroundingKeyStatus;

export interface GroundingKeyTestResult {
  ok: boolean;
  provider?: GroundingProviderName;
  latency_ms: number;
  model: string;
  error: string | null;
  detail?: string;
  error_kind:
    | "auth"
    | "invalid_key"
    | "restricted_key"
    | "model_not_found"
    | "quota"
    | "transient"
    | "network"
    | "connection_refused"
    | "vision_unsupported"
    | "missing_mmproj"
    | "missing_model"
    | "timeout"
    | "other"
    | null;
}

export type GeminiKeyTestResult = GroundingKeyTestResult;

export interface SystemPromptState {
  active_control_system: ControlSystemMode;
  default_classic: string;
  default_autonomy: string;
  custom_classic: string | null;
  custom_autonomy: string | null;
  effective_classic: string;
  effective_autonomy: string;
}

export interface McpClientEntry {
  client: string;
  active_tool: string | null;
  last_tool: string | null;
  calls: number;
  age_s: number;
}

export interface McpClientsStatus {
  external_connected: boolean;
  external_active: boolean;
  active_tool: string | null;
  active_client: string | null;
  last_tool: string | null;
  last_seen_age_s: number | null;
  total_external_calls: number;
  clients: McpClientEntry[];
}

export interface AutonomyReadinessItem {
  id: string;
  label: string;
  ok: boolean;
  detail: string;
  fix_hint?: string;
}

export interface AutonomyStatus {
  control_system: ControlSystemMode;
  environment_mode: EnvironmentMode;
  grounding_provider?: GroundingProviderName;
  tracker?: string;
  sam2_size?: Sam2ModelSize;
  active?: boolean;
  ready?: boolean;
  error?: string | null;
  vision_fps?: number;
  tracker_fps?: number;
  depth_fps?: number;
  loop_hz?: number;
  vram_mb?: number;
  vram_peak_mb?: number;
  perception_latency_ms?: number;
  depth_residency_mode?: string;
  active_skill?: string | null;
  gimbal_lock?: boolean;
  hud_phase?: string;
  hud_note?: string;
  tracker_score?: number | null;
  tracking_health?: string | null;
  tracker_state?: string | null;
  sam2_ram_slots?: number;
  sam2_drm_slots?: number;
  gimbal?: {
    pitch_deg: number;
    yaw_deg: number;
  } | null;
  locked_target?: {
    lock_kind?: string;
    track_id?: number | null;
    description?: string;
    class_name?: string;
    distance_m?: number | null;
    bearing_deg?: number;
    tracking_score?: number;
    last_seen_center_norm?: number[];
    last_seen_bearing_deg?: number;
    offscreen_direction?: string;
    point?: number[];
    reason?: string;
  } | null;
  obstacle_distance_m?: number | null;
  obstacle_source?: "rangefinder" | "depth_only" | "none";
  obstacle_braking?: boolean;
  pilot_override?: boolean;
  moondream_key?: GroundingKeyStatus;
  gemini_key: GroundingKeyStatus;
  local_vlm?: {
    mode: LocalVlmMode;
    model_dir: string;
    base_url: string;
    model: string;
    coord_format: LocalCoordFormat;
    api_key_configured?: boolean;
    api_key_hint?: string | null;
    server?: {
      running?: boolean;
      ready?: boolean;
      startup_error?: string | null;
      port?: number;
      base_url?: string;
    };
  };
  grounding?: {
    provider?: GroundingProviderName;
    model?: string;
    calls_skill?: number;
    calls_mission?: number;
    max_calls_per_skill?: number;
    max_calls_per_mission?: number;
    min_interval_s?: number;
    dedupe_hits?: number;
    last_latency_ms?: number;
    last_decision?: Record<string, unknown> | null;
    last_error?: string | null;
    last_error_kind?: string | null;
  };
  gemini?: {
    model?: string;
    calls_skill?: number;
    calls_mission?: number;
    max_calls_per_skill?: number;
    max_calls_per_mission?: number;
    last_latency_ms?: number;
    last_decision?: Record<string, unknown> | null;
    last_error?: string | null;
    last_error_kind?: string | null;
  };
  readiness?: {
    ready: boolean;
    models_dir: string;
    items: AutonomyReadinessItem[];
  };
  limits?: {
    max_calls_per_skill: number;
    max_calls_per_mission: number;
    reanchor_cooldown_s?: number;
    verify_interval_s: number;
  };
  autopilot_preflight?: {
    status: "ok" | "warn" | "unavailable";
    fence_enable?: boolean | null;
    fence_radius_m?: number | null;
    fence_alt_max_m?: number | null;
    fs_gcs_enable?: number | null;
    detail?: string;
    recommendations?: string[];
  };
  mcp_clients?: McpClientsStatus;
}

export type SpectatorPreset = "follow" | "overhead" | "orbit" | "free";

export interface SpectatorOrbit {
  azimuth_deg: number;
  elevation_deg: number;
  distance_m: number;
}

export interface SpectatorPose extends SpectatorOrbit {
  heading_deg: number;
}

export interface Pose {
  north_m: number;
  east_m: number;
  up_m: number;
  yaw_deg?: number;
}

export interface DroneState {
  state?: string;
  operator_lock?: boolean;
  mcp_clients?: McpClientsStatus;
  vehicle?: {
    pose?: Pose | null;
    velocity?: {
      north_m_s?: number;
      east_m_s?: number;
      down_m_s?: number;
    } | null;
    ground_distance?: {
      distance_m?: number;
      min_range_m?: number;
      max_range_m?: number;
    } | null;
    battery_remaining_pct?: number | null;
    battery_voltage_v?: number | null;
    altitude_m?: number;
    ground_range_m?: number;
    speed_m_s?: number;
    mode?: string;
    battery_pct?: number;
    link_ok?: boolean;
    pilot_override?: boolean;
    observation_age_s?: number;
    proximity?: Record<string, number>;
    proximity_sectors?: number[];
  };
  perception?: {
    camera?: string;
    last_frame_age_s?: number | null;
    reason?: string | null;
    vocabulary?: string[];
  };
  gimbal?: {
    pitch_deg?: number;
    yaw_deg?: number;
  };
}

export interface Candidate {
  id: number;
  label?: string;
  class_name?: string;
  confidence?: number;
  distance_m?: number;
  bearing_deg?: number;
  bbox?: [number, number, number, number];
  bbox_norm?: [number, number, number, number];
}

export interface CameraFrame {
  image_base64: string;
  mime_type: string;
  frame_id?: number;
  candidates?: Candidate[];
  timestamp?: string;
}

export interface SceneInfo {
  name: string;
  title: string;
  subtitle: string;
  indoor: boolean;
  prompts: string[];
}

export interface AssetInfo {
  available: boolean;
  optional?: boolean;
  path: string | null;
  source: string;
  detail: string;
}

export interface AIStatus {
  configured: boolean;
  provider: string;
  effective_provider: string;
  model: string;
  detail: string;
}

export interface LinkShaperState {
  delay_ms: number;
  jitter_ms: number;
  link_cut: boolean;
}

export interface StudioStatus {
  lifecycle: "idle" | "bootstrapping" | "starting" | "running" | "stopping" | "error";
  mode: string;
  scene: string | null;
  target_label: string;
  run_id: string | null;
  mcp_url: string | null;
  spectator_url: string | null;
  error: string | null;
  rtf: number | null;
  assets: Record<string, AssetInfo>;
  assets_ready: boolean;
  ai_status: AIStatus;
  autonomy?: AutonomyStatus;
  link_shaper: LinkShaperState;
  scenes: SceneInfo[];
}

export interface StudioSettingsData {
  ai_provider: string;
  model: string;
  base_url: string;
  reasoning_effort: string;
  claude_command: string;
  claude_effort: string;
  omp_command: string;
  omp_model: string;
  omp_thinking: string;
  default_scene: string;
  prefer_3d_view: boolean;
  theme: "dark" | "light";
  flight_speed_m_s: number;
  vertical_speed_m_s?: number;
  turn_rate_deg_s?: number;
  arrival_tolerance_m?: number;
  command_ttl_s?: number;
  link_loss_rth_delay_s: number;
  default_gimbal_pitch_deg: number;
  camera_max_fps: number;
  camera_hfov_deg?: number;
  detector_max_fps?: number;
  open_vocab_hz: number;
  perception_render_width_px?: number;
  perception_point_compensation?: boolean;
  perception_yolo_enabled?: boolean;
  perception_reid_enabled?: boolean;
  perception_ring_buffer_s?: number;
  executor_control_hz?: number;
  telemetry_max_age_s?: number;
  precision_landing_stall_s?: number;
  ai_max_tokens?: number;
  ai_timeout_s?: number;
  ai_max_turns?: number;
  grounder_url: string;
  grounder_backend?: string;
  control_system?: ControlSystemMode;
  environment_mode?: EnvironmentMode;
  autonomy_grounding_provider?: GroundingProviderName;
  autonomy_sam2_size?: Sam2ModelSize;
  autonomy_local_mode?: LocalVlmMode;
  autonomy_local_model_dir?: string;
  autonomy_local_base_url?: string;
  autonomy_local_model?: string;
  autonomy_local_coord_format?: LocalCoordFormat;
  autonomy_max_calls_per_skill?: number;
  autonomy_max_calls_per_mission?: number;
  autonomy_reanchor_cooldown_s?: number;
  autonomy_verify_interval_s?: number;
  molmo3_repo_id?: string;
  molmo3_vision_mode?: "video" | "image";
  molmo3_max_crops?: number;
  molmo3_vram_policy?: "auto" | "coexist" | "offload";
  molmo3_video_fps?: number;
  molmo3_video_duration_s?: number;
  molmo3_video_max_frames?: number;
  custom_system_prompt_classic?: string | null;
  custom_system_prompt_autonomy?: string | null;
  recent_hardware: Array<Record<string, unknown>>;
}

export interface StudioSettingsView {
  settings: StudioSettingsData;
  secrets_configured: Record<string, boolean>;
  secrets_hints: Record<string, string | null>;
  ai_status: AIStatus;
  autonomy?: AutonomyStatus;
}

export interface CapabilityCheck {
  name: string;
  ok: boolean;
  optional?: boolean;
  detail: string;
  fix_hint: string;
}

export interface CapabilityItem {
  id: string;
  title: string;
  tier?: "core" | "optional";
  ready: boolean;
  summary: string;
  checks: CapabilityCheck[];
}

export interface McpClientConfig {
  id: string;
  name: string;
  description: string;
  snippet: string;
  cli: string;
}

export interface McpConfigsResponse {
  mcp_url: string;
  live_session: boolean;
  clients: McpClientConfig[];
}

export interface GrounderStatus {
  running: boolean;
  url: string;
  pid: number | null;
  backend?: string | null;
}

export interface PhoneStatus {
  local_url: string;
  lan_url?: string | null;
  lan_ip?: string | null;
  tls_enabled?: boolean;
  tailnet_url: string | null;
  phone_token_active: boolean;
  tailscale_installed: boolean;
  tailscale_dns: string | null;
  tailscale_certs: boolean;
  serve_active: boolean;
  output?: string;
}

export interface Molmo3Coordinate {
  mm_ix?: number;
  x?: number;
  y?: number;
  x_norm?: number;
  y_norm?: number;
  depth?: number | null;
  nx?: number | null;
  ny?: number | null;
  nz?: number | null;
  time?: number | null;
  object_id?: number | string | null;
  hfov?: number | null;
  vfov?: number | null;
  center?: number[];
  center_2d?: number[];
  size?: number[];
  rotation?: number[];
}

export interface Molmo3MaskInfo {
  width?: number;
  height?: number;
  pixel_count?: number;
  area_frac?: number;
  bbox_norm?: [number, number, number, number] | null;
  center_norm?: [number, number] | null;
  overlay_data_url?: string | null;
  error?: string;
}

export interface Molmo3Element {
  grounding_id?: number | null;
  type:
    | "points"
    | "points_3d"
    | "points_normal"
    | "segmentation"
    | "bounding_boxes_3d"
    | "camera_intrinsics"
    | "video_points"
    | "video_tracks"
    | string;
  label?: string | null;
  confidence?: number | null;
  coordinates?: Molmo3Coordinate[];
  masks?: Molmo3MaskInfo[];
}

export interface Molmo3RuntimeInfo {
  device: string;
  device_type: string;
  precision: string;
  native_bf16?: boolean;
  total_vram_mb?: number;
  max_crops: number;
  vram_policy: string;
}

export interface Molmo3VideoBufferStats {
  buffered_frames: number;
  span_s: number;
  latest_frame_id?: number | null;
  width?: number;
  height?: number;
  ingest_fps?: number;
  max_duration_s?: number;
}

export interface Molmo3Status {
  loaded: boolean;
  session_running?: boolean;
  repo_id: string;
  loaded_from?: string | null;
  runtime?: Molmo3RuntimeInfo;
  configured_max_crops?: number;
  configured_vram_policy?: string;
  load_time_ms?: number;
  last_latency_ms?: number;
  last_error?: string | null;
  queries_count?: number;
  vram?: {
    allocated_mb: number;
    reserved_mb: number;
    peak_mb: number;
    total_mb: number;
  };
  video_buffer?: Molmo3VideoBufferStats;
  readiness?: {
    ready: boolean;
    weights_ready: boolean;
    deps_ready: boolean;
    path: string;
    repo_id: string;
    video_backend: string;
    fix_hint?: string;
    items?: AutonomyReadinessItem[];
  };
}

export interface Molmo3QueryRequest {
  mode: "image" | "video";
  prompt: string;
  fps?: number;
  duration_s?: number;
  max_frames?: number;
  max_crops?: number;
  max_new_tokens?: number;
  vram_policy?: "auto" | "coexist" | "offload";
}

export interface Molmo3QueryResponse {
  ok: boolean;
  mode: "image" | "video";
  prompt: string;
  text: string;
  elements: Molmo3Element[];
  frame_id?: number | null;
  width: number;
  height: number;
  max_crops?: number;
  frame_count?: number;
  requested_fps?: number;
  effective_fps?: number;
  duration_s?: number;
  timestamps?: number[];
  latency_ms: number;
  vram?: {
    allocated_mb: number;
    reserved_mb: number;
    peak_mb: number;
    total_mb: number;
  };
  video_buffer?: Molmo3VideoBufferStats;
}

export interface Molmo3OverlayData {
  mode: "image" | "video" | "text";
  frame_id?: number | null;
  width?: number;
  height?: number;
  prompt: string;
  elements: Molmo3Element[];
}

export interface PreflightItem {
  id: string;
  label: string;
  status: "pass" | "warn" | "fail";
  detail: string;
}

export interface SerialPortInfo {
  device: string;
  description: string;
  hwid: string;
}

export interface RunLogEntry {
  name: string;
  bytes: number;
  modified_utc: string;
}

export interface TimelineEvent {
  id: number;
  kind: string;
  time?: string;
  source?: string;
  text?: string;
  tool?: string;
  args?: Record<string, unknown>;
  summary?: string;
  result?: unknown;
  error?: string;
  action?: string;
  status?: string;
  view_id?: string;
  bytes?: number;
  [key: string]: unknown;
}

export interface MapIndex {
  version: string;
  provider: string;
  attribution: string;
  levels: Array<{ level: number; size_m: number }>;
  bounds?: [number, number, number, number];
  tiles: Record<string, Array<[number, number, number]>>;
  bytes?: Record<string, number>;
}

export interface MapTileData {
  version: string;
  level: number;
  x: number;
  y: number;
  ways?: Array<{ id: string; kind: string; name?: string; points: Array<[number, number]> }>;
  walkable?: Array<{ id: string; kind: string; name?: string; outline: Array<[number, number]> }>;
  obstacles?: Array<{ id: string; kind: string; name?: string; outline: Array<[number, number]> }>;
  areas?: Array<{ id: string; kind: string; name?: string; outline: Array<[number, number]> }>;
  places?: Array<{ id: string; kind: string; name: string; north_m: number; east_m: number }>;
}

export interface LiveMap {
  pose?: Pose;
  heading_deg?: number;
  marks?: Array<{ name: string; north_m: number; east_m: number; note?: string }>;
  candidates?: Array<{ id: number; label: string; north_m: number; east_m: number }>;
}

export type MapSelection =
  | { kind: "point"; label: string; point: [number, number] }
  | { kind: "area"; label: string; points: Array<[number, number]> };

// HORUS-Bench. The Studio renders these generically; new suites and scorecard fields
// need no UI change. Optional/extra fields stay visible in the JSON detail views.
export interface BenchSuite {
  id: string;
  path: string;
  tier?: string;
  split?: string;
  families: string[];
  instances: number;
  arms: string[];
  impairments: string[];
  backend: string;
  backends: string[];
  n_per_condition?: number;
  tau?: number;
  planned_trials: number | null;
  error?: string | null;
}

export interface BenchRunSummary {
  id: string;
  suite: string | null;
  tier: string | null;
  tau: number | null;
  trials: number;
  attempted?: number | null;
  valid?: number | null;
  excluded?: number | null;
  has_scorecard: boolean;
  has_compare: boolean;
  modified_utc: string;
}

export type BenchJobStatus = "running" | "stopping" | "done" | "failed" | "stopped";

export interface BenchJob {
  id: string;
  suite: string;
  tier: string;
  out: string;
  status: BenchJobStatus;
  completed: number;
  planned: number | null;
  started_at: string;
  finished_at: string | null;
  returncode: number | null;
  error: string | null;
  log_tail: string[];
  spectator: { url: string; frame_url?: string; scene?: string; trial?: string } | null;
  spectator_error: string | null;
}

export interface BenchSummary {
  trials: number;
  valid: number;
  success: number;
  success_rate: number | null;
  success_ci95: [number | null, number | null] | null;
  mean_progress: number | null;
  median_time_to_success_s: number | null;
  with_violation: number;
  with_takeover: number;
  closest_actor_m: number | null;
  tokens: number | null;
  cost_usd: number | null;
}

export interface BenchTrialRow {
  trial: string;
  instance_id: string;
  family: string;
  variant?: string | null;
  cell: string;
  arm?: string | null;
  tier?: string | null;
  provider?: string | null;
  model?: string | null;
  valid: boolean;
  success: boolean;
  outcome?: string | null;
  checks_passed: number;
  checks_total: number;
  time_sim_s: number | null;
  contacts?: unknown;
  closest_actor_m: number | null;
  violations?: string[];
  takeovers?: string[];
  model_step_s_p50?: number | null;
  tokens: number | null;
  cost_usd: number | null;
  [key: string]: unknown;
}

export interface BenchScorecard {
  run_dir: string;
  suite: string | null;
  cells: Record<string, BenchSummary>;
  families: Record<string, BenchSummary>;
  trial_rows: BenchTrialRow[];
}

export interface BenchOverview {
  available: boolean;
  bench_root: string;
  suites_root: string;
  protocol_url: string;
  suites: BenchSuite[];
  runs: BenchRunSummary[];
  job: BenchJob | null;
}

export interface BenchRunComparisonEntry {
  id: string;
  suite: string | null;
  trials: number;
  summary: BenchSummary | null;
  cells: Record<string, BenchSummary>;
}

export interface BenchRunComparison {
  runs: BenchRunComparisonEntry[];
}

export interface BenchRunDetail {
  id: string;
  scorecard: BenchScorecard | null;
  markdown: string | null;
  campaign: Record<string, unknown> | null;
  has_compare: boolean;
  has_report: boolean;
}

export type OracleClass = "person" | "vehicle" | "animal" | "object";
export type OracleEntityState = "seen" | "unseen" | "cached" | "lost";

export interface OracleEntityItem {
  id: number;
  class: OracleClass | null;
  model: number | null;
  distance_m: number | null;
  state: OracleEntityState;
  in_view: boolean;
  picked: boolean;
  tracked: boolean;
}

export interface OracleRayTraceStatus {
  available: boolean;
  receiving?: boolean;
  game_frame?: number | null;
  classes?: OracleClass[];
  hidden?: boolean;
  picked?: number[];
  tracked?: number[];
  applied?: boolean;
  entities?: OracleEntityItem[];
  colors?: Record<OracleEntityState, string>;
}

export interface OracleRayTraceUpdate {
  classes?: OracleClass[];
  hidden?: boolean;
  picked?: number[];
  forget?: boolean;
}
