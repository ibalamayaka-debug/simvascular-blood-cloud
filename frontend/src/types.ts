export type VesselGeometry = 'stenosis' | 'aneurysm' | 'curved' | 'tandem' | 'coarctation' | 's_bend' | 'eccentric_sac' | 'fusiform_dissection' | 'coronary_bridge' | 'post_stenotic_sac' | 'wavy_tortuous' | 'carotid_sinus_bulb' | 'triple_tandem_serial' | 'subclavian_steal_arch' | 'bilobed_hourglass_aneurysm' | 'carotid_web_shelf' | 'fmd_string_of_beads' | 'popliteal_entrapment_bend' | 'graft_anastomosis_hood' | 'renal_ostial_plaque' | 'av_fistula_swing_segment';
export type RheologyId = 'carreau_yasuda' | 'newtonian';
export type FieldId = 'WSS_pa' | 'U_mag' | 'p_mmhg' | 'mu_mpas';
export type PaletteId = 'arterial' | 'rainbow';
export type SolverViewMode = 'split' | 'simvascular' | 'crimson';

export interface BloodSimParams {
  geometry: VesselGeometry;
  diameter_mm: number;
  severity_pct: number;
  flow_ml_min: number;
  rheology: RheologyId;
  distal_bp_mmhg: number;
}

export interface SolverKpis {
  reynolds: number;
  inlet_velocity_ms: number;
  peak_velocity_ms: number;
  proximal_bp_mmhg: number;
  distal_bp_mmhg: number;
  pressure_drop_mmhg: number;
  pressure_drop_pa: number;
  ffr_index: number;
  mean_wss_pa: number;
  max_wss_pa: number;
  min_wss_pa: number;
  mean_viscosity_mpas: number;
  n_elements: number;
  n_nodes: number;
  vessel_length_mm: number;
  diameter_m: number;
  length_m: number;
}

export interface SolverUrls {
  wall: string;
  slice_long: string;
  slice_cross: string;
  streamlines: string;
}

export interface BloodSimMetrics {
  case_key: string;
  solver: string;
  params: BloodSimParams;
  kpis: SolverKpis;
  crimson_kpis?: SolverKpis;
  comparison?: {
    dp_diff_mmhg: number;
    dp_rel_pct: number;
    wss_max_diff_pa: number;
    wss_max_rel_pct: number;
    mean_wss_rel_pct: number;
    u_peak_diff_ms: number;
    u_peak_rel_pct: number;
    ffr_diff: number;
    sv_formulation: string;
    crimson_formulation: string;
  };
  charts: {
    axial_hemodynamics: {
      s_over_d: number[];
      p_mmhg: number[];
      p_mmhg_crimson?: number[];
      wss_pa: number[];
      wss_pa_crimson?: number[];
    };
    radial_profile: {
      r_over_r: number[];
      u_norm_sv: number[];
      u_norm_crimson?: number[];
      u_poiseuille: number[];
      mu_mpas: number[];
    };
  };
  timing_sec: {
    mesh_gen: number;
    simvascular_fem: number;
    crimson_fem?: number;
    total: number;
  };
  computed_at: string;
}

export interface BloodSimResponse {
  status: string;
  cached: boolean;
  backend: string;
  case_key: string;
  metrics: BloodSimMetrics;
  urls: SolverUrls & {
    crimson_wall?: string;
    crimson_slice_long?: string;
    crimson_slice_cross?: string;
    crimson_streamlines?: string;
    metrics: string;
  };
}
