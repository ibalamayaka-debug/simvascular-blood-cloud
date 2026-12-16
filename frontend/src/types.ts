export type VesselGeometry = 'stenosis' | 'aneurysm' | 'curved';
export type RheologyId = 'carreau_yasuda' | 'newtonian';
export type FieldId = 'WSS_pa' | 'U_mag' | 'p_mmhg' | 'mu_mpas';
export type PaletteId = 'arterial' | 'rainbow';

export interface BloodSimParams {
  geometry: VesselGeometry;
  diameter_mm: number;
  severity_pct: number;
  flow_ml_min: number;
  rheology: RheologyId;
  distal_bp_mmhg: number;
}

export interface BloodSimMetrics {
  case_key: string;
  solver: string;
  params: BloodSimParams;
  kpis: {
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
  };
  charts: {
    axial_hemodynamics: {
      s_over_d: number[];
      p_mmhg: number[];
      wss_pa: number[];
    };
    radial_profile: {
      r_over_r: number[];
      u_norm_sv: number[];
      u_poiseuille: number[];
      mu_mpas: number[];
    };
  };
  timing_sec: {
    mesh_gen: number;
    simvascular_fem: number;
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
  urls: {
    wall: string;
    slice_long: string;
    slice_cross: string;
    streamlines: string;
    metrics: string;
  };
}
