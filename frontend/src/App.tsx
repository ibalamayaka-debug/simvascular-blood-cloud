import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertCircle,
  Database,
  Eye,
  Gauge,
  GitCompare,
  HeartPulse,
  PanelLeftClose,
  PanelLeftOpen,
  Play,
  Stethoscope,
  Timer,
  Zap,
} from 'lucide-react';
import { Vessel3DViewer } from './components/Vessel3DViewer';
import { BloodCharts } from './components/BloodCharts';
import { detectInitialLang, TRANSLATIONS, type Lang } from './i18n';
import type {
  BloodSimMetrics,
  BloodSimParams,
  BloodSimResponse,
  FieldId,
  PaletteId,
  RheologyId,
  SolverViewMode,
  VesselGeometry,
} from './types';

const DEFAULT_PARAMS: BloodSimParams = {
  geometry: 'stenosis',
  diameter_mm: 6.5,
  severity_pct: 55,
  flow_ml_min: 400,
  rheology: 'carreau_yasuda',
  distal_bp_mmhg: 85,
};

function hemodynamicsEstimate(p: BloodSimParams) {
  const rho = 1060;
  const mu = 0.0035;
  const D = p.diameter_mm * 1e-3;
  const L = 8.0 * D;
  const A0 = Math.PI * (0.5 * D) ** 2;
  const Q = (p.flow_ml_min * 1e-6) / 60;
  const U0 = Q / Math.max(A0, 1e-12);
  const Re = (rho * U0 * D) / mu;

  const dpVisc = (128 * mu * L * Q) / (Math.PI * Math.pow(D, 4));
  let uPeak = 2.0 * U0;
  let dpSten = 0;

  if (p.geometry !== 'aneurysm' && p.severity_pct > 0) {
    const dMin = D * Math.max(1 - p.severity_pct / 100, 0.22);
    const aMin = Math.PI * (0.5 * dMin) ** 2;
    const uThroat = Q / aMin;
    uPeak = Math.max(1.45 * uThroat, 2.0 * U0);
    dpSten = 0.78 * 0.5 * rho * Math.pow(uThroat - U0, 2) + (64 * mu * (1.2 * D) * Q) / (Math.PI * Math.pow(dMin, 4));
  } else if (p.geometry === 'aneurysm') {
    uPeak = 2.0 * U0;
    dpSten = 0.15 * dpVisc;
  }

  const dpPa = dpVisc + dpSten;
  const dpMmhg = dpPa / 133.322;
  const ffr = p.distal_bp_mmhg / Math.max(p.distal_bp_mmhg + dpMmhg, 1);
  return { Re, uPeak, dpMmhg, ffr };
}

function makeCachedResp(m: BloodSimMetrics): BloodSimResponse {
  return {
    status: 'ok',
    cached: true,
    backend: 'cloudflare-kv-cache',
    case_key: m.case_key,
    metrics: m,
    urls: {
      wall: `/api/results/${m.case_key}/wall.vtp`,
      slice_long: `/api/results/${m.case_key}/slice_long.vtp`,
      slice_cross: `/api/results/${m.case_key}/slice_cross.vtp`,
      streamlines: `/api/results/${m.case_key}/streamlines.vtp`,
      crimson_wall: m.crimson_kpis ? `/api/results/${m.case_key}/crimson_wall.vtp` : undefined,
      crimson_slice_long: m.crimson_kpis ? `/api/results/${m.case_key}/crimson_slice_long.vtp` : undefined,
      crimson_slice_cross: m.crimson_kpis ? `/api/results/${m.case_key}/crimson_slice_cross.vtp` : undefined,
      crimson_streamlines: m.crimson_kpis ? `/api/results/${m.case_key}/crimson_streamlines.vtp` : undefined,
      metrics: `/api/results/${m.case_key}/metrics.json`,
    },
  };
}

export const App: React.FC = () => {
  const [lang, setLang] = useState<Lang>(detectInitialLang);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [params, setParams] = useState<BloodSimParams>(DEFAULT_PARAMS);

  const [viewMode, setViewMode] = useState<SolverViewMode>('split');
  const [field, setField] = useState<FieldId>('WSS_pa');
  const [palette, setPalette] = useState<PaletteId>('arterial');
  const [showWall, setShowWall] = useState(true);
  const [wallOpacity, setWallOpacity] = useState(0.75);
  const [cutaway, setCutaway] = useState(true);
  const [showLong, setShowLong] = useState(true);
  const [showCross, setShowCross] = useState(true);
  const [showStreams, setShowStreams] = useState(true);
  const [showEdges, setShowEdges] = useState(false);
  const [playing, setPlaying] = useState(true);

  const [result, setResult] = useState<BloodSimResponse | null>(null);
  const [cachedList, setCachedList] = useState<BloodSimMetrics[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const t = TRANSLATIONS[lang];
  const est = useMemo(() => hemodynamicsEstimate(params), [params]);

  useEffect(() => {
    document.title = t.pageTitle;
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
    try { localStorage.setItem('sv_blood_lang', lang); } catch {}
  }, [lang, t.pageTitle]);

  useEffect(() => {
    (async () => {
      try {
        const res = await fetch('/api/cases');
        if (!res.ok) return;
        const d = (await res.json()) as { cases?: BloodSimMetrics[] };
        const list = d.cases ?? [];
        setCachedList(list);
        if (list.length > 0) {
          setParams(list[0].params);
          setResult(makeCachedResp(list[0]));
        }
      } catch {}
    })();
  }, []);

  const handleSimulate = async (override?: BloodSimParams) => {
    const target = override ?? params;
    setLoading(true);
    setError('');
    try {
      const res = await fetch('/api/simulate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(target),
      });
      const data = (await res.json()) as BloodSimResponse & { error?: string };
      if (!res.ok) throw new Error(data.error || `Error ${res.status}`);
      setResult(data);
      setParams(data.metrics.params);
      const cr = await fetch('/api/cases');
      if (cr.ok) {
        const cd = (await cr.json()) as { cases?: BloodSimMetrics[] };
        setCachedList(cd.cases ?? []);
      }
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  };

  const sv = result?.metrics.kpis;
  const cr = result?.metrics.crimson_kpis;
  const cmp = result?.metrics.comparison;
  const tm = result?.metrics.timing_sec;

  return (
    <div className={`app-layout ${sidebarOpen ? '' : 'sidebar-collapsed'}`}>
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-top">
            <div className="brand-badge">{t.badge}</div>
            <div className="lang-switch">
              <button type="button" className={lang === 'zh' ? 'active' : ''} onClick={() => setLang('zh')}>中文</button>
              <button type="button" className={lang === 'en' ? 'active' : ''} onClick={() => setLang('en')}>EN</button>
            </div>
          </div>
          <h1>{t.title}</h1>
          <p>{t.subtitle}</p>
        </div>

        <section className="panel-section">
          <div className="section-title"><Stethoscope size={14} /> {t.sectionInput}</div>

          <div className="preset-row">
            <span className="sub-label">{t.presetsTitle}</span>
            <div className="preset-grid">
              {[
                { label: '🫘 肾动脉开口粥样硬化狭窄 (5.5mm · 65%)', p: { geometry: 'renal_ostial_plaque' as VesselGeometry, diameter_mm: 5.5, severity_pct: 65, flow_ml_min: 480, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 95 } },
                { label: '⚡ 血透动静脉内瘘 AVF 摆动段 (6.5mm · 55%)', p: { geometry: 'av_fistula_swing_segment' as VesselGeometry, diameter_mm: 6.5, severity_pct: 55, flow_ml_min: 920, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 70 } },
                { label: '🦵 腘动脉屈膝陷迫急弯 PAES (6.0mm · 60%)', p: { geometry: 'popliteal_entrapment_bend' as VesselGeometry, diameter_mm: 6.0, severity_pct: 60, flow_ml_min: 420, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 85 } },
                { label: '🪡 搭桥血管端侧吻合口兜帽 (6.0mm · 55%)', p: { geometry: 'graft_anastomosis_hood' as VesselGeometry, diameter_mm: 6.0, severity_pct: 55, flow_ml_min: 390, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 82 } },
                { label: '🕸️ 颈动脉蹼薄隔膜滞留袋 (6.5mm · 55%)', p: { geometry: 'carotid_web_shelf' as VesselGeometry, diameter_mm: 6.5, severity_pct: 55, flow_ml_min: 360, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 85 } },
                { label: '📿 FMD 串珠样肾动脉多级窄扩 (5.5mm · 55%)', p: { geometry: 'fmd_string_of_beads' as VesselGeometry, diameter_mm: 5.5, severity_pct: 55, flow_ml_min: 440, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 92 } },
                { label: '🏹 锁骨下动脉盗血大弓开口狭窄 (7.0mm · 60%)', p: { geometry: 'subclavian_steal_arch' as VesselGeometry, diameter_mm: 7.0, severity_pct: 60, flow_ml_min: 480, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 82 } },
                { label: '⏳ 双叶哑铃型腹主动脉瘤 (18.0mm · 80%)', p: { geometry: 'bilobed_hourglass_aneurysm' as VesselGeometry, diameter_mm: 18.0, severity_pct: 80, flow_ml_min: 2200, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 85 } },
                { label: '🫀 颈动脉窦膨大 + 偏心脂质斑块 (6.5mm · 55%)', p: { geometry: 'carotid_sinus_bulb' as VesselGeometry, diameter_mm: 6.5, severity_pct: 55, flow_ml_min: 380, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 85 } },
                { label: '⛓️ 弥漫性三串联冠脉斑块 FFR (3.5mm · 52%)', p: { geometry: 'triple_tandem_serial' as VesselGeometry, diameter_mm: 3.5, severity_pct: 52, flow_ml_min: 140, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 85 } },
                { label: '💥 斑块狭窄 + 狭窄后动脉瘤囊 (6.0mm · 60%)', p: { geometry: 'post_stenotic_sac' as VesselGeometry, diameter_mm: 6.0, severity_pct: 60, flow_ml_min: 380, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 85 } },
                { label: '〰️ 三弯波浪迂曲动脉 (5.0mm · 45%)', p: { geometry: 'wavy_tortuous' as VesselGeometry, diameter_mm: 5.0, severity_pct: 45, flow_ml_min: 320, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 85 } },
                { label: '⚡ B 型主动脉夹层内膜片 + 假腔膨出 (18mm · 75%)', p: { geometry: 'fusiform_dissection' as VesselGeometry, diameter_mm: 18.0, severity_pct: 75, flow_ml_min: 3200, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 85 } },
                { label: '🌉 冠脉 LAD 心肌桥长段压迫 FFR (3.4mm · 55%)', p: { geometry: 'coronary_bridge' as VesselGeometry, diameter_mm: 3.4, severity_pct: 55, flow_ml_min: 135, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 85 } },
                { label: '🐍 颈内动脉虹吸部 S 型双弯 (5.2mm · 35%)', p: { geometry: 's_bend' as VesselGeometry, diameter_mm: 5.2, severity_pct: 35, flow_ml_min: 320, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 85 } },
                { label: '🫧 偏心囊状动脉瘤 (6.0mm · 85% 偏心囊)', p: { geometry: 'eccentric_sac' as VesselGeometry, diameter_mm: 6.0, severity_pct: 85, flow_ml_min: 360, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 85 } },
                { label: '🌊 主动脉弓缩窄 CoA (16mm · 60% 峡部缩窄)', p: { geometry: 'coarctation' as VesselGeometry, diameter_mm: 16.0, severity_pct: 60, flow_ml_min: 3600, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 80 } },
                { label: '🔗 冠脉串联双狭窄 FFR (3.6mm · 双 58% 斑块)', p: { geometry: 'tandem' as VesselGeometry, diameter_mm: 3.6, severity_pct: 58, flow_ml_min: 140, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 85 } },
                { label: '🧠 脑基底动脉大动脉瘤 (4.2mm · 85% 扩张)', p: { geometry: 'aneurysm' as VesselGeometry, diameter_mm: 4.2, severity_pct: 85, flow_ml_min: 180, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 85 } },
                { label: '🔥 肾动脉弯曲重度狭窄 (5.5mm · 68% 狭窄)', p: { geometry: 'curved' as VesselGeometry, diameter_mm: 5.5, severity_pct: 68, flow_ml_min: 450, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 95 } },
                { label: '🫀 颈动脉 55% 狭窄 (非牛顿)', p: { geometry: 'stenosis' as VesselGeometry, diameter_mm: 6.5, severity_pct: 55, flow_ml_min: 400, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 85 } },
                { label: '⚖️ 颈动脉 55% 狭窄 (同牛顿)', p: { geometry: 'stenosis' as VesselGeometry, diameter_mm: 6.5, severity_pct: 55, flow_ml_min: 400, rheology: 'newtonian' as RheologyId, distal_bp_mmhg: 85 } },
                { label: '💔 冠脉 LAD 65% 重度狭窄', p: { geometry: 'stenosis' as VesselGeometry, diameter_mm: 3.5, severity_pct: 65, flow_ml_min: 120, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 85 } },
                { label: '🩸 腹主动脉梭形动脉瘤', p: { geometry: 'aneurysm' as VesselGeometry, diameter_mm: 16.0, severity_pct: 65, flow_ml_min: 2200, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 85 } },
                { label: '🧬 90° 弯曲颈动脉弓段', p: { geometry: 'curved' as VesselGeometry, diameter_mm: 6.5, severity_pct: 25, flow_ml_min: 380, rheology: 'carreau_yasuda' as RheologyId, distal_bp_mmhg: 85 } },
              ].map((item) => (
                <button key={item.label} type="button" className="chip-preset" onClick={() => setParams(item.p)}>
                  {item.label}
                </button>
              ))}
            </div>
          </div>

          <label className="select-row">
            <span>{t.geomLabel}</span>
            <select
              value={params.geometry}
              onChange={(e) => {
                const g = e.target.value as VesselGeometry;
                setParams({ ...params, geometry: g, severity_pct: g === 'aneurysm' ? Math.max(params.severity_pct, 45) : Math.min(params.severity_pct, 75) });
              }}
            >
              <option value="stenosis">{t.geomStenosis}</option>
              <option value="aneurysm">{t.geomAneurysm}</option>
              <option value="curved">{t.geomCurved}</option>
              <option value="tandem">{t.geomTandem}</option>
              <option value="coarctation">{t.geomCoarct}</option>
              <option value="s_bend">{t.geomSBend}</option>
              <option value="eccentric_sac">{t.geomEccSac}</option>
              <option value="fusiform_dissection">{t.geomDissect}</option>
              <option value="coronary_bridge">{t.geomBridge}</option>
              <option value="post_stenotic_sac">{t.geomPostSac}</option>
              <option value="wavy_tortuous">{t.geomWavy}</option>
              <option value="carotid_sinus_bulb">{t.geomCarotidBulb}</option>
              <option value="triple_tandem_serial">{t.geomTripleTandem}</option>
              <option value="subclavian_steal_arch">{t.geomSubclavian}</option>
              <option value="bilobed_hourglass_aneurysm">{t.geomBilobed}</option>
              <option value="carotid_web_shelf">{t.geomCarotidWeb}</option>
              <option value="fmd_string_of_beads">{t.geomFmdBeads}</option>
              <option value="popliteal_entrapment_bend">{t.geomPopliteal}</option>
              <option value="graft_anastomosis_hood">{t.geomBypassHood}</option>
              <option value="renal_ostial_plaque">{t.geomRenalOstial}</option>
              <option value="av_fistula_swing_segment">{t.geomAvfSwing}</option>
            </select>
          </label>

          <label className="input-row">
            <div className="input-head">
              <span>{t.diameter}</span>
              <input type="number" min={2.5} max={25} step={0.5} value={params.diameter_mm} onChange={(e) => setParams({ ...params, diameter_mm: Number(e.target.value) })} />
            </div>
            <input type="range" min={2.5} max={22} step={0.5} value={Math.min(params.diameter_mm, 22)} onChange={(e) => setParams({ ...params, diameter_mm: Number(e.target.value) })} />
          </label>

          <label className="input-row">
            <div className="input-head">
              <span>{params.geometry === 'aneurysm' ? t.severityAneurysm : t.severityStenosis}</span>
              <input type="number" min={0} max={params.geometry === 'aneurysm' ? 90 : 75} step={5} value={params.severity_pct} onChange={(e) => setParams({ ...params, severity_pct: Number(e.target.value) })} />
            </div>
            <input type="range" min={0} max={params.geometry === 'aneurysm' ? 90 : 75} step={5} value={params.severity_pct} onChange={(e) => setParams({ ...params, severity_pct: Number(e.target.value) })} />
          </label>

          <label className="input-row">
            <div className="input-head">
              <span>{t.flowRate}</span>
              <input type="number" min={20} max={6000} step={10} value={params.flow_ml_min} onChange={(e) => setParams({ ...params, flow_ml_min: Number(e.target.value) })} />
            </div>
            <input type="range" min={30} max={3000} step={10} value={Math.min(params.flow_ml_min, 3000)} onChange={(e) => setParams({ ...params, flow_ml_min: Number(e.target.value) })} />
          </label>

          <label className="select-row">
            <span>{t.rheologyLabel}</span>
            <select value={params.rheology} onChange={(e) => setParams({ ...params, rheology: e.target.value as RheologyId })}>
              <option value="carreau_yasuda">{t.rheoCarreau}</option>
              <option value="newtonian">{t.rheoNewtonian}</option>
            </select>
          </label>

          <label className="input-row">
            <div className="input-head">
              <span>{t.distalBp}</span>
              <input type="number" min={40} max={150} step={5} value={params.distal_bp_mmhg} onChange={(e) => setParams({ ...params, distal_bp_mmhg: Number(e.target.value) })} />
            </div>
            <input type="range" min={50} max={130} step={5} value={params.distal_bp_mmhg} onChange={(e) => setParams({ ...params, distal_bp_mmhg: Number(e.target.value) })} />
          </label>

          <div className="instant-box">
            <div className="instant-head"><Zap size={13} /> {t.instantTitle}</div>
            <div className="instant-grid">
              <span>Re ≈ <b>{Math.round(est.Re).toLocaleString()}</b></span>
              <span>Umax ≈ <b>{est.uPeak.toFixed(2)} m/s</b></span>
              <span>ΔP ≈ <b>{est.dpMmhg.toFixed(1)} mmHg</b></span>
              <span>FFR ≈ <b>{est.ffr.toFixed(2)}</b></span>
            </div>
          </div>

          <button type="button" className="run-btn" disabled={loading} onClick={() => handleSimulate()}>
            <Play size={15} /> {loading ? t.runningBtn : t.runBtn}
          </button>
        </section>

        <section className="panel-section">
          <div className="section-title"><Eye size={14} /> {t.sectionVisual}</div>
          <div className="viewmode-switch">
            <button type="button" className={viewMode === 'split' ? 'active' : ''} onClick={() => setViewMode('split')}>{t.viewSplit}</button>
            <button type="button" className={viewMode === 'simvascular' ? 'active' : ''} onClick={() => setViewMode('simvascular')}>{t.viewSv}</button>
            <button type="button" className={viewMode === 'crimson' ? 'active' : ''} onClick={() => setViewMode('crimson')}>{t.viewCr}</button>
          </div>
          <label className="select-row">
            <span>{t.fieldLabel}</span>
            <select value={field} onChange={(e) => setField(e.target.value as FieldId)}>
              <option value="WSS_pa">{t.fields.WSS_pa}</option>
              <option value="U_mag">{t.fields.U_mag}</option>
              <option value="p_mmhg">{t.fields.p_mmhg}</option>
              <option value="mu_mpas">{t.fields.mu_mpas}</option>
            </select>
          </label>
          <div className="palette-switch">
            <button type="button" className={palette === 'arterial' ? 'active' : ''} onClick={() => setPalette('arterial')}>{t.palArterial}</button>
            <button type="button" className={palette === 'rainbow' ? 'active' : ''} onClick={() => setPalette('rainbow')}>{t.palRainbow}</button>
          </div>
          <div className="toggle-list">
            <label className="checkbox-row"><input type="checkbox" checked={showWall} onChange={(e) => setShowWall(e.target.checked)} /><span>{t.showWall}</span></label>
            <label className="input-row">
              <div className="input-head"><span>{t.wallOpacity}</span><strong>{Math.round(wallOpacity * 100)}%</strong></div>
              <input type="range" min={0.15} max={1.0} step={0.05} value={wallOpacity} onChange={(e) => setWallOpacity(Number(e.target.value))} />
            </label>
            <label className="checkbox-row"><input type="checkbox" checked={showLong} onChange={(e) => setShowLong(e.target.checked)} /><span>{t.showLong}</span></label>
            <label className="checkbox-row"><input type="checkbox" checked={showCross} onChange={(e) => setShowCross(e.target.checked)} /><span>{t.showCross}</span></label>
            <label className="checkbox-row"><input type="checkbox" checked={showStreams} onChange={(e) => setShowStreams(e.target.checked)} /><span>{t.showStreams}</span></label>
            <label className="checkbox-row"><input type="checkbox" checked={showEdges} onChange={(e) => setShowEdges(e.target.checked)} /><span>{t.showEdges}</span></label>
          </div>
        </section>

        <div className="sidebar-footer"><HeartPulse size={13} /><span>Modal 12-Core SimVascular + CRIMSON · Cloudflare KV</span></div>
      </aside>

      <main className="workspace">
        <header className="kpi-bar">
          <button type="button" className="collapse-btn" onClick={() => setSidebarOpen((v) => !v)} title={sidebarOpen ? t.hideSidebar : t.showSidebar}>
            {sidebarOpen ? <PanelLeftClose size={16} /> : <PanelLeftOpen size={16} />}
          </button>
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label"><Gauge size={14} /> {t.kpiDp}</div>
              <div className="kpi-value gold">
                {sv ? `SV ${sv.pressure_drop_mmhg} vs CR ${cr?.pressure_drop_mmhg ?? '--'} mmHg` : '--'}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label"><Activity size={14} /> {t.kpiFfr}</div>
              <div className="kpi-value coral">
                {sv ? `FFR ${sv.ffr_index}/${cr?.ffr_index ?? '--'} · ${sv.peak_velocity_ms}/${cr?.peak_velocity_ms ?? '--'}m/s` : '--'}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label"><HeartPulse size={14} /> {t.kpiWss}</div>
              <div className="kpi-value cyan">
                {sv ? `SV ${sv.max_wss_pa} vs CR ${cr?.max_wss_pa ?? '--'} Pa` : '--'}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label"><GitCompare size={14} /> {t.kpiMeanWss}</div>
              <div className="kpi-value violet">
                {sv ? `${sv.mean_wss_pa} vs ${cr?.mean_wss_pa ?? '--'} Pa (ΔP ${cmp ? `${cmp.dp_rel_pct >= 0 ? '+' : ''}${cmp.dp_rel_pct}%` : '--'})` : '--'}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">{result?.cached ? <Database size={14} /> : <Timer size={14} />} {t.kpiMesh}</div>
              <div className={`kpi-value ${result?.cached ? 'sage' : 'gold'}`}>
                {sv && tm ? `${(sv.n_elements / 1000).toFixed(1)}k · SV ${tm.simvascular_fem}s + CR ${tm.crimson_fem ?? '--'}s` : '--'}
              </div>
            </div>
          </div>
        </header>

        {error && <div className="error-banner"><AlertCircle size={15} /><span>{error}</span></div>}

        <div className="viewer-wrapper">
          <Vessel3DViewer
            lang={lang} result={result} viewMode={viewMode} field={field} palette={palette}
            showWall={showWall} wallOpacity={wallOpacity} cutaway={cutaway}
            onToggleCutaway={() => setCutaway((v) => !v)}
            showLong={showLong} showCross={showCross}
            showStreams={showStreams} showEdges={showEdges} playing={playing}
            onTogglePlay={() => setPlaying((v) => !v)} loading={loading}
          />
        </div>

        {result?.metrics && (
          <div className="charts-dock">
            <BloodCharts lang={lang} metrics={result.metrics} />
          </div>
        )}

        {cachedList.length > 0 && (
          <footer className="presets-strip">
            <span className="strip-label"><Database size={13} /> {t.cachedStrip}</span>
            <div className="strip-items">
              {cachedList.map((c) => (
                <button
                  key={c.case_key}
                  type="button"
                  className={`case-chip ${c.case_key === result?.case_key ? 'active' : ''}`}
                  onClick={() => { setParams(c.params); setResult(makeCachedResp(c)); }}
                >
                  {c.params.geometry === 'aneurysm' ? 'Aneurysm' : c.params.geometry === 'curved' ? '90°Arch' : c.params.geometry === 'tandem' ? 'Tandem' : c.params.geometry === 'coarctation' ? 'CoA' : c.params.geometry === 's_bend' ? 'S-Bend' : c.params.geometry === 'eccentric_sac' ? 'BerrySac' : 'Stenosis'} · D{c.params.diameter_mm}mm ({c.params.severity_pct}% · {c.params.rheology === 'newtonian' ? 'Newt' : 'CY'}) · SV ΔP={c.kpis.pressure_drop_mmhg} vs CR {c.crimson_kpis?.pressure_drop_mmhg ?? '--'}mmHg
                </button>
              ))}
            </div>
          </footer>
        )}
      </main>
    </div>
  );
};
