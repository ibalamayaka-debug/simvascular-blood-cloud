import React from 'react';
import { TRANSLATIONS, type Lang } from '../i18n';
import type { BloodSimMetrics } from '../types';

function buildPath(xs: number[], ys: number[], xMin: number, xMax: number, yMin: number, yMax: number, w: number, h: number, pad: number): string {
  const sx = (x: number) => pad + ((x - xMin) / Math.max(xMax - xMin, 1e-9)) * (w - 2 * pad);
  const sy = (y: number) => h - pad - ((y - yMin) / Math.max(yMax - yMin, 1e-9)) * (h - 2 * pad);
  return xs.map((x, i) => `${i === 0 ? 'M' : 'L'}${sx(x).toFixed(1)},${sy(ys[i]).toFixed(1)}`).join(' ');
}

function fmtPct(v?: number): string {
  if (v === undefined || Number.isNaN(v)) return '--';
  return `${v >= 0 ? '+' : ''}${v.toFixed(1)}%`;
}

export const BloodCharts: React.FC<{ lang: Lang; metrics: BloodSimMetrics }> = ({ lang, metrics }) => {
  const t = TRANSLATIONS[lang];
  const ax = metrics.charts?.axial_hemodynamics;
  const rd = metrics.charts?.radial_profile;
  if (!ax || !rd) return null;

  const sv = metrics.kpis;
  const cr = metrics.crimson_kpis;
  const cmp = metrics.comparison;
  const tm = metrics.timing_sec;

  const w = 420;
  const h = 142;
  const pad = 24;

  const xd = ax.s_over_d;
  const pSv = ax.p_mmhg;
  const pCr = ax.p_mmhg_crimson ?? pSv;
  const wssSv = ax.wss_pa;
  const wssCr = ax.wss_pa_crimson ?? wssSv;

  const xMin = Math.min(...xd);
  const xMax = Math.max(...xd);
  const pMin = Math.min(...pSv, ...pCr);
  const pMax = Math.max(...pSv, ...pCr, pMin + 0.5);
  const wMin = Math.min(...wssSv, ...wssCr, 0);
  const wMax = Math.max(...wssSv, ...wssCr, wMin + 0.5);

  const pSvPath = buildPath(xd, pSv, xMin, xMax, pMin, pMax, w, h, pad);
  const pCrPath = buildPath(xd, pCr, xMin, xMax, pMin, pMax, w, h, pad);
  const wssSvPath = buildPath(xd, wssSv, xMin, xMax, wMin, wMax, w, h, pad);
  const wssCrPath = buildPath(xd, wssCr, xMin, xMax, wMin, wMax, w, h, pad);

  const rr = rd.r_over_r;
  const radSv = buildPath(rr, rd.u_norm_sv, -1, 1, 0, 1.06, w, h, pad);
  const radCr = rd.u_norm_crimson ? buildPath(rr, rd.u_norm_crimson, -1, 1, 0, 1.06, w, h, pad) : '';
  const radLam = buildPath(rr, rd.u_poiseuille, -1, 1, 0, 1.06, w, h, pad);

  return (
    <div className="charts-grid three-col">
      <div className="chart-card">
        <div className="chart-head">
          <strong>{t.chartAxTitle}</strong>
          <span>{t.chartAxSub}</span>
        </div>
        <svg viewBox={`0 0 ${w} ${h}`} className="chart-svg">
          <path d={wssSvPath} fill="none" stroke="#22d3ee" strokeWidth="2.0" />
          {ax.wss_pa_crimson && <path d={wssCrPath} fill="none" stroke="#a78bfa" strokeWidth="1.9" strokeDasharray="5 3" />}
          <path d={pSvPath} fill="none" stroke="#fb7185" strokeWidth="2.4" />
          {ax.p_mmhg_crimson && <path d={pCrPath} fill="none" stroke="#fbbf24" strokeWidth="2.0" strokeDasharray="4 3" />}
          <text x={pad} y={pad + 8} fontSize="9.5" fill="#fb7185">P max {pMax.toFixed(1)} mmHg</text>
          <text x={pad} y={h - pad - 4} fontSize="9.5" fill="#fbbf24">P min {pMin.toFixed(1)} mmHg</text>
          <text x={w - pad} y={pad + 8} fontSize="9.5" fill="#22d3ee" textAnchor="end">WSS peak {wMax.toFixed(1)} Pa</text>
          <text x={pad} y={h - 6} fontSize="9.2" fill="#c8b3c2">x/D = {xd[0]?.toFixed(1)}</text>
          <text x={w - pad} y={h - 6} fontSize="9.2" fill="#c8b3c2" textAnchor="end">x/D = {xd[xd.length - 1]?.toFixed(1)}</text>
        </svg>
      </div>

      <div className="chart-card">
        <div className="chart-head">
          <strong>{t.chartRadTitle}</strong>
          <span>{t.chartRadSub}</span>
        </div>
        <svg viewBox={`0 0 ${w} ${h}`} className="chart-svg">
          <path d={radLam} fill="none" stroke="rgba(251,191,36,0.72)" strokeWidth="1.5" strokeDasharray="2 3" />
          <path d={radSv} fill="none" stroke="#f43f5e" strokeWidth="2.4" />
          {radCr && <path d={radCr} fill="none" stroke="#a78bfa" strokeWidth="2.1" strokeDasharray="5 3" />}
          <text x={pad} y={pad + 8} fontSize="9.5" fill="#f43f5e">● SimVascular</text>
          <text x={pad + 85} y={pad + 8} fontSize="9.5" fill="#a78bfa">● CRIMSON</text>
          <text x={w - pad} y={pad + 8} fontSize="9.5" fill="#fbbf24" textAnchor="end">Poiseuille</text>
          <text x={pad} y={h - 6} fontSize="9.2" fill="#c8b3c2">-1</text>
          <text x={w * 0.5} y={h - 6} fontSize="9.2" fill="#c8b3c2" textAnchor="middle">r/R = 0</text>
          <text x={w - pad} y={h - 6} fontSize="9.2" fill="#c8b3c2" textAnchor="end">+1</text>
        </svg>
      </div>

      <div className="chart-card compare-table-card">
        <div className="chart-head">
          <strong>{t.tableTitle}</strong>
          <span>{t.tableSub}</span>
        </div>
        <table className="cmp-table">
          <thead>
            <tr>
              <th>{t.colMetric}</th>
              <th className="sv-col">{t.colSv}</th>
              <th className="cr-col">{t.colCr}</th>
              <th>{t.colDiff}</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>ΔP (mmHg)</td>
              <td>{sv.pressure_drop_mmhg}</td>
              <td>{cr ? cr.pressure_drop_mmhg : '--'}</td>
              <td>{fmtPct(cmp?.dp_rel_pct)}</td>
            </tr>
            <tr>
              <td>FFR (Pd/Pa)</td>
              <td>{sv.ffr_index}</td>
              <td>{cr ? cr.ffr_index : '--'}</td>
              <td>{cmp ? `${cmp.ffr_diff >= 0 ? '+' : ''}${cmp.ffr_diff.toFixed(3)}` : '--'}</td>
            </tr>
            <tr>
              <td>Umax (m/s)</td>
              <td>{sv.peak_velocity_ms}</td>
              <td>{cr ? cr.peak_velocity_ms : '--'}</td>
              <td>{fmtPct(cmp?.u_peak_rel_pct)}</td>
            </tr>
            <tr>
              <td>WSSmax (Pa)</td>
              <td>{sv.max_wss_pa}</td>
              <td>{cr ? cr.max_wss_pa : '--'}</td>
              <td>{fmtPct(cmp?.wss_max_rel_pct)}</td>
            </tr>
            <tr>
              <td>WSSavg / Time</td>
              <td>{sv.mean_wss_pa}Pa · {tm.simvascular_fem}s</td>
              <td>{cr ? `${cr.mean_wss_pa}Pa · ${tm.crimson_fem ?? '--'}s` : '--'}</td>
              <td>{fmtPct(cmp?.mean_wss_rel_pct)}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
};
