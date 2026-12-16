import React from 'react';
import { TRANSLATIONS, type Lang } from '../i18n';
import type { BloodSimMetrics } from '../types';

function buildPath(xs: number[], ys: number[], xMin: number, xMax: number, yMin: number, yMax: number, w: number, h: number, pad: number): string {
  const sx = (x: number) => pad + ((x - xMin) / Math.max(xMax - xMin, 1e-9)) * (w - 2 * pad);
  const sy = (y: number) => h - pad - ((y - yMin) / Math.max(yMax - yMin, 1e-9)) * (h - 2 * pad);
  return xs.map((x, i) => `${i === 0 ? 'M' : 'L'}${sx(x).toFixed(1)},${sy(ys[i]).toFixed(1)}`).join(' ');
}

export const BloodCharts: React.FC<{ lang: Lang; metrics: BloodSimMetrics }> = ({ lang, metrics }) => {
  const t = TRANSLATIONS[lang];
  const ax = metrics.charts?.axial_hemodynamics;
  const rd = metrics.charts?.radial_profile;
  if (!ax || !rd) return null;

  const w = 440;
  const h = 148;
  const pad = 26;

  const xd = ax.s_over_d;
  const pMmhg = ax.p_mmhg;
  const wss = ax.wss_pa;
  const xMin = Math.min(...xd);
  const xMax = Math.max(...xd);
  const pMin = Math.min(...pMmhg);
  const pMax = Math.max(...pMmhg, pMin + 0.5);
  const wMin = Math.min(...wss, 0);
  const wMax = Math.max(...wss, wMin + 0.5);

  const pPath = buildPath(xd, pMmhg, xMin, xMax, pMin, pMax, w, h, pad);
  const wssPath = buildPath(xd, wss, xMin, xMax, wMin, wMax, w, h, pad);

  const rr = rd.r_over_r;
  const pSv = buildPath(rr, rd.u_norm_sv, -1, 1, 0, 1.06, w, h, pad);
  const pLam = buildPath(rr, rd.u_poiseuille, -1, 1, 0, 1.06, w, h, pad);

  return (
    <div className="charts-grid">
      <div className="chart-card">
        <div className="chart-head">
          <strong>{t.chartAxTitle}</strong>
          <span>{t.chartAxSub}</span>
        </div>
        <svg viewBox={`0 0 ${w} ${h}`} className="chart-svg">
          <path d={wssPath} fill="none" stroke="#22d3ee" strokeWidth="1.9" strokeDasharray="5 3" />
          <path d={pPath} fill="none" stroke="#fb7185" strokeWidth="2.5" />
          <text x={pad} y={pad + 8} fontSize="9.5" fill="#fb7185">{pMax.toFixed(1)} mmHg</text>
          <text x={pad} y={h - pad - 4} fontSize="9.5" fill="#fb7185">{pMin.toFixed(1)} mmHg</text>
          <text x={w - pad} y={pad + 8} fontSize="9.5" fill="#22d3ee" textAnchor="end">WSS max {wMax.toFixed(1)} Pa</text>
          <text x={pad} y={h - 7} fontSize="9.5" fill="#c8b3c2">x/D = {xd[0]?.toFixed(1)}</text>
          <text x={w - pad} y={h - 7} fontSize="9.5" fill="#c8b3c2" textAnchor="end">x/D = {xd[xd.length - 1]?.toFixed(1)}</text>
        </svg>
      </div>
      <div className="chart-card">
        <div className="chart-head">
          <strong>{t.chartRadTitle}</strong>
          <span>{t.chartRadSub}</span>
        </div>
        <svg viewBox={`0 0 ${w} ${h}`} className="chart-svg">
          <path d={pLam} fill="none" stroke="rgba(251,191,36,0.75)" strokeWidth="1.6" strokeDasharray="2 3" />
          <path d={pSv} fill="none" stroke="#f43f5e" strokeWidth="2.5" />
          <text x={pad} y={pad + 8} fontSize="9.5" fill="#f43f5e">SimVascular FEM</text>
          <text x={w - pad} y={pad + 8} fontSize="9.5" fill="#fbbf24" textAnchor="end">Poiseuille 1-(r/R)²</text>
          <text x={pad} y={h - 7} fontSize="9.5" fill="#c8b3c2">r/R = -1 (Wall)</text>
          <text x={w * 0.5} y={h - 7} fontSize="9.5" fill="#c8b3c2" textAnchor="middle">Lumen Center (0)</text>
          <text x={w - pad} y={h - 7} fontSize="9.5" fill="#c8b3c2" textAnchor="end">+1 (Wall)</text>
        </svg>
      </div>
    </div>
  );
};
