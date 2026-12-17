import React, { useCallback, useEffect, useRef, useState } from 'react';
import '@kitware/vtk.js/Rendering/Profiles/Geometry';
import vtkGenericRenderWindow from '@kitware/vtk.js/Rendering/Misc/GenericRenderWindow';
import vtkXMLPolyDataReader from '@kitware/vtk.js/IO/XML/XMLPolyDataReader';
import vtkPolyData from '@kitware/vtk.js/Common/DataModel/PolyData';
import vtkPoints from '@kitware/vtk.js/Common/Core/Points';
import vtkCellArray from '@kitware/vtk.js/Common/Core/CellArray';
import vtkDataArray from '@kitware/vtk.js/Common/Core/DataArray';
import vtkMapper from '@kitware/vtk.js/Rendering/Core/Mapper';
import vtkActor from '@kitware/vtk.js/Rendering/Core/Actor';
import vtkColorTransferFunction from '@kitware/vtk.js/Rendering/Core/ColorTransferFunction';
import { ColorMode, ScalarMode } from '@kitware/vtk.js/Rendering/Core/Mapper/Constants';
import { Box, Compass, Layers, Pause, Play, Scissors } from 'lucide-react';
import { TRANSLATIONS, type Lang } from '../i18n';
import type { BloodSimResponse, FieldId, PaletteId, SolverViewMode } from '../types';

interface Props {
  lang: Lang;
  result: BloodSimResponse | null;
  viewMode: SolverViewMode;
  field: FieldId;
  palette: PaletteId;
  showWall: boolean;
  wallOpacity: number;
  cutaway: boolean;
  onToggleCutaway: () => void;
  showLong: boolean;
  showCross: boolean;
  showStreams: boolean;
  showEdges: boolean;
  playing: boolean;
  onTogglePlay: () => void;
  loading: boolean;
}

type RGB = [number, number, number];
const ARTERIAL_STOPS: Array<[number, RGB]> = [
  [0.0, [32, 22, 78]],
  [0.24, [118, 22, 92]],
  [0.50, [212, 28, 68]],
  [0.76, [249, 115, 22]],
  [0.92, [251, 191, 36]],
  [1.0, [255, 247, 205]],
];
const RAINBOW_STOPS: Array<[number, RGB]> = [
  [0.0, [20, 62, 204]],
  [0.24, [0, 176, 245]],
  [0.48, [34, 204, 102]],
  [0.72, [250, 212, 24]],
  [0.88, [249, 115, 22]],
  [1.0, [220, 28, 38]],
];
const ARTERIAL_CSS = 'linear-gradient(90deg, #20164e 0%, #76165c 24%, #d41c44 50%, #f97316 76%, #fbbf24 92%, #fff7cd 100%)';
const RAINBOW_CSS = 'linear-gradient(90deg, #143ecc 0%, #00b0f5 24%, #22cc66 48%, #fad418 72%, #f97316 88%, #dc1c26 100%)';
const STEPS = 54;
const SIDES = 5;

interface StreamLine { pts: Float32Array; u: Float32Array; nrm: Float32Array; bnm: Float32Array; phase: number; waves: number; }
interface AnimStream { lines: StreamLine[]; poly: ReturnType<typeof vtkPolyData.newInstance>; cols: Uint8Array; colArr: ReturnType<typeof vtkDataArray.newInstance>; }

interface SceneBundle {
  grw: ReturnType<typeof vtkGenericRenderWindow.newInstance>;
  wallActor: ReturnType<typeof vtkActor.newInstance>; wallMapper: ReturnType<typeof vtkMapper.newInstance>;
  longActor: ReturnType<typeof vtkActor.newInstance>; longMapper: ReturnType<typeof vtkMapper.newInstance>;
  crossActor: ReturnType<typeof vtkActor.newInstance>; crossMapper: ReturnType<typeof vtkMapper.newInstance>;
  streamActor: ReturnType<typeof vtkActor.newInstance>; streamMapper: ReturnType<typeof vtkMapper.newInstance>;
  sliceLut: ReturnType<typeof vtkColorTransferFunction.newInstance>;
  longPoly: ReturnType<typeof vtkPolyData.newInstance> | null;
  wallFullPoly: ReturnType<typeof vtkPolyData.newInstance> | null;
  wallCutPoly: ReturnType<typeof vtkPolyData.newInstance> | null;
  animStream: AnimStream | null;
  uBounds: [number, number];
  loaded: boolean;
}

function sampleStops(stops: Array<[number, RGB]>, tRaw: number): RGB {
  const t = Math.min(Math.max(tRaw, 0), 1);
  let s0 = stops[0], s1 = stops[stops.length - 1];
  for (let i = 0; i < stops.length - 1; i++) {
    if (t >= stops[i][0] && t <= stops[i + 1][0]) { s0 = stops[i]; s1 = stops[i + 1]; break; }
  }
  const f = (t - s0[0]) / Math.max(s1[0] - s0[0], 1e-6);
  return [s0[1][0] + (s1[1][0] - s0[1][0]) * f, s0[1][1] + (s1[1][1] - s0[1][1]) * f, s0[1][2] + (s1[1][2] - s0[1][2]) * f];
}

function applyStops(lut: ReturnType<typeof vtkColorTransferFunction.newInstance>, stops: Array<[number, RGB]>, lo: number, hi: number) {
  lut.removeAllPoints();
  const span = Math.max(hi - lo, 1e-6);
  for (const [pos, [r, g, b]] of stops) lut.addRGBPoint(lo + pos * span, r / 255, g / 255, b / 255);
  lut.setMappingRange(lo, hi);
  lut.updateRange();
}

function parseVtp(buf: ArrayBuffer) {
  const r = vtkXMLPolyDataReader.newInstance();
  r.parseAsArrayBuffer(buf);
  return r.getOutputData(0);
}

function makeCutawayWall(fullPoly: ReturnType<typeof vtkPolyData.newInstance>) {
  const pts = fullPoly.getPoints().getData() as Float32Array;
  const polys = fullPoly.getPolys().getData() as Uint32Array;
  const outPolys: number[] = [];
  let i = 0;
  while (i < polys.length) {
    const n = polys[i];
    let zSum = 0;
    for (let k = 1; k <= n; k++) zSum += pts[polys[i + k] * 3 + 2];
    if (zSum / n <= 1e-6) {
      outPolys.push(n);
      for (let k = 1; k <= n; k++) outPolys.push(polys[i + k]);
    }
    i += n + 1;
  }
  const cut = vtkPolyData.newInstance();
  cut.shallowCopy(fullPoly);
  const ca = vtkCellArray.newInstance();
  ca.setData(new Uint32Array(outPolys));
  cut.setPolys(ca);
  return cut;
}

function activeRange(poly: ReturnType<typeof vtkPolyData.newInstance>, field: string): [number, number] {
  const arr = poly.getPointData().getArrayByName(field) || poly.getPointData().getArrayByName('U_mag');
  if (!arr) return [0.05, 1];
  const sorted = Array.from(arr.getData() as Float32Array).sort((a, b) => a - b);
  const n = sorted.length;
  if (n < 8) return [sorted[0] ?? 0, (sorted[n - 1] ?? 1) || 1];
  if (field === 'p_mmhg' || field === 'mu_mpas') {
    const lo = sorted[Math.floor(n * 0.01)];
    const hi = sorted[Math.floor(n * 0.99)];
    return hi > lo + 1e-4 ? [lo, hi] : [lo, lo + 0.5];
  }
  const lo = sorted[Math.floor(n * 0.015)];
  const hi = Math.max(sorted[Math.floor(n * 0.992)], lo + 1e-4);
  return [lo, hi];
}

function buildAnimStreams(rawPoly: ReturnType<typeof parseVtp>, tubeR: number): AnimStream {
  const rawPts = rawPoly.getPoints().getData() as Float32Array | Float64Array;
  const rawLines = rawPoly.getLines().getData() as Uint32Array | Int32Array;
  const rawUArr = rawPoly.getPointData().getArrayByName('U_mag');
  const rawU = rawUArr ? (rawUArr.getData() as Float32Array | Float64Array) : null;
  const lines: StreamLine[] = [];
  let cursor = 0, lc = 0;
  while (cursor < rawLines.length) {
    const n = rawLines[cursor++];
    if (n < 4) { cursor += n; continue; }
    const sCum = new Float32Array(n);
    for (let k = 1; k < n; k++) {
      const i0 = rawLines[cursor + k - 1], i1 = rawLines[cursor + k];
      sCum[k] = sCum[k - 1] + Math.hypot(rawPts[i1 * 3] - rawPts[i0 * 3], rawPts[i1 * 3 + 1] - rawPts[i0 * 3 + 1], rawPts[i1 * 3 + 2] - rawPts[i0 * 3 + 2]);
    }
    const tot = sCum[n - 1];
    if (tot <= 1e-6) { cursor += n; continue; }
    const pts = new Float32Array(STEPS * 3), uVals = new Float32Array(STEPS);
    let seg = 0;
    for (let s = 0; s < STEPS; s++) {
      const tt = (s / (STEPS - 1)) * tot;
      while (seg < n - 2 && sCum[seg + 1] < tt) seg++;
      const f = Math.min(Math.max((tt - sCum[seg]) / Math.max(sCum[seg + 1] - sCum[seg], 1e-9), 0), 1);
      const i0 = rawLines[cursor + seg], i1 = rawLines[cursor + seg + 1];
      pts[s * 3] = rawPts[i0 * 3] + (rawPts[i1 * 3] - rawPts[i0 * 3]) * f;
      pts[s * 3 + 1] = rawPts[i0 * 3 + 1] + (rawPts[i1 * 3 + 1] - rawPts[i0 * 3 + 1]) * f;
      pts[s * 3 + 2] = rawPts[i0 * 3 + 2] + (rawPts[i1 * 3 + 2] - rawPts[i0 * 3 + 2]) * f;
      uVals[s] = (rawU ? rawU[i0] : 1) + ((rawU ? rawU[i1] : 1) - (rawU ? rawU[i0] : 1)) * f;
    }
    const nrm = new Float32Array(STEPS * 3), bnm = new Float32Array(STEPS * 3);
    let nx = 0, ny = 0, nz = 1;
    for (let s = 0; s < STEPS; s++) {
      const sp = Math.max(0, s - 1), sn = Math.min(STEPS - 1, s + 1);
      let tx = pts[sn * 3] - pts[sp * 3], ty = pts[sn * 3 + 1] - pts[sp * 3 + 1], tz = pts[sn * 3 + 2] - pts[sp * 3 + 2];
      const tl = Math.hypot(tx, ty, tz) || 1;
      tx /= tl; ty /= tl; tz /= tl;
      if (s === 0) {
        const uy = Math.abs(tz) > 0.9 ? 1 : 0, uz = Math.abs(tz) > 0.9 ? 0 : 1, d = uy * ty + uz * tz;
        nx = -d * tx; ny = uy - d * ty; nz = uz - d * tz;
      } else {
        const d = nx * tx + ny * ty + nz * tz;
        nx -= d * tx; ny -= d * ty; nz -= d * tz;
      }
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      nrm[s * 3] = nx; nrm[s * 3 + 1] = ny; nrm[s * 3 + 2] = nz;
      bnm[s * 3] = ty * nz - tz * ny; bnm[s * 3 + 1] = tz * nx - tx * nz; bnm[s * 3 + 2] = tx * ny - ty * nx;
    }
    const h = Math.sin((lc + 1) * 12.9898) * 43758.5453;
    lines.push({ pts, u: uVals, nrm, bnm, phase: h - Math.floor(h), waves: 2.6 + (lc % 3) * 0.25 });
    lc++; cursor += n;
  }
  const nL = lines.length, vpl = STEPS * SIDES;
  const ptsBuf = new Float32Array(nL * vpl * 3), cols = new Uint8Array(nL * vpl * 4);
  const polys = new Uint32Array(nL * (STEPS - 1) * SIDES * 2 * 4);
  let pi = 0;
  for (let l = 0; l < nL; l++) {
    const bv = l * vpl;
    for (let s = 0; s < STEPS - 1; s++) {
      const r0 = bv + s * SIDES, r1 = bv + (s + 1) * SIDES;
      for (let k = 0; k < SIDES; k++) {
        const kn = (k + 1) % SIDES;
        polys[pi++] = 3; polys[pi++] = r0 + k; polys[pi++] = r0 + kn; polys[pi++] = r1 + kn;
        polys[pi++] = 3; polys[pi++] = r0 + k; polys[pi++] = r1 + kn; polys[pi++] = r1 + k;
      }
    }
  }
  const ct = new Float32Array(SIDES), stbl = new Float32Array(SIDES);
  for (let k = 0; k < SIDES; k++) { const a = (k / SIDES) * Math.PI * 2; ct[k] = Math.cos(a) * tubeR; stbl[k] = Math.sin(a) * tubeR; }
  let off = 0;
  for (const l of lines) for (let s = 0; s < STEPS; s++) {
    const p3 = s * 3;
    for (let k = 0; k < SIDES; k++) {
      ptsBuf[off++] = l.pts[p3] + l.nrm[p3] * ct[k] + l.bnm[p3] * stbl[k];
      ptsBuf[off++] = l.pts[p3 + 1] + l.nrm[p3 + 1] * ct[k] + l.bnm[p3 + 1] * stbl[k];
      ptsBuf[off++] = l.pts[p3 + 2] + l.nrm[p3 + 2] * ct[k] + l.bnm[p3 + 2] * stbl[k];
    }
  }
  const poly = vtkPolyData.newInstance();
  const vpts = vtkPoints.newInstance(); vpts.setData(ptsBuf, 3); poly.setPoints(vpts);
  const vpol = vtkCellArray.newInstance(); vpol.setData(polys); poly.setPolys(vpol);
  const colArr = vtkDataArray.newInstance({ name: 'StreamRGBA', values: cols, numberOfComponents: 4 });
  poly.getPointData().setScalars(colArr);
  return { lines, poly, cols, colArr };
}

function updateStreamColors(st: AnimStream, tSec: number, uMin: number, uMax: number, pal: PaletteId) {
  const stops = pal === 'arterial' ? ARTERIAL_STOPS : RAINBOW_STOPS;
  const span = Math.max(uMax - uMin, 1e-4);
  let off = 0;
  for (const l of st.lines) for (let s = 0; s < STEPS; s++) {
    const tf = s / (STEPS - 1);
    const [br, bg, bb] = sampleStops(stops, (l.u[s] - uMin) / span);
    const rp = tf * l.waves - tSec * 0.65 + l.phase;
    const cyc = rp - Math.floor(rp);
    const pulse = cyc > 0.30 ? (cyc < 0.88 ? Math.pow((cyc - 0.30) / 0.58, 2) : 1 - ((cyc - 0.88) / 0.12) * 0.22) : 0;
    const edge = Math.min(tf * 12, (1 - tf) * 10, 1);
    const r = Math.min(255, (br + (255 - br) * pulse * 0.45) | 0);
    const g = Math.min(255, (bg + (255 - bg) * pulse * 0.45) | 0);
    const b = Math.min(255, (bb + (255 - bb) * pulse * 0.45) | 0);
    const a = Math.min(255, ((72 + pulse * 183) * edge) | 0);
    for (let k = 0; k < SIDES; k++) { st.cols[off++] = r; st.cols[off++] = g; st.cols[off++] = b; st.cols[off++] = a; }
  }
  st.colArr.modified();
}

function createScene(el: HTMLDivElement, bg: [number, number, number]): { scene: SceneBundle; dispose: () => void } {
  let disposed = false;
  const grw = vtkGenericRenderWindow.newInstance({ background: bg });
  grw.setContainer(el);
  grw.resize();
  const ren = grw.getRenderer();
  const sliceLut = vtkColorTransferFunction.newInstance();

  const mkActor = (opacity: number, lighting: boolean, arrName?: string) => {
    const m = vtkMapper.newInstance();
    m.setLookupTable(sliceLut);
    m.setColorMode(ColorMode.MAP_SCALARS);
    m.setScalarMode(ScalarMode.USE_POINT_FIELD_DATA);
    m.setScalarVisibility(true);
    if (arrName) m.setColorByArrayName(arrName);
    const a = vtkActor.newInstance();
    a.setMapper(m);
    a.setVisibility(false);
    a.getProperty().setOpacity(opacity);
    a.getProperty().setLighting(lighting);
    a.getProperty().setAmbient(0.38);
    a.getProperty().setDiffuse(0.68);
    a.getProperty().setSpecular(0.36);
    a.getProperty().setSpecularPower(24);
    a.getProperty().setEdgeColor(0.22, 0.10, 0.16);
    ren.addActor(a);
    return [a, m] as const;
  };
  const [wallActor, wallMapper] = mkActor(0.82, true, 'WSS_pa');
  const [longActor, longMapper] = mkActor(0.90, false);
  const [crossActor, crossMapper] = mkActor(0.96, false);

  const streamMapper = vtkMapper.newInstance();
  streamMapper.setColorMode(ColorMode.DIRECT_SCALARS);
  streamMapper.setScalarMode(ScalarMode.USE_POINT_DATA);
  streamMapper.setScalarVisibility(true);
  const streamActor = vtkActor.newInstance();
  streamActor.setMapper(streamMapper);
  streamActor.setVisibility(false);
  streamActor.getProperty().setLighting(false);
  ren.addActor(streamActor);

  const ro = new ResizeObserver(() => {
    if (!disposed && el.clientWidth > 4 && el.clientHeight > 4) grw.resize();
  });
  ro.observe(el);

  const scene: SceneBundle = {
    grw, wallActor, wallMapper, longActor, longMapper, crossActor, crossMapper,
    streamActor, streamMapper, sliceLut, longPoly: null, wallFullPoly: null, wallCutPoly: null,
    animStream: null, uBounds: [0.05, 1.5], loaded: false,
  };
  return {
    scene,
    dispose: () => {
      disposed = true;
      ro.disconnect();
      try { grw.delete(); } catch {}
    },
  };
}

const vtpCache = new Map<string, ArrayBuffer>();
async function getVtp(url: string) {
  const hit = vtpCache.get(url);
  if (hit) return hit;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`VTP fetch failed (${res.status})`);
  const buf = await res.arrayBuffer();
  vtpCache.set(url, buf);
  return buf;
}

export const Vessel3DViewer: React.FC<Props> = ({
  lang, result, viewMode, field, palette, showWall, wallOpacity, cutaway, onToggleCutaway, showLong, showCross, showStreams, showEdges, playing, onTogglePlay, loading,
}) => {
  const t = TRANSLATIONS[lang];
  const langRef = useRef(lang); langRef.current = lang;
  const svElRef = useRef<HTMLDivElement | null>(null);
  const crElRef = useRef<HTMLDivElement | null>(null);
  const svSceneRef = useRef<SceneBundle | null>(null);
  const crSceneRef = useRef<SceneBundle | null>(null);
  const clockRef = useRef(0);
  const stRef = useRef({ palette, showStreams, playing, viewMode });
  stRef.current = { palette, showStreams, playing, viewMode };
  const [meshStatus, setMeshStatus] = useState('');
  const [range, setRange] = useState<[number, number]>([0.1, 10.0]);

  const setCamOne = useCallback((s: SceneBundle | null, mode: 'iso' | 'side' | 'inlet', res: BloodSimResponse | null) => {
    if (!s || !s.loaded || !res) return;
    const ren = s.grw.getRenderer();
    const cam = ren.getActiveCamera();
    const L = res.metrics.kpis.length_m;
    const D = res.metrics.kpis.diameter_m;
    const isCurved = res.metrics.params.geometry === 'curved';
    if (isCurved) {
      const rb = 2.5 * D;
      cam.setFocalPoint(rb * 0.45, rb * 0.35, 0);
      if (mode === 'side') cam.setPosition(rb * 0.45, rb * 0.35, L * 1.18);
      else if (mode === 'inlet') cam.setPosition(-L * 0.35, rb * 1.0, L * 0.32);
      else cam.setPosition(-L * 0.22, -L * 0.35, L * 0.74);
    } else {
      cam.setFocalPoint(L * 0.48, 0, 0);
      if (mode === 'side') cam.setPosition(L * 0.48, 0, L * 0.96);
      else if (mode === 'inlet') cam.setPosition(-L * 0.16, -D * 2.1, D * 1.7);
      else cam.setPosition(L * 0.26, -L * 0.58, L * 0.46);
    }
    cam.setViewUp(0, 1, 0);
    ren.resetCameraClippingRange();
    s.grw.getRenderWindow().render();
  }, []);

  const setCam = useCallback((mode: 'iso' | 'side' | 'inlet', res: BloodSimResponse | null) => {
    setCamOne(svSceneRef.current, mode, res);
    setCamOne(crSceneRef.current, mode, res);
  }, [setCamOne]);

  const syncVisuals = useCallback(() => {
    const sv = svSceneRef.current;
    const cr = crSceneRef.current;
    if (!sv || !sv.loaded || !sv.longPoly || !sv.wallFullPoly) return;

    const svRef = field === 'WSS_pa' ? sv.wallFullPoly : sv.longPoly;
    let [lo, hi] = activeRange(svRef, field);
    if (cr && cr.loaded && cr.longPoly && cr.wallFullPoly) {
      const crRef = field === 'WSS_pa' ? cr.wallFullPoly : cr.longPoly;
      const [clo, chi] = activeRange(crRef, field);
      lo = Math.min(lo, clo);
      hi = Math.max(hi, chi);
    }
    setRange([lo, hi]);
    const stops = palette === 'arterial' ? ARTERIAL_STOPS : RAINBOW_STOPS;

    for (const s of [sv, cr]) {
      if (!s || !s.loaded) continue;
      applyStops(s.sliceLut, stops, lo, hi);
      for (const m of [s.longMapper, s.crossMapper]) {
        m.setColorByArrayName(field);
        m.setScalarRange(lo, hi);
      }
      const wp = cutaway ? s.wallCutPoly : s.wallFullPoly;
      if (wp) {
        const wField = wp.getPointData().getArrayByName(field) ? field : 'WSS_pa';
        s.wallMapper.setInputData(wp);
        s.wallMapper.setColorByArrayName(wField);
        s.wallMapper.setScalarRange(lo, hi);
      }
      s.wallActor.getProperty().setOpacity(wallOpacity);
      s.wallActor.setVisibility(showWall);
      s.longActor.setVisibility(showLong);
      s.crossActor.setVisibility(showCross);
      s.wallActor.getProperty().setEdgeVisibility(showEdges);
      s.longActor.getProperty().setEdgeVisibility(showEdges);
      if (s.animStream) updateStreamColors(s.animStream, clockRef.current, s.uBounds[0], s.uBounds[1], palette);
      s.streamActor.setVisibility(showStreams);
      s.grw.getRenderWindow().render();
    }
  }, [field, palette, showWall, wallOpacity, cutaway, showLong, showCross, showStreams, showEdges]);

  useEffect(() => {
    if (!svElRef.current || !crElRef.current) return;
    let disposed = false;
    const svObj = createScene(svElRef.current, [0.062, 0.044, 0.072]);
    const crObj = createScene(crElRef.current, [0.052, 0.048, 0.086]);
    svSceneRef.current = svObj.scene;
    crSceneRef.current = crObj.scene;

    let rafId = 0, lastTs = performance.now();
    const tick = (ts: number) => {
      if (disposed) return;
      const dt = Math.min((ts - lastTs) / 1000, 0.05); lastTs = ts;
      const st = stRef.current;
      if (st.playing && st.showStreams) {
        clockRef.current += dt;
        const sv = svSceneRef.current;
        const cr = crSceneRef.current;
        if (sv && sv.loaded && sv.animStream && st.viewMode !== 'crimson') {
          updateStreamColors(sv.animStream, clockRef.current, sv.uBounds[0], sv.uBounds[1], st.palette);
          sv.grw.getRenderWindow().render();
        }
        if (cr && cr.loaded && cr.animStream && st.viewMode !== 'simvascular') {
          updateStreamColors(cr.animStream, clockRef.current, cr.uBounds[0], cr.uBounds[1], st.palette);
          cr.grw.getRenderWindow().render();
        }
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      svObj.dispose();
      crObj.dispose();
      svSceneRef.current = null;
      crSceneRef.current = null;
    };
  }, []);

  useEffect(() => {
    const sv = svSceneRef.current;
    const cr = crSceneRef.current;
    setTimeout(() => {
      try { if (sv) { sv.grw.resize(); sv.grw.getRenderWindow().render(); } } catch {}
      try { if (cr) { cr.grw.resize(); cr.grw.getRenderWindow().render(); } } catch {}
    }, 30);
  }, [viewMode]);

  useEffect(() => {
    if (!result || !svSceneRef.current) return;
    let cancelled = false;
    (async () => {
      setMeshStatus(TRANSLATIONS[langRef.current].loadingVtp);
      try {
        const loadInto = async (s: SceneBundle, urls: { wall: string; slice_long: string; slice_cross: string; streamlines: string }) => {
          const [wb, lb, cb, sb] = await Promise.all([
            getVtp(urls.wall), getVtp(urls.slice_long), getVtp(urls.slice_cross), getVtp(urls.streamlines),
          ]);
          if (cancelled) return;
          const wallFullPoly = parseVtp(wb), longPoly = parseVtp(lb), crossPoly = parseVtp(cb);
          s.wallFullPoly = wallFullPoly;
          s.wallCutPoly = makeCutawayWall(wallFullPoly);
          s.longPoly = longPoly;
          s.longMapper.setInputData(longPoly);
          s.crossMapper.setInputData(crossPoly);
          const [uLo, uHi] = activeRange(longPoly, 'U_mag');
          s.uBounds = [uLo, uHi];
          const anim = buildAnimStreams(parseVtp(sb), result.metrics.kpis.diameter_m * 0.025);
          s.animStream = anim;
          s.streamMapper.setInputData(anim.poly);
          s.loaded = true;
        };

        const tasks: Promise<void>[] = [
          loadInto(svSceneRef.current!, {
            wall: result.urls.wall,
            slice_long: result.urls.slice_long,
            slice_cross: result.urls.slice_cross,
            streamlines: result.urls.streamlines,
          }),
        ];
        if (crSceneRef.current && result.urls.crimson_wall && result.urls.crimson_slice_long && result.urls.crimson_slice_cross && result.urls.crimson_streamlines) {
          tasks.push(
            loadInto(crSceneRef.current, {
              wall: result.urls.crimson_wall,
              slice_long: result.urls.crimson_slice_long,
              slice_cross: result.urls.crimson_slice_cross,
              streamlines: result.urls.crimson_streamlines,
            })
          );
        }
        await Promise.all(tasks);
        if (cancelled) return;
        syncVisuals();
        setCam('iso', result);
        setMeshStatus('');
      } catch (e) {
        if (!cancelled) setMeshStatus((e as Error).message);
      }
    })();
    return () => { cancelled = true; };
  }, [result, setCam, syncVisuals]);

  useEffect(() => {
    if (result && svSceneRef.current?.loaded) syncVisuals();
  }, [result, field, palette, showWall, wallOpacity, cutaway, showLong, showCross, showStreams, showEdges, syncVisuals]);

  const dec = Math.abs(range[1] - range[0]) < 1.2 ? 2 : 1;
  const svK = result?.metrics.kpis;
  const crK = result?.metrics.crimson_kpis;
  const gridClass = viewMode === 'simvascular' ? 'single-sv' : viewMode === 'crimson' ? 'single-cr' : '';

  return (
    <div className="viewer-shell">
      <div className={`dual-vtk-grid ${gridClass}`}>
        <div className={`vtk-pane ${viewMode === 'crimson' ? 'pane-hidden' : ''}`}>
          <div ref={svElRef} className="vtk-canvas" />
          {svK && (
            <div className="solver-pane-badge sv-badge">
              <span>🔵 SimVascular (svMultiPhysics)</span>
              <span>· WSSmax {svK.max_wss_pa}Pa · ΔP {svK.pressure_drop_mmhg}mmHg</span>
            </div>
          )}
        </div>
        <div className={`vtk-pane ${viewMode === 'simvascular' ? 'pane-hidden' : ''}`}>
          <div ref={crElRef} className="vtk-canvas" />
          {crK && (
            <div className="solver-pane-badge cr-badge">
              <span>🟣 CRIMSON (CRIMSONFlowsolver)</span>
              <span>· WSSmax {crK.max_wss_pa}Pa · ΔP {crK.pressure_drop_mmhg}mmHg</span>
            </div>
          )}
        </div>
      </div>

      <div className="viewer-toolbar">
        <button type="button" className={playing ? 'active' : ''} onClick={onTogglePlay}>
          {playing ? <Pause size={13} /> : <Play size={13} />} {playing ? t.pause : t.play}
        </button>
        <button type="button" className={cutaway ? 'active' : ''} onClick={onToggleCutaway}>
          <Scissors size={13} /> {cutaway ? t.fullPipeBtn : t.cutawayBtn}
        </button>
        <button type="button" onClick={() => setCam('iso', result)}><Box size={13} /> {t.camIso}</button>
        <button type="button" onClick={() => setCam('side', result)}><Layers size={13} /> {t.camSide}</button>
        <button type="button" onClick={() => setCam('inlet', result)}><Compass size={13} /> {t.camInlet}</button>
      </div>

      {result && (
        <div className="colorbars-stack">
          <div className="colorbar-card">
            <div className="colorbar-header"><span>{t.fields[field]}</span></div>
            <div className="colorbar-strip" style={{ background: palette === 'arterial' ? ARTERIAL_CSS : RAINBOW_CSS }} />
            <div className="colorbar-ticks">
              {[0, 0.25, 0.5, 0.75, 1].map((f) => <span key={f}>{(range[0] + (range[1] - range[0]) * f).toFixed(dec)}</span>)}
            </div>
          </div>
        </div>
      )}
      <div className="viewer-hint">{t.hint}</div>

      {(loading || meshStatus || !result) && (
        <div className="viewer-overlay">
          {loading ? (
            <div className="spinner-card"><div className="spinner" /><h3>{t.loadingCloud}</h3><p>{t.loadingDesc}</p></div>
          ) : meshStatus ? (
            <div className="spinner-card"><div className="spinner" /><h3>{meshStatus}</h3></div>
          ) : (
            <div className="spinner-card"><h3>{t.emptyTitle}</h3></div>
          )}
        </div>
      )}
    </div>
  );
};
