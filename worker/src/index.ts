export interface Env {
  SV_BLOOD_KV: KVNamespace;
  RATE_LIMIT_KV: KVNamespace;
  COMPUTE_BASE_URL?: string;
  COMPUTE_AUTH_TOKEN?: string;
  ALLOWED_ORIGIN: string;
  MAX_RUNS_PER_IP_PER_HOUR: string;
  ASSETS?: Fetcher;
}

interface BloodSimParams {
  geometry: 'stenosis' | 'aneurysm' | 'curved' | 'tandem' | 'coarctation' | 's_bend' | 'eccentric_sac' | 'fusiform_dissection' | 'coronary_bridge' | 'post_stenotic_sac' | 'wavy_tortuous' | 'carotid_sinus_bulb' | 'triple_tandem_serial' | 'subclavian_steal_arch' | 'bilobed_hourglass_aneurysm' | 'carotid_web_shelf' | 'fmd_string_of_beads' | 'popliteal_entrapment_bend' | 'graft_anastomosis_hood' | 'renal_ostial_plaque' | 'av_fistula_swing_segment';
  diameter_mm: number;
  severity_pct: number;
  flow_ml_min: number;
  rheology: 'carreau_yasuda' | 'newtonian';
  distal_bp_mmhg: number;
}

const VALID_FILES = new Set([
  'wall.vtp',
  'slice_long.vtp',
  'slice_cross.vtp',
  'streamlines.vtp',
  'crimson_wall.vtp',
  'crimson_slice_long.vtp',
  'crimson_slice_cross.vtp',
  'crimson_streamlines.vtp',
  'metrics.json',
]);

function corsHeaders(env: Env): Record<string, string> {
  return {
    'Access-Control-Allow-Origin': env.ALLOWED_ORIGIN || '*',
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization',
  };
}

function jsonResp(data: unknown, status: number, env: Env): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json; charset=utf-8', ...corsHeaders(env) },
  });
}

function normalize(raw: Partial<BloodSimParams>): BloodSimParams {
  const gRaw = String(raw.geometry ?? 'stenosis').toLowerCase().trim();
  const geometry: BloodSimParams['geometry'] =
    gRaw === 'aneurysm'
      ? 'aneurysm'
      : gRaw === 'curved'
        ? 'curved'
        : gRaw === 'tandem'
          ? 'tandem'
          : gRaw === 'coarctation'
            ? 'coarctation'
            : gRaw === 's_bend'
              ? 's_bend'
              : gRaw === 'eccentric_sac'
                ? 'eccentric_sac'
                : gRaw === 'fusiform_dissection'
                  ? 'fusiform_dissection'
                  : gRaw === 'coronary_bridge'
                    ? 'coronary_bridge'
                    : gRaw === 'post_stenotic_sac'
                      ? 'post_stenotic_sac'
                      : gRaw === 'wavy_tortuous'
                        ? 'wavy_tortuous'
                        : gRaw === 'carotid_sinus_bulb'
                          ? 'carotid_sinus_bulb'
                          : gRaw === 'triple_tandem_serial'
                            ? 'triple_tandem_serial'
                            : gRaw === 'subclavian_steal_arch'
                              ? 'subclavian_steal_arch'
                              : gRaw === 'bilobed_hourglass_aneurysm'
                                ? 'bilobed_hourglass_aneurysm'
                                : gRaw === 'carotid_web_shelf'
                                  ? 'carotid_web_shelf'
                                  : gRaw === 'fmd_string_of_beads'
                                    ? 'fmd_string_of_beads'
                                    : gRaw === 'popliteal_entrapment_bend'
                                      ? 'popliteal_entrapment_bend'
                                      : gRaw === 'graft_anastomosis_hood'
                                        ? 'graft_anastomosis_hood'
                                        : gRaw === 'renal_ostial_plaque'
                                          ? 'renal_ostial_plaque'
                                          : gRaw === 'av_fistula_swing_segment'
                                            ? 'av_fistula_swing_segment'
                                            : 'stenosis';
  const diameter_mm = Number(Math.min(Math.max(Number(raw.diameter_mm ?? 6.5), 2.5), 25.0).toFixed(1));
  const maxSev = geometry === 'aneurysm' || geometry === 'eccentric_sac' || geometry === 'fusiform_dissection' || geometry === 'bilobed_hourglass_aneurysm' ? 90 : 75;
  const severity_pct = Number(Math.min(Math.max(Number(raw.severity_pct ?? 55), 0), maxSev).toFixed(0));
  const flow_ml_min = Number(Math.min(Math.max(Number(raw.flow_ml_min ?? 400), 20), 6000).toFixed(0));
  const rRaw = String(raw.rheology ?? 'carreau_yasuda').toLowerCase().trim();
  const rheology: BloodSimParams['rheology'] = rRaw === 'newtonian' ? 'newtonian' : 'carreau_yasuda';
  const distal_bp_mmhg = Number(Math.min(Math.max(Number(raw.distal_bp_mmhg ?? 85), 40), 150).toFixed(0));
  return { geometry, diameter_mm, severity_pct, flow_ml_min, rheology, distal_bp_mmhg };
}

async function caseKeyOf(p: BloodSimParams): Promise<string> {
  const canonical =
    `svcr2|g=${p.geometry}|d=${p.diameter_mm.toFixed(1)}|s=${p.severity_pct.toFixed(0)}|` +
    `q=${p.flow_ml_min.toFixed(0)}|rh=${p.rheology}|bp=${p.distal_bp_mmhg.toFixed(0)}`;
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(canonical));
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('')
    .slice(0, 16);
}

function buildUrls(caseKey: string) {
  return {
    wall: `/api/results/${caseKey}/wall.vtp`,
    slice_long: `/api/results/${caseKey}/slice_long.vtp`,
    slice_cross: `/api/results/${caseKey}/slice_cross.vtp`,
    streamlines: `/api/results/${caseKey}/streamlines.vtp`,
    crimson_wall: `/api/results/${caseKey}/crimson_wall.vtp`,
    crimson_slice_long: `/api/results/${caseKey}/crimson_slice_long.vtp`,
    crimson_slice_cross: `/api/results/${caseKey}/crimson_slice_cross.vtp`,
    crimson_streamlines: `/api/results/${caseKey}/crimson_streamlines.vtp`,
    metrics: `/api/results/${caseKey}/metrics.json`,
  };
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: corsHeaders(env) });
    }

    const url = new URL(request.url);
    const path = url.pathname;

    if (!path.startsWith('/api/')) {
      if (env.ASSETS) return env.ASSETS.fetch(request);
      return new Response('Not Found', { status: 404 });
    }

    if (path === '/api/health') {
      return jsonResp(
        {
          status: 'ok',
          service: 'simvascular-blood-cloud',
          solvers: ['SimVascular svMultiPhysics 1.0', 'CRIMSON Flowsolver'],
          compute_configured: Boolean(env.COMPUTE_BASE_URL),
        },
        200,
        env
      );
    }

    if (path === '/api/cases' && request.method === 'GET') {
      const raw = await env.SV_BLOOD_KV.get('index:cases');
      const kvList: Array<{ case_key: string }> = raw ? JSON.parse(raw) : [];
      let staticList: Array<{ case_key: string }> = [];
      if (env.ASSETS) {
        try {
          const sr = await env.ASSETS.fetch(new Request(new URL('/precomputed/index.json', request.url)));
          if (sr.ok) staticList = (await sr.json()) as Array<{ case_key: string }>;
        } catch {}
      }
      const seen = new Set(staticList.map((x) => x.case_key));
      return jsonResp({ cases: [...staticList, ...kvList.filter((x) => !seen.has(x.case_key))] }, 200, env);
    }

    const resMatch = path.match(/^\/api\/results\/([a-f0-9]{16})\/([a-z0-9_.-]+)$/);
    if (resMatch && (request.method === 'GET' || request.method === 'HEAD')) {
      const [, caseKey, fname] = resMatch;
      if (!VALID_FILES.has(fname)) return jsonResp({ error: 'Invalid file' }, 400, env);
      let val = await env.SV_BLOOD_KV.get(`case:${caseKey}:${fname}`);
      if (!val && env.ASSETS) {
        try {
          const ar = await env.ASSETS.fetch(new Request(new URL(`/precomputed/${caseKey}/${fname}`, request.url)));
          if (ar.ok) val = await ar.text();
        } catch {}
      }
      if (!val) return jsonResp({ error: 'Not found in KV or Edge Assets' }, 404, env);
      const ct = fname.endsWith('.json') ? 'application/json; charset=utf-8' : 'application/xml; charset=utf-8';
      return new Response(request.method === 'HEAD' ? null : val, {
        status: 200,
        headers: { 'Content-Type': ct, 'Cache-Control': 'public, max-age=31536000, immutable', ...corsHeaders(env) },
      });
    }

    if (path === '/api/simulate' && request.method === 'POST') {
      let body: Partial<BloodSimParams> & { force?: boolean } = {};
      try {
        body = (await request.json()) as Partial<BloodSimParams> & { force?: boolean };
      } catch {
        return jsonResp({ error: 'Invalid JSON body' }, 400, env);
      }

      const params = normalize(body);
      const caseKey = await caseKeyOf(params);

      if (!body.force) {
        let cachedRaw = await env.SV_BLOOD_KV.get(`case:${caseKey}:metrics.json`);
        if (!cachedRaw && env.ASSETS) {
          try {
            const ar = await env.ASSETS.fetch(new Request(new URL(`/precomputed/${caseKey}/metrics.json`, request.url)));
            if (ar.ok) cachedRaw = await ar.text();
          } catch {}
        }
        if (cachedRaw) {
          return jsonResp(
            {
              status: 'ok',
              cached: true,
              backend: 'cloudflare-kv-cache',
              case_key: caseKey,
              metrics: JSON.parse(cachedRaw),
              urls: buildUrls(caseKey),
            },
            200,
            env
          );
        }
      }

      if (!env.COMPUTE_BASE_URL) return jsonResp({ error: 'COMPUTE_BASE_URL missing' }, 503, env);

      const ip = request.headers.get('CF-Connecting-IP') || 'anon';
      const hourBucket = Math.floor(Date.now() / 3600000);
      const rlKey = `rl:svcr:${ip}:${hourBucket}`;
      const limit = Math.max(1, parseInt(env.MAX_RUNS_PER_IP_PER_HOUR || '30', 10));
      const used = parseInt((await env.RATE_LIMIT_KV.get(rlKey)) || '0', 10);
      if (used >= limit) return jsonResp({ error: `Hourly cloud quota reached (${limit}/hr).` }, 429, env);

      const base = env.COMPUTE_BASE_URL.replace(/\/$/, '');
      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      if (env.COMPUTE_AUTH_TOKEN) headers['Authorization'] = `Bearer ${env.COMPUTE_AUTH_TOKEN}`;

      const modalRes = await fetch(`${base}/simulate`, {
        method: 'POST',
        headers,
        body: JSON.stringify(params),
      });
      if (!modalRes.ok) {
        const errText = await modalRes.text();
        return jsonResp({ error: `Cloud Dual-Solver failed (${modalRes.status}): ${errText.slice(0, 600)}` }, 502, env);
      }

      const payload = (await modalRes.json()) as {
        metrics: { case_key?: string } & Record<string, unknown>;
        files_content: Record<string, string>;
      };

      try {
        const writes: Promise<void>[] = [
          env.SV_BLOOD_KV.put(`case:${caseKey}:metrics.json`, JSON.stringify(payload.metrics)),
        ];
        for (const [fname, content] of Object.entries(payload.files_content || {})) {
          if (VALID_FILES.has(fname) && content) {
            writes.push(env.SV_BLOOD_KV.put(`case:${caseKey}:${fname}`, content));
          }
        }
        await Promise.all(writes);

        const idxRaw = await env.SV_BLOOD_KV.get('index:cases');
        const idxList: Array<{ case_key: string; crimson_kpis?: unknown }> = idxRaw ? JSON.parse(idxRaw) : [];
        const updated = [
          payload.metrics as { case_key: string; crimson_kpis?: unknown },
          ...idxList.filter((x) => x.case_key !== caseKey && Boolean(x.crimson_kpis)),
        ].slice(0, 48);
        await env.SV_BLOOD_KV.put('index:cases', JSON.stringify(updated));
        await env.RATE_LIMIT_KV.put(rlKey, String(used + 1), { expirationTtl: 3900 });
      } catch {}

      return jsonResp(
        {
          status: 'ok',
          cached: false,
          backend: 'modal-simvascular-and-crimson-12core',
          case_key: caseKey,
          metrics: payload.metrics,
          urls: buildUrls(caseKey),
        },
        200,
        env
      );
    }

    return jsonResp({ error: 'Not found' }, 404, env);
  },
};
