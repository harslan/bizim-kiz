// Bizim Kız'ın beyni: küçük bir transformer, düz JavaScript. Sunucu yok, sen dokununca burada düşünüyor.
export async function yukle(cfg, dosya) {
  const s64 = atob((await (await fetch(dosya)).json()).w), b = Uint8Array.from(s64, c => c.charCodeAt(0)).buffer; let o = 0; const w = {};
  for (const [k, r, c] of cfg.sekil) {
    const s = new Float32Array(b.slice(o, o + 4 * r)); o += 4 * r;
    const q = new Int8Array(b, o, r * c); o += r * c;
    const a = new Float32Array(r * c); for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) a[i * c + j] = q[i * c + j] * s[i];
    w[k] = a;
  }
  return w;
}
const nrm = (x, s) => { let m = 0; for (const v of x) m += v * v; m = Math.sqrt(m / x.length + 1e-6); return x.map((v, i) => v / m * s[i]); };
const mul = (x, M, c) => { const y = new Float32Array(c); for (let i = 0; i < x.length; i++) { const v = x[i]; if (v) for (let j = 0, o = i * c; j < c; j++) y[j] += v * M[o + j]; } return y; };
const gelu = v => 0.5 * v * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (v + 0.044715 * v * v * v)));
export function adim(cfg, w, st, tok, pos) {            // bir harf okur, sonraki harfin puanlarını verir
  const { D, H, L } = cfg, d = D / H; let h = new Float32Array(D);
  for (let i = 0; i < D; i++) h[i] = w.e[tok * D + i] * 8 + w.p[pos * D + i] * 8;
  for (let n = 0; n < L; n++) {
    const z = mul(nrm(h, w['l1' + n]), w['q' + n], 3 * D), q = z.slice(0, D);
    (st[n] ||= { k: [], v: [] }).k.push(z.slice(D, 2 * D)); st[n].v.push(z.slice(2 * D));
    const out = new Float32Array(D);
    for (let e = 0; e < H; e++) {
      const s = st[n].k.map(k => { let t = 0; for (let i = e * d; i < (e + 1) * d; i++) t += q[i] * k[i]; return t / Math.sqrt(d); });
      const mx = Math.max(...s), p = s.map(v => Math.exp(v - mx)), sm = p.reduce((a, b) => a + b, 0);
      p.forEach((a, t) => { const v = st[n].v[t]; for (let i = e * d; i < (e + 1) * d; i++) out[i] += a / sm * v[i]; });
    }
    const a = mul(out, w['o' + n], D); for (let i = 0; i < D; i++) h[i] += a[i];
    const m = mul(mul(nrm(h, w['l2' + n]), w['u' + n], 4 * D).map(gelu), w['d' + n], D); for (let i = 0; i < D; i++) h[i] += m[i];
  }
  h = nrm(h, w.l); const V = cfg.harfler.length, y = new Float32Array(V);
  for (let v = 0; v < V; v++) { let t = 0; for (let i = 0; i < D; i++) t += h[i] * w.e[v * D + i]; y[v] = t; }
  return y;
}
export function soyle(cfg, w, isi = 0.8, rnd = Math.random) {
  const st = []; let tok = 0, s = '';
  for (let i = 0; i < cfg.T - 1; i++) {
    const y = adim(cfg, w, st, tok, i).map(v => v / isi), mx = Math.max(...y); let p = [...y].map(v => Math.exp(v - mx)), r = rnd() * p.reduce((a, b) => a + b, 0);
    tok = 0; while (tok < p.length - 1 && (r -= p[tok]) > 0) tok++;
    if (tok === 0) break; s += cfg.harfler[tok];
  }
  return s.trim();
}
