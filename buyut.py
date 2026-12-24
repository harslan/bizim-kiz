"""Bizim Kız'ı büyütür: anne.txt'yi okur, modeli sıfırdan eğitir, beş yaşını kaydeder.
Satır biçimi: "Cümle." ya da "Cümle. | söyleyenin adı". Çalıştır: pip install jax optax && python buyut.py"""
import base64, datetime, json, jax, jax.numpy as jnp, numpy as np, optax

S = [x for x in (l.split('|')[0].strip() for l in open('anne.txt', encoding='utf8')) if x]
assert all(len(x) <= 80 for x in S), 'Cümleler en çok 80 harf olsun.'
D, L, H, T, B = 96, 2, 4, 96, 32
harfler = ['\n'] + sorted(set(''.join(S))); no = {c: i for i, c in enumerate(harfler)}; V = len(harfler)
rng = np.random.default_rng(0)
YASLAR = [1, 22, 99, 317, min(4000, round(847 * len(S) / 85))]      # cümle arttıkça büyümesi uzar

def metin(): return np.array([no[c] for i in rng.permutation(len(S)) for c in S[i] + '\n'], np.int32)
def dogur(k):
    ks = iter(jax.random.split(k, 99)); n = lambda *s: jax.random.normal(next(ks), s) * .02
    return dict(e=n(V, D), p=n(T, D), b=[dict(q=n(D, 3*D), o=n(D, D), u=n(D, 4*D), d=n(4*D, D), l1=jnp.ones(D), l2=jnp.ones(D)) for _ in range(L)], l=jnp.ones(D))
norm = lambda x, s: x / jnp.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * s
maske = jnp.tril(jnp.ones((T, T), bool))
def dusun(P, x, key=None):
    t = x.shape[1]; h = P['e'][x] * 8 + P['p'][:t] * 8
    for i, b in enumerate(P['b']):
        r = lambda a: a.reshape(*a.shape[:2], H, D // H).swapaxes(1, 2)
        q, k, v = map(r, jnp.split(norm(h, b['l1']) @ b['q'], 3, -1))
        a = jax.nn.softmax(jnp.where(maske[:t, :t], q @ k.swapaxes(-1, -2) / np.sqrt(D // H), -1e9), -1)
        h = h + (a @ v).swapaxes(1, 2).reshape(h.shape) @ b['o']; h = h + jax.nn.gelu(norm(h, b['l2']) @ b['u']) @ b['d']
        if key is not None: h = h * jax.random.bernoulli(jax.random.fold_in(key, i), .9, h.shape) / .9
    return norm(h, P['l']) @ P['e'].T
P = dogur(jax.random.PRNGKey(0))
opt = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(lambda s: 3e-3 * jnp.minimum(1, (s + 1) / 100), weight_decay=.05)); O = opt.init(P)
hata = lambda P, x, k: optax.softmax_cross_entropy_with_integer_labels(dusun(P, x[:, :-1], k), x[:, 1:]).mean()
@jax.jit
def ogren(P, O, x, k):
    h, g = jax.value_and_grad(hata)(P, x, k); u, O = opt.update(g, O, P); return optax.apply_updates(P, u), O, h
puan = jax.jit(lambda P, x, i: dusun(P, x)[0, i])
def soyle(P, isi=.85):
    s = [0]
    while len(s) < T:
        x = np.zeros((1, T), np.int32); x[0, :len(s)] = s; p = np.asarray(puan(P, x, len(s) - 1), np.float64) / isi
        p = np.exp(p - p.max()); c = int(rng.choice(V, p=p / p.sum()))
        if c == 0: break
        s.append(c)
    return ''.join(harfler[c] for c in s[1:]).strip()
def kaydet(P, adim):
    w = {'e': P['e'], 'p': P['p'], 'l': P['l'], **{f'{k}{n}': b[k] for n, b in enumerate(P['b']) for k in ('q', 'o', 'u', 'd', 'l1', 'l2')}}
    ham, sekil = b'', []
    for k, a in w.items():
        a = np.atleast_2d(np.asarray(a, np.float32)); s = np.abs(a).max(1) / 127 + 1e-9
        sekil.append([k, *a.shape]); ham += s.astype('<f4').tobytes() + np.round(a / s[:, None]).astype(np.int8).tobytes()
    return base64.b64encode(ham).decode(), sekil

yaslar = []; key = jax.random.PRNGKey(1)
for i in range(YASLAR[-1]):
    if i % 50 == 0:
        M = metin()
        while len(M) < 4 * T: M = np.concatenate([M, metin()])
    j = rng.integers(0, len(M) - T - 1, B); P, O, h = ogren(P, O, np.stack([M[a:a + T + 1] for a in j]), jax.random.fold_in(key, i))
    if i + 1 in YASLAR:
        w, sekil = kaydet(P, i + 1); f = f'kiz-{len(yaslar)}.json'; json.dump({'w': w}, open(f, 'w')); yaslar.append({'adim': i + 1, 'dosya': f})
        print(i + 1, round(float(h), 2), '|', soyle(P, .8), flush=True)
json.dump({'harfler': ''.join(harfler), 'D': D, 'H': H, 'L': L, 'T': T, 'sekil': sekil, 'yaslar': yaslar, 'sayi': int(sum(a.size for a in jax.tree.leaves(P)))}, open('kiz.json', 'w', encoding='utf8'), ensure_ascii=False)
g = json.load(open('gunluk.json', encoding='utf8')); b = datetime.date.today(); AY = 'Ocak Şubat Mart Nisan Mayıs Haziran Temmuz Ağustos Eylül Ekim Kasım Aralık'.split()
g.append({'gun': (b - datetime.date(2026, 12, 24)).days + 1, 'tarih': f'{b.day} {AY[b.month - 1]} {b.year}', 'cumle': len(S), 'soz': soyle(P)})
json.dump(g, open('gunluk.json', 'w', encoding='utf8'), ensure_ascii=False, indent=1); print('ilk sözü:', g[-1]['soz'])
