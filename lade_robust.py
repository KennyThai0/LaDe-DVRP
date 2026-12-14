"""Module cho Notebook 07 (B2): kiểm tra độ bền của kết quả dự báo theo góp ý phản biện.
- HA cuộn (rolling HA) thay cho HA cố định trên tập train;
- LightGBM có offset log(HA + 0,1) (init_score) và đầu ra Negative Binomial (r ước lượng hợp lý cực đại trên tập val);
- PIT-ECE, độ phủ ngẫu nhiên hoá (Cov80 theo PIT), kiểm định t theo khối ngày, TOST tương đương, Holm, bootstrap Bonferroni.
v1 – 2026-12-11.
"""
import numpy as np, pandas as pd
from scipy.stats import nbinom, poisson, ttest_1samp, t as tdist
from scipy.optimize import minimize_scalar

import lade_forecast as LF
import lade_stgnn as G

OFF_EPS = 0.1


# ------------------------------------------------------------------ 1. HA cuộn
def rolling_ha(P, S_, weeks=4, days=None):
    """HA cuộn cho từng mẫu (cell, d, slot_tgt):
    - weeks > 0: trung bình cùng khung, cùng thứ, `weeks` tuần gần nhất TRƯỚC ngày d (chỉ ngày hợp lệ);
    - days > 0 : trung bình cùng khung của `days` ngày hợp lệ gần nhất trước d (mọi thứ trong tuần).
    Chỉ dùng thông tin trước ngày dự báo → không rò rỉ. Thiếu dữ liệu → dùng HA cố định."""
    Y, valid = P["Y"], P["valid"]; C, D, S = Y.shape
    acc = np.zeros((C, D, S), np.float32); cnt = np.zeros(D, np.float32)
    if days:
        vd = np.where(valid)[0]
        for i, d in enumerate(vd):
            prev = vd[max(0, i - days):i]
            if len(prev): acc[:, d] = Y[:, prev].mean(1); cnt[d] = len(prev)
    else:
        for d in range(D):
            prev = [d - 7 * k for k in range(1, weeks + 1) if d - 7 * k >= 0 and valid[d - 7 * k]]
            if prev: acc[:, d] = Y[:, prev].mean(1); cnt[d] = len(prev)
    c, d, s = S_.cell.values, S_.d.values, S_.slot_tgt.values
    out = acc[c, d, s]
    return np.where(cnt[d] > 0, out, S_.ha.values).astype(np.float32)


# ------------------------------------------------------------------ 2. LightGBM có offset + NegBin
def fit_lgb_offset(S_, seed=42, max_rows=4_000_000, params=None, offset=True):
    """LightGBM mục tiêu Poisson; offset=True: init_score = log(HA + 0,1) nên cây chỉ học hệ số hiệu chỉnh quanh HA
    (cùng cấu trúc với NB-Nowcast). Trả về (μ cho mọi hàng của S_, model, best_iter, val_deviance)."""
    import lightgbm as lgb
    p = dict(objective="poisson", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
             feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, seed=seed, verbose=-1)
    if params: p.update(params)
    tr = np.where(S_.part == "train")[0]; va = np.where(S_.part == "val")[0]
    tr = np.random.default_rng(seed).choice(tr, min(len(tr), max_rows), replace=False)
    off = np.log(S_.ha.values.astype(np.float64) + OFF_EPS)
    dtr = lgb.Dataset(S_.iloc[tr][LF.LGB_F], S_.y.values[tr], categorical_feature=["dow"],
                      init_score=off[tr] if offset else None)
    dva = lgb.Dataset(S_.iloc[va][LF.LGB_F], S_.y.values[va], reference=dtr, init_score=off[va] if offset else None)
    m = lgb.train(p, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    mu = np.empty(len(S_))
    for i in range(0, len(S_), 2_000_000):
        raw = m.predict(S_.iloc[i:i + 2_000_000][LF.LGB_F], num_iteration=m.best_iteration, raw_score=True)
        mu[i:i + 2_000_000] = np.exp(raw + (off[i:i + 2_000_000] if offset else 0.0))
    y = S_.y.values[va]; mv = np.clip(mu[va], 1e-6, None)
    dev = 2 * np.mean(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mv), 0) - (y - mv))
    return mu, m, int(m.best_iteration), float(dev)


def tune_lgb(S_, grid, seed=42, max_rows=2_000_000, offset=True):
    """Tìm siêu tham số trên tập val (Poisson deviance). grid: list các dict tham số. Trả về bảng kết quả, tham số tốt nhất."""
    rows = []
    for g in grid:
        _, _, it, dev = fit_lgb_offset(S_, seed, max_rows, g, offset)
        rows.append({**g, "best_iter": it, "val_deviance": dev}); print("   ", g, "→ dev", round(dev, 5), "iter", it)
    T = pd.DataFrame(rows).sort_values("val_deviance")
    best = {k: T.iloc[0][k] for k in grid[0]}
    best = {k: (int(v) if float(v).is_integer() else float(v)) for k, v in best.items()}
    return T, best


def fit_nb_r(mu, y, by=None):
    """Ước lượng r (NegBin, Var = μ + μ²/r) bằng hợp lý cực đại với μ cố định; theo nhóm `by` (ví dụ thành phố)."""
    mu = np.clip(np.asarray(mu, float), 1e-6, None); y = np.asarray(y, float)
    def one(m, yy):
        f = lambda lr: -nbinom.logpmf(yy, np.exp(lr), np.exp(lr) / (np.exp(lr) + m)).sum()
        return float(np.exp(minimize_scalar(f, bounds=(-3, 8), method="bounded").x))
    if by is None: return one(mu, y)
    by = np.asarray(by); return {g: one(mu[by == g], y[by == g]) for g in np.unique(by)}


# ------------------------------------------------------------------ 3. chỉ số hiệu chuẩn
def pit(mu, y, r=None, seed=0):
    mu = np.clip(np.asarray(mu, float), 1e-6, None); y = np.asarray(y, float); v = np.random.default_rng(seed).random(len(y))
    if r is None or np.isinf(r).all(): return poisson.cdf(y - 1, mu) + v * poisson.pmf(y, mu)
    p = r / (r + mu); return nbinom.cdf(y - 1, r, p) + v * nbinom.pmf(y, r, p)


def pit_ece(u, bins=10):
    """PIT-ECE = ½ Σ_b |tần suất PIT trong bin b − 1/B| (tổng biến phân giữa histogram PIT và phân phối đều)."""
    h = np.histogram(u, bins=bins, range=(0, 1))[0] / len(u); return float(np.abs(h - 1 / bins).sum() / 2)


def cov80_rand(u):
    """Độ phủ 80% ngẫu nhiên hoá: tỷ lệ PIT ∈ [0,1; 0,9]. Với biến đếm, khoảng [q0,1; q0,9] trên số nguyên luôn phủ
    quá mức (≥ 80%) do tính rời rạc; PIT ngẫu nhiên hoá loại bỏ hiệu ứng này (bằng 0,80 nếu hiệu chuẩn hoàn hảo)."""
    return float(np.mean((u >= .1) & (u <= .9)))


def crps(mu, y, r=None):
    if r is None: return LF.crps_poisson(mu, y)
    return G.crps_dist(np.asarray(mu, float), np.asarray(r, float), np.asarray(y, float))


# ------------------------------------------------------------------ 4. kiểm định
def tost(dd, margin):
    """TOST trên chênh lệch theo ngày dd (A − B) với biên tương đương ±margin. Trả về p_TOST (tương đương nếu < α)."""
    dd = np.asarray(dd, float); n = len(dd); m = dd.mean(); se = dd.std(ddof=1) / np.sqrt(n)
    p_lo = 1 - tdist.cdf((m + margin) / se, n - 1)       # H0: diff ≤ −margin
    p_hi = tdist.cdf((m - margin) / se, n - 1)           # H0: diff ≥ +margin
    return float(max(p_lo, p_hi))


def compare(M, A, B, margin_pct=(1.0, 2.0), n_boot=1000, alpha=0.05, seed=0):
    """So sánh mô hình A với B theo từng thành phố.
    A, B: dict(name, kind='nb'|'poisson', cols=[(mu_col, r_col|None), ...]) — nhiều cột = nhiều seed (CRPS lấy trung bình,
    PIT-ECE lấy trung bình các seed).
    Trả về bảng: ΔCRPS%, t-test khối ngày (Holm theo thành phố), TOST với biên ±margin% CRPS của B,
    chênh PIT-ECE và Cov80 ngẫu nhiên hoá, CI bootstrap theo khối ngày với mức Bonferroni (1 − α/số thành phố)."""
    rng = np.random.default_rng(seed); rows = []; cities = sorted(M.city.unique()); lvl = alpha / len(cities)
    def stats(spec, g):
        y = g.y.values; cr, pits = [], []
        for mu_c, r_c in spec["cols"]:
            r = g[r_c].values if r_c else None
            cr.append(crps(g[mu_c].values, y, r)); pits.append(pit(g[mu_c].values, y, r, seed=len(pits)))
        return np.mean(cr, 0), pits
    for c in cities:
        g = M[M.city == c]; days = g.d.values; ud = np.unique(days)
        ca, pa = stats(A, g); cb, pb = stats(B, g)
        dd = pd.Series(ca - cb).groupby(days).mean().values; tt = ttest_1samp(dd, 0.0)
        row = {"city": c, "A": A["name"], "B": B["name"], "CRPS_A": ca.mean(), "CRPS_B": cb.mean(),
               "Δ%": 100 * (ca.mean() / cb.mean() - 1), "p_t": tt.pvalue, "n_days": len(ud)}
        for mg in margin_pct: row[f"p_TOST±{mg}%"] = tost(dd, mg / 100 * cb.mean())
        ea = np.mean([pit_ece(u) for u in pa]); eb = np.mean([pit_ece(u) for u in pb])
        row.update(PIT_ECE_A=ea, PIT_ECE_B=eb, Cov80r_A=np.mean([cov80_rand(u) for u in pa]),
                   Cov80r_B=np.mean([cov80_rand(u) for u in pb]))
        idx = {d: np.where(days == d)[0] for d in ud}; diffs = []
        for _ in range(n_boot):
            ii = np.concatenate([idx[d] for d in rng.choice(ud, len(ud))])
            diffs.append(np.mean([pit_ece(u[ii]) for u in pa]) - np.mean([pit_ece(u[ii]) for u in pb]))
        lo, hi = np.percentile(diffs, [100 * lvl / 2, 100 * (1 - lvl / 2)])
        row.update(ΔPIT_ECE=ea - eb, PIT_CI_lo=lo, PIT_CI_hi=hi,
                   PIT_kết_luận="A hiệu chuẩn tốt hơn" if hi < 0 else ("A kém hơn" if lo > 0 else "không khác biệt"))
        rows.append(row)
    T = pd.DataFrame(rows); T["p_holm"] = G.holm(T.p_t.values)
    for mg in margin_pct: T[f"p_TOST±{mg}%_holm"] = G.holm(T[f"p_TOST±{mg}%"].values)
    T["CRPS_kết_luận"] = np.select(
        [(T.p_holm < alpha) & (T["Δ%"] < 0), (T.p_holm < alpha) & (T["Δ%"] > 0), T[f"p_TOST±{margin_pct[-1]}%_holm"] < alpha],
        ["A tốt hơn", "A kém hơn", f"tương đương (±{margin_pct[-1]}%)"], "không kết luận")
    return T


def seed_ci(values):
    """Trung bình và khoảng tin cậy 95% (t) qua các seed."""
    v = np.asarray(values, float); n = len(v); m = v.mean()
    if n < 2: return m, np.nan, np.nan
    h = tdist.ppf(.975, n - 1) * v.std(ddof=1) / np.sqrt(n); return m, m - h, m + h
