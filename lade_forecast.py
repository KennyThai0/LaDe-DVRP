"""Module dùng chung cho Notebook 03 và 03b: dựng tensor nhu cầu, tạo mẫu, baseline, đánh giá.
Bài 1 – LaDe-DVRP. Mọi hàm đều không rò rỉ thông tin tương lai."""
import numpy as np, pandas as pd
from scipy.stats import poisson
import lightgbm as lgb

FEATS = ["lag0","lag1","lag2","nb_lag0","cum_cell","cum_city","ratio_today","y_1d","y_7d","ha","cell_mean"]
LGB_F = FEATS + ["slot_tgt","dow","h"]

# ---------------------------------------------------------------- 1. tensor Y[c, d, s]
def build_panel(d, unit="grid", grid_m=1000, delta_min=30, day_start=7, day_end=19, min_cell_orders=100):
    """d: DataFrame của MỘT thành phố (lng, lat, accept_time, region_id).
    unit = 'grid' (ô vuông grid_m mét) hoặc 'region' (region_id của Cainiao)."""
    NS = (day_end - day_start) * 60 // delta_min
    lat0 = float(d.lat.mean())
    x = (d.lng - d.lng.min()).values * 111320 * np.cos(np.radians(lat0)); y = (d.lat - d.lat.min()).values * 110540
    if unit == "grid":
        key = (x // grid_m).astype(np.int64) * 100000 + (y // grid_m).astype(np.int64)
    else:
        key = d.region_id.values.astype(np.int64)
    mins = (d.accept_time - d.accept_time.dt.normalize()).dt.total_seconds().values / 60 - day_start * 60
    slot = np.floor(mins / delta_min).astype(int); inwin = (slot >= 0) & (slot < NS)
    cnt = pd.Series(key[inwin]).value_counts()
    keep = np.sort(cnt[cnt >= min_cell_orders].index.values)
    m = inwin & np.isin(key, keep)
    days = pd.date_range(d.accept_time.min().normalize(), d.accept_time.max().normalize(), freq="D")
    di = (d.accept_time.dt.normalize() - days[0]).dt.days.values
    ci = pd.Series(np.arange(len(keep)), index=keep)
    Y = np.zeros((len(keep), len(days), NS), np.float32)
    np.add.at(Y, (ci[key[m]].values, di[m], slot[m]), 1)
    valid = np.isin(days, d.accept_time.dt.normalize().unique())
    # toạ độ tâm của mỗi đơn vị (mét) để xác định lân cận
    cx = pd.Series(x[m]).groupby(key[m]).mean().reindex(keep).values
    cy = pd.Series(y[m]).groupby(key[m]).mean().reindex(keep).values
    info = dict(unit=unit if unit == "region" else f"grid{grid_m}m", delta_min=delta_min, cells=len(keep),
                days=int(valid.sum()), kept=float(m.sum() / len(d)),
                mean_per_cellslot=float(Y[:, valid].mean()), zero_share=float((Y[:, valid] == 0).mean()))
    return dict(Y=Y, valid=valid, days=days, xy=np.c_[cx, cy], info=info, unit=unit, grid_m=grid_m,
                keys=keep, origin=dict(lng_min=float(d.lng.min()), lat_min=float(d.lat.min()), lat0=lat0))


def cell_of(lng, lat, P):
    """Chỉ số ô dự báo (0..C−1) của các toạ độ (lng, lat) theo đúng lưới của panel P; −1 nếu ngoài các ô được giữ."""
    o = P["origin"]; lng = np.asarray(lng, float); lat = np.asarray(lat, float)
    x = (lng - o["lng_min"]) * 111320 * np.cos(np.radians(o["lat0"])); y = (lat - o["lat_min"]) * 110540
    key = (np.floor(x / P["grid_m"])).astype(np.int64) * 100000 + (np.floor(y / P["grid_m"])).astype(np.int64)
    pos = {k: i for i, k in enumerate(P["keys"])}
    return np.array([pos.get(int(k), -1) for k in key])

def neighbor_matrix(xy, unit, grid_m, k=4):
    """Ma trận lân cận nhị phân: lưới → 8 ô kề; region → k region gần nhất theo tâm."""
    D = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf)
    if unit == "grid":
        A = (D <= 1.5 * grid_m).astype(np.float32)
    else:
        A = np.zeros_like(D, dtype=np.float32); idx = np.argsort(D, 1)[:, :k]
        A[np.arange(len(D))[:, None], idx] = 1
    return A

def split_days(valid):
    vd = np.where(valid)[0]; n = len(vd)
    return vd[:int(.6 * n)], vd[int(.6 * n):int(.8 * n)], vd[int(.8 * n):]

# ---------------------------------------------------------------- 2. mẫu (vector hoá)
def make_samples(P, H=4, city=""):
    Y, valid, days = P["Y"], P["valid"], P["days"]; C, D, S = Y.shape
    tr, va, te = split_days(valid)
    part = np.full(D, "", object); part[tr] = "train"; part[va] = "val"; part[te] = "test"
    dow = pd.DatetimeIndex(days).dayofweek.values
    HA = np.zeros((C, 7, S), np.float32)
    for w in range(7):
        dd = tr[dow[tr] == w]
        if len(dd): HA[:, w] = Y[:, dd].mean(1)
    cum = Y.cumsum(2); cumcity = cum.sum(0)
    ref = cumcity[tr].mean(0) + 1e-6
    A = neighbor_matrix(P["xy"], P["unit"], P["grid_m"])
    NB = np.einsum("ij,jds->ids", A, Y)
    cmean = Y[:, tr].mean((1, 2))
    dv = np.where(valid)[0]
    prev1 = np.where((dv - 1 >= 0) & valid[np.clip(dv - 1, 0, None)], dv - 1, -1)
    prev7 = np.where((dv - 7 >= 0) & valid[np.clip(dv - 7, 0, None)], dv - 7, -1)
    out = []
    for h in range(1, H + 1):
        ts = np.arange(2, S - h)
        if len(ts) == 0: continue
        cc, dd_, tt = np.meshgrid(np.arange(C), np.arange(len(dv)), ts, indexing="ij")
        dabs = dv[dd_]; s = tt + h
        def lagday(prev):
            p = prev[dd_]; v = np.where(p >= 0, Y[cc, np.clip(p, 0, None), s], np.nan); return v
        f = dict(cell=cc, d=dabs, t=tt, h=np.full(cc.shape, h), y=Y[cc, dabs, s],
                 lag0=Y[cc, dabs, tt], lag1=Y[cc, dabs, tt - 1], lag2=Y[cc, dabs, tt - 2], nb_lag0=NB[cc, dabs, tt],
                 cum_cell=cum[cc, dabs, tt], cum_city=cumcity[dabs, tt], ratio_today=cumcity[dabs, tt] / ref[tt],
                 y_1d=lagday(prev1), y_7d=lagday(prev7), ha=HA[cc, dow[dabs], s], slot_tgt=s, dow=dow[dabs],
                 cell_mean=cmean[cc])
        out.append(pd.DataFrame({k: v.ravel() for k, v in f.items()}))
    S_ = pd.concat(out, ignore_index=True)
    fl = S_.select_dtypes("float64").columns; S_[fl] = S_[fl].astype("float32")
    S_["part"] = part[S_.d.values]; S_["city"] = city
    return S_

# ---------------------------------------------------------------- 3. mô hình
def baselines(S_):
    return {"Zero": np.zeros(len(S_), np.float32), "HA": S_.ha.values,
            "SN-1d": S_.y_1d.fillna(S_.ha).values, "SN-7d": S_.y_7d.fillna(S_.ha).values}

def glm_X(D, NS, H):
    F = D[FEATS].apply(lambda col: col.fillna(D["ha"])).fillna(0)
    X = np.log1p(np.nan_to_num(F.clip(lower=0).values.astype(np.float64), nan=0.0, posinf=0.0))
    ang = 2 * np.pi * D.slot_tgt.values / NS
    return np.c_[X, np.sin(ang), np.cos(ang), np.eye(7)[D.dow.values], np.eye(H)[D.h.values - 1]]

def fit_glm(S_, NS, H, seed=42, max_rows=1_500_000):
    from sklearn.linear_model import PoissonRegressor
    tr = np.where(S_.part == "train")[0]; va = (S_.part == "val").values
    tr = np.random.default_rng(seed).choice(tr, min(len(tr), max_rows), replace=False)
    best = None
    for a in [1e-4, 1e-3, 1e-2]:
        g = PoissonRegressor(alpha=a, max_iter=300).fit(glm_X(S_.iloc[tr], NS, H), S_.y.values[tr])
        iv = np.random.default_rng(seed).choice(np.where(va)[0], min(va.sum(), 500_000), replace=False)
        mae = np.abs(g.predict(glm_X(S_.iloc[iv], NS, H)) - S_.y.values[iv]).mean()
        if best is None or mae < best[0]: best = (mae, g)
    g = best[1]; out = np.empty(len(S_))
    for i in range(0, len(S_), 2_000_000):          # dự báo theo lô để tiết kiệm RAM
        out[i:i+2_000_000] = g.predict(glm_X(S_.iloc[i:i+2_000_000], NS, H))
    return out

def fit_lgb(S_, seed=42, max_rows=4_000_000, verbose=False):
    tr = np.where(S_.part == "train")[0]; va = (S_.part == "val").values
    tr = np.random.default_rng(seed).choice(tr, min(len(tr), max_rows), replace=False)
    params = dict(objective="poisson", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
                  feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, seed=seed, verbose=-1)
    dtr = lgb.Dataset(S_.iloc[tr][LGB_F], S_.y.values[tr], categorical_feature=["dow"])
    dva = lgb.Dataset(S_.loc[va, LGB_F], S_.y[va], reference=dtr)
    cb = [lgb.early_stopping(100, verbose=False)] + ([lgb.log_evaluation(200)] if verbose else [])
    m = lgb.train(params, dtr, 3000, valid_sets=[dva], callbacks=cb)
    return m.predict(S_[LGB_F], num_iteration=m.best_iteration), m

# ---------------------------------------------------------------- 4. đánh giá
def crps_poisson(mu, y, chunk=200_000):
    """CRPS chính xác cho dự báo Poisson(mu): Σ_k (F(k) − 1{y ≤ k})²."""
    mu = np.clip(np.asarray(mu, float), 1e-6, None); y = np.asarray(y, float); out = np.empty(len(y))
    for i in range(0, len(y), chunk):
        m, yy = mu[i:i + chunk], y[i:i + chunk]
        K = int(max(yy.max(), poisson.ppf(1 - 1e-6, m.max()))) + 1
        k = np.arange(K + 1)[None, :]
        F = poisson.cdf(k, m[:, None]); I = (yy[:, None] <= k)
        out[i:i + chunk] = ((F - I) ** 2).sum(1)
    return out

def pit_randomized(mu, y, seed=0):
    mu = np.clip(mu, 1e-6, None); v = np.random.default_rng(seed).random(len(y))
    return poisson.cdf(y - 1, mu) + v * poisson.pmf(y, mu)

def evaluate(mu, y):
    mu = np.clip(np.asarray(mu, float), 1e-6, None); y = np.asarray(y, float)
    med = poisson.ppf(.5, mu); lo, hi = poisson.ppf(.1, mu), poisson.ppf(.9, mu)
    pit = pit_randomized(mu, y); hist = np.histogram(pit, bins=10, range=(0, 1))[0] / len(pit)
    return dict(MAE_mean=np.abs(mu - y).mean(), MAE_median=np.abs(med - y).mean(),
                RMSE=np.sqrt(((mu - y) ** 2).mean()), WAPE=np.abs(mu - y).sum() / max(y.sum(), 1),
                CRPS=crps_poisson(mu, y).mean(), PIT_ECE=np.abs(hist - 0.1).sum() / 2,
                Cov80=np.mean((y >= lo) & (y <= hi)))

def eval_table(S_, preds, mask, by=("city",)):
    rows = []
    for key, g in S_[mask].groupby(list(by)):
        idx = g.index.values; key = key if isinstance(key, tuple) else (key,)
        for name, p in preds.items():
            rows.append({**dict(zip(by, key)), "model": name, **evaluate(p[idx], g.y.values)})
    T = pd.DataFrame(rows)
    for col in ["WAPE", "CRPS"]:      # skill so với HA (dương = tốt hơn HA)
        ref = T[T.model == "HA"].set_index(list(by))[col]
        T[f"Skill_{col}"] = 1 - T[col] / T.set_index(list(by)).index.map(ref).values
    return T
