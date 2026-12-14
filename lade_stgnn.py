"""Module cho Notebook 04 — mô hình đề xuất ST-GNN với đầu ra Negative Binomial (Bài 1, RQ2).
Dùng chung bộ đặc trưng của lade_forecast.make_samples (không rò rỉ thông tin tương lai), sau đó
xếp mẫu thành tensor [K mẫu (d, t, h), C nút, F đặc trưng] trên đồ thị không gian của từng thành phố.
"""
import math, time, copy
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as Fnn
from scipy.stats import nbinom, poisson

import lade_forecast as LF

INTRADAY = ["lag0", "lag1", "lag2", "nb_lag0", "cum_cell", "cum_city", "ratio_today"]   # tín hiệu trong ngày
HIST = ["y_1d", "y_7d", "ha", "cell_mean"]                                             # tín hiệu lịch sử


# ------------------------------------------------------------------ 1. dữ liệu dạng đồ thị
def norm_adj(A):
    """Â = D^-1/2 (A + I) D^-1/2."""
    A = A + np.eye(len(A), dtype=np.float32)
    d = 1 / np.sqrt(A.sum(1)); return (A * d[:, None] * d[None, :]).astype(np.float32)


def node_features(S_, use_intraday=True, H=None, NS=None):
    """Biến đổi đặc trưng của từng hàng thành vector đầu vào của nút (đã chuẩn hoá thô)."""
    cols = (INTRADAY if use_intraday else []) + HIST
    X = S_[cols].copy()
    X["y_1d"] = X.y_1d.fillna(S_.ha); X["y_7d"] = X.y_7d.fillna(S_.ha)
    X = np.log1p(np.nan_to_num(X.clip(lower=0).values.astype(np.float32), nan=0.0, posinf=0.0))
    ang = 2 * np.pi * S_.slot_tgt.values / NS
    oh_dow = np.eye(7, dtype=np.float32)[S_.dow.values]
    oh_h = np.eye(H, dtype=np.float32)[S_.h.values - 1]
    return np.c_[X, np.sin(ang), np.cos(ang), oh_dow, oh_h].astype(np.float32)


class CityGraphData:
    """Gói dữ liệu một thành phố: X [K, C, F], y [K, C], ha [K, C], meta (d, t, h, part) cho K mẫu."""
    def __init__(self, city, P, S_, H, NS, use_intraday=True):
        self.city = city; C = P["Y"].shape[0]
        S_ = S_.sort_values(["d", "t", "h", "cell"]).reset_index(drop=True)
        K = len(S_) // C; assert K * C == len(S_), "mỗi (d, t, h) phải đủ C nút"
        F = node_features(S_, use_intraday, H, NS)
        self.X = torch.from_numpy(F.reshape(K, C, -1))
        self.y = torch.from_numpy(S_.y.values.astype(np.float32).reshape(K, C))
        self.ha = S_.ha.values.astype(np.float32).reshape(K, C)
        self.OFF = torch.from_numpy(np.log(self.ha + 0.1))     # offset log(HA + 0,1): mô hình học hệ số hiệu chỉnh quanh HA
        meta = S_.iloc[::C][["d", "t", "h", "part"]].reset_index(drop=True); self.meta = meta
        self.A = torch.from_numpy(norm_adj(LF.neighbor_matrix(P["xy"], P["unit"], P["grid_m"])))
        self.I = torch.eye(C)
        self.idx = {p: np.where(meta.part.values == p)[0] for p in ["train", "val", "test"]}
        self.rows = S_[["cell", "d", "t", "h", "y"]]   # để ghép lại với kết quả baseline


# ------------------------------------------------------------------ 2. mô hình
class GraphBlock(nn.Module):
    """H' = LN(H + ReLU(H W_self + Â H W_nb)) — một lớp GCN có kết nối tắt."""
    def __init__(self, d, dropout):
        super().__init__(); self.ws = nn.Linear(d, d); self.wn = nn.Linear(d, d, bias=False)
        self.ln = nn.LayerNorm(d); self.dp = nn.Dropout(dropout)
    def forward(self, h, A):
        return self.ln(h + self.dp(Fnn.relu(self.ws(h) + torch.einsum("ij,bjd->bid", A, self.wn(h)))))


class STGNN_NB(nn.Module):
    """Mã hoá đặc trưng nút → L lớp GCN → đầu ra (log μ, log r) của phân phối NegBin (hoặc chỉ log μ nếu Poisson)."""
    def __init__(self, f_in, d=64, layers=2, dropout=0.1, head="nb", offset=True):
        super().__init__(); self.head = head; self.offset = offset
        self.enc = nn.Sequential(nn.Linear(f_in, d), nn.ReLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([GraphBlock(d, dropout) for _ in range(layers)])
        self.out = nn.Linear(d, 2 if head == "nb" else 1)
    def forward(self, x, A, off=None):
        h = self.enc(x)
        for b in self.blocks: h = b(h, A)
        o = self.out(h)
        if self.offset and off is not None:      # log μ = log(HA + 0,1) + g(x): học phần hiệu chỉnh so với HA
            mu = torch.exp(torch.clamp(off + o[..., 0], max=12)) + 1e-4
        else:
            mu = Fnn.softplus(o[..., 0]) + 1e-4
        r = Fnn.softplus(o[..., 1]) + 1e-2 if self.head == "nb" else None
        return mu, r


def nll(y, mu, r):
    if r is None:                                   # Poisson
        return (mu - y * torch.log(mu) + torch.lgamma(y + 1)).mean()
    return -(torch.lgamma(y + r) - torch.lgamma(r) - torch.lgamma(y + 1)
             + r * torch.log(r / (r + mu)) + y * torch.log(mu / (r + mu))).mean()


# ------------------------------------------------------------------ 3. huấn luyện
def train_model(datas, f_in, head="nb", use_graph=True, offset=True, d=64, layers=2, dropout=0.1, lr=1e-3,
                epochs=60, patience=8, batch=32, seed=42, device="cpu", verbose=True):
    """Huấn luyện một mô hình chung trên nhiều thành phố (mỗi batch thuộc một thành phố)."""
    torch.manual_seed(seed); np.random.seed(seed)
    m = STGNN_NB(f_in, d, layers, dropout, head, offset).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, bad = np.inf, None, 0
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        m.train(); t0 = time.time(); tl = []
        jobs = [(k, idx) for k, D in enumerate(datas)
                for idx in np.array_split(rng.permutation(D.idx["train"]), max(1, len(D.idx["train"]) // batch))]
        rng.shuffle(jobs)
        for k, idx in jobs:
            D = datas[k]; A = (D.A if use_graph else D.I).to(device)
            mu, r = m(D.X[idx].to(device), A, D.OFF[idx].to(device)); loss = nll(D.y[idx].to(device), mu, r)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
            tl.append(loss.item())
        vl = np.mean([evaluate_nll(m, D, "val", use_graph, device) for D in datas])
        if verbose: print(f"  epoch {ep:02d}  train {np.mean(tl):.4f}  val {vl:.4f}  ({time.time()-t0:.0f}s)")
        if vl < best - 1e-4: best, best_state, bad = vl, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= patience: break
    m.load_state_dict(best_state); m.eval(); return m


@torch.no_grad()
def evaluate_nll(m, D, part, use_graph, device):
    m.eval(); A = (D.A if use_graph else D.I).to(device); out = []
    for idx in np.array_split(D.idx[part], max(1, len(D.idx[part]) // 256)):
        mu, r = m(D.X[idx].to(device), A, D.OFF[idx].to(device)); out.append(nll(D.y[idx].to(device), mu, r).item() * len(idx))
    return sum(out) / max(len(D.idx[part]), 1)


@torch.no_grad()
def predict(m, D, part="test", use_graph=True, device="cpu"):
    m.eval(); A = (D.A if use_graph else D.I).to(device); MU, R = [], []
    for idx in np.array_split(D.idx[part], max(1, len(D.idx[part]) // 256)):
        mu, r = m(D.X[idx].to(device), A, D.OFF[idx].to(device)); MU.append(mu.cpu().numpy())
        R.append(r.cpu().numpy() if r is not None else np.full_like(mu.cpu().numpy(), np.inf))
    return np.concatenate(MU), np.concatenate(R)


# ------------------------------------------------------------------ 4. đánh giá dự báo phân phối
def _cdf(k, mu, r):
    """CDF của NegBin(μ, r); r = inf → Poisson."""
    if np.isinf(r).all(): return poisson.cdf(k, mu)
    p = r / (r + mu); return nbinom.cdf(k, r, p)


def crps_dist(mu, r, y, chunk=100_000):
    mu = np.clip(mu, 1e-6, None).astype(float); y = y.astype(float); out = np.empty(len(y))
    for i in range(0, len(y), chunk):
        m_, r_, y_ = mu[i:i+chunk], r[i:i+chunk], y[i:i+chunk]
        K = int(max(y_.max(), np.quantile(m_, 1) * 4 + 30)) + 1
        k = np.arange(K + 1)[None, :]
        rr = r_[:, None] if not np.isinf(r_).all() else np.inf
        F = poisson.cdf(k, m_[:, None]) if np.isinf(r_).all() else nbinom.cdf(k, rr, rr / (rr + m_[:, None]))
        out[i:i+chunk] = ((F - (y_[:, None] <= k)) ** 2).sum(1)
    return out


def evaluate_dist(mu, r, y, seed=0):
    mu = np.clip(mu, 1e-6, None); y = y.astype(float)
    if np.isinf(r).all():
        lo, md, hi = poisson.ppf(.1, mu), poisson.ppf(.5, mu), poisson.ppf(.9, mu)
        Fm, f = poisson.cdf(y - 1, mu), poisson.pmf(y, mu)
    else:
        p = r / (r + mu)
        lo, md, hi = nbinom.ppf(.1, r, p), nbinom.ppf(.5, r, p), nbinom.ppf(.9, r, p)
        Fm, f = nbinom.cdf(y - 1, r, p), nbinom.pmf(y, r, p)
    pit = Fm + np.random.default_rng(seed).random(len(y)) * f
    hist = np.histogram(pit, bins=10, range=(0, 1))[0] / len(pit)
    crps = crps_dist(mu, r, y)
    return dict(MAE_mean=np.abs(mu - y).mean(), MAE_median=np.abs(md - y).mean(),
                RMSE=np.sqrt(((mu - y) ** 2).mean()), WAPE=np.abs(mu - y).sum() / max(y.sum(), 1),
                CRPS=crps.mean(), PIT_ECE=np.abs(hist - .1).sum() / 2, Cov80=np.mean((y >= lo) & (y <= hi))), crps


def paired_block_test(crps_a, crps_b, days):
    """Kiểm định t ghép cặp trên chênh lệch CRPS trung bình theo NGÀY (khối) — tránh tự tương quan trong ngày.
    Trả về (chênh lệch trung bình a−b, t, p hai phía)."""
    from scipy.stats import ttest_1samp
    dd = pd.Series(crps_a - crps_b).groupby(np.asarray(days)).mean()
    t = ttest_1samp(dd.values, 0.0)
    return dd.mean(), t.statistic, t.pvalue


# ------------------------------------------------------------------ 5. kiểm định cho bài báo (nhiều seed + Holm)
def holm(pvals):
    """Hiệu chỉnh Holm–Bonferroni cho một họ kiểm định; trả về p đã hiệu chỉnh (cùng thứ tự)."""
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i])); adj[i] = run
    return adj


def significance_table(M, seed_names, refs=("LightGBM", "HA"), alpha=0.05):
    """Kiểm định CRPS của mô hình đề xuất so với từng baseline, theo từng thành phố.
    - CRPS mô hình = trung bình CRPS qua các seed (seed-averaged), nên không phụ thuộc seed tốt nhất.
    - Khối = ngày test: t-test ghép cặp trên chênh lệch CRPS trung bình ngày; thêm Wilcoxon để kiểm tra độ bền.
    - Holm–Bonferroni trên họ 5 thành phố cho mỗi baseline.
    - Báo cáo thêm số seed (trong tổng) cho ra cải thiện có ý nghĩa ở mức 5%."""
    from scipy.stats import ttest_1samp, wilcoxon
    rows = []
    for c, g in M.groupby("city"):
        y = g.y.values; days = g.d.values
        per_seed = [crps_dist(g[s + "_mu"].values, g[s + "_r"].values, y) for s in seed_names]
        ours = np.mean(per_seed, axis=0)
        for ref in refs:
            cref = LF.crps_poisson(g[ref].values, y)
            dd = pd.Series(ours - cref).groupby(days).mean()
            t = ttest_1samp(dd.values, 0.0); w = wilcoxon(dd.values)
            n_win = sum(ttest_1samp(pd.Series(ps - cref).groupby(days).mean().values, 0.0).pvalue < alpha
                        and (ps - cref).mean() < 0 for ps in per_seed)
            rows.append({"city": c, "vs": ref, "CRPS_ours": ours.mean(), "CRPS_ref": cref.mean(),
                         "ΔCRPS": dd.mean(), "Δ%": 100 * ours.mean() / cref.mean() - 100,
                         "t": t.statistic, "p_t": t.pvalue, "p_wilcoxon": w.pvalue,
                         "seeds_signif": f"{n_win}/{len(seed_names)}", "n_days": len(dd)})
    T = pd.DataFrame(rows)
    T["p_holm"] = T.groupby("vs").p_t.transform(lambda s: holm(s.values))
    T["kết luận"] = np.where((T.p_holm < alpha) & (T["ΔCRPS"] < 0), "tốt hơn (có ý nghĩa)",
                     np.where((T.p_holm < alpha) & (T["ΔCRPS"] > 0), "kém hơn (có ý nghĩa)", "không khác biệt"))
    return T


def calibration_test(M, seed_names, ref="LightGBM", n_boot=500, seed=0):
    """So sánh PIT-ECE (hiệu chuẩn) giữa mô hình đề xuất (seed 0..k, lấy trung bình) và baseline Poisson,
    khoảng tin cậy 95% bằng bootstrap theo khối ngày."""
    rng = np.random.default_rng(seed); rows = []
    def ece(pit): h = np.histogram(pit, bins=10, range=(0, 1))[0] / len(pit); return np.abs(h - .1).sum() / 2
    for c, g in M.groupby("city"):
        y = g.y.values; days = g.d.values; ud = np.unique(days)
        pits = []
        for s in seed_names:
            mu, r = np.clip(g[s + "_mu"].values, 1e-6, None), g[s + "_r"].values; p = r / (r + mu)
            pits.append(nbinom.cdf(y - 1, r, p) + rng.random(len(y)) * nbinom.pmf(y, r, p))
        lam = np.clip(g[ref].values, 1e-6, None)
        pit_ref = poisson.cdf(y - 1, lam) + rng.random(len(y)) * poisson.pmf(y, lam)
        idx_by_day = {d: np.where(days == d)[0] for d in ud}
        diffs = []
        for _ in range(n_boot):
            ii = np.concatenate([idx_by_day[d] for d in rng.choice(ud, len(ud))])
            diffs.append(np.mean([ece(p[ii]) for p in pits]) - ece(pit_ref[ii]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append({"city": c, "PIT_ECE_ours": np.mean([ece(p) for p in pits]), f"PIT_ECE_{ref}": ece(pit_ref),
                     "Δ": np.mean([ece(p) for p in pits]) - ece(pit_ref), "CI95_lo": lo, "CI95_hi": hi,
                     "kết luận": "hiệu chuẩn tốt hơn" if hi < 0 else ("kém hơn" if lo > 0 else "không khác biệt")})
    return pd.DataFrame(rows)
