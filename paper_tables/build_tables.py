"""Sinh toàn bộ bảng (tab/*.tex) và các con số dùng trong văn bản (tab/numbers.tex) từ thư mục outputs.
Không có con số nào gõ tay: mọi giá trị trong bài lấy từ file kết quả của Notebook 01–09.
Run from paper_tables/:  python build_tables.py   (LADE_OUT defaults to ../outputs/). Writes tab/*.tex and tab/numbers.tex.
v2 – 2026-12-13 (định vị: benchmark + ba phát hiện thực nghiệm)."""
import os, re, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

U = os.environ.get("LADE_OUT", "../outputs/")
os.makedirs("tab", exist_ok=True)
ORD = ["Shanghai", "Hangzhou", "Chongqing", "Yantai", "Jilin"]
AB = {"Shanghai": "SH", "Hangzhou": "HZ", "Chongqing": "CQ", "Yantai": "YT", "Jilin": "JL"}
NUM = {}                                   # macro -> chuỗi; ghi ra tab/numbers.tex


WIDE = {"tab_data", "tab_instances", "tab_audit", "tab_resolution", "tab_forecast", "tab_tests", "tab_ablation", "tab_routing", "tab_gps"}


def w(name, s):
    s = re.sub(r"(?<=[\s&\[(])-(?=\d)", "$-$", s)          # dấu trừ đúng kiểu toán học
    if name in WIDE and "\\begin{tabular}" in s and "resizebox" not in s:
        s = s.replace(r"\begin{tabular}", r"\resizebox{\linewidth}{!}{\begin{tabular}", 1).replace(r"\end{tabular}", r"\end{tabular}}", 1)
    open(f"tab/{name}.tex", "w").write(s)


def num(key, val):
    assert re.fullmatch(r"[A-Za-z]+", key), key
    NUM[key] = val
    return val


def pv(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def rng(a, b, d=1, pct=False):
    if a < 0 or b < 0:
        s = f"${a:.{d}f}$ to ${b:.{d}f}$"
    else:
        s = f"{a:.{d}f}--{b:.{d}f}"
    return s + ("\\%" if pct else "")


def fmt(x, d=3):
    s = f"{x:+.{d}f}"
    return s.replace("-0." + "0" * d, "0." + "0" * d).replace("+0." + "0" * d, "0." + "0" * d)


# ======================================================================= 1. Data (Notebook 01)
t = pd.read_csv(U + "table1_city_stats.csv").set_index("city").loc[ORD]
rows = "\n".join(f"{c} & {int(r.Orders):,} & {int(r.Couriers):,} & {int(r.Regions)} & {int(r.AOIs):,} & {int(r.Days)} & {r.Resp_med:.0f} & {r.Late_pct:.2f} & {r.DoD:.2f} & {r.eDoD:.2f} \\\\" for c, r in t.iterrows())
num("nOrders", f"{int(t.Orders.sum()):,}".replace(",", "{,}"))
num("nOrdersM", f"{t.Orders.sum()/1e6:.2f}")
num("DoDrange", rng(t.DoD.min() * 100, t.DoD.max() * 100, 0) + "\\%")
num("Resprange", rng(t.Resp_med.min(), t.Resp_med.max(), 0))
w("tab_data", r"""\begin{table}[t]\centering\small
\caption{LaDe-P after cleaning (May--October 2022). Resp.\ = median minutes from acceptance to pick-up; Late = share of pick-ups after the end of the time window; DoD/eDoD = degree and effective degree of dynamism (reference time 08:00).}\label{tab:data}
\begin{tabular}{lrrrrrrrrr}\toprule
City & Orders & Couriers & Regions & AOIs & Days & Resp. & Late (\%) & DoD & eDoD\\\midrule
""" + rows + r"""
\midrule Total & """ + f"{int(t.Orders.sum()):,}" + r""" & """ + f"{int(t.Couriers.sum()):,}" + r""" & & & & & & & \\\bottomrule\end{tabular}\end{table}""")

if os.path.exists(U + "pickup_clean.parquet"):
    pc = pd.read_parquet(U + "pickup_clean.parquet", columns=["city", "accept_time"])
    mshare = pc.groupby(pc.city.astype(str)).accept_time.apply(lambda x: x.dt.hour.between(7, 8).mean()); del pc
else:  # kho GitHub không chứa pickup_clean.parquet: dùng bảng tỷ lệ theo giờ do Notebook 01 dữ liệu sinh ra
    hs = pd.read_csv(U + "hourly_accept_share.csv")
    mshare = hs[hs.hour.between(7, 8)].groupby("city").share.sum()
num("morningShare", rng(100 * mshare.min(), 100 * mshare.max(), 0) + "\\%")
cl0 = pd.read_csv(U + "cleaning_log.csv")
num("nRawM", f"{(cl0.remaining.iloc[0] + cl0.removed.iloc[0])/1e6:.2f}")
num("nRemovedLong", f"{int(cl0.removed.iloc[4]):,}".replace(",", "{,}")); num("pctRemovedLong", f"{cl0['removed_%'].iloc[4]:.2f}")
num("nRemovedLate", str(int(cl0.removed.iloc[5])))
num("pctRemovedAll", f"{100*cl0.removed.sum()/(cl0.remaining.iloc[0]+cl0.removed.iloc[0]):.1f}")
assert int(cl0.remaining.iloc[-1]) == int(t.Orders.sum())

# ======================================================================= 2. Instances (Notebook 02 v4)
idx = pd.read_csv(U + "instance_index.csv", dtype={"date": str})
assert idx.file.is_unique, "instance_index.csv còn tên file trùng — chạy Notebook 02 v4"
t = pd.read_csv(U + "table2_instances.csv")
assert int(t.Instances.sum()) == len(idx)
rows = []
for c in ORD:
    for s in ["S", "M", "L"]:
        g = t[(t.city == c) & (t.size_class == s)]
        if len(g):
            r = g.iloc[0]
            rows.append(f"{c if s == 'S' else ''} & {s} & {int(r.Instances):,} & {r.Req_mean:.0f} & {int(r.Req_max):,} & {r.Veh_mean:.1f} & {int(idx[(idx.city==c)&(idx.size_class==s)].n_vehicles.max())} & {r.DoD:.2f} & {r.eDoD:.2f} \\\\")
num("nInst", f"{len(idx):,}".replace(",", "{,}"))
for s in "SML":
    num("nInst" + s, f"{int((idx.size_class == s).sum()):,}".replace(",", "{,}"))
num("maxReq", f"{int(idx.n_requests.max()):,}".replace(",", "{,}"))
num("maxVeh", str(int(idx.n_vehicles.max())))
sk = pd.read_csv(U + "instances_skipped.csv")
_t1 = pd.read_csv(U + "table1_city_stats.csv").set_index("city"); _lost = int(_t1.Orders.sum() - idx.n_requests.sum())
assert 0 <= _lost < 0.01 * _t1.Orders.sum()
num("nReqUnreach", f"{_lost:,}".replace(",", "{,}")); num("pctReqUnreach", f"{100*_lost/_t1.Orders.sum():.2f}")
_lc = (_t1.Orders - idx.groupby("city").n_requests.sum()) / _t1.Orders * 100
num("pctReqUnreachMax", f"{_lc.max():.1f}")
num("nTestInst", f"{int((idx.split=='test').sum()):,}".replace(",", "{,}"))
num("nSkipped", str(len(sk)))
w("tab_instances", r"""\begin{table}[t]\centering\small
\caption{The LaDe-DVRP benchmark: one instance per (city, region, day). Size classes: S ($\le$100 requests), M (101--500), L ($>$500). Vehicles = couriers active in the region that day.}\label{tab:instances}
\begin{tabular}{llrrrrrrr}\toprule
City & Class & Instances & Req.\ (mean) & Req.\ (max) & Veh.\ (mean) & Veh.\ (max) & DoD & eDoD\\\midrule
""" + "\n".join(rows) + r"""
\midrule\multicolumn{2}{l}{Total} & """ + f"{len(idx):,}" + r""" &&&&&&\\\bottomrule\end{tabular}\end{table}""")
sp = idx.groupby(["city", "split"]).date_iso.agg(["min", "max"])
assert all(sp.loc[(c, "train"), "max"] < sp.loc[(c, "val"), "min"] <= sp.loc[(c, "val"), "max"] < sp.loc[(c, "test"), "min"] for c in ORD)

# ======================================================================= 3. Timestamp audit + GPS (Notebook 02, 06)
F = pd.read_csv(U + "b1/b1_floor_fields.csv"); P = pd.read_csv(U + "b1/b1_gps_position.csv").set_index("city")
SPD = pd.read_csv(U + "b1/b1_gps_speed.csv").set_index("city"); DW = pd.read_csv(U + "b1/b1_dwell.csv").set_index("city")
CAL = json.load(open(U + "b1/b1_calibration.json")); cl = pd.read_csv(U + "calibration.csv").set_index("city")
fv = lambda c, fld, col: F[(F.city == c) & (F.field == fld)].iloc[0][col]
MEAS = [
    ("\\emph{Timestamps (May--October)}", None),
    ("Consecutive pick-up pairs", lambda c: f"{int(fv(c,'pickup_time','pairs')):,}"),
    ("Gaps $<$5\\,min, \\texttt{pickup\\_time} (\\%)", lambda c: f"{100*fv(c,'pickup_time','share_<5'):.1f}"),
    ("\\texttt{pickup\\_gps\\_time} $=$ \\texttt{pickup\\_time} (\\%)", lambda c: f"{100*fv(c,'pickup_gps_time','gps_equals_pickup'):.0f}"),
    ("Gaps $<$5\\,min, \\texttt{pickup\\_gps\\_time} (\\%)", lambda c: f"{100*fv(c,'pickup_gps_time','share_<5'):.1f}"),
    ("Gaps $<$5\\,min, \\texttt{accept\\_time} (\\%)", lambda c: f"{100*fv(c,'accept_time','share_<5'):.1f}"),
    ("Slope $\\hat\\alpha$ of gap on network time", lambda c: f"{cl.loc[c,'alpha_hat']:.2f}"),
    ("Pick-up GPS point to order (m, median)", lambda c: f"{P.loc[c,'median_m']:.0f}"),
    ("\\emph{GPS trajectories (March--April)}", None),
    ("Speed while moving (km/h, median)", lambda c: f"{SPD.loc[c,'50%']:.1f}"),
    ("Speed while moving (km/h, time-weighted mean)", lambda c: f"{SPD.loc[c,'time_weighted_mean_kmh']:.1f}"),
    ("Speed between stops (km/h)", lambda c: f"{SPD.loc[c,'effective_kmh_between_stops']:.1f}"),
    ("Network speed of instances (km/h)", lambda c: f"{CAL[c]['v_network_kmh']:.1f}"),
    ("Stop duration (min, median / p75)", lambda c: f"{DW.loc[c,'median_min']:.2f} / {DW.loc[c,'p75_min']:.1f}"),
]
rows = []
for lab, fn in MEAS:
    rows.append(f"\\multicolumn{{6}}{{l}}{{{lab}}}\\\\" if fn is None else f"\\quad {lab} & " + " & ".join(fn(c) for c in ORD) + "\\\\")
w("tab_audit", r"""\begin{table}[t]\centering\small
\caption{Timestamp audit and GPS evidence. Pairs = consecutive pick-ups by the same courier at different AOIs within 60\,min; a gap is the time between the two events in the named field. $\hat\alpha$ = slope of a median regression of the pick-up gap on network travel time (about 1 if timestamps were exact). Trajectories: 20-s GPS records released with LaDe for 21~March--20~April 2022; speed between stops is time-weighted over the movement between two stops of at least 60\,s.}\label{tab:audit}
\begin{tabular}{l rrrrr}\toprule
 & SH & HZ & CQ & YT & JL\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")
pk = F[F.field == "pickup_time"]; gp = F[F.field == "pickup_gps_time"]; ac = F[F.field == "accept_time"]
num("nPairsM", f"{pk.pairs.sum()/1e6:.1f}")
num("gpsEqRange", rng(100 * gp.gps_equals_pickup.min(), 100 * gp.gps_equals_pickup.max(), 0) + "\\%")
num("gpsLtFiveRange", rng(100 * gp["share_<5"].min(), 100 * gp["share_<5"].max(), 1) + "\\%")
num("acceptLtFiveRange", rng(100 * ac["share_<5"].min(), 100 * ac["share_<5"].max(), 0) + "\\%")
num("alphaRange", rng(cl.alpha_hat.min(), cl.alpha_hat.max(), 2))
num("gpsDistRange", rng(P.median_m.min(), P.median_m.max(), 0))
num("moveSpeedRange", rng(SPD["50%"].min(), SPD["50%"].max(), 1))
num("twSpeedRange", rng(SPD.time_weighted_mean_kmh.min(), SPD.time_weighted_mean_kmh.max(), 1))
num("effSpeedRange", rng(SPD.effective_kmh_between_stops.min(), SPD.effective_kmh_between_stops.max(), 1))
vn = [CAL[c]["v_network_kmh"] for c in ORD]; ag = [CAL[c]["alpha_gps"] for c in ORD]; sg = [CAL[c]["service_gps_min"] for c in ORD]
num("netSpeedRange", rng(min(vn), max(vn), 1))
num("alphaGpsRange", rng(min(ag), max(ag), 1))
num("dwellMed", rng(DW.median_min.min(), DW.median_min.max(), 2) if DW.median_min.nunique() > 1 else f"{DW.median_min.iloc[0]:.2f}")
num("dwellPsf", rng(DW.p75_min.min(), DW.p75_min.max(), 1))
num("serviceGps", rng(min(sg), max(sg), 2))
num("alphaMedRange", rng(min(CAL[c]["v_network_kmh"] / SPD.loc[c, "50%"] for c in ORD), max(CAL[c]["v_network_kmh"] / SPD.loc[c, "50%"] for c in ORD), 2))
num("alphaMoveRange", rng(min(CAL[c]["v_network_kmh"] / SPD.loc[c, "time_weighted_mean_kmh"] for c in ORD),
                          max(CAL[c]["v_network_kmh"] / SPD.loc[c, "time_weighted_mean_kmh"] for c in ORD), 1))

# ======================================================================= 4. Resolution (Notebook 03b) + within-city density (07)
t = pd.read_csv(U + "table_s1_resolution.csv")
rows = "\n".join(f"{r.unit_label} & {int(r.delta_min)} & {r.orders_per_cellslot:.2f} & " + " & ".join(f"{r[c]:.3f}" for c in ORD) + f" & {r.mean_skill:.3f} & {int(r['n_cities_skill>=0.10'])}/5 \\\\" for _, r in t.iterrows())
D = pd.read_csv(U + "b2/b2_density_within_city.csv").set_index("city").loc[ORD]
import glob as _g
from scipy.stats import spearmanr as _sp
_R = pd.concat([pd.read_csv(f) for f in sorted(_g.glob(U + "resolution/res_*.csv"))])
_DC = _R.drop_duplicates(["city", "config"]).pivot_table(index=["unit_label", "delta_min"], columns="city", values="mean_per_cellslot")
_DC = _DC.reindex([(r.unit_label, r.delta_min) for _, r in t.iterrows()])
for c in ORD:
    _rho = _sp(_DC[c].values, t[c].values).correlation
    assert abs(_rho - D.loc[c, "spearman_rho"]) < 0.006, (c, _rho, D.loc[c, "spearman_rho"])
_pool = {c: _sp(t.orders_per_cellslot.values, t[c].values).correlation for c in ORD}
num("rhoPooledRange", rng(min(_pool.values()), max(_pool.values()), 2))
w("tab_density_city", r"""\begin{table}[t]\centering\small
\caption{Mean orders per cell and slot by city for the eight configurations of Table~\ref{tab:resolution}. The within-city rank correlations in Table~\ref{tab:resolution} use these densities.}\label{tab:densitycity}
\begin{tabular}{lr rrrrr}\toprule
Unit & $\Delta$ (min) & SH & HZ & CQ & YT & JL\\\midrule
""" + "\n".join(f"{u} & {int(d)} & " + " & ".join(f"{_DC.loc[(u, d), c]:.2f}" for c in ORD) + " \\\\" for (u, d) in _DC.index) + r"""
\bottomrule\end{tabular}\end{table}""")
rows += "\n\\midrule Spearman $\\rho$, pooled density & & & " + " & ".join(f"{_pool[c]:.2f}" for c in ORD) + " & & \\\\"
rows += "\nSpearman $\\rho$, city density & & & " + " & ".join(f"{D.loc[c,'spearman_rho']:.2f}" for c in ORD) + " & & \\\\"
w("tab_resolution", r"""\begin{table}[t]\centering\small
\caption{CRPS skill of LightGBM over the fixed historical average (HA) on the test period, by spatio-temporal resolution (horizon 2\,h). Density = mean orders per cell and slot. Last rows: rank correlation between density and skill across the eight configurations, using the pooled density shown here or each city's own density (Table~\\ref{tab:densitycity} in the supplementary material).}\label{tab:resolution}
\begin{tabular}{lrr rrrrr rr}\toprule
Unit & $\Delta$ (min) & Density & SH & HZ & CQ & YT & JL & Mean & $\ge 0.10$\\\midrule
""" + rows + r"""
\bottomrule\end{tabular}\end{table}""")
r1 = t[(t.unit_label == "1 km") & (t.delta_min == 30)].iloc[0]; rg = t[(t.unit_label == "region") & (t.delta_min == 60)].iloc[0]
r3 = t[(t.unit_label == "3 km") & (t.delta_min == 60)].iloc[0]
num("skillFine", f"{r1.mean_skill:.3f}"); num("densFine", f"{r1.orders_per_cellslot:.2f}")
num("skillCoarse", f"{rg.mean_skill:.3f}"); num("densCoarse", f"{rg.orders_per_cellslot:.1f}")
num("skillMain", f"{r3.mean_skill:.3f}"); num("densMain", f"{r3.orders_per_cellslot:.2f}")
num("rhoRange", rng(D.spearman_rho.min(), D.spearman_rho.max(), 2))

# ======================================================================= 5. Forecast comparison (Notebook 07)
M = pd.read_csv(U + "b2/b2_table_main.csv")
NBL = [m for m in M.model.unique() if m.startswith("NB-Nowcast")][0]
MODELS = [("HA", "HA (fixed)"), ("HA-7d", "HA-7d (rolling)"), ("LightGBM-tuned", "LightGBM (Poisson)"),
          ("LightGBM-off-NB", "LightGBM-off-NB"), (NBL, "NB-Nowcast")]
rows = []
for c in ORD:
    for i, (m, lab) in enumerate(MODELS):
        r = M[(M.city == c) & (M.model == m)].iloc[0]
        rows.append(f"{c if i == 0 else ''} & {lab} & {r.CRPS:.3f} & {r['Skill_vs_HA']:+.3f} & {r['Skill_vs_HA-7d']:+.3f} & {r.PIT_ECE:.3f} & {r.Cov80_rand:.3f}\\\\")
    rows.append(r"\addlinespace")
w("tab_forecast", r"""\begin{table}[t]\centering\footnotesize
\caption{In-shift nowcasting on the test period (3\,km cells, 60-min slots, horizons 1--2 slots). Skill $=1-\mathrm{CRPS}/\mathrm{CRPS}_{\mathrm{ref}}$ against the fixed HA (training period) and the rolling HA-7d (same slot, previous seven days). LightGBM is tuned on the validation set; LightGBM-off-NB adds the offset $\log(\mathrm{HA}+0.1)$ and a negative-binomial output. NB-Nowcast: CRPS averaged over five seeds. Cov$_{80}$ = share of randomised PIT values in $[0.1,0.9]$ (0.80 if calibrated).}\label{tab:forecast}
\begin{tabular}{llrrrrr}\toprule
City & Model & CRPS & Skill vs HA & Skill vs HA-7d & PIT-ECE & Cov$_{80}$\\\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule\end{tabular}\end{table}""")
nb = M[M.model == NBL].set_index("city"); lg = M[M.model == "LightGBM-tuned"].set_index("city")
num("nbSkillHA", rng(100 * nb.Skill_vs_HA.min(), 100 * nb.Skill_vs_HA.max(), 1) + "\\%")
num("nbSkillHAsevenMin", f"{100*nb['Skill_vs_HA-7d'].min():.1f}"); num("nbSkillHAsevenMax", f"{100*nb['Skill_vs_HA-7d'].max():.1f}")
num("nbSkillHAsevenMinCity", nb['Skill_vs_HA-7d'].idxmin())
num("lgbSkillHAsevenHZ", f"{100*lg.loc['Hangzhou','Skill_vs_HA-7d']:+.1f}")
hs = M[M.model == "HA-7d"].set_index("city")
num("haSevenSkillRange", rng(100 * hs.Skill_vs_HA.min(), 100 * hs.Skill_vs_HA.max(), 1) + "\\%")
num("nbCovRange", rng(nb.Cov80_rand.min(), nb.Cov80_rand.max(), 2))
lo = M[M.model == "LightGBM-off"].set_index("city")
num("offWorseCities", str(int((lo.CRPS > lg.CRPS).sum())))

T = pd.read_csv(U + "b2/b2_tests.csv")
rows = []
for B_, lab in [("LightGBM-tuned", "LightGBM (Poisson)"), ("LightGBM-off-NB", "LightGBM-off-NB"), ("HA-7d", "HA-7d")]:
    rows.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{NB-Nowcast vs {lab}}}}}\\\\")
    for c in ORD:
        r = T[(T.city == c) & (T.B == B_)].iloc[0]
        rows.append(f"\\quad {c} & {r['Δ%']:+.2f} & {pv(r.p_holm)} & {pv(r['p_TOST±1.0%_holm'])} & {pv(r['p_TOST±2.0%_holm'])} & {r.PIT_ECE_A:.3f} / {r.PIT_ECE_B:.3f} & [{fmt(r.PIT_CI_lo)}, {fmt(r.PIT_CI_hi)}]\\\\")
w("tab_tests", r"""\begin{table}[t]\centering\footnotesize
\caption{Statistical comparison of NB-Nowcast with three references. $\Delta$CRPS = relative difference of mean CRPS; $p_{\mathrm{Holm}}$ = paired $t$-test on day-averaged CRPS differences, Holm-adjusted over cities; TOST = two one-sided tests of equivalence within $\pm1\%$ and $\pm2\%$ of the reference CRPS (Holm-adjusted; small values indicate equivalence). PIT-ECE of NB-Nowcast / reference, with a day-block bootstrap interval of the difference at the Bonferroni level $1-0.05/5$.}\label{tab:tests}
\begin{tabular}{l rrrr r r}\toprule
 & $\Delta$CRPS (\%) & $p_{\mathrm{Holm}}$ & TOST $\pm1\%$ & TOST $\pm2\%$ & PIT-ECE & CI of $\Delta$PIT-ECE\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")
tl = T[T.B == "LightGBM-tuned"].set_index("city")
eq2 = tl[tl["p_TOST±2.0%_holm"] < 0.05].index.tolist()
num("nEqTwo", str(len(eq2))); num("eqTwoCities", ", ".join(eq2))
num("eqOneCities", ", ".join(tl[tl["p_TOST±1.0%_holm"] < 0.05].index.tolist()) or "none")
better = tl[(tl.p_holm < 0.05) & (tl["Δ%"] < 0)]
num("nbBetterCity", ", ".join(better.index)); num("nbBetterPct", ", ".join(f"{-v:.1f}" for v in better["Δ%"]))
pitL = tl[tl.PIT_CI_hi < 0].index.tolist(); num("pitBetterVsLgb", ", ".join(pitL) or "none"); num("nPitBetterVsLgb", str(len(pitL)))
tn = T[T.B == "LightGBM-off-NB"].set_index("city")
num("nPitDiffVsOffNB", str(int(((tn.PIT_CI_hi < 0) | (tn.PIT_CI_lo > 0)).sum())))
num("crpsVsOffNBRange", rng(-tn["Δ%"].max(), -tn["Δ%"].min(), 1) + "\\%")
th = T[T.B == "HA-7d"].set_index("city")
num("haSevenHZp", f"{th.loc['Hangzhou','p_holm']:.2f}")

A = pd.read_csv(U + "b2/b2_ablation_5seeds.csv")
LAB = {"noGraph": "$-$ graph ($A=I$)", "Poisson": "$-$ NB head (Poisson)", "noOffset": "$-$ HA offset", "noIntra": "$-$ intraday features"}
rows = []
for v in ["noGraph", "Poisson", "noOffset", "noIntra"]:
    g = A[A.variant == v].set_index("city")
    cells = " & ".join(fmt(g.loc[c,'ΔCRPS%'], 1) for c in ORD)
    a = g.loc["all"]
    rows.append(f"{LAB[v]} & {cells} & {a['ΔCRPS%']:+.2f} [{a.CI_lo:+.2f}, {a.CI_hi:+.2f}] & {fmt(a.ΔPIT_ECE)} [{fmt(a.PIT_CI_lo)}, {fmt(a.PIT_CI_hi)}]\\\\")
    k = {"noGraph": "Graph", "Poisson": "Pois", "noOffset": "Off", "noIntra": "Intra"}[v]
    num("abl" + k, f"{a['ΔCRPS%']:+.1f}".replace("+", "+")); num("abl" + k + "CI", f"[{a.CI_lo:+.1f}, {a.CI_hi:+.1f}]")
    num("abl" + k + "PIT", fmt(a.ΔPIT_ECE)); num("abl" + k + "PITCI", f"[{fmt(a.PIT_CI_lo)}, {fmt(a.PIT_CI_hi)}]")
w("tab_ablation", r"""\begin{table}[t]\centering\small
\caption{Ablation of NB-Nowcast over five seeds: relative change of test CRPS when a component is removed, by city (mean over seeds) and for all cities with a 95\% $t$-interval over seeds; change of PIT-ECE (all cities) with its interval. Positive values mean the component helps.}\label{tab:ablation}
\begin{tabular}{l rrrrr rr}\toprule
Variant & SH & HZ & CQ & YT & JL & $\Delta$CRPS all (\%) & $\Delta$PIT-ECE all\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")

Hh = pd.read_csv(U + "b2/b2_holidays.csv")
hp = Hh[Hh.model == NBL].pivot_table(index="city", columns="subset", values="Skill_vs_HA-7d")
num("holShift", f"{100*(hp['no holidays']-hp['all']).abs().max():.1f}")
cfg = json.load(open(U + "b2/lgb_config.json"))
num("lgbLeaves", str(cfg["best_params"]["LightGBM-tuned"]["num_leaves"])); num("lgbMinLeaf", str(cfg["best_params"]["LightGBM-tuned"]["min_data_in_leaf"]))
rc = cfg["r_city"]; num("rRange", rng(min(rc.values()), max(rc.values()), 0))

# transfer (Notebook 04, appendix)
t = pd.read_csv(U + "table6_transfer_grid3000m_60min.csv").set_index("model")
TG = ["Chongqing", "Yantai", "Jilin"]
def row(lbl, k, pct=False): return lbl + " & " + " & ".join((f"{t.loc[k,c]:+.1f}" if pct else f"{t.loc[k,c]:.3f}") for c in TG) + "\\\\"
w("tab_transfer", r"""\begin{table}[t]\centering\small
\caption{Zero-shot cross-city transfer: models trained on Shanghai and Hangzhou only and evaluated on the test period of the other cities (CRPS, seed 0). Gap = relative CRPS increase over the in-domain model.}\label{tab:transfer}
\begin{tabular}{lrrr}\toprule
 & Chongqing & Yantai & Jilin\\\midrule
""" + "\n".join([row("HA", "HA"), row("LightGBM (in-domain)", "LightGBM"), row("LightGBM (transfer)", "LightGBM-transfer"),
                  row("NB-Nowcast (in-domain)", "STGNN-NB#0"), row("NB-Nowcast (transfer)", "STGNN-NB-transfer"), r"\midrule",
                  row("Gap LightGBM (\\%)", "Transfer gap LightGBM (%)", True), row("Gap NB-Nowcast (\\%)", "Transfer gap STGNN-NB (%)", True)]) + r"""
\bottomrule\end{tabular}\end{table}""")
gaps = pd.concat([t.loc["Transfer gap LightGBM (%)", TG], t.loc["Transfer gap STGNN-NB (%)", TG]])
num("transferMax", f"{gaps.max():.1f}")

# ======================================================================= 6. Routing (Notebooks 05, 05b, 09)
base = pd.read_parquet(U + "rq3/results_grid3000m_60min_p0_f100_th20.parquet"); base["policy"] = base.policy.replace({"offline": "offline-ins"})
hg = pd.read_parquet(U + "rq3/hgs_p0_f100.parquet")
rh = pd.read_parquet(U + "b4/rh_p0_f100.parquet")
b4t = pd.read_csv(U + "b4/b4_table_routing.csv").set_index("policy")
# Tập so sánh = các instance của Notebook 05 mà HGS khả thi, trừ 5 instance mơ hồ do lỗi ngày (Notebook 02 v3);
# lấy đúng tập mà Notebook 08 v2 dùng (b3_grid) và kiểm chéo với Notebook 09 v2 (b4_table_routing.csv) bên dưới.
files = set(base.file) & set(hg[hg.feasible].file)
b3 = pd.read_parquet(U + "b3/b3_grid.parquet"); files = sorted(files & set(b3.file))
assert len(files) == int(b3.file.nunique())
NR = len(files); num("nRouting", str(NR)); num("nSampled", str(base.file.nunique())); num("nHgsInfeas", str(int((~hg.feasible).sum())))
num("nAmbig", str(base.file.nunique() - int((~hg.feasible).sum()) - NR))
R = pd.concat([base[base.file.isin(files)], rh[rh.file.isin(files)]], ignore_index=True).drop_duplicates(["file", "policy"])
offs = [hg[["file", "km", "feasible", "late_rate"]]]
for p in [U + "rq3/hgs_long_p0_f100.parquet", U + "b4/hgs_long2_p0_f100.parquet"]:
    offs.append(pd.read_parquet(p)[["file", "km", "feasible", "late_rate"]])
OFF = pd.concat(offs, ignore_index=True); OFF = OFF[OFF.feasible.astype(bool) & OFF.file.isin(files)].reset_index(drop=True)
best = OFF.loc[OFF.groupby("file").km.idxmin()].set_index("file")
W = R.pivot_table(index="file", columns="policy", values="km"); W["offline-HGS"] = best.km
Lr = R.pivot_table(index="file", columns="policy", values="late_rate"); Lr["offline-HGS"] = best.late_rate
sz = idx.set_index("file").size_class.reindex(W.index)
PL = {"human": "Couriers (observed)", "drive-first": "Drive-first", "wait-slack": "Wait-slack", "wait-HA": "Wait-forecast (HA)",
      "wait-LGB": "Wait-forecast (LightGBM)", "wait-NB": "Wait-forecast (NB-Nowcast)", "wait-oracle": "Wait-forecast (oracle)",
      "offline-ins": "Offline insertion", "RH-HGS": "RH-HGS", "RH-HGS+slack": "RH-HGS + wait-slack", "offline-HGS": "Offline HGS (best known)"}
order = ["drive-first", "wait-slack", "wait-HA", "wait-LGB", "wait-NB", "wait-oracle", "RH-HGS", "RH-HGS+slack", "offline-ins", "offline-HGS", "human"]
rows = []; RT = {}
for p in order:
    gap = 100 * (W[p] / W["offline-HGS"] - 1); rm = 100 * (W[p].mean() / W["drive-first"].mean() - 1); mr = (100 * (W[p] / W["drive-first"] - 1)).mean()
    RT[p] = dict(km=W[p].mean(), rm=rm, mr=mr, S=gap[sz == "S"].mean(), M=gap[sz == "M"].mean(), L=gap[sz == "L"].mean(), all=gap.mean(), late=100 * Lr[p].mean())
    if p == "human": continue
    rows.append(f"{PL[p]} & {RT[p]['km']:.1f} & {rm:+.1f} & {mr:+.1f} & {RT[p]['S']:.1f} & {RT[p]['M']:.1f} & {RT[p]['L']:.1f} & {RT[p]['all']:.1f} & {RT[p]['late']:.2f}\\\\")
    if p in ("wait-oracle", "RH-HGS+slack"): rows.append(r"\addlinespace")
# kiểm tra chéo với Notebook 09
for p, q in [("wait-slack", "wait-slack"), ("RH-HGS+slack", "RH-HGS+slack"), ("offline-HGS", "offline-HGS (best)")]:
    assert abs(RT[p]["km"] - b4t.loc[q, "km"]) < 0.06, (p, RT[p]["km"], b4t.loc[q, "km"])
nS, nM, nL = (int((sz == s).sum()) for s in "SML")
num("nRS", str(nS)); num("nRM", str(nM)); num("nRL", str(nL))
w("tab_routing", r"""\begin{table}[t]\centering\small
\caption{Routing on """ + str(NR) + r""" test instances (S/M/L: """ + f"{nS}/{nM}/{nL}" + r"""; 2-h time windows, full fleet). km = mean pick-up distance per instance; $\Delta_{\mathrm{RM}}$ = ratio of mean distances to drive-first; $\bar\Delta$ = mean of per-instance relative changes; Gap = mean excess over the best known offline HGS solution of the instance; Late = share of late pick-ups. RH-HGS re-optimises all open requests every 15\,min. All = unweighted mean over the sample; Section~\\ref{sec:f2} also weights the classes by their shares in the test set.}\label{tab:routing}
\begin{tabular}{l rrr rrrr r}\toprule
 & & & & \multicolumn{4}{c}{Gap to offline HGS (\%)} & \\\cmidrule(lr){5-8}
Policy & km & $\Delta_{\mathrm{RM}}$ (\%) & $\bar\Delta$ (\%) & S & M & L & All & Late (\%)\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")
for p, k in [("drive-first", "Drive"), ("wait-slack", "Slack"), ("wait-NB", "WaitNB"), ("wait-oracle", "Oracle"), ("RH-HGS", "Reopt"), ("RH-HGS+slack", "ReoptWait"), ("offline-ins", "OffIns")]:
    num("gap" + k, f"{RT[p]['all']:.1f}"); num("rm" + k, f"{RT[p]['rm']:.1f}"); num("mr" + k, f"{RT[p]['mr']:.1f}")
    for s in "SML": num("gap" + k + s, f"{RT[p][s]:.1f}")
# trọng số theo tổng thể tập test (S/M/L)
_ts = idx[idx.split == "test"].size_class.value_counts(normalize=True)
for p_, k_ in [("drive-first", "Drive"), ("wait-slack", "Slack"), ("RH-HGS", "Reopt"), ("RH-HGS+slack", "ReoptWait")]:
    num("gapPop" + k_, f"{sum(_ts[c] * RT[p_][c] for c in 'SML'):.1f}")
num("testShareS", f"{100*_ts['S']:.0f}"); num("testShareM", f"{100*_ts['M']:.0f}"); num("testShareL", f"{100*_ts['L']:.0f}")
num("humanRm", f"{RT['human']['rm']:.0f}")
num("sampleShare", f"{100*NR/int((idx.split=='test').sum()):.1f}")
# 2x2: chờ x tối ưu lại, tương tác trên tỷ số các trung bình, bootstrap theo instance
_X = W[["drive-first", "wait-slack", "RH-HGS", "RH-HGS+slack"]].dropna()
def _inter(X):
    m = X.mean(); return (m["RH-HGS+slack"] * m["drive-first"]) / (m["wait-slack"] * m["RH-HGS"]) - 1
_m = _X.mean(); _exp = 1 - (_m["wait-slack"] / _m["drive-first"]) * (_m["RH-HGS"] / _m["drive-first"])
_rng = np.random.default_rng(2026); _bs = [_inter(_X.iloc[_rng.integers(0, len(_X), len(_X))]) for _ in range(5000)]
num("synExp", f"{100*_exp:.1f}"); num("synObs", f"{-RT['RH-HGS+slack']['rm']:.1f}")
_iv = 100 * _inter(_X); _lo, _hi = np.percentile(_bs, [2.5, 97.5]) * 100
assert _hi < 0
num("synInterAbs", f"{-_iv:.1f}"); num("synCI", f"{-_hi:.1f}--{-_lo:.1f}")
num("rmHGS", f"{RT['offline-HGS']['rm']:.1f}")
for p, k in [("wait-slack", "Slack"), ("RH-HGS", "Reopt"), ("RH-HGS+slack", "ReoptWait"), ("offline-HGS", "HGS"), ("wait-NB", "WaitNB"), ("wait-oracle", "Oracle"), ("offline-ins", "OffIns")]:
    num("red" + k, f"{-RT[p]['rm']:.1f}"); num("redMr" + k, f"{-RT[p]['mr']:.1f}")
num("lateMaxOnline", f"{max(RT[p]['late'] for p in order if p not in ('human','offline-HGS')):.2f}")
fw = [-RT[p]["rm"] for p in ("wait-HA", "wait-LGB", "wait-NB")]; num("redForecastRange", rng(min(fw), max(fw), 1))
num("nbVsLgbKm", f"{100*abs(W['wait-NB'].mean()/W['wait-LGB'].mean()-1):.2f}")
num("nbVsHaKm", f"{100*abs(W['wait-NB'].mean()/W['wait-HA'].mean()-1):.2f}")
num("oracleVsNb", f"{100*(W['wait-oracle'].mean()/W['wait-NB'].mean()-1):+.1f}")

# kiểm định từng cặp (Wilcoxon, Holm)
def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); a = np.empty(m); r = 0.0
    for k, i in enumerate(o): r = max(r, min(1.0, (m - k) * p[i])); a[i] = r
    return a
PR = [("wait-slack", "drive-first"), ("RH-HGS", "drive-first"), ("RH-HGS+slack", "wait-slack"), ("RH-HGS+slack", "RH-HGS"),
      ("wait-NB", "wait-HA"), ("wait-NB", "wait-LGB"), ("wait-oracle", "wait-NB"), ("wait-NB", "wait-slack"), ("offline-HGS", "RH-HGS+slack")]
tr = []
for a, b in PR:
    d = (W[a] - W[b]).dropna(); tr.append(dict(A=a, B=b, d=100 * (W[a].mean() / W[b].mean() - 1), p=wilcoxon(d).pvalue if (d != 0).any() else 1.0))
TR = pd.DataFrame(tr); TR["ph"] = holm(TR.p.values)
rows = "\n".join(f"{PL[r.A]} vs {PL[r.B]} & {r.d:+.2f} & {pv(r.ph)}\\\\" for r in TR.itertuples())
w("tab_routing_tests", r"""\begin{table}[t]\centering\small
\caption{Paired Wilcoxon signed-rank tests on instance-level distance (base scenario, $n=""" + str(NR) + r"""$), Holm-adjusted over the comparisons. $\Delta$ = difference of the mean distances of A and B relative to that of B.}\label{tab:routingtests}
\begin{tabular}{l rr}\toprule
A vs B & $\Delta$ (\%) & $p_{\mathrm{Holm}}$\\\midrule
""" + rows + r"""
\bottomrule\end{tabular}\end{table}""")
gt = lambda a, b: TR[(TR.A == a) & (TR.B == b)].iloc[0]
num("redReoptWaitVsSlack", f"{-gt('RH-HGS+slack','wait-slack').d:.1f}"); num("redReoptWaitVsReopt", f"{-gt('RH-HGS+slack','RH-HGS').d:.1f}")
num("nbVsHaP", pv(gt("wait-NB", "wait-HA").ph)); num("nbVsLgbP", pv(gt("wait-NB", "wait-LGB").ph))

# pressure scenarios (Notebook 05) trên cùng tập instance
rows = []; PS = {}
for (pm, ff), lbl in [((60, 0.6), "60-min promise, 60\\% fleet"), ((45, 0.5), "45-min promise, 50\\% fleet")]:
    Rp = pd.read_parquet(U + f"rq3/results_grid3000m_60min_p{pm}_f{int(ff*100)}_th20.parquet"); Rp = Rp[Rp.file.isin(files)].drop_duplicates(["file", "policy"])
    Hp = pd.read_parquet(U + f"rq3/hgs_p{pm}_f{int(ff*100)}.parquet"); Hp = Hp[Hp.feasible & Hp.file.isin(files)]
    Wp = Rp.pivot_table(index="file", columns="policy", values="km"); Lp = Rp.pivot_table(index="file", columns="policy", values="late_rate")
    rows.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{{lbl}}}}}\\\\")
    for p in ["drive-first", "wait-slack", "wait-NB", "wait-oracle"]:
        rm = 100 * (Wp[p].mean() / Wp["drive-first"].mean() - 1)
        rows.append(f"\\quad {PL[p]} & {Wp[p].mean():.1f} & {rm:+.1f} & {100*Lp[p].mean():.2f}\\\\")
        PS[(pm, p)] = (rm, 100 * Lp[p].mean(), wilcoxon(Wp[p] - Wp["drive-first"]).pvalue if p != "drive-first" else 1)
    rmh = 100 * (Hp.km.mean() / Wp["drive-first"].reindex(Hp.file).mean() - 1)
    rows.append(f"\\quad Offline HGS ($n={len(Hp)}$) & {Hp.km.mean():.1f} & {rmh:+.1f} & {100*Hp.late_rate.mean():.2f}\\\\")
    PS[(pm, "hgs")] = (rmh, 100 * Hp.late_rate.mean(), len(Hp))
w("tab_pressure", r"""\begin{table}[t]\centering\small
\caption{Stress scenarios on the instances of Table~\ref{tab:routing}: deadlines tightened to $\min(l_i,r_i+60)$ or $\min(l_i,r_i+45)$\,min with 60\% or 50\% of the fleet. $\Delta_{\mathrm{RM}}$ relative to drive-first (for HGS on the instances it solves). HGS relaxes infeasible time windows in 120-min steps, so it can be late.}\label{tab:pressure}
\begin{tabular}{lrrr}\toprule
Policy & km & $\Delta_{\mathrm{RM}}$ (\%) & Late (\%)\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")
num("redSlackSixty", f"{-PS[(60,'wait-slack')][0]:.1f}"); num("redSlackFortyFive", f"{-PS[(45,'wait-slack')][0]:.1f}")
num("hgsLateFortyFive", f"{PS[(45,'hgs')][1]:.1f}")
num("onlineLateFortyFive", rng(min(PS[(45, p)][1] for p in ["drive-first", "wait-slack", "wait-NB", "wait-oracle"]),
                               max(PS[(45, p)][1] for p in ["drive-first", "wait-slack", "wait-NB", "wait-oracle"]), 1))

# HGS convergence (05b + 09)
first = hg[hg.feasible & hg.file.isin(files)].set_index("file").km
imp = 100 * (1 - best.km / first.reindex(best.index))
rows = []
for s in "SML":
    x = imp[sz.reindex(imp.index) == s]
    rows.append(f"{s} & {len(x)} & {x.mean():.1f} & {x.max():.1f}\\\\")
    num("hgsImp" + s, f"{x.mean():.1f}")
w("tab_hgs", r"""\begin{table}[t]\centering\small
\caption{Convergence of the offline reference: distance reduction of the best known solution (over runs of 3/10/30\,s, 30/120\,s and 60/300\,s for M/L) relative to the first HGS run (S 3\,s, M 10\,s, L 30\,s).}\label{tab:hgs}
\begin{tabular}{lrrr}\toprule
Class & $n$ & Mean reduction (\%) & Max (\%)\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")

# ======================================================================= 7. Waiting-rule sensitivity (Notebook 08)
G3 = b3[b3.file.isin(files)].drop_duplicates(["file", "config"])
W3 = G3.pivot_table(index="file", columns="config", values="km"); setv = G3.drop_duplicates("file").set_index("file").set.reindex(W3.index)
rep = W3[setv == "report"]; tun = W3[setv == "tune"]
num("nTune", str(len(tun))); num("nReport", str(len(rep)))
d = lambda X, c: 100 * (X[c].mean() / X["drive-first"].mean() - 1)
TH, WI = [0.05, 0.1, 0.2, 0.35, 0.5], [5, 15, 30]
rows = []
for th in TH:
    rows.append(f"{th:g} & " + " & ".join(f"{d(W3, f'NB_th{th:g}_w{w_}'):+.1f}" for w_ in WI) + "\\\\")
rows.append(r"\midrule Oracle (any $\theta$) & " + " & ".join(f"{d(W3, f'oracle_th0.2_w{w_}'):+.1f}" for w_ in WI) + "\\\\")
assert all(abs(d(W3, f"oracle_th{th:g}_w15") - d(W3, "oracle_th0.2_w15")) < 1e-9 for th in TH)
sl = " & ".join(f"{d(W3, f'slack_b{b}'):+.1f}" for b in [10, 20, 30, 45])
nz = " & ".join(f"{d(W3, c):+.1f}" for c in ["oracle_th0.5_w15"] + [f"oracle_th0.5_w15_eps{e}" for e in [0.1, 0.2, 0.3]])
w("tab_waiting", r"""\begin{table}[t]\centering\small
\caption{Sensitivity of the waiting rules (base scenario, all """ + str(len(W3)) + r""" instances): change of mean distance relative to drive-first (\%). Top: forecast-triggered waiting with NB-Nowcast by threshold $\theta$ and window $w$; the oracle's probability is 0 or 1, so it does not depend on $\theta$. Bottom: slack buffer of wait-slack, and the oracle ($\theta=0.5$, $w=15$) with its answer flipped with probability $\varepsilon$.}\label{tab:waiting}
\begin{tabular}{lrrr}\toprule
$\theta$ & $w=5$ & $w=15$ & $w=30$\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}

\vspace{4pt}
\begin{tabular}{lrrrr}\toprule
Wait-slack buffer (min) & 10 & 20 & 30 & 45\\\midrule
$\Delta_{\mathrm{RM}}$ (\%) & """ + sl + r"""\\\midrule
Oracle flip probability $\varepsilon$ & 0 & 0.1 & 0.2 & 0.3\\\midrule
$\Delta_{\mathrm{RM}}$ (\%) & """ + nz + r"""\\\bottomrule\end{tabular}\end{table}""")
# chọn trên tập tune, báo cáo trên tập report
def pick(X, pref): return min([c for c in X.columns if c.startswith(pref) and "eps" not in c], key=lambda c: X[c].mean())
bnb, bor, bsl = pick(tun, "NB_th"), pick(tun, "oracle_th"), pick(tun, "slack_b")
sel_t = []
for a, b in [(bnb, bsl), (bor, bnb), (bor, bsl), (bsl, "drive-first"), (bnb, "drive-first")]:
    x = rep[a] - rep[b]; sel_t.append(dict(A=a, B=b, d=100 * (rep[a].mean() / rep[b].mean() - 1), p=wilcoxon(x).pvalue))
ST = pd.DataFrame(sel_t); ST["ph"] = holm(ST.p.values)
def lab3(c):
    if c == "drive-first": return "Drive-first"
    if c.startswith("slack"): return f"Wait-slack (buffer {c.split('_b')[1]} min)"
    m = re.match(r"(NB|oracle)_th([\d.]+)_w(\d+)", c); return f"{'NB-Nowcast' if m[1]=='NB' else 'Oracle'} ($\\theta={m[2]}$, $w={m[3]}$)"
rows = "\n".join(f"{lab3(r.A)} vs {lab3(r.B)} & {r.d:+.2f} & {pv(r.ph)}\\\\" for r in ST.itertuples())
w("tab_waiting_tests", r"""\begin{table}[t]\centering\small
\caption{Waiting rules with parameters selected on """ + str(len(tun)) + r""" tuning instances and evaluated on """ + str(len(rep)) + r""" held-out instances: paired Wilcoxon tests, Holm-adjusted. $\Delta$ as in Table~\ref{tab:routingtests}.}\label{tab:waitingtests}
\begin{tabular}{l rr}\toprule
A vs B & $\Delta$ (\%) & $p_{\mathrm{Holm}}$\\\midrule
""" + rows + r"""
\bottomrule\end{tabular}\end{table}""")
g3 = lambda a, b: ST[(ST.A == a) & (ST.B == b)].iloc[0]
num("bestNbTheta", re.match(r"NB_th([\d.]+)_w(\d+)", bnb)[1]); num("bestNbW", re.match(r"NB_th([\d.]+)_w(\d+)", bnb)[2])
num("bestOrW", re.match(r"oracle_th([\d.]+)_w(\d+)", bor)[2]); num("bestSlackBuf", bsl.split("_b")[1])
num("redBestNbVsDrive", f"{-g3(bnb,'drive-first').d:.1f}"); num("redBestSlackVsDrive", f"{-g3(bsl,'drive-first').d:.1f}")
num("bestNbVsSlack", f"{g3(bnb,bsl).d:.1f}"); num("bestNbVsSlackP", pv(g3(bnb, bsl).ph))
num("redBestOrVsNb", f"{-g3(bor,bnb).d:.1f}"); num("bestOrVsNbP", pv(g3(bor, bnb).ph))
num("bestOrVsSlack", f"{g3(bor,bsl).d:.1f}"); num("bestOrVsSlackP", pv(g3(bor, bsl).ph))
num("redNbGridRange", rng(min(-d(W3, f"NB_th{th:g}_w{w_}") for th in TH for w_ in WI), max(-d(W3, f"NB_th{th:g}_w{w_}") for th in TH for w_ in WI), 1))
num("redSlackBufRange", rng(min(-d(W3, f"slack_b{b}") for b in [10, 20, 30, 45]), max(-d(W3, f"slack_b{b}") for b in [10, 20, 30, 45]), 1))
num("redOracleW", ", ".join(f"{-d(W3, f'oracle_th0.2_w{w_}'):.1f}" for w_ in WI))

# ======================================================================= 8. GPS-calibrated routing (Notebook 09, step 4)
Q = pd.read_parquet(U + "b4/gps_p0_f100.parquet"); Q = Q[Q.file.isin(files)].drop_duplicates(["file", "policy"])
bad = set(Q[(Q.policy == "offline-HGS") & (~Q.feasible.astype(bool))].file); Q = Q[~Q.file.isin(bad)]
Wq = Q.pivot_table(index="file", columns="policy", values="km"); Lq = Q.pivot_table(index="file", columns="policy", values="late_rate")
szq = idx.set_index("file").size_class.reindex(Wq.index)
rows = []
for p in ["drive-first", "wait-slack", "RH-HGS+slack", "offline-HGS"]:
    gap = 100 * (Wq[p] / Wq["offline-HGS"] - 1)
    rows.append(f"{PL[p].replace(' (best known)','')} & {Wq[p].mean():.1f} & {100*(Wq[p].mean()/Wq['drive-first'].mean()-1):+.1f} & {gap[szq=='S'].mean():.1f} & {gap[szq=='M'].mean():.1f} & {gap[szq=='L'].mean():.1f} & {gap.mean():.1f} & {100*Lq[p].mean():.2f}\\\\")
    num("gps" + {"drive-first": "Drive", "wait-slack": "Slack", "RH-HGS+slack": "RHS", "offline-HGS": "HGS"}[p], f"{gap.mean():.1f}")
num("nGps", str(len(Wq)))
w("tab_gps", r"""\begin{table}[t]\centering\small
\caption{Routing with GPS-calibrated travel and service times ($T'=\alpha_{\mathrm{GPS}}T$ with $\alpha_{\mathrm{GPS}}=""" + NUM["alphaGpsRange"] + r"""$ by city; service time """ + NUM["serviceGps"] + r"""\,min), on """ + str(len(Wq)) + r""" instances for which HGS finds a feasible solution (10/30/120\,s for S/M/L). Columns as in Table~\ref{tab:routing}.}\label{tab:gps}
\begin{tabular}{l rr rrrr r}\toprule
 & & & \multicolumn{4}{c}{Gap to offline HGS (\%)} & \\\cmidrule(lr){4-7}
Policy & km & $\Delta_{\mathrm{RM}}$ (\%) & S & M & L & All & Late (\%)\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")

# RH-HGS thời gian chạy
rt = rh[rh.file.isin(files)].drop_duplicates(["file", "policy"]).merge(idx[["file", "size_class"]], on="file", suffixes=("", "_i"))
tt = rt[rt.policy == "RH-HGS+slack"].groupby("size_class_i").wall_s.mean()
num("rhWallL", f"{tt['L']:.0f}")

# ======================================================================= ghi numbers.tex
with open("tab/numbers.tex", "w") as f:
    f.write("% Tự sinh bởi build_tables.py — không sửa tay\n")
    for k, v in NUM.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(len(NUM), "macro;", "bảng:", sorted(os.listdir("tab")))
