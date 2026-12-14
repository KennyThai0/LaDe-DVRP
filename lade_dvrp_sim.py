"""[v2 – 2026-12-11: thêm t_scale/service_s, prob_window_s, oracle nhiễu, RollingHGS (B4)]
Bộ mô phỏng DVRPTW lấy hàng theo thời gian rời rạc (epoch) cho Notebook 05 — RQ3.
Chính sách:
  - reactive      : chèn rẻ nhất khi có đơn mới + tìm kiếm cục bộ (relocate) định kỳ
  - anticipatory  : như reactive + "khách ảo" lấy mẫu từ dự báo phân phối (μ, r) cho H giờ tới,
                    xe rảnh được điều tới vùng có khách ảo (định vị trước)
  - offline       : biết trước toàn bộ đơn (thông tin hoàn hảo) — mốc tham chiếu
Giả định (ghi vào bài):
  * TW mềm: được lấy sớm (31% đơn thực tế lấy trước tw_start), trễ sau tw_end bị phạt;
  * không lấy trước release (đơn chưa tồn tại); không ràng buộc tải trọng (shipper xe máy, kiện nhỏ);
  * xe xuất phát từ kho, cuối ngày quay về kho; khoảng cách/thời gian từ ma trận mạng đường của instance.
"""
import json, time, math
import numpy as np

INF = 10 ** 9


class Instance:
    """promise_min: nếu đặt (ví dụ 60), hạn lấy hàng l_i = min(tw_end, release + promise) — kịch bản cam kết phản hồi nhanh.
    fleet_frac: chỉ dùng một phần đội xe thực tế (giữ các shipper có nhiều đơn nhất) — kịch bản thiếu xe."""
    def __init__(self, path, day_start_h=7, promise_min=None, fleet_frac=1.0, t_scale=1.0, service_s=None):
        """t_scale: nhân ma trận thời gian (hiệu chỉnh tốc độ từ GPS, Notebook 09/B1); service_s: thay thời gian phục vụ."""
        I = json.load(open(path)); self.meta = I["meta"]
        self.T = np.asarray(I["time_matrix_s"], dtype=np.float64) * float(t_scale)
        self.D = np.asarray(I["dist_matrix_m"], dtype=np.float64)
        self.locs = I["locations"]
        rq = I["requests"]
        self.n = len(rq)
        self.loc = np.array([q["loc"] for q in rq]); self.rel = np.array([q["release"] for q in rq], float)
        self.e = np.array([q["tw_start_eff"] for q in rq], float); self.l = np.array([q["tw_end"] for q in rq], float)
        self.s = np.array([q["service"] for q in rq], float)
        if service_s is not None: self.s[:] = float(service_s)
        self.actual_courier = np.array([q["actual_courier"] for q in rq]); self.actual_pickup = np.array([q["actual_pickup"] for q in rq], float)
        t0 = day_start_h * 3600
        if promise_min is not None:
            self.l = np.minimum(self.l, np.maximum(self.rel, t0) + promise_min * 60)
        V = I["vehicles"]
        if fleet_frac < 1.0:
            load = {v["courier_id"]: int((self.actual_courier == v["courier_id"]).sum()) for v in V}
            V = sorted(V, key=lambda v: -load[v["courier_id"]])[:max(1, int(round(fleet_frac * len(V))))]
        self.veh_start = np.array([max(v["start"], t0) for v in V], float)
        self.veh_end = np.array([v["end"] for v in V], float)
        self.m = len(self.veh_start)


class Sim:
    """Một lần mô phỏng cho một instance và một chính sách."""
    def __init__(self, inst, policy="reactive", epoch_s=300, reopt_every=6, w_late=5.0, w_virtual=0.3,
                 ls_passes=1, sampler=None, resample_every_s=3600, reposition=True, seed=0, day_start_h=7,
                 wait="none", prob_fn=None, theta=0.2, slack_buffer_min=20, prob_window_s=None, max_wait_min=60):
        self.I = inst; self.policy = policy; self.epoch = epoch_s; self.reopt_every = reopt_every
        self.wl = w_late; self.wv = w_virtual; self.ls_passes = ls_passes; self.sampler = sampler
        self.resample = resample_every_s; self.reposition = reposition; self.rng = np.random.default_rng(seed)
        self.t0 = day_start_h * 3600
        m = inst.m
        self.pos = np.zeros(m, int); self.tfree = inst.veh_start.copy(); self.routes = [[] for _ in range(m)]
        self.km = 0.0; self.late = np.zeros(inst.n); self.start_srv = np.full(inst.n, np.nan); self.served_by = np.full(inst.n, -1)
        # khách ảo: dùng chỉ số âm; thuộc tính lưu ở dict
        self.vloc, self.vrel, self.vl, self.vs = {}, {}, {}, {}; self.vid = -1
        self.cpu = 0.0; self.n_events = 0
        # chiến lược chờ: "none" (chạy ngay), "slack" (chờ khi còn dư thời gian), "forecast" (chờ khi dự báo
        # xác suất có đơn mới gần điểm sắp tới ≥ theta và còn dư thời gian)
        self.wait = wait; self.prob_fn = prob_fn; self.theta = theta; self.buf = slack_buffer_min * 60; self.n_wait = 0
        # cửa sổ xác suất của luật chờ (mặc định = 1 epoch); B3 quét 5/15/30 phút
        self.win = int(prob_window_s) if prob_window_s else epoch_s; self.max_wait = max_wait_min * 60

    # ---------------- thuộc tính của một điểm dừng (thật > = 0, ảo < 0)
    def _attr(self, k):
        if k >= 0: return self.I.loc[k], self.I.rel[k], self.I.l[k], self.I.s[k], 1.0
        return self.vloc[k], self.vrel[k], self.vl[k], self.vs[k], self.wv

    def _route_arrays(self, r):
        R = self.routes[r]; n = len(R)
        loc = np.empty(n, int); rel = np.empty(n); l = np.empty(n); s = np.empty(n); w = np.empty(n)
        for i, k in enumerate(R): loc[i], rel[i], l[i], s[i], w[i] = self._attr(k)
        return loc, rel, l, s, w

    def _schedule(self, r, now, loc, rel, s):
        """Thời điểm bắt đầu phục vụ từng điểm trên tuyến r (không chờ tw_start, nhưng chờ release)."""
        T = self.I.T; p = self.pos[r]; t = max(self.tfree[r], now); st = np.empty(len(loc))
        for i in range(len(loc)):
            t = max(t + T[p, loc[i]], rel[i]); st[i] = t; t += s[i]; p = loc[i]
        return st

    # ---------------- chèn rẻ nhất (vector hoá theo vị trí chèn)
    def best_insertion(self, k, now, skip_route=None):
        kloc, krel, kl, ks, kw = self._attr(k); T = self.I.T; best = (INF, -1, -1)
        for r in range(self.I.m):
            if r == skip_route and False: pass
            loc, rel, l, s, w = self._route_arrays(r); n = len(loc)
            prev = np.r_[self.pos[r], loc]                            # điểm đứng trước mỗi vị trí chèn p = 0..n
            nxt = np.r_[loc, -1]
            st = self._schedule(r, now, loc, rel, s) if n else np.empty(0)
            # thời điểm sẵn sàng rời điểm trước vị trí p
            ready = np.r_[max(self.tfree[r], now), st + s] if n else np.array([max(self.tfree[r], now)])
            arr_k = np.maximum(ready + T[prev, kloc], krel); dep_k = arr_k + ks
            # độ trễ lan truyền cho các điểm sau (xấp xỉ không có khe chờ)
            back = np.where(nxt >= 0, T[kloc, np.where(nxt >= 0, nxt, 0)], 0.0)
            old_leg = np.where(nxt >= 0, T[prev, np.where(nxt >= 0, nxt, 0)], 0.0)
            delta_time = np.where(nxt >= 0, dep_k + back - (ready + old_leg), 0.0)
            delta_time = np.maximum(delta_time, 0.0)
            dtravel = T[prev, kloc] + back - old_leg
            own_late = kw * self.wl * np.maximum(0.0, arr_k - kl)
            if n:
                # Δ trễ của các điểm j ≥ p: ma trận (n+1) × n
                P = np.arange(n + 1)[:, None]; J = np.arange(n)[None, :]
                newst = st[None, :] + np.where(J >= P, delta_time[:, None], 0.0)
                dl = (np.maximum(0, newst - l[None, :]) - np.maximum(0, st - l)[None, :]) * (w * self.wl)[None, :]
                succ = dl.sum(1)
            else:
                succ = np.zeros(1)
            # tuyến sau thời điểm kết thúc ca bị phạt
            over = np.maximum(0.0, dep_k - self.I.veh_end[r]) * self.wl
            cost = dtravel + own_late + succ + over
            p = int(np.argmin(cost))
            if cost[p] < best[0]: best = (float(cost[p]), r, p)
        return best

    def insert(self, k, now):
        c, r, p = self.best_insertion(k, now); self.routes[r].insert(p, k)
        if self.tfree[r] < now: self.tfree[r] = now          # xe đang rảnh chỉ khởi hành sau khi nhận kế hoạch
        return c

    def route_cost(self, r, now):
        loc, rel, l, s, w = self._route_arrays(r)
        if not len(loc): return 0.0
        st = self._schedule(r, now, loc, rel, s); T = self.I.T
        trav = T[np.r_[self.pos[r], loc[:-1]], loc].sum()
        return trav + (w * self.wl * np.maximum(0, st - l)).sum()

    def local_search(self, now):
        """Relocate: rút từng đơn thật ra và chèn lại vào vị trí tốt nhất nếu giảm chi phí."""
        for _ in range(self.ls_passes):
            improved = False
            for r in range(self.I.m):
                for k in list(self.routes[r]):
                    if k < 0: continue
                    before = self.route_cost(r, now); i = self.routes[r].index(k); self.routes[r].pop(i)
                    gain = before - self.route_cost(r, now)
                    c, r2, p = self.best_insertion(k, now)
                    if c < gain - 1e-6: self.routes[r2].insert(p, k); improved = improved or (r2 != r or True)
                    else: self.routes[r].insert(i, k)
            if not improved: break

    # ---------------- thực thi kế hoạch đến thời điểm `now`
    def advance(self, now):
        I = self.I; T, Dm = I.T, I.D
        for r in range(I.m):
            while True:
                real = [k for k in self.routes[r] if k >= 0]
                if real and self.tfree[r] <= now and self.wait != "none" and self._should_wait(r, real, now):
                    self.n_wait += 1; break
                if real and self.tfree[r] <= now:
                    k = real[0]; self.routes[r].remove(k)
                    dep = self.tfree[r]; arr = dep + T[self.pos[r], I.loc[k]]
                    st = max(arr, I.rel[k]); self.km += Dm[self.pos[r], I.loc[k]] / 1000
                    self.start_srv[k] = st; self.late[k] = max(0.0, st - I.l[k]); self.served_by[k] = r
                    self.tfree[r] = st + I.s[k]; self.pos[r] = I.loc[k]
                    continue
                # không còn đơn thật: định vị trước tới khách ảo đầu tiên (nếu có), rồi đứng chờ
                if (not real and self.reposition and self.routes[r] and self.tfree[r] <= now
                        and self.routes[r][0] < 0):
                    k = self.routes[r].pop(0); vl = self.vloc[k]; self.tfree[r] = max(self.tfree[r], now)
                    if vl != self.pos[r]:
                        self.km += Dm[self.pos[r], vl] / 1000; self.tfree[r] += T[self.pos[r], vl]; self.pos[r] = vl
                    continue
                break

    def _should_wait(self, r, real, now):
        """Chỉ chờ nếu MỌI đơn thật trên tuyến vẫn kịp hạn khi khởi hành muộn thêm một epoch + vùng đệm."""
        I = self.I; loc = I.loc[real]; rel = I.rel[real]; s = I.s[real]
        t = max(self.tfree[r], now) + self.epoch; p = self.pos[r]; slack = INF
        for i in range(len(real)):
            t = max(t + I.T[p, loc[i]], rel[i]); slack = min(slack, I.l[real[i]] - t); t += s[i]; p = loc[i]
        if slack < self.buf: return False
        if self.wait == "slack": return True
        if now - max(self.tfree[r], self.t0) > self.max_wait: return False   # không chờ quá max_wait liên tục
        return self.prob_fn(now, int(loc[0]), self.win) >= self.theta

    # ---------------- khách ảo
    def drop_virtual(self):
        for r in range(self.I.m): self.routes[r] = [k for k in self.routes[r] if k >= 0]
        self.vloc.clear(); self.vrel.clear(); self.vl.clear(); self.vs.clear()

    def add_virtual(self, now):
        if self.sampler is None: return
        for (loc, rel, tw_end, s) in self.sampler(now, self.rng):
            k = self.vid; self.vid -= 1
            self.vloc[k], self.vrel[k], self.vl[k], self.vs[k] = loc, rel, tw_end, s
            self.insert(k, now)

    # ---------------- vòng lặp chính
    def run(self):
        I = self.I; tic = time.perf_counter()
        if self.policy == "offline":
            for k in np.argsort(I.rel): self.insert(int(k), self.t0)
            self.local_search(self.t0); revealed = np.ones(I.n, bool)
        else:
            revealed = np.zeros(I.n, bool)
        now = self.t0; ep = 0; last_sample = -INF
        horizon_end = max(I.rel.max(), self.t0) + 6 * 3600
        while now <= horizon_end:
            self.advance(now)
            new = np.where(~revealed & (I.rel <= now))[0]
            if self.policy == "anticipatory" and now - last_sample >= self.resample:
                self.drop_virtual(); self.add_virtual(now); last_sample = now
            for k in new[np.argsort(I.rel[new])]:
                t1 = time.perf_counter(); self.insert(int(k), now); self.cpu += time.perf_counter() - t1; self.n_events += 1
            revealed[new] = True
            if ep % self.reopt_every == 0 and self.policy != "offline": self.local_search(now)
            if revealed.all() and not any(k >= 0 for R in self.routes for k in R): break
            now += self.epoch; ep += 1
        # phục vụ nốt các đơn còn lại rồi về kho
        self.drop_virtual(); self.advance(INF)
        for r in range(I.m): self.km += I.D[self.pos[r], 0] / 1000
        self.wall = time.perf_counter() - tic
        return self.summary()

    def summary(self):
        I = self.I; late = self.late
        return dict(km=self.km, n_late=int((late > 0).sum()), late_rate=float((late > 0).mean()),
                    late_min=float(late.sum() / 60), served=int(np.isfinite(self.start_srv).sum()), n=I.n,
                    vehicles_used=int(len(set(self.served_by[self.served_by >= 0]))),
                    ms_per_event=1000 * self.cpu / max(self.n_events, 1), wall_s=self.wall, n_wait=self.n_wait)


def human_baseline(inst):
    """Lộ trình thực tế của shipper trên cùng ma trận: kho → các AOI theo thứ tự pickup_time → kho."""
    I = inst; km = 0.0
    for c in np.unique(I.actual_courier):
        idx = np.where(I.actual_courier == c)[0]; idx = idx[np.argsort(I.actual_pickup[idx])]
        seq = [0] + [I.loc[k] for k in idx] + [0]
        km += sum(I.D[a, b] for a, b in zip(seq[:-1], seq[1:])) / 1000
    late = np.maximum(0, I.actual_pickup - I.l)
    return dict(km=km, n_late=int((late > 0).sum()), late_rate=float((late > 0).mean()), late_min=float(late.sum() / 60),
                served=I.n, n=I.n, vehicles_used=len(np.unique(I.actual_courier)), ms_per_event=np.nan, wall_s=0.0)


# ------------------------------------------------------------------ bộ lấy mẫu khách ảo
def make_sampler(inst, cell_of_loc, share, loc_weight, fc, d, mode, delta_min=60, day_start_h=7, H=2,
                 tw_len_s=7200, service_s=None, oracle_window=None):
    """Tạo hàm sampler(now, rng) → danh sách (loc, release, tw_end, service) của khách ảo cho H khung tới.
    mode ∈ {"HA","LightGBM","NB","oracle"}:
      - HA / LightGBM: N ~ Poisson(μ·share) theo từng ô; NB: N ~ NegBin(μ·share, r) (thinning giữ nguyên r);
      - oracle: dùng chính các đơn thật sẽ xuất hiện trong H khung tới (dự báo hoàn hảo).
    cell_of_loc: mảng ô dự báo của từng location (−1 nếu ngoài lưới); share[cell]: tỷ lệ đơn của ô thuộc region này;
    loc_weight: trọng số lịch sử của từng location để đặt khách ảo trong ô; fc: dict (t, h) → (μ[cells], r[cells])."""
    svc = service_s if service_s is not None else float(np.median(inst.s))
    cells = np.unique(cell_of_loc[cell_of_loc >= 0])
    locs_in = {c: np.where(cell_of_loc == c)[0] for c in cells}
    slot_s = delta_min * 60

    def sampler(now, rng):
        out = []; t_origin = int((now - day_start_h * 3600) // slot_s) - 1     # khung vừa kết thúc
        for h in range(1, H + 1):
            s0 = day_start_h * 3600 + (t_origin + h) * slot_s
            if mode == "oracle":
                idx = np.where((inst.rel >= s0) & (inst.rel < s0 + slot_s))[0]
                for k in idx: out.append((int(inst.loc[k]), float(inst.rel[k]), float(inst.l[k]), svc))
                continue
            key = (t_origin, h)
            if key not in fc: continue
            mu, r = fc[key]
            for c in cells:
                lam = mu[c] * share.get(c, 0.0)
                if lam <= 1e-6: continue
                if mode == "NB" and np.isfinite(r[c]): n = rng.negative_binomial(r[c], r[c] / (r[c] + lam))
                else: n = rng.poisson(lam)
                if n == 0: continue
                cand = locs_in[c]; wgt = loc_weight[cand]; wgt = wgt / wgt.sum() if wgt.sum() > 0 else None
                for _ in range(int(n)):
                    li = int(rng.choice(cand, p=wgt)); rel = s0 + rng.random() * slot_s
                    out.append((li, rel, rel + tw_len_s, svc))
        return out
    return sampler


# ------------------------------------------------------------------ xác suất có đơn mới (cho chiến lược chờ có dự báo)
def make_prob_fn(inst, cell_of_loc, share, fc, mode, delta_min=60, day_start_h=7, noise=0.0, seed=0):
    """prob(now, loc, window_s) = P(có ≥ 1 đơn mới trong ô của `loc`, thuộc region này, trong `window_s` giây tới).
    λ = μ_ô(khung kế tiếp) · share_ô · window/Δ.  NB: P0 = (r/(r+λ))^r (thinning giữ r);  Poisson: P0 = e^−λ.
    oracle: 1 nếu thực sự có đơn xuất hiện trong ô đó trong cửa sổ, ngược lại 0.
    Trước khi có dự báo (khung gốc đầu tiên) → trả về 0 (không chờ).
    Quy đổi khung Δ (60 phút) → cửa sổ w (5–30 phút): giả định cường độ đều trong khung, λ_w = μ·share·w/Δ.
    noise > 0 (chỉ oracle): lật kết quả với xác suất `noise` — oracle có nhiễu, dùng cho B3."""
    slot_s = delta_min * 60; rng = np.random.default_rng(seed)
    def prob(now, loc, window_s):
        c = cell_of_loc[loc]
        if c < 0: return 0.0
        if mode == "oracle":
            same = cell_of_loc[inst.loc] == c
            v = float(np.any(same & (inst.rel > now) & (inst.rel <= now + window_s)))
            return 1.0 - v if (noise > 0 and rng.random() < noise) else v
        t_origin = int((now - day_start_h * 3600) // slot_s) - 1
        key = (t_origin, 1)
        if key not in fc: return 0.0
        mu, r = fc[key]; lam = mu[c] * share.get(c, 0.0) * window_s / slot_s
        if lam <= 0: return 0.0
        if mode == "NB" and np.isfinite(r[c]):
            return float(1 - (r[c] / (r[c] + lam)) ** r[c])
        return float(1 - np.exp(-lam))
    return prob


# ------------------------------------------------------------------ mốc offline mạnh: PyVRP (HGS)
def offline_pyvrp(inst, time_limit_s=10, seed=0, max_relax=2):
    """Lời giải offline (biết trước mọi đơn) bằng PyVRP/HGS — mốc tham chiếu cho benchmark.
    Mô hình: mỗi đơn là một khách có cửa sổ [max(release,0), tw_end] (xe được đến sớm và chờ đơn xuất hiện),
    thời gian phục vụ s_i; xe xuất phát từ kho sau giờ bắt đầu ca; mục tiêu = tổng quãng đường (m).
    TW trong PyVRP là cứng: nếu lời giải không khả thi, nới tw_end thêm 120 phút mỗi lần (tối đa max_relax lần;
    nếu vẫn không khả thi → feasible=False, nên loại khỏi so sánh). Số phút trễ tính lại theo tw_end GỐC.
    Tương thích PyVRP 0.11.x (Python 3.10, Windows) và ≥ 0.14 (API có add_location)."""
    import warnings
    from pyvrp import Model
    from pyvrp.stop import MaxRuntime
    I = inst; T = np.rint(I.T).astype(np.int64); D = np.rint(I.D).astype(np.int64)
    rel = np.maximum(I.rel, 0).astype(np.int64); l0 = I.l.astype(np.int64)
    new_api = hasattr(Model, "add_location")
    for k in range(max_relax + 1):
        late_lim = np.maximum(l0, rel + T[0, I.loc]) + k * 7200
        m = Model()
        if new_api:                                  # PyVRP ≥ 0.14: khách gắn với location dùng chung
            dloc = m.add_location(0, 0); depot = m.add_depot(dloc)
            used = np.unique(I.loc); locs = {0: dloc}
            for u in used: locs[int(u)] = m.add_location(0, 0)
        else:                                        # PyVRP 0.11: mỗi khách là một nút có toạ độ riêng
            depot = m.add_depot(0, 0)
        for st in np.unique(I.veh_start):
            m.add_vehicle_type(num_available=int((I.veh_start == st).sum()), start_depot=depot, end_depot=depot,
                               tw_early=int(st))
        for i in range(I.n):
            kw = dict(service_duration=int(I.s[i]), tw_early=int(rel[i]), tw_late=int(late_lim[i]))
            if new_api: m.add_client(locs[int(I.loc[i])], **kw)
            else: m.add_client(0, 0, **kw)
        if new_api:
            keys = [0] + [int(u) for u in used]
            for a in keys:
                for b in keys:
                    m.add_edge(locs[a], locs[b], distance=int(D[a, b]) if a != b else 0, duration=int(T[a, b]) if a != b else 0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = m.solve(stop=MaxRuntime(time_limit_s), seed=seed, display=False)
        else:
            from pyvrp import solve
            nodes = np.r_[0, I.loc]                  # thứ tự nút trong ProblemData: depot, rồi các khách
            Dm = D[np.ix_(nodes, nodes)].copy(); Tm = T[np.ix_(nodes, nodes)].copy()
            np.fill_diagonal(Dm, 0); np.fill_diagonal(Tm, 0)
            data = m.data().replace(distance_matrices=[Dm], duration_matrices=[Tm])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = solve(data, stop=MaxRuntime(time_limit_s), seed=seed, display=False)
        if res.best.is_feasible(): break
    sol = res.best
    # tính lại thời điểm phục vụ theo ma trận gốc (chung cho mọi phiên bản)
    late = np.zeros(I.n); served = 0
    for r in sol.routes():
        if new_api: visits = [a.idx for a in r.schedule() if a.is_client()]
        else: visits = [v - 1 for v in r.visits()]          # 0.11: chỉ số khách tính cả depot đứng đầu
        t = float(r.start_time()) if hasattr(r, "start_time") else float(I.veh_start.min()); p = 0
        for ci in visits:
            t = max(t + I.T[p, I.loc[ci]], rel[ci]); late[ci] = max(0.0, t - l0[ci]); t += I.s[ci]; p = I.loc[ci]; served += 1
    return dict(km=sol.distance() / 1000, n_late=int((late > 0).sum()), late_rate=float((late > 0).mean()),
                late_min=float(late.sum() / 60), served=served, n=I.n,
                vehicles_used=int(sol.num_routes()), ms_per_event=np.nan, wall_s=float(res.runtime),
                feasible=bool(sol.is_feasible()), relax_steps=k)


# ------------------------------------------------------------------ B4: rolling-horizon HGS (giải lại định kỳ)
def _pyvrp_solve(Dm, Tm, n_dep, veh_start_node, veh_tw_early, end_node, svc, tw_early, tw_late, time_limit_s, seed):
    """Giải một bài VRPTW nhiều điểm xuất phát bằng PyVRP, ma trận theo NÚT (depot trước, khách sau).
    Tương thích PyVRP 0.11 (add_depot(x, y)) và ≥ 0.14 (add_location). Trả về (feasible, distance, {vehicle: [client idx]})."""
    import warnings
    from pyvrp import Model, solve
    from pyvrp.stop import MaxRuntime
    new_api = hasattr(Model, "add_location"); m = Model(); deps = []
    for _ in range(n_dep):
        deps.append(m.add_depot(m.add_location(0, 0)) if new_api else m.add_depot(0, 0))
    for v in range(len(veh_start_node)):
        m.add_vehicle_type(num_available=1, start_depot=deps[veh_start_node[v]], end_depot=deps[end_node],
                           tw_early=int(veh_tw_early[v]))
    for j in range(len(svc)):
        kw = dict(service_duration=int(svc[j]), tw_early=int(tw_early[j]), tw_late=int(tw_late[j]))
        if new_api: m.add_client(m.add_location(0, 0), **kw)
        else: m.add_client(0, 0, **kw)
    data = m.data().replace(distance_matrices=[Dm], duration_matrices=[Tm])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = solve(data, stop=MaxRuntime(time_limit_s), seed=seed, display=False)
    sol = res.best; plan = {}
    for r in sol.routes():
        if hasattr(r, "visits"): cl = [v - n_dep for v in r.visits()]                  # 0.11: chỉ số nút
        else: cl = [a.idx for a in r.schedule() if a.is_client()]                        # ≥ 0.14: chỉ số khách
        plan[int(r.vehicle_type())] = cl
    return bool(sol.is_feasible()), int(sol.distance()), plan


class RollingHGS(Sim):
    """Chính sách online mạnh (B4): giữa hai lần giải lại, đơn mới được chèn rẻ nhất; cứ `reopt_every` epoch
    (mặc định 3 × 5 phút = 15 phút) TOÀN BỘ kế hoạch chưa thực thi được giải lại bằng HGS (PyVRP) với:
      - xe r xuất phát tại vị trí đã cam kết pos[r], sớm nhất lúc max(tfree[r], now); kết thúc ở kho;
      - mỗi đơn đã lộ chưa phục vụ là một khách, TW cứng [0, l_i'] với l_i' = max(l_i, thời điểm sớm nhất có thể tới),
        nới thêm 120 phút/lần (tối đa `max_relax` lần) nếu không khả thi;
      - mục tiêu = tổng quãng đường (giống offline-HGS); open_end=True bỏ chặng quay về kho trong khi ca còn diễn ra
        (kế hoạch trong ca là tuyến mở, chặng về kho vẫn được tính vào km thực khi mô phỏng kết thúc).
    Lời giải HGS được nhận nếu khả thi và không dài hơn kế hoạch hiện tại (hoặc kế hoạch hiện tại có đơn trễ)."""
    def __init__(self, inst, hgs_time_s=1.0, hgs_seed=0, max_relax=2, open_end=True, **kw):
        kw.setdefault("reopt_every", 3)
        super().__init__(inst, policy="reactive", **kw)
        self.hgs_t = hgs_time_s; self.hgs_seed = hgs_seed; self.max_relax = max_relax; self.open_end = open_end
        self.n_resolve = 0; self.n_accept = 0; self.hgs_cpu = 0.0

    def _plan_cost(self, now):
        dist, late = 0.0, False
        for r in range(self.I.m):
            R = [k for k in self.routes[r] if k >= 0]
            if not R: continue
            loc = self.I.loc[R]; seq = np.r_[self.pos[r], loc] if self.open_end else np.r_[self.pos[r], loc, 0]
            dist += self.I.D[seq[:-1], seq[1:]].sum()
            st = self._schedule(r, now, loc, self.I.rel[R], self.I.s[R])
            late = late or bool((st > self.I.l[R] + 1).any())
        return dist, late

    def local_search(self, now):
        I = self.I; ks = np.array(sorted(k for R in self.routes for k in R if k >= 0), int)
        if len(ks) == 0: return
        tic = time.perf_counter(); self.n_resolve += 1
        start = np.maximum(self.tfree, now)
        nodes = np.r_[0, self.pos, I.loc[ks]]                      # nút 0 = kho (điểm kết thúc), 1..m = điểm xuất phát
        n_dep = 1 + I.m
        Dm = np.rint(I.D[np.ix_(nodes, nodes)]).astype(np.int64); Tm = np.rint(I.T[np.ix_(nodes, nodes)]).astype(np.int64)
        np.fill_diagonal(Dm, 0); np.fill_diagonal(Tm, 0)
        if self.open_end:   # tuyến mở trong ca: bỏ chi phí quay về kho (về kho chỉ tính khi hết đơn), giống chèn rẻ nhất
            Dm[:, 0] = 0; Tm[:, 0] = 0
        earliest = (start[:, None] + I.T[np.ix_(self.pos, I.loc[ks])]).min(0)
        tw0 = np.maximum(np.rint(I.l[ks]), np.ceil(earliest)).astype(np.int64)
        tw_e = np.zeros(len(ks), np.int64)
        best = None
        for k in range(self.max_relax + 1):
            feas, dist, plan = _pyvrp_solve(Dm, Tm, n_dep, np.arange(1, I.m + 1), np.rint(start).astype(np.int64), 0,
                                            np.rint(I.s[ks]).astype(np.int64), tw_e, tw0 + k * 7200,
                                            self.hgs_t, self.hgs_seed + self.n_resolve)
            if feas: best = (dist, plan); break
        if best is not None:
            inc_dist, inc_late = self._plan_cost(now)
            if inc_late or best[0] <= inc_dist + 1:
                for r in range(I.m): self.routes[r] = [int(ks[j]) for j in best[1].get(r, [])]
                self.n_accept += 1
        self.hgs_cpu += time.perf_counter() - tic

    def summary(self):
        out = super().summary()
        out.update(n_resolve=self.n_resolve, n_accept=self.n_accept, hgs_cpu_s=self.hgs_cpu); return out
