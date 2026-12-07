# %% [markdown]
# # QUEUE-Net: state-aware neural queueing for probabilistic EV charging load forecasting and transformer overload risk
# **Data:** ACN-Data — Z. J. Lee, T. Li, S. H. Low, "ACN-Data: Analysis and Applications of an Open EV Charging Dataset",
# Proc. ACM e-Energy '19, doi:10.1145/3307772.3328313. Sites: Caltech, JPL, Office001.
#
# **Method:** site load = power of vehicles already charging (conditioned on their elapsed time: conditional survival)
# + power of future arrivals (non-homogeneous Poisson intensity from a neural network) convolved with a learned,
# physically constrained charging kernel (monotone survival, power ≤ EVSE rating). Trained end-to-end on the aggregate
# load (analytic compound-Poisson moments) together with session-level likelihoods; quantiles by Monte Carlo.
#
# **Protocols:** L0 random days · L1 chronological · L2 site held out (+ chronological) · COVID-19 regime shift (FULL).
#
# **Run:** Runtime → T4 GPU. Put your free ACN-Data API token in Colab *Secrets* as `ACN_TOKEN`
# (key icon on the left), or paste it when asked. The token is never written to any output file.
# Alternatively, download session JSON files from https://ev.caltech.edu/dataset and place them in
# `MyDrive/EV_QUEUE/raw/` with the site name in the file name (e.g. `caltech_sessions.json`).

# %%
MODE = "QUICK"          # "QUICK" or "FULL"

# %%
import os, sys, io, re, json, time, math, gzip, warnings, random, shutil
warnings.filterwarnings("ignore")
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    os.system("pip -q install lightgbm >/dev/null 2>&1")
import numpy as np, pandas as pd

ROOT = os.environ.get("EVQ_ROOT", "/content/drive/MyDrive/EV_QUEUE" if IN_COLAB else "./EV_QUEUE")
RAW_DIR = os.environ.get("EVQ_RAW", os.path.join(ROOT, "raw"))
CACHE = os.path.join(ROOT, "cache")
VERSION = "v3"
OUT = os.path.join(ROOT, f"{MODE}_{VERSION}")
for d in [RAW_DIR, CACHE, OUT] + [os.path.join(OUT, s) for s in ["tables", "runs", "traces", "kernels"]]:
    os.makedirs(d, exist_ok=True)

CFG = dict(
    QUICK=dict(sites=["caltech", "jpl"], start="2018-11-01", end="2019-12-31",
               split=dict(train_end="2019-08-31", val_end="2019-09-30", cal_end="2019-10-31"),
               covid=None, seeds=[0], epochs=25, patience=5, train_every=2, eval_every=3, S=200, n_boot=500),
    FULL=dict(sites=["caltech", "jpl", "office001"], start="2018-11-01", end="2020-06-30",
              split=dict(train_end="2019-09-30", val_end="2019-10-31", cal_end="2019-11-30", test_end="2020-02-29"),
              covid=dict(start="2020-03-16", end="2020-06-30"), seeds=[0, 1, 2], epochs=40, patience=6,
              train_every=1, eval_every=3, S=300, n_boot=1000),
)[MODE]
CFG.setdefault("split", {}); CFG["split"].setdefault("test_end", CFG["end"])
CFG.update(dt_min=15, H=96, L=128, Tcap=192, QLEV=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
           models=["SNaive-EQ", "QGBDT", "MQ-LSTM", "BU-static", "QUEUE-Net"],
           ablations=["QUEUE-noState", "QUEUE-noIntent", "QUEUE-noAFT", "QUEUE-noCox", "QUEUE-noE2E", "QUEUE-noPhys"], lam_reg=0.01, tz="America/Los_Angeles",
           rating_q=0.9, api="https://ev.caltech.edu/api/v1/")
if os.environ.get("EVQ_SMOKE"): CFG.update(epochs=2, patience=1, S=50, n_boot=30, seeds=[0])   # testing only
print(MODE, json.dumps(CFG, default=str))
T_START = time.time()
QLEV = np.array(CFG["QLEV"]); H, L = CFG["H"], CFG["L"]

# %% [markdown]
# ## 1. Sessions: local JSON files first, otherwise the ACN-Data API (token required)

# %%
def rfc1123(ts):
    return pd.Timestamp(ts).tz_localize("UTC").strftime("%a, %d %b %Y %H:%M:%S GMT")

def get_token():
    tok = os.environ.get("ACN_TOKEN")
    if not tok and IN_COLAB:
        try:
            from google.colab import userdata
            tok = userdata.get("ACN_TOKEN")
        except Exception:
            tok = None
    if not tok:
        import getpass
        tok = getpass.getpass("ACN-Data API token: ")
    return tok.strip()

def fetch_api(site, start, end, token):
    import requests
    where = f'connectionTime>="{rfc1123(start)}" and connectionTime<="{rfc1123(end)}"'
    url = CFG["api"] + f"sessions/{site}"
    params = {"where": where, "sort": "connectionTime"}
    items, page = [], 0
    while url:
        r = requests.get(url, auth=(token, ""), params=params, timeout=120)
        r.raise_for_status()
        js = r.json(); items += js.get("_items", [])
        nxt = js.get("_links", {}).get("next")
        url = (CFG["api"] + nxt["href"]) if nxt else None
        params = None; page += 1
        if page % 20 == 0: print(f"  {site}: {len(items)} sessions")
    return items

def load_sessions(site):
    cache = os.path.join(CACHE, f"acn_{site}_{CFG['start']}_{CFG['end']}.json.gz")
    if os.path.exists(cache):
        return json.load(gzip.open(cache, "rt"))
    local = [f for f in sorted(os.listdir(RAW_DIR)) if f.lower().endswith(".json") and site in f.lower()]
    if local:
        items = []
        for f in local:
            js = json.load(open(os.path.join(RAW_DIR, f)))
            items += js["_items"] if isinstance(js, dict) else js
        print(f"{site}: {len(items)} sessions from local files {local}")
    else:
        items = fetch_api(site, CFG["start"], pd.Timestamp(CFG["end"]) + pd.Timedelta(days=1), get_token())
        print(f"{site}: {len(items)} sessions from the ACN-Data API")
    json.dump(items, gzip.open(cache, "wt"))
    return items

def to_frame(items, site):
    rows = []
    for it in items:
        ui = it.get("userInputs") or []
        last = ui[-1] if isinstance(ui, list) and ui else {}
        rows.append(dict(site=site, sessionID=it.get("sessionID"), stationID=it.get("stationID"), userID=it.get("userID"),
                         arr=it.get("connectionTime"), dep=it.get("disconnectTime"), done=it.get("doneChargingTime"),
                         kwh=it.get("kWhDelivered"), kwh_req=last.get("kWhRequested"), min_avail=last.get("minutesAvailable")))
    df = pd.DataFrame(rows)
    for c in ["arr", "dep", "done"]:
        df[c] = pd.to_datetime(df[c], utc=True, errors="coerce").dt.tz_convert(None)
    df["kwh"] = pd.to_numeric(df["kwh"], errors="coerce")
    df["done"] = df["done"].where(df["done"].notna() & (df["done"] <= df["dep"]), df["dep"])
    return df

SESS = []
for s in CFG["sites"]:
    SESS.append(to_frame(load_sessions(s), s))
SESS = pd.concat(SESS, ignore_index=True)
n0 = len(SESS)
SESS = SESS[SESS.arr.notna() & SESS.dep.notna() & (SESS.kwh > 0.1) & (SESS.dep > SESS.arr)]
SESS = SESS[(SESS.arr >= pd.Timestamp(CFG["start"])) & (SESS.arr < pd.Timestamp(CFG["end"]) + pd.Timedelta(days=1))]
SESS["charge_h"] = ((SESS.done - SESS.arr).dt.total_seconds() / 3600).clip(lower=0.25)
SESS["p"] = SESS.kwh / SESS.charge_h
print(f"sessions kept {len(SESS)}/{n0}")

# %% [markdown]
# ## 2. 15-minute grid, site load, arrivals, occupancy and calendar features
# Load in bin t = Σ p_i · 1{a_i ≤ t < a_i + Tc_i} with constant session power p_i = kWh / charging time
# (uniform-power approximation of the session record, used identically for all models).

# %%
from pandas.tseries.holiday import USFederalHolidayCalendar
DT = pd.Timedelta(minutes=CFG["dt_min"])
HOL = set(USFederalHolidayCalendar().holidays(start="2018-01-01", end="2021-12-31").date)
PMAX = float(np.quantile(SESS.p, 0.995))
print("EVSE power cap (99.5th pct of session power):", round(PMAX, 2), "kW")

def fourier(x, period, k):
    return np.concatenate([np.c_[np.sin(2 * np.pi * j * x / period), np.cos(2 * np.pi * j * x / period)] for j in range(1, k + 1)], 1)

class Site:
    def __init__(self, name, df):
        self.name = name
        t0 = pd.Timestamp(CFG["start"]); t1 = pd.Timestamp(CFG["end"]) + pd.Timedelta(days=1)
        self.grid = pd.date_range(t0, t1, freq=DT, inclusive="left")
        T = len(self.grid); self.T = T
        df = df.sort_values("arr")
        a = ((df.arr - t0) / DT).astype(int).values
        tc = np.clip(np.ceil((df.done - df.arr) / DT).astype(int).values, 1, CFG["Tcap"])
        d = np.clip(np.ceil((df.dep - df.arr) / DT).astype(int).values, 1, 4 * CFG["Tcap"])
        tc = np.minimum(tc, d)
        p = np.minimum(df.p.values, PMAX)
        ok = (a >= 0) & (a < T)
        self.a, self.tc, self.d, self.p = a[ok], tc[ok], d[ok], p[ok]
        self.user = df.userID.values[ok]; self.station = df.stationID.values[ok]
        kr = pd.to_numeric(df.kwh_req, errors="coerce").values[ok]; mav = pd.to_numeric(df.min_avail, errors="coerce").values[ok]
        has = np.isfinite(kr) & np.isfinite(mav) & (kr > 0) & (mav > 0)
        self.kreq = np.where(has, kr, 0.0)
        # driver-declared intent from the mobile app (known at plug-in): requested energy and stated parking time
        self.ui = np.c_[np.where(has, np.log1p(kr), 0), np.where(has, np.log1p(mav / 60), 0), has].astype(np.float32)
        diff = np.zeros(T + 1); np.add.at(diff, self.a, self.p); np.add.at(diff, np.minimum(self.a + self.tc, T), -self.p)
        self.y = np.round(np.maximum(np.cumsum(diff)[:T], 0), 4)        # remove floating-point residues
        occ = np.zeros(T + 1); np.add.at(occ, self.a, 1); np.add.at(occ, np.minimum(self.a + self.d, T), -1)
        self.occ = np.cumsum(occ)[:T]
        self.n = np.bincount(self.a, minlength=T).astype(float)
        loc = self.grid.tz_localize("UTC").tz_convert(CFG["tz"])
        self.lday = np.asarray(loc.tz_localize(None).normalize()).astype("datetime64[D]")
        how = np.asarray(loc.dayofweek * 96 + loc.hour * 4 + loc.minute // 15).astype(float)
        hod = np.asarray(loc.hour * 4 + loc.minute // 15).astype(float)
        hol = np.array([dd in HOL for dd in loc.date], float)
        wkend = np.asarray(loc.dayofweek >= 5).astype(float)
        self.how = how.astype(int); self.hod = hod.astype(int)
        cal = np.c_[fourier(how, 672, 6), fourier(hod, 96, 4), wkend, hol]
        # 4-week same-weekday history levels (strictly past) for arrivals and load
        self.lvl_n = self._lvl(self.n); self.lvl_y = self._lvl(self.y)
        # 28-day site summaries known on each local day (charging time and power medians)
        days = np.unique(self.lday); med_tc, med_p = {}, {}
        sd = self.lday[self.a]
        g_tc, g_p = np.median(self.tc), np.median(self.p)
        for dd in days:
            m = (sd >= dd - np.timedelta64(28, "D")) & (sd < dd)
            med_tc[dd] = np.median(self.tc[m]) if m.sum() >= 20 else g_tc
            med_p[dd] = np.median(self.p[m]) if m.sum() >= 20 else g_p
        self.med_tc = np.array([med_tc[dd] for dd in self.lday]); self.med_p = np.array([med_p[dd] for dd in self.lday])
        self.Xk = cal.astype(np.float32)
        # accelerated-failure-time transfer: site charging-time and power scales from the previous 28 days (history only)
        self.rtc = (self.med_tc / 8.0).astype(np.float32); self.rp = (self.med_p / 5.0).astype(np.float32)
        self.n_evse = len(pd.unique(self.station))
        self.cap = self.n_evse * PMAX
        self.day_index = {dd: i for i, dd in enumerate(days)}

    def _lvl(self, x):
        T = self.T; out = np.full(T, np.nan); W = 672
        acc = np.zeros(T); cnt = np.zeros(T)
        for k in range(1, 5):
            sh = np.full(T, np.nan); sh[k * W:] = x[: T - k * W]
            ok = ~np.isnan(sh); acc[ok] += sh[ok]; cnt[ok] += 1
        out = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
        sm = out.copy(); sm[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
        return sm

    def bins_between(self, d0, d1):
        """Bin indices whose local day is in [d0, d1]."""
        d0 = np.datetime64(pd.Timestamp(d0).date()); d1 = np.datetime64(pd.Timestamp(d1).date())
        return np.flatnonzero((self.lday >= d0) & (self.lday <= d1))

SITES = {s: Site(s, SESS[SESS.site == s]) for s in CFG["sites"]}
inv = []
for s, S in SITES.items():
    df = SESS[SESS.site == s]
    inv.append(dict(site=s, sessions=len(df), users=df.userID.nunique(), evse=S.n_evse, first=str(df.arr.min()), last=str(df.arr.max()),
                    mean_kwh=df.kwh.mean(), median_charge_h=df.charge_h.median(), mean_load_kw=S.y.mean(), max_load_kw=S.y.max(),
                    cap_kw=S.cap, user_input_frac=df.kwh_req.notna().mean()))
inv = pd.DataFrame(inv); inv.to_csv(os.path.join(OUT, "tables", "inventory.csv"), index=False); print(inv.round(2).to_string())

# %% [markdown]
# ## 3. Forecast origins and batches (all information strictly up to the end of the origin bin)

# %%
DK = SITES[CFG["sites"][0]].Xk.shape[1]
DI = DK + 6

def origins(S, bins, every):
    """Origins t0 whose horizon fits and whose history summaries exist."""
    t = bins[(bins >= 4 * 672 + L) & (bins + H < S.T)]
    t = t[np.isfinite(S.lvl_n[np.minimum(t + H, S.T - 1)])]
    return t[t % (4 * every) == 0]

def today_ratio(S, t0):
    d = S.lday[t0]; st = np.searchsorted(S.lday, d)
    A = S.n[st:t0 + 1].sum(); E = np.nansum(S.lvl_n[st:t0 + 1])
    return math.log((A + 1) / (E + 1))

def hist_ratios(S, t0):
    """Arrival level relative to the 4-week same-weekday history: so far today, yesterday, last 7 days (all strictly past)."""
    d = S.lday[t0]; st = np.searchsorted(S.lday, d)
    y0 = max(0, st - 96); w0 = max(0, st - 7 * 96)
    f = lambda a, b: math.log((S.n[a:b].sum() + 1) / (np.nansum(S.lvl_n[a:b]) + 1))
    return f(st, t0 + 1), f(y0, st), f(w0, st)

def make_batch(S, t0s, state=True):
    B = len(t0s); fut = t0s[:, None] + 1 + np.arange(H)[None]
    Xk_f = S.Xk[fut]
    lvl = np.nan_to_num(S.lvl_n[fut], nan=np.nanmean(S.lvl_n))
    r = np.array([hist_ratios(S, t) for t in t0s])
    sameday = (S.lday[fut] == S.lday[t0s][:, None]).astype(np.float32)
    Xi_f = np.concatenate([Xk_f, np.log(lvl + 0.05)[..., None], np.broadcast_to(r[:, None, :], (B, H, 3)),
                           np.broadcast_to((np.arange(H) / H)[None, :, None], (B, H, 1)), sameday[..., None]], -1)
    # sessions that arrived in the last L bins (status at t0 known when state=True)
    lo = np.searchsorted(S.a, t0s - L + 1); hi = np.searchsorted(S.a, t0s, side="right")
    A = max(1, int((hi - lo).max()))
    ia = np.zeros((B, A), int); ma = np.zeros((B, A), bool)
    for i in range(B):
        k = hi[i] - lo[i]; ia[i, :k] = np.arange(lo[i], hi[i]); ma[i, :k] = True
    e = t0s[:, None] - S.a[ia]
    chg = ma & (S.a[ia] + S.tc[ia] > t0s[:, None])
    return dict(sameday=sameday, rtc_f=S.rtc[fut], rp_f=S.rp[fut], rtc_a=S.rtc[S.a[ia]], rp_a=S.rp[S.a[ia]], xu_a=(S.ui[ia] * ma[..., None]).astype(np.float32),
                t0=t0s, Xk_f=Xk_f.astype(np.float32), Xi_f=Xi_f.astype(np.float32), lvl=lvl.astype(np.float32),
                y=S.y[fut].astype(np.float32), n=S.n[fut].astype(np.float32), Xk_a=S.Xk[S.a[ia]].astype(np.float32),
                e=np.where(ma, e, 0), pa=np.where(ma, S.p[ia], 0).astype(np.float32), chg=chg, ma=ma,
                cap=np.full(B, S.cap, np.float32), y_now=S.y[t0s].astype(np.float32))

# %% [markdown]
# ## 4. QUEUE-Net

# %%
import torch, torch.nn as nn, torch.nn.functional as F
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV)
if DEV == "cpu": print("WARNING: no GPU. In Colab choose Runtime > Change runtime type > T4 GPU, then Run all (results are cached).")
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
def T_(x, dtype=torch.float32): return torch.as_tensor(x, dtype=dtype, device=DEV)

def mlp(i, o, d=96): return nn.Sequential(nn.Linear(i, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, o))

def aft_interp(Cb, r):
    """Survival on a site-rescaled time axis: C(k) = Cb(k / r), linear interpolation, flat beyond the grid."""
    n = Cb.shape[-1]
    x = (torch.arange(n, device=Cb.device, dtype=Cb.dtype) / r.unsqueeze(-1)).clamp(max=n - 1)
    i0 = x.floor().long(); i1 = (i0 + 1).clamp(max=n - 1); w = x - i0.to(x.dtype)
    return torch.gather(Cb, -1, i0) * (1 - w) + torch.gather(Cb, -1, i1) * w

class QueueNet(nn.Module):
    def __init__(self, phys=True, aft=True):
        super().__init__()
        self.phys, self.aft = phys, aft
        self.ker = mlp(DK, L + 2); self.kerc = mlp(DK + 3, L + 2); self.lam = mlp(DI, 1)
        with torch.no_grad():
            for k in (self.ker, self.kerc): k[-1].bias[:L] = -2.5
            self.lam[-1].bias.zero_()
        self.log_k = nn.Parameter(torch.tensor(math.log(10.0)))   # Cox day-effect shape: Z ~ Gamma(k, 1/k)
        self.cox = True
    def kernels(self, xk, rtc, rp, xu=None):
        """Returns hazards h (..,L), survival of charging C (..,L) with C[0]=1, mean power mu, power CV."""
        o = self.ker(xk) if xu is None else self.kerc(torch.cat([xk, xu], -1))
        one = torch.ones_like(o[..., :1])
        if self.phys:   # monotone survival of charging time, power within EVSE rating
            h0 = torch.sigmoid(o[..., :L]); Cb = torch.cat([one, torch.cumprod(1 - h0, -1)], -1)
            mu = PMAX * torch.sigmoid(o[..., L] + (torch.log(rp) if self.aft else 0))
        else:           # unconstrained ablation
            Cb = torch.cat([one, torch.sigmoid(o[..., :L] + 2.5)], -1)
            mu = F.softplus(o[..., L]) * 3 * (rp if self.aft else 1)
        C = aft_interp(Cb, rtc) if self.aft else Cb
        h = (1 - C[..., 1:] / C[..., :-1].clamp(min=1e-6)).clamp(1e-6, 1 - 1e-6)
        cv = F.softplus(o[..., L + 1]) * 0.5 + 0.05
        return h, C[..., :L], mu, cv
    def intensity(self, xi, lvl):
        f = self.lam(xi).squeeze(-1).clamp(-5, 5); self.last_f = f
        return (lvl + 0.05) * torch.exp(f)

LAGIDX = torch.clamp(torch.arange(H)[None, :] - torch.arange(H)[:, None], 0, L - 1).to(DEV)    # [j, i] = i - j
LAGOK = (torch.arange(H)[None, :] >= torch.arange(H)[:, None]).float().to(DEV)

def moments(model, b, state=True, intent=True):
    lam = model.intensity(T_(b["Xi_f"]), T_(b["lvl"]))
    _, Cf, muf, cvf = model.kernels(T_(b["Xk_f"]), T_(b["rtc_f"]), T_(b["rp_f"]))
    M = Cf[:, torch.arange(H, device=DEV)[:, None], LAGIDX] * LAGOK          # (B, j, i) = C_j(i - j)
    w1 = lam * muf; w2 = lam * muf ** 2 * (1 + cvf ** 2)
    mean = torch.einsum("bj,bji->bi", w1, M); var = torch.einsum("bj,bji->bi", w2, M)
    if model.cox:   # doubly stochastic (Cox) arrivals: one gamma day effect for the rest of today, one for tomorrow
        sd = T_(b["sameday"])
        for g in (sd, 1 - sd):
            var = var + torch.exp(-model.log_k) * torch.einsum("bj,bji->bi", w1 * g, M) ** 2
    _, Ca, mua, cva = model.kernels(T_(b["Xk_a"]), T_(b["rtc_a"]), T_(b["rp_a"]), T_(b["xu_a"]) if (state and intent) else None)
    e = T_(b["e"], torch.long); ma = T_(b["ma"]); chg = T_(b["chg"])
    lag = (e[..., None] + 1 + torch.arange(H, device=DEV)[None, None])
    okl = (lag < L).float(); lagc = lag.clamp(max=L - 1)
    Cl = torch.gather(Ca, 2, lagc) * okl
    if state:
        Ce = torch.gather(Ca, 2, e[..., None].clamp(max=L - 1)).clamp(min=1e-6)
        q = (Cl / Ce).clamp(0, 1); pa = T_(b["pa"])[..., None]
        mean = mean + (chg[..., None] * pa * q).sum(1); var = var + (chg[..., None] * pa ** 2 * q * (1 - q)).sum(1)
    else:   # arrivals known, status and power unknown: unconditional survival, mean power
        q = Cl; m1 = mua[..., None]
        mean = mean + (ma[..., None] * m1 * q).sum(1)
        var = var + (ma[..., None] * (m1 ** 2 * (1 + cva[..., None] ** 2) * q - (m1 * q) ** 2)).sum(1)
    return mean, var.clamp(min=1e-3), lam

def session_nll(model, xk, rtc, rp, xu, tc, p, intent=True):
    out = _session_nll(model.kernels(xk, rtc, rp), tc, p)
    if intent: out = out + _session_nll(model.kernels(xk, rtc, rp, xu), tc, p)
    return out

def _session_nll(ker, tc, p):
    h, C, mu, cv = ker
    n = tc.clamp(max=L)
    k = torch.arange(L, device=DEV)[None]
    surv = (k < (n - 1)[:, None]).float()
    ll = (torch.log1p(-h.clamp(max=1 - 1e-6)) * surv).sum(1)
    ev = (tc <= L).float()
    ll = ll + ev * torch.log(torch.gather(h, 1, (n - 1)[:, None]).squeeze(1).clamp(min=1e-6))
    cens = 1 - ev
    ll = ll + cens * torch.log1p(-torch.gather(h, 1, (n - 1)[:, None]).squeeze(1).clamp(max=1 - 1e-6))
    s2 = torch.log1p(cv ** 2); m = torch.log(mu.clamp(min=1e-3)) - s2 / 2
    llp = -0.5 * (torch.log(p.clamp(min=1e-3)) - m) ** 2 / s2 - 0.5 * torch.log(s2) - torch.log(p.clamp(min=1e-3))
    return -(ll + llp).mean()

def train_queue(name, train_sets, val_sets, seed):
    """train_sets / val_sets: list of (Site, origins array)."""
    set_seed(seed); rng = np.random.default_rng(seed)
    model = QueueNet(phys=(name != "QUEUE-noPhys"), aft=(name != "QUEUE-noAFT")).to(DEV)
    model.cox = name != "QUEUE-noCox"
    intent = name != "QUEUE-noIntent"
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    state = name != "QUEUE-noState"; agg_w = 0.0 if name == "QUEUE-noE2E" else 1.0
    sess = []   # training sessions: arrival before the last training origin
    for S, t0 in train_sets:
        m = S.a <= t0.max()
        sess.append((S.Xk[S.a[m]], S.tc[m], S.p[m], S.rtc[S.a[m]], S.rp[S.a[m]], S.ui[m]))
    SX, STC, SP, SR, SRP, SU = [np.concatenate([s[i] for s in sess]) for i in range(6)]
    items = [(si, t) for si, (S, t0) in enumerate(train_sets) for t in t0]
    def val_score():
        model.eval(); tot, cnt = 0.0, 0
        with torch.no_grad():
            for S, t0 in val_sets:
                for i in range(0, len(t0), 128):
                    b = make_batch(S, t0[i:i + 128]); mean, var, _ = moments(model, b, state, intent)
                    y = T_(b["y"]); tot += float((0.5 * torch.log(var) + (y - mean) ** 2 / (2 * var)).sum()); cnt += y.numel()
        return tot / cnt
    best, best_state, bad = np.inf, None, 0
    for ep in range(CFG["epochs"]):
        model.train(); order = rng.permutation(len(items))
        for i in range(0, len(order), 64):
            chunk = [items[j] for j in order[i:i + 64]]
            loss = 0.0
            for si in set(c[0] for c in chunk):
                S = train_sets[si][0]; t0s = np.array([c[1] for c in chunk if c[0] == si])
                b = make_batch(S, t0s); mean, var, lam = moments(model, b, state, intent)
                y = T_(b["y"]); n = T_(b["n"])
                agg = (0.5 * torch.log(var) + (y - mean) ** 2 / (2 * var)).mean()
                arr = (lam - n * torch.log(lam.clamp(min=1e-6))).mean() + CFG["lam_reg"] * (model.last_f ** 2).mean()
                loss = loss + agg_w * agg + arr
            js = rng.integers(0, len(STC), 512)
            loss = loss + session_nll(model, T_(SX[js]), T_(SR[js]), T_(SRP[js]), T_(SU[js]), T_(STC[js], torch.long), T_(SP[js]), intent)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sc = val_score()
        if sc < best - 1e-4: best, bad, best_state = sc, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= CFG["patience"]: break
    model.load_state_dict(best_state); model.eval()
    return model, dict(epochs=ep + 1, val_nll=best, params=int(sum(p.numel() for p in model.parameters())))

# %% [markdown]
# ## 5. Monte-Carlo simulation of the queue (QUEUE-Net, its ablations and the empirical bottom-up baseline)

# %%
def simulate(b, lam, Cf, muf, cvf, Ca, mua, cva, S, phys=True, state=True, k=None):
    """Exact sampling: Poisson arrivals, charging times from the survival kernels, lognormal session power."""
    B = lam.shape[0]
    Cf = torch.cummin(Cf, -1).values; Ca = torch.cummin(Ca, -1).values      # valid survival for sampling (no-op when constrained)
    lam_s = lam[:, None, :].expand(B, S, H)
    if k is not None:   # Cox day effects
        gd = torch.distributions.Gamma(k, k).sample((B, S, 2)).to(DEV)
        sd = T_(b["sameday"])[:, None, :]
        lam_s = lam_s * (sd * gd[..., :1] + (1 - sd) * gd[..., 1:])
    n = torch.poisson(lam_s.contiguous())                                          # (B,S,H)
    N = int(min(max(1, n.max().item()), 40))
    m = (torch.arange(N, device=DEV)[None, None, None] < n[..., None]).float()   # (B,S,H,N)
    Fcdf = (1 - Cf).contiguous()                                                  # (B,H,L) nondecreasing
    u = torch.rand(B, H, S * N, device=DEV)
    tc = torch.searchsorted(Fcdf, u).clamp(min=1).view(B, H, S, N).permute(0, 2, 1, 3)   # (B,S,H,N)
    s2 = torch.log1p(cvf ** 2); mlog = torch.log(muf.clamp(min=1e-3)) - s2 / 2
    p = torch.exp(mlog[:, None, :, None] + torch.sqrt(s2)[:, None, :, None] * torch.randn(B, S, H, N, device=DEV))
    if phys: p = p.clamp(max=PMAX)
    p = p * m
    j = torch.arange(H, device=DEV)[None, None, :, None].expand(B, S, H, N)
    end = (j + tc).clamp(max=H)
    diff = torch.zeros(B, S, H + 1, device=DEV)
    diff.scatter_add_(2, j.reshape(B, S, -1), p.reshape(B, S, -1)); diff.scatter_add_(2, end.reshape(B, S, -1), -p.reshape(B, S, -1))
    ysim = torch.cumsum(diff, 2)[..., :H]
    # vehicles that arrived before the origin
    e = T_(b["e"], torch.long); A = e.shape[1]
    Fa = (1 - Ca).contiguous()
    ua = torch.rand(B, A, S, device=DEV)
    if state:
        Ce = torch.gather(Ca, 2, e[..., None].clamp(max=L - 1))                  # (B,A,1)
        tgt = 1 - Ce * (1 - ua)
        tca = torch.searchsorted(Fa, tgt)
        pa = T_(b["pa"])[..., None].expand(B, A, S); act = T_(b["chg"])[..., None].expand(B, A, S)
    else:
        tca = torch.searchsorted(Fa, ua).clamp(min=1)
        s2a = torch.log1p(cva ** 2); ml = torch.log(mua.clamp(min=1e-3)) - s2a / 2
        pa = torch.exp(ml[..., None] + torch.sqrt(s2a)[..., None] * torch.randn(B, A, S, device=DEV))
        if phys: pa = pa.clamp(max=PMAX)
        act = T_(b["ma"])[..., None].expand(B, A, S)
    rem = (tca - e[..., None] - 1).clamp(min=0, max=H)                          # future bins still charging
    pa = pa * act * (rem > 0)
    da = torch.zeros(B, S, H + 1, device=DEV)
    zero = torch.zeros_like(rem)
    da.scatter_add_(2, zero.permute(0, 2, 1).reshape(B, S, -1), pa.permute(0, 2, 1).reshape(B, S, -1))
    da.scatter_add_(2, rem.permute(0, 2, 1).reshape(B, S, -1), -pa.permute(0, 2, 1).reshape(B, S, -1))
    ysim = ysim + torch.cumsum(da, 2)[..., :H]
    ysim = torch.minimum(ysim.clamp(min=0), T_(b["cap"])[:, None, None])
    return torch.round(ysim * 1e4) / 1e4

def predict_queue(model, S_, t0s, name, nsamp, rating):
    state = name != "QUEUE-noState"; intent = state and name != "QUEUE-noIntent"; out_q, out_p = [], []
    with torch.no_grad():
        for i in range(0, len(t0s), 32):
            b = make_batch(S_, t0s[i:i + 32])
            lam = model.intensity(T_(b["Xi_f"]), T_(b["lvl"]))
            _, Cf, muf, cvf = model.kernels(T_(b["Xk_f"]), T_(b["rtc_f"]), T_(b["rp_f"]))
            _, Ca, mua, cva = model.kernels(T_(b["Xk_a"]), T_(b["rtc_a"]), T_(b["rp_a"]), T_(b["xu_a"]) if intent else None)
            ys = simulate(b, lam, Cf, muf, cvf, Ca, mua, cva, nsamp, phys=model.phys, state=state,
                          k=torch.exp(model.log_k).detach().cpu() if model.cox else None)
            out_q.append(torch.quantile(ys, T_(QLEV), dim=1).permute(1, 2, 0).cpu().numpy())
            out_p.append((ys > rating).float().mean(1).cpu().numpy())
    return np.concatenate(out_q), np.concatenate(out_p)

class Empirical:
    """Two-stage bottom-up baseline: historical arrival rates + Kaplan–Meier charging kernels and power by hour of day."""
    def __init__(self, train_sets):
        a_hod = np.concatenate([S.hod[S.a[S.a <= t0.max()]] for S, t0 in train_sets]) // 4
        tc = np.concatenate([S.tc[S.a <= t0.max()] for S, t0 in train_sets]); p = np.concatenate([S.p[S.a <= t0.max()] for S, t0 in train_sets])
        self.C = np.zeros((24, L)); self.mu = np.zeros(24); self.cv = np.zeros(24)
        for hh in range(24):
            mk = a_hod == hh
            if mk.sum() < 20: mk = np.ones_like(mk)
            t = np.minimum(tc[mk], L); surv = np.array([(t > k).mean() for k in range(L)]); surv[0] = 1.0
            self.C[hh] = surv; self.mu[hh] = p[mk].mean(); self.cv[hh] = p[mk].std() / p[mk].mean()
    def predict(self, S_, t0s, nsamp, rating, state=True):
        out_q, out_p = [], []
        with torch.no_grad():
            for i in range(0, len(t0s), 32):
                b = make_batch(S_, t0s[i:i + 32])
                fut = b["t0"][:, None] + 1 + np.arange(H)[None]; hf = S_.hod[fut] // 4
                lo = np.searchsorted(S_.a, b["t0"] - L + 1)
                ia = np.clip(lo[:, None] + np.arange(b["e"].shape[1])[None], 0, len(S_.a) - 1); ha = S_.hod[S_.a[ia]] // 4
                ys = simulate(b, T_(b["lvl"]), T_(self.C[hf]), T_(self.mu[hf]), T_(self.cv[hf]), T_(self.C[ha]), T_(self.mu[ha]),
                              T_(self.cv[ha]), nsamp, phys=True, state=state)
                out_q.append(torch.quantile(ys, T_(QLEV), dim=1).permute(1, 2, 0).cpu().numpy())
                out_p.append((ys > rating).float().mean(1).cpu().numpy())
        return np.concatenate(out_q), np.concatenate(out_p)

# %% [markdown]
# ## 6. Direct quantile baselines: seasonal naive with empirical errors, quantile GBDT, MQ-LSTM

# %%
def scale_of(S_, t0s):
    st = np.maximum(t0s - 28 * 96, 0)
    cs = np.r_[0, np.cumsum(S_.y)]
    return ((cs[t0s + 1] - cs[st]) / np.maximum(t0s + 1 - st, 1) + 1.0).astype(np.float32)

def declared_remaining(S_, t0s):
    """Sum over vehicles charging at t0 of driver-declared energy still to deliver (kWh)."""
    lo = np.searchsorted(S_.a, t0s - L + 1); hi = np.searchsorted(S_.a, t0s, side="right"); out = np.zeros(len(t0s))
    for i, t in enumerate(t0s):
        j = np.arange(lo[i], hi[i]); c = j[(S_.a[j] + S_.tc[j] > t) & (S_.kreq[j] > 0)]
        out[i] = np.maximum(S_.kreq[c] - S_.p[c] * 0.25 * (t - S_.a[c] + 1), 0).sum()
    return out

def direct_features(S_, t0s):
    fut = t0s[:, None] + 1 + np.arange(H)[None]; sc = scale_of(S_, t0s)[:, None]
    lag_w = S_.y[fut - 672] / sc; lvl = np.nan_to_num(S_.lvl_y[fut], nan=0) / sc
    now = np.broadcast_to((S_.y[t0s] / sc[:, 0])[:, None], fut.shape); occ = np.broadcast_to(S_.occ[t0s][:, None], fut.shape) / 20
    rr = np.array([hist_ratios(S_, t) for t in t0s])
    r, r_y, r_w = [np.broadcast_to(rr[:, i][:, None], fut.shape) for i in range(3)]
    hh = np.broadcast_to(np.arange(H)[None] / H, fut.shape)
    dr = np.broadcast_to((declared_remaining(S_, t0s) / sc[:, 0] / 4)[:, None], fut.shape)
    X = np.concatenate([S_.Xk[fut], np.stack([lag_w, lvl, now, occ, r, r_y, r_w, hh, dr], -1)], -1).astype(np.float32)
    return X, sc

def pinball(y, q):
    d = y[..., None] - q
    return np.maximum(QLEV * d, (QLEV - 1) * d)

class SNaive:
    def __init__(self, train_sets):
        res = []
        for S_, t0 in train_sets:
            fut = t0[:, None] + 1 + np.arange(H)[None]; res.append(S_.y[fut] - S_.y[fut - 672])
        self.rq = np.quantile(np.concatenate(res), QLEV, axis=0).T     # (H, Q)
    def predict(self, S_, t0s, rating):
        fut = t0s[:, None] + 1 + np.arange(H)[None]
        q = np.clip(S_.y[fut - 672][..., None] + self.rq[None], 0, S_.cap)
        return np.sort(q, -1), exceed_from_q(q, rating)

def exceed_from_q(q, r):
    out = np.empty(q.shape[:2])
    for i in range(q.shape[0]):
        for h in range(q.shape[1]):
            out[i, h] = 1 - np.interp(r, q[i, h], QLEV, left=0.025, right=0.975)
    return out

class QGBDT:
    def __init__(self, train_sets, val_sets, seed):
        import lightgbm as lgb
        def stack(sets, step):
            X, Y = [], []
            for S_, t0 in sets:
                Xf, sc = direct_features(S_, t0); fut = t0[:, None] + 1 + np.arange(H)[None]
                X.append(Xf[:, ::step].reshape(-1, Xf.shape[-1])); Y.append((S_.y[fut] / sc)[:, ::step].reshape(-1))
            return np.concatenate(X), np.concatenate(Y)
        X, Y = stack(train_sets, 4); Xv, Yv = stack(val_sets, 8)
        self.m = []
        for a in QLEV:
            g = lgb.LGBMRegressor(objective="quantile", alpha=float(a), n_estimators=600, learning_rate=0.05, num_leaves=31,
                                  min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)
            g.fit(X, Y, eval_set=[(Xv, Yv)], callbacks=[lgb.early_stopping(50, verbose=False)]); self.m.append(g)
    def predict(self, S_, t0s, rating):
        Xf, sc = direct_features(S_, t0s); flat = Xf.reshape(-1, Xf.shape[-1])
        q = np.stack([g.predict(flat) for g in self.m], -1).reshape(len(t0s), H, -1) * sc[..., None]
        q = np.sort(np.clip(q, 0, S_.cap), -1)
        return q, exceed_from_q(q, rating)

class MQLSTM(nn.Module):
    def __init__(self, enc_in=3, dx=None):
        super().__init__()
        self.rnn = nn.GRU(enc_in, 64, batch_first=True)
        self.dec = nn.Sequential(nn.Linear(64 + dx, 96), nn.GELU(), nn.Linear(96, 96), nn.GELU(), nn.Linear(96, len(QLEV)))
    def forward(self, enc, X):
        _, h = self.rnn(enc); z = h[-1][:, None].expand(-1, X.shape[1], -1)
        o = self.dec(torch.cat([z, X], -1))
        return torch.cat([o[..., :1], o[..., :1] + torch.cumsum(F.softplus(o[..., 1:]), -1)], -1)

def mq_inputs(S_, t0s):
    Xf, sc = direct_features(S_, t0s)
    past = t0s[:, None] - np.arange(191, -1, -1)[None]
    enc = np.stack([S_.y[past] / sc, S_.n[past] / (np.nanmean(S_.lvl_n) + 0.1), S_.occ[past] / 20], -1).astype(np.float32)
    return enc, Xf, sc

def train_mq(train_sets, val_sets, seed):
    set_seed(seed); rng = np.random.default_rng(seed)
    dx = direct_features(train_sets[0][0], train_sets[0][1][:2])[0].shape[-1]
    model = MQLSTM(dx=dx).to(DEV); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    items = [(si, t) for si, (S_, t0) in enumerate(train_sets) for t in t0]; ql = T_(QLEV)
    def loss_of(S_, t0s):
        enc, X, sc = mq_inputs(S_, t0s); fut = t0s[:, None] + 1 + np.arange(H)[None]
        q = model(T_(enc), T_(X)); y = T_(S_.y[fut] / sc)[..., None]; d = y - q
        return torch.maximum(ql * d, (ql - 1) * d).mean()
    best, bs, bad = np.inf, None, 0
    for ep in range(CFG["epochs"]):
        model.train(); order = rng.permutation(len(items))
        for i in range(0, len(order), 64):
            chunk = [items[j] for j in order[i:i + 64]]; loss = 0
            for si in set(c[0] for c in chunk):
                loss = loss + loss_of(train_sets[si][0], np.array([c[1] for c in chunk if c[0] == si]))
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            v = np.mean([float(loss_of(S_, t0[i:i + 256])) for S_, t0 in val_sets for i in range(0, len(t0), 256)])
        if v < best - 1e-5: best, bad, bs = v, 0, {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= CFG["patience"]: break
    model.load_state_dict(bs); model.eval(); return model

def predict_mq(model, S_, t0s, rating):
    qs = []
    with torch.no_grad():
        for i in range(0, len(t0s), 256):
            enc, X, sc = mq_inputs(S_, t0s[i:i + 256]); qs.append(model(T_(enc), T_(X)).cpu().numpy() * sc[..., None])
    q = np.sort(np.clip(np.concatenate(qs), 0, S_.cap), -1)
    return q, exceed_from_q(q, rating)

# %% [markdown]
# ## 7. Metrics: probabilistic accuracy, intervals, 24-h peak, overload risk, conformal recalibration

# %%
from sklearn.metrics import roc_auc_score
def rating_of(S_, before_bin):
    """Transformer rating proxy: 90th percentile of daily peaks over the 60 days before the test window (history only)."""
    lo = max(0, before_bin - 60 * 96); seg = S_.y[lo:before_bin]
    peaks = seg[: len(seg) // 96 * 96].reshape(-1, 96).max(1)
    return float(np.quantile(peaks, CFG["rating_q"])) if len(peaks) else float(S_.y.max())

def evaluate(y, q, pex, rating):
    pb = pinball(y, q)
    i10, i90, i05, i95, i50 = [list(QLEV).index(v) for v in (0.1, 0.9, 0.05, 0.95, 0.5)]
    tol = 1e-3   # kW; equality at zero load counts as covered
    cov80 = ((y >= q[..., i10] - tol) & (y <= q[..., i90] + tol)).mean(); cov90 = ((y >= q[..., i05] - tol) & (y <= q[..., i95] + tol)).mean()
    w90 = q[..., i95] - q[..., i05]
    act = (q[..., i95] > tol) | (y > tol)          # bins where charging is possible (excludes trivially covered empty bins)
    cov90_active = ((y >= q[..., i05] - tol) & (y <= q[..., i95] + tol))[act].mean() if act.any() else np.nan
    wink = w90 + (2 / 0.1) * (np.maximum(q[..., i05] - y - tol, 0) + np.maximum(y - q[..., i95] - tol, 0))
    pk_true = y.max(1); pk_pred = q[..., i50].max(1)
    ev = (y > rating).astype(int)
    out = dict(CRPS=2 * pb.mean(), pinball=pb.mean(), MAE=np.abs(y - q[..., i50]).mean(), cov80=cov80, cov90=cov90, cov90_active=cov90_active,
               width80=(q[..., i90] - q[..., i10]).mean(), width90=w90.mean(), winkler90=wink.mean(),
               peak_MAE=np.abs(pk_true - pk_pred).mean(), peak_MAPE=np.mean(np.abs(pk_true - pk_pred) / np.maximum(pk_true, 1)),
               overload_rate=ev.mean(), overload_brier=np.mean((pex - ev) ** 2),
               overload_AUC=roc_auc_score(ev.ravel(), pex.ravel()) if 0 < ev.mean() < 1 else np.nan)
    return out

def cqr(qc, yc, qt, alpha_pairs=((0.1, 0.9), (0.05, 0.95)), blocks=4):
    """Split conformalised quantile regression per horizon block; returns adjusted copy of qt."""
    qt = qt.copy()
    for lo_, hi_ in alpha_pairs:
        il, ih = list(QLEV).index(lo_), list(QLEV).index(hi_); a = 1 - (hi_ - lo_)
        for bk in range(blocks):
            hs = slice(bk * H // blocks, (bk + 1) * H // blocks)
            s = np.maximum(qc[:, hs, il] - yc[:, hs], yc[:, hs] - qc[:, hs, ih]).ravel()
            k = min(int(np.ceil((len(s) + 1) * (1 - a))), len(s)); adj = np.sort(s)[k - 1]
            qt[:, hs, il] -= adj; qt[:, hs, ih] += adj
    return np.maximum(qt, 0)

# %% [markdown]
# ## 8. Protocols

# %%
SP = CFG["split"]; D = lambda s: pd.Timestamp(s)
def chrono_bins(S_):
    st = D(CFG["start"])
    return dict(train=S_.bins_between(st, SP["train_end"]),
                val=S_.bins_between(D(SP["train_end"]) + pd.Timedelta(days=1), SP["val_end"]),
                cal=S_.bins_between(D(SP["val_end"]) + pd.Timedelta(days=1), SP["cal_end"]),
                test=S_.bins_between(D(SP["cal_end"]) + pd.Timedelta(days=1), SP["test_end"]))

def random_day_bins(S_, seed):
    days = np.unique(S_.lday[chrono_bins(S_)["train"][0]:chrono_bins(S_)["test"][-1] + 1])
    rng = np.random.default_rng(seed); perm = rng.permutation(days); n = len(days)
    parts = dict(train=perm[: int(0.7 * n)], val=perm[int(0.7 * n): int(0.8 * n)], cal=perm[int(0.8 * n): int(0.9 * n)], test=perm[int(0.9 * n):])
    return {k: np.flatnonzero(np.isin(S_.lday, v)) for k, v in parts.items()}

def protocol(level, seed):
    """Returns list of folds: dict(name, train=[(S,orig)], val, cal_test=[(S, cal_orig, test_orig)])."""
    ev, tr_every = CFG["eval_every"], CFG["train_every"]; folds = []
    if level in ("L0", "L1"):
        tr, va, ct = [], [], []
        for S_ in SITES.values():
            bb = random_day_bins(S_, seed) if level == "L0" else chrono_bins(S_)
            tr.append((S_, origins(S_, bb["train"], tr_every))); va.append((S_, origins(S_, bb["val"], ev)))
            ct.append((S_, origins(S_, bb["cal"], ev), origins(S_, bb["test"], ev)))
        folds.append(dict(name="all", train=tr, val=va, cal_test=ct))
    elif level == "L2":
        for hold in SITES:
            tr, va = [], []
            for s, S_ in SITES.items():
                if s == hold: continue
                bb = chrono_bins(S_); tr.append((S_, origins(S_, bb["train"], tr_every))); va.append((S_, origins(S_, bb["val"], ev)))
            Sh = SITES[hold]; bb = chrono_bins(Sh)
            folds.append(dict(name=f"hold_{hold}", train=tr, val=va, cal_test=[(Sh, origins(Sh, bb["cal"], ev), origins(Sh, bb["test"], ev))]))
    elif level == "COVID":
        tr, va, ct = [], [], []
        for s, S_ in SITES.items():
            bb = chrono_bins(S_); tr.append((S_, origins(S_, bb["train"], tr_every))); va.append((S_, origins(S_, bb["val"], ev)))
            cb = S_.bins_between(CFG["covid"]["start"], CFG["covid"]["end"])
            ct.append((S_, origins(S_, bb["cal"], ev), origins(S_, cb, ev)))
        folds.append(dict(name="covid", train=tr, val=va, cal_test=ct))
    return folds

# %% [markdown]
# ## 9. Run (each model × fold × seed cached in runs/)

# %%
def run_model(level, name, seed, fold):
    tag = f"{level}_{name}_s{seed}_{fold['name']}"; path = os.path.join(OUT, "runs", tag + ".npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True); return {k: z[k] for k in z.files}
    t0 = time.time(); info = {}
    if name.startswith("QUEUE"):
        model, info = train_queue(name, fold["train"], fold["val"], seed)
        pred = lambda S_, t, r: predict_queue(model, S_, t, name, CFG["S"], r)
        if name == "QUEUE-Net" and seed == CFG["seeds"][0]:
            S0 = fold["cal_test"][0][0]
            with torch.no_grad():
                hods = np.arange(0, 96, 8); xk = torch.stack([T_(S0.Xk[np.flatnonzero(S0.hod == hh)[len(np.flatnonzero(S0.hod == hh)) // 2]]) for hh in hods])
                ii = np.array([np.flatnonzero(S0.hod == hh)[len(np.flatnonzero(S0.hod == hh)) // 2] for hh in hods])
                _, C, mu, cv = model.kernels(xk, T_(S0.rtc[ii]), T_(S0.rp[ii]))
            np.savez(os.path.join(OUT, "kernels", f"{level}_{fold['name']}.npz"), hod=hods, C=C.cpu().numpy(), mu=mu.cpu().numpy())
    elif name == "BU-static":
        emp = Empirical(fold["train"]); pred = lambda S_, t, r: emp.predict(S_, t, CFG["S"], r)
    elif name == "SNaive-EQ":
        sn = SNaive(fold["train"]); pred = lambda S_, t, r: sn.predict(S_, t, r)
    elif name == "QGBDT":
        g = QGBDT(fold["train"], fold["val"], seed); pred = lambda S_, t, r: g.predict(S_, t, r)
    elif name == "MQ-LSTM":
        mq = train_mq(fold["train"], fold["val"], seed); pred = lambda S_, t, r: predict_mq(mq, S_, t, r)
    info["train_s"] = time.time() - t0
    rec = dict(info=json.dumps(info))
    for k, (S_, tc, tt) in enumerate(fold["cal_test"]):
        r = rating_of(S_, int(tt.min()) if len(tt) else S_.T)
        t1 = time.time(); qc, _ = pred(S_, tc, r); qt, pt = pred(S_, tt, r); info_ms = 1000 * (time.time() - t1) / max(len(tc) + len(tt), 1)
        fut_c = tc[:, None] + 1 + np.arange(H)[None]; fut_t = tt[:, None] + 1 + np.arange(H)[None]
        rec.update({f"site{k}": S_.name, f"rating{k}": r, f"tc{k}": tc, f"tt{k}": tt, f"qc{k}": qc.astype(np.float32),
                    f"qt{k}": qt.astype(np.float32), f"pt{k}": pt.astype(np.float32), f"yc{k}": S_.y[fut_c].astype(np.float32),
                    f"yt{k}": S_.y[fut_t].astype(np.float32), f"ms{k}": info_ms})
    np.savez_compressed(path, **rec)
    return rec

LEVELS = ["L0", "L1", "L2"] + (["COVID"] if CFG["covid"] else [])
RES = {}
for level in LEVELS:
    for seed in CFG["seeds"]:
        for fold in protocol(level, 0):
            models = CFG["models"] + (CFG["ablations"] if level in ("L1", "L2") else [])
            for name in models:
                if seed != CFG["seeds"][0] and name in ("SNaive-EQ", "BU-static"): continue   # deterministic / non-learned
                if name in CFG["ablations"] and seed != CFG["seeds"][0]: continue
                t0 = time.time(); rec = run_model(level, name, seed, fold)
                RES.setdefault((level, name, seed), []).append((fold["name"], rec))
                m = evaluate(rec["yt0"], rec["qt0"], rec["pt0"], float(rec["rating0"]))
                print(f"{level} {fold['name']} {name} s{seed}: CRPS={m['CRPS']:.3f} cov90={m['cov90']:.3f} "
                      f"({time.time()-t0:.0f}s, total {(time.time()-T_START)/60:.0f} min)")

# %% [markdown]
# ## 10. Tables

# %%
rows, rows_site, rows_h = [], [], []
for (level, name, seed), folds in RES.items():
    for fname, rec in folds:
        k = 0
        while f"site{k}" in rec:
            y, q, p, r = rec[f"yt{k}"], rec[f"qt{k}"], rec[f"pt{k}"], float(rec[f"rating{k}"])
            if len(y) == 0: k += 1; continue
            for cal in ["raw", "CQR"]:
                qq = q if cal == "raw" else cqr(rec[f"qc{k}"], rec[f"yc{k}"], q)
                m = evaluate(y, qq, p, r)
                rows_site.append(dict(level=level, model=name, seed=seed, fold=fname, site=str(rec[f"site{k}"]), cal=cal, n_origins=len(y),
                                      mean_load=float(y.mean()), ms_per_origin=float(rec[f"ms{k}"]), **m))
            ph = 2 * pinball(y, q).mean((0, 2))
            for h in range(H): rows_h.append(dict(level=level, model=name, seed=seed, site=str(rec[f"site{k}"]), h=h + 1, CRPS=ph[h]))
            k += 1
RS = pd.DataFrame(rows_site); RS.to_csv(os.path.join(OUT, "tables", "metrics_by_site.csv"), index=False)
num = [c for c in RS.columns if c not in ("level", "model", "seed", "fold", "site", "cal")]
# pooled over sites (origin-weighted), then mean ± sd over seeds
w = RS.assign(wt=RS.n_origins)
def wavg(g): return pd.Series({c: np.average(g[c], weights=g.wt) for c in num if c not in ("n_origins",)})
per_seed = w.groupby(["level", "model", "cal", "seed"]).apply(wavg).reset_index()
agg = per_seed.groupby(["level", "model", "cal"]).agg(["mean", "std"])
agg.columns = [f"{a}_{b}" if b == "std" else a for a, b in agg.columns]; agg = agg.reset_index().drop(columns=["seed", "seed_std"], errors="ignore")
agg.to_csv(os.path.join(OUT, "tables", "main_results.csv"), index=False)
print(agg[agg.cal == "raw"][["level", "model", "CRPS", "CRPS_std", "MAE", "cov80", "cov90", "cov90_active", "winkler90", "peak_MAPE", "overload_brier", "overload_AUC"]].round(3).to_string())
print(agg[agg.cal == "CQR"][["level", "model", "CRPS", "cov80", "cov90", "width90"]].round(3).to_string())
pd.DataFrame(rows_h).groupby(["level", "model", "h"]).CRPS.mean().reset_index().to_csv(os.path.join(OUT, "tables", "crps_by_horizon.csv"), index=False)

if "L0" in agg.level.values and "L1" in agg.level.values:
    a = agg[agg.cal == "raw"].pivot(index="model", columns="level", values="CRPS")
    a["L1_over_L0"] = a["L1"] / a["L0"]
    if "L2" in a: a["L2_over_L0"] = a["L2"] / a["L0"]
    a.to_csv(os.path.join(OUT, "tables", "leakage_inflation.csv")); print(a.round(3).to_string())

# paired day-block bootstrap on CRPS: QUEUE-Net vs each other model, per level, Holm-corrected
def per_origin_crps(level, name):
    out = []
    for seed in CFG["seeds"]:
        if (level, name, seed) not in RES: continue
        vals, days = [], []
        for fname, rec in RES[(level, name, seed)]:
            k = 0
            while f"site{k}" in rec:
                if len(rec[f"yt{k}"]):
                    vals.append(2 * pinball(rec[f"yt{k}"], rec[f"qt{k}"]).mean((1, 2)))
                    S_ = SITES[str(rec[f"site{k}"])]; days.append(np.array([f"{S_.name}_{d}" for d in S_.lday[rec[f"tt{k}"]]]))
                k += 1
        out.append((np.concatenate(vals), np.concatenate(days)))
    return out
brow = []
rng = np.random.default_rng(0)
for level in LEVELS:
    ref = per_origin_crps(level, "QUEUE-Net")
    if not ref: continue
    days = ref[0][1]; ud = np.unique(days); idx = [np.flatnonzero(days == d) for d in ud]
    rv = np.mean([r[0] for r in ref], 0)
    for name in [m for m in CFG["models"] + CFG["ablations"] if m != "QUEUE-Net"]:
        oth = per_origin_crps(level, name)
        if not oth or len(oth[0][0]) != len(rv): continue
        ov = np.mean([o[0] for o in oth], 0); d = rv - ov
        bs = np.array([np.mean(d[np.concatenate([idx[i] for i in rng.integers(0, len(ud), len(ud))])]) for _ in range(CFG["n_boot"])])
        p = max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / CFG["n_boot"])
        brow.append(dict(level=level, comparison=f"QUEUE-Net vs {name}", dCRPS=d.mean(), rel=d.mean() / ov.mean(),
                         ci_lo=np.quantile(bs, 0.025), ci_hi=np.quantile(bs, 0.975), p_raw=min(p, 1)))
B = pd.DataFrame(brow)
if len(B):
    for level in B.level.unique():
        sub = B[B.level == level].sort_values("p_raw"); m_, run, adj = len(sub), 0, []
        for i, p in enumerate(sub.p_raw): run = max(run, min(1, (m_ - i) * p)); adj.append(run)
        B.loc[sub.index, "p_holm"] = adj
B.to_csv(os.path.join(OUT, "tables", "bootstrap.csv"), index=False); print(B.round(4).to_string())

# %% [markdown]
# ## 11. Example traces for figures

# %%
for level in ["L1", "L2"]:
    keep = {}
    for name in CFG["models"]:
        if (level, name, CFG["seeds"][0]) not in RES: continue
        fname, rec = RES[(level, name, CFG["seeds"][0])][0]
        y = rec["yt0"]; sel = np.argsort(-y.max(1))[:4]
        keep[f"{name}_q"] = rec["qt0"][sel]; keep["y"] = y[sel]; keep["t0"] = rec["tt0"][sel]; keep["site"] = str(rec["site0"]); keep["rating"] = float(rec["rating0"])
        keep[f"{name}_p"] = rec["pt0"][sel]
    if keep: np.savez_compressed(os.path.join(OUT, "traces", f"{level}.npz"), **keep)

# %% [markdown]
# ## 12. Manifest and results zip

# %%
manifest = dict(mode=MODE, version=VERSION, cfg=CFG, pmax=PMAX, device=DEV, torch=torch.__version__, minutes=(time.time() - T_START) / 60,
                dataset="ACN-Data (Lee, Li, Low, e-Energy 2019, doi:10.1145/3307772.3328313)")
json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=1, default=str)
# small zip for analysis (tables, traces, kernels); per-run predictions stay on Drive in runs/
tmpd = os.path.join("/tmp", f"evq_{MODE}"); shutil.rmtree(tmpd, ignore_errors=True)
shutil.copytree(OUT, tmpd, ignore=shutil.ignore_patterns("runs"))
zp = shutil.make_archive(os.path.join(ROOT, f"EV_QUEUE_{MODE}_{VERSION}_results"), "zip", tmpd)
print("results zip:", zp, f"({os.path.getsize(zp)/1e6:.1f} MB)")
if IN_COLAB:
    from google.colab import files
    try: files.download(zp)
    except Exception as e: print("download from Drive instead:", e)
