#!/usr/bin/env python
"""Food Delivery Analytics: acquire -> clean -> validate -> features -> EDA/dashboard -> ML-ready -> tracking.

Usage:
    python pipeline.py                       # synthetic data (no network needed)
    python pipeline.py --input orders.csv    # your own data (see SCHEMA below)
"""
import argparse, base64, hashlib, io, json, uuid
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Expected columns for --input: order_id, order_timestamp, restaurant_name, cuisine, zone,
# order_value, distance_km, items_count, delivery_time_min, rating, payment_method, weather
WEEK = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DAYPARTS = ["Night", "Morning", "Lunch", "Afternoon", "Dinner", "Late night"]
CATS = ["fast", "normal", "slow", "very_slow"]
C = dict(ink="#17262B", teal="#0E6F68", sage="#7FB5AE", amber="#D99A00", brick="#B5443A", mute="#6B7C80")


# ───────────────────────── 1. Acquisition ─────────────────────────
def acquire(path=None, n=12000, seed=42):
    """Load a CSV, or generate a realistic, deliberately messy synthetic order log."""
    if path:
        return pd.read_csv(path)
    rng = np.random.default_rng(seed)
    hour_p = np.array([1, 1, 0.3, 0.2, 0.2, 0.3, 1, 2, 3, 3, 4, 8, 10, 8, 4, 3, 3, 5, 9, 12, 11, 7, 4, 2], float)
    hours = rng.choice(24, n, p=hour_p / hour_p.sum())
    days = rng.integers(0, 120, n)
    dow_boost = rng.random(n) < 0.12                      # extra weekend demand (1 Jul 2026 is a Wednesday)
    days = np.where(dow_boost, np.minimum((days // 7) * 7 + rng.choice([3, 4], n), 119), days)
    ts = (pd.Timestamp("2026-07-01") + pd.to_timedelta(days, "D") + pd.to_timedelta(hours, "h")
          + pd.to_timedelta(rng.integers(0, 3600, n), "s"))

    n_rest = 40
    cuisines = rng.choice(["Indian", "Chinese", "Italian", "Fast Food", "Desserts", "Healthy"], n_rest)
    quality = rng.normal(4.1, 0.35, n_rest).clip(3.0, 4.8)
    rid = rng.choice(n_rest, n, p=rng.dirichlet(np.ones(n_rest) * 4))
    dist = rng.gamma(2.5, 1.4, n).clip(0.3, 15)
    items = rng.integers(1, 8, n)
    weather = rng.choice(["Clear", "Rain", "Fog"], n, p=[.72, .2, .08])
    rush = np.isin(hours, [12, 13, 19, 20, 21]).astype(int)
    prep = 8 + items * 1.5 + rng.normal(0, 3, n)
    travel = dist * 3.2 * (1 + 0.35 * (weather == "Rain") + 0.15 * (weather == "Fog")) + rush * 5
    dt = (prep + travel + rng.normal(0, 4, n)).clip(8, None)
    rating = np.round(quality[rid] - 0.03 * np.maximum(dt - 35, 0) + rng.normal(0, 0.55, n)).clip(1, 5)

    df = pd.DataFrame({
        "order_id": [f"ORD{i:06d}" for i in range(n)],
        "order_timestamp": ts.astype(str),
        "restaurant_name": [f"{cuisines[r]} House {r:02d}" for r in rid],
        "cuisine": cuisines[rid],
        "zone": rng.choice(["North", "South", "East", "West", "Central", "Airport"], n),
        "order_value": (60 + items * rng.normal(85, 20, n)).clip(40).round(2),
        "distance_km": dist.round(2),
        "items_count": items,
        "delivery_time_min": dt.round(1),
        "rating": rating,
        "payment_method": rng.choice(["UPI", "Card", "Cash", "Wallet"], n, p=[.5, .25, .15, .1]),
        "weather": weather,
    })
    # inject real-world mess
    m = lambda p: rng.random(n) < p
    df.loc[m(.09), "delivery_time_min"] = np.nan          # missing delivery times
    df.loc[m(.005), "delivery_time_min"] = 0               # sensor glitches
    df.loc[m(.003), "delivery_time_min"] = 999
    df.loc[m(.35), "rating"] = np.nan                      # most orders are never rated
    df.loc[m(.004), "rating"] = 6
    df.loc[m(.003), "distance_km"] = -1
    df.loc[m(.02), "weather"] = np.nan
    df.loc[m(.02), "payment_method"] = np.nan
    up = m(.10)
    df.loc[up, "restaurant_name"] = df.loc[up, "restaurant_name"].str.upper()
    df.loc[m(.05), "cuisine"] = df["cuisine"] + " "
    df = pd.concat([df, df.sample(int(n * .015), random_state=seed)], ignore_index=True)  # duplicates
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


# ───────────────────────── 2. Cleaning ─────────────────────────
def clean(raw):
    """Standardise, remove impossible values, impute missing delivery times (with a flag)."""
    log, d = {"rows_raw": len(raw)}, raw.copy()
    d["order_timestamp"] = pd.to_datetime(d["order_timestamp"], errors="coerce")
    n = len(d); d = d.drop_duplicates("order_id"); log["duplicates_removed"] = n - len(d)
    n = len(d); d = d.dropna(subset=["order_timestamp", "order_id"]); log["bad_timestamp_removed"] = n - len(d)

    for c in ["restaurant_name", "cuisine", "zone", "weather", "payment_method"]:
        d[c] = (d[c].fillna("Unknown").astype(str).str.strip().str.title()
                .replace({"": "Unknown", "Nan": "Unknown"}))
    d["items_count"] = pd.to_numeric(d["items_count"], errors="coerce").clip(lower=1)

    bad_rating = ~d["rating"].between(1, 5) & d["rating"].notna()
    log["invalid_ratings_nulled"] = int(bad_rating.sum()); d.loc[bad_rating, "rating"] = np.nan
    bad_dist = ~(d["distance_km"] > 0)
    log["invalid_distance_imputed"] = int(bad_dist.sum())
    d.loc[bad_dist, "distance_km"] = d["distance_km"][~bad_dist].median()

    # delivery time: missing + implausible (<5 or >180 min) -> impute from comparable orders
    implausible = d["delivery_time_min"].notna() & ~d["delivery_time_min"].between(5, 180)
    d.loc[implausible, "delivery_time_min"] = np.nan
    d["is_delivery_imputed"] = d["delivery_time_min"].isna()
    log["delivery_missing_raw"] = int(raw["delivery_time_min"].isna().sum())
    log["delivery_implausible_nulled"] = int(implausible.sum())
    band = pd.qcut(d["distance_km"], 4, labels=False, duplicates="drop")
    peak = d["order_timestamp"].dt.hour.isin([12, 13, 19, 20, 21])
    grp = d.groupby([band, peak])["delivery_time_min"].transform("median")
    d["delivery_time_min"] = d["delivery_time_min"].fillna(grp).fillna(d["delivery_time_min"].median())
    log["delivery_imputed_total"] = int(d["is_delivery_imputed"].sum())
    log["rows_clean"] = len(d)
    return d.sort_values("order_timestamp").reset_index(drop=True), log


# ───────────────────────── 3. Validation ─────────────────────────
def validate(d, raw_missing_pct):
    checks = [
        ("order_id is unique", d["order_id"].is_unique, ""),
        ("no missing delivery times after cleaning", d["delivery_time_min"].notna().all(), ""),
        ("delivery time within 5-180 min", bool(d["delivery_time_min"].between(5, 180).all()), ""),
        ("distance above 0 km", bool((d["distance_km"] > 0).all()), ""),
        ("ratings within 1-5", bool(d["rating"].dropna().between(1, 5).all()), ""),
        ("timestamps not in the future", bool((d["order_timestamp"] <= pd.Timestamp.now()).all()), ""),
        ("raw missing delivery time under 15%", raw_missing_pct < 15, f"{raw_missing_pct:.1f}% missing"),
        ("rating coverage above 50%", d["rating"].notna().mean() > .5, f"{d['rating'].notna().mean():.0%} rated"),
    ]
    return [dict(check=c, passed=bool(p), detail=x) for c, p, x in checks]


# ───────────────────────── 4. Feature engineering ─────────────────────────
def add_features(d):
    d = d.copy(); ts = d["order_timestamp"]
    d["order_date"] = ts.dt.date.astype(str)
    d["order_hour"] = ts.dt.hour
    d["weekday_name"] = ts.dt.day_name()
    d["weekday_num"] = ts.dt.dayofweek
    d["is_weekend"] = (d["weekday_num"] >= 5).astype(int)
    d["daypart"] = pd.cut(d["order_hour"], [-1, 5, 10, 14, 17, 22, 23], labels=DAYPARTS).astype(str)
    d["delivery_category"] = pd.cut(d["delivery_time_min"], [0, 25, 40, 55, np.inf], labels=CATS).astype(str)
    d["speed_kmh"] = (d["distance_km"] / (d["delivery_time_min"] / 60)).round(2)
    d["value_per_item"] = (d["order_value"] / d["items_count"]).round(2)
    return d


NUM = ["distance_km", "items_count", "order_value", "order_hour", "is_weekend"]
CAT = ["cuisine", "weather", "payment_method", "daypart", "zone", "weekday_name"]
TARGET = "delivery_time_min"   # rating is excluded from features: it only exists after delivery (leakage)


def build_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT),
    ])


# ───────────────────────── 5. Experiment tracking ─────────────────────────
class Tracker:
    """Append-only JSONL run log: params, metrics, dataset hash. Swap for MLflow/W&B by editing log()."""
    def __init__(self, path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, name, params, metrics, tags=None):
        rec = dict(run_id=uuid.uuid4().hex[:8], timestamp=pd.Timestamp.now().isoformat(timespec="seconds"),
                   name=name, params=params, metrics={k: round(float(v), 4) for k, v in metrics.items()},
                   tags=tags or {})
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec


def fingerprint(df):
    return hashlib.md5(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:10]


def train_models(df, out, tracker, data_hash):
    ml = df[~df["is_delivery_imputed"]].sort_values("order_timestamp")      # train only on observed targets
    cut = int(len(ml) * .8); tr, te = ml.iloc[:cut], ml.iloc[cut:]          # time-based split, no shuffling
    X_tr, X_te, y_tr, y_te = tr[NUM + CAT], te[NUM + CAT], tr[TARGET], te[TARGET]
    results = [dict(model="Median baseline", mae=mean_absolute_error(y_te, np.full(len(y_te), y_tr.median())),
                    r2=0.0)]
    tracker.log("baseline", {"strategy": "median"}, {"mae": results[0]["mae"], "r2": 0}, {"data": data_hash})
    for name, mdl, params in [
        ("Ridge", Ridge(alpha=1.0), {"alpha": 1.0}),
        ("Gradient boosting", GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=.08,
                                                         random_state=0), {"n_estimators": 200, "max_depth": 3}),
    ]:
        pipe = Pipeline([("prep", build_preprocessor()), ("model", mdl)]).fit(X_tr, y_tr)
        p = pipe.predict(X_te)
        r = dict(model=name, mae=mean_absolute_error(y_te, p), r2=r2_score(y_te, p)); results.append(r)
        tracker.log(name, params, {"mae": r["mae"], "r2": r["r2"]},
                    {"data": data_hash, "train_rows": len(tr), "test_rows": len(te)})
    # reusable artefacts: fitted preprocessor + transformed, ML-ready dataset
    prep = build_preprocessor().fit(X_tr)
    joblib.dump(prep, out / "artifacts/preprocessor.joblib")
    Xt = pd.DataFrame(prep.transform(ml[NUM + CAT]), columns=prep.get_feature_names_out(), index=ml.index)
    Xt.insert(0, "order_id", ml["order_id"].values)
    Xt[TARGET] = ml[TARGET].values
    Xt["split"] = np.where(np.arange(len(ml)) < cut, "train", "test")
    Xt.to_csv(out / "data/ml_ready.csv", index=False)
    return results, Xt.shape


# ───────────────────────── 6. EDA & charts ─────────────────────────
def _png(fig):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="white"); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=C["ink"], fontweight="bold", pad=10)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#C9D3D1")
    ax.tick_params(colors=C["mute"], labelsize=9)


def make_figures(df):
    obs = df[~df["is_delivery_imputed"]]; rated = df.dropna(subset=["rating"]); figs = {}

    hc = df["order_hour"].value_counts().reindex(range(24), fill_value=0); top3 = hc.nlargest(3).index
    f, ax = plt.subplots(figsize=(6.4, 3.3))
    ax.bar(hc.index, hc.values, color=[C["amber"] if h in top3 else C["teal"] for h in hc.index])
    _style(ax, "Orders by hour of day"); ax.set_xticks(range(0, 24, 3)); figs["hours"] = _png(f)

    pv = (df.pivot_table(index="weekday_name", columns="order_hour", values="order_id", aggfunc="count", fill_value=0)
          .reindex(WEEK).reindex(columns=range(24), fill_value=0))
    f, ax = plt.subplots(figsize=(6.4, 3.3))
    ax.imshow(pv.values, aspect="auto", cmap=LinearSegmentedColormap.from_list("t", ["#EAF2F0", C["teal"]]))
    ax.set_yticks(range(7)); ax.set_yticklabels([w[:3] for w in WEEK]); ax.set_xticks(range(0, 24, 3))
    _style(ax, "Orders by weekday and hour"); [s.set_visible(False) for s in ax.spines.values()]
    figs["heatmap"] = _png(f)

    g = obs.groupby("order_hour")["delivery_time_min"]
    f, ax = plt.subplots(figsize=(6.4, 3.3))
    ax.plot(g.median(), color=C["teal"], lw=2.2, label="Median")
    ax.plot(g.quantile(.9), color=C["brick"], lw=1.8, ls="--", label="Slowest 10%")
    ax.axhline(40, color=C["mute"], lw=.8, ls=":"); ax.legend(frameon=False, fontsize=9)
    _style(ax, "Delivery time by hour (minutes)"); ax.set_xticks(range(0, 24, 3)); figs["speed"] = _png(f)

    ct = pd.crosstab(obs["daypart"], obs["delivery_category"], normalize="index").reindex(DAYPARTS).reindex(columns=CATS, fill_value=0)
    f, ax = plt.subplots(figsize=(6.4, 3.3)); left = np.zeros(len(ct))
    for c, col in zip(CATS, [C["teal"], C["sage"], C["amber"], C["brick"]]):
        ax.barh(ct.index, ct[c].values, left=left, color=col, label=c.replace("_", " ")); left += ct[c].values
    ax.invert_yaxis(); ax.legend(ncol=4, frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(.5, -.28))
    _style(ax, "Delivery speed mix by part of day"); figs["mix"] = _png(f)

    r = rated.groupby("restaurant_name")["rating"].agg(avg="mean", n="size"); r = r[r["n"] >= 50]
    sel = pd.concat([r.nsmallest(8, "avg"), r.nlargest(8, "avg")]).drop_duplicates().sort_values("avg")
    f, ax = plt.subplots(figsize=(6.4, 4.2)); ys = range(len(sel))
    cols = [C["brick"] if i < 8 else C["teal"] for i in ys]
    ax.hlines(ys, sel["avg"].min() - .1, sel["avg"], color=cols, lw=1.5); ax.scatter(sel["avg"], ys, color=cols, s=36, zorder=3)
    ax.set_yticks(list(ys)); ax.set_yticklabels(sel.index, fontsize=8); _style(ax, "Lowest and highest rated restaurants")
    ax.set_xlabel("Average rating (restaurants with 50+ ratings)", fontsize=9, color=C["mute"]); figs["restaurants"] = _png(f)

    rc = obs.dropna(subset=["rating"]).groupby("delivery_category")["rating"].mean().reindex(CATS)
    f, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.bar([c.replace("_", " ") for c in CATS], rc.values, color=[C["teal"], C["sage"], C["amber"], C["brick"]])
    for i, v in enumerate(rc.values): ax.text(i, v + .02, f"{v:.2f}", ha="center", fontsize=9, color=C["ink"])
    ax.set_ylim(rc.min() - .4, rc.max() + .2); _style(ax, "Average rating by delivery speed"); figs["rating_speed"] = _png(f)

    daily = df.set_index("order_timestamp").resample("D").size()
    f, ax = plt.subplots(figsize=(13, 3.2))
    ax.plot(daily.index, daily.values, color=C["sage"], lw=1); ax.plot(daily.index, daily.rolling(7).mean(), color=C["teal"], lw=2.4)
    _style(ax, "Daily orders with 7-day average"); figs["trend"] = _png(f)
    return figs


def make_insights(df):
    obs = df[~df["is_delivery_imputed"]]; rated = df.dropna(subset=["rating"]); out = []
    hc = df["order_hour"].value_counts(); top = sorted(hc.nlargest(3).index)
    out.append(f"Orders peak at {', '.join(f'{h}:00' for h in top)}, which together carry {hc.nlargest(3).sum() / len(df):.0%} of volume.")
    wd = df["weekday_name"].value_counts(); out.append(f"{wd.idxmax()} is the busiest weekday, {wd.max() / wd.mean() - 1:.0%} above the average day.")
    pk = obs["order_hour"].isin([12, 13, 19, 20, 21]); a, b = obs.loc[pk, TARGET].median(), obs.loc[~pk, TARGET].median()
    out.append(f"Peak-hour deliveries take {a - b:.1f} min longer at the median ({a:.0f} vs {b:.0f} min).")
    wm = obs.groupby("weather")[TARGET].median()
    if {"Rain", "Clear"} <= set(wm.index):
        out.append(f"Rain adds {wm['Rain'] - wm['Clear']:.1f} min to the median delivery compared with clear weather.")
    sl = obs["delivery_category"].isin(["slow", "very_slow"]).mean(); out.append(f"{sl:.0%} of deliveries are slow (over 40 min).")
    ro = obs.dropna(subset=["rating"]); f_, s_ = ro.loc[ro.delivery_category == "fast", "rating"].mean(), ro.loc[ro.delivery_category.isin(["slow", "very_slow"]), "rating"].mean()
    out.append(f"Fast deliveries average {f_:.2f} stars against {s_:.2f} for slow ones, so speed moves ratings.")
    r = rated.groupby("restaurant_name")["rating"].agg(["mean", "size"]); r = r[r["size"] >= 50]
    out.append(f"Best rated: {r['mean'].idxmax()} ({r['mean'].max():.2f}). Lowest rated: {r['mean'].idxmin()} ({r['mean'].min():.2f}).")
    daily = df.set_index("order_timestamp").resample("D").size(); l28, p28 = daily.iloc[-29:-1].mean(), daily.iloc[-57:-29].mean()
    out.append(f"Daily orders over the last 28 days are {l28 / p28 - 1:+.0%} versus the 28 days before.")
    return out


# ───────────────────────── 7. Dashboard ─────────────────────────
CSS = """
:root{--bg:#F1F4F2;--ink:#17262B;--mute:#5B6B6F;--rule:#CBD5D2;--teal:#0E6F68;--paper:#fff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Segoe UI",system-ui,sans-serif}
main{max-width:1120px;margin:0 auto;padding:48px 24px 72px}
h1,h2,.num{font-family:Georgia,"Iowan Old Style",serif;font-weight:700}
h1{font-size:2.3rem;line-height:1.15;margin:0 0 8px;max-width:22ch}
.lede{color:var(--mute);max-width:62ch;margin:0 0 32px}
.kpis{display:flex;flex-wrap:wrap;border-top:2px solid var(--ink);border-bottom:1px solid var(--rule);margin-bottom:40px}
.kpi{flex:1 1 160px;padding:16px 20px 16px 0;margin-right:20px;border-right:1px solid var(--rule)}
.kpi:last-child{border-right:0}.num{font-size:2rem;display:block}.lab{color:var(--mute);font-size:.88rem}
h2{font-size:1.35rem;margin:44px 0 12px}
ul.find{margin:0;padding-left:1.1rem;max-width:74ch}ul.find li{margin:6px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:24px}
figure{margin:0;background:var(--paper);padding:14px;border:1px solid var(--rule)}figure img{width:100%;height:auto;display:block}
figcaption{font-size:.88rem;color:var(--mute);padding-top:8px}
table{border-collapse:collapse;width:100%;background:var(--paper);font-size:.92rem}
th,td{text-align:left;padding:8px 12px;border-bottom:1px solid var(--rule)}th{background:#E6ECEA}
td.r,th.r{text-align:right}.ok{color:var(--teal);font-weight:600}.bad{color:#B5443A;font-weight:600}
.note{font-size:.88rem;color:var(--mute);max-width:74ch}
@media(max-width:520px){.grid{grid-template-columns:1fr}h1{font-size:1.8rem}}
"""


def build_dashboard(df, log, checks, results, shape, insights, figs):
    obs = df[~df["is_delivery_imputed"]]
    kpis = [(f"{len(df):,}", "orders analysed"), (f"{obs[TARGET].median():.0f} min", "median delivery time"),
            (f"{obs['delivery_category'].isin(['slow', 'very_slow']).mean():.0%}", "deliveries over 40 min"),
            (f"{df['rating'].mean():.2f}", "average rating"),
            (f"{log['delivery_missing_raw'] / log['rows_raw']:.1%}", "delivery times were missing")]
    k = "".join(f'<div class="kpi"><span class="num">{a}</span><span class="lab">{b}</span></div>' for a, b in kpis)
    fig = lambda key, cap: f'<figure><img alt="{cap}" src="data:image/png;base64,{figs[key]}"><figcaption>{cap}</figcaption></figure>'
    chk = "".join(f"<tr><td>{c['check']}</td><td class=\"{'ok' if c['passed'] else 'bad'}\">{'Pass' if c['passed'] else 'Fail'}</td><td>{c['detail']}</td></tr>" for c in checks)
    mdl = "".join(f"<tr><td>{r['model']}</td><td class=\"r\">{r['mae']:.2f}</td><td class=\"r\">{r['r2']:.2f}</td></tr>" for r in results)
    clog = "".join(f"<tr><td>{k_.replace('_', ' ')}</td><td class=\"r\">{v:,}</td></tr>" for k_, v in log.items())
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Food delivery analysis</title><style>{CSS}</style></head><body><main>
<h1>Where deliveries slow down, and what it costs in ratings</h1>
<p class="lede">Order volume, delivery speed and restaurant ratings from {df['order_timestamp'].min():%d %b %Y} to {df['order_timestamp'].max():%d %b %Y}. Delivery-time figures use only orders with a recorded time; imputed times are excluded from speed charts.</p>
<div class="kpis">{k}</div>
<h2>What the data says</h2><ul class="find">{''.join(f'<li>{i}</li>' for i in insights)}</ul>
<h2>Order trends</h2><div class="grid">{fig('hours', 'Three busiest hours highlighted in amber.')}{fig('heatmap', 'Darker cells mean more orders.')}</div>
<div style="margin-top:24px">{fig('trend', 'Daily orders (light) and the 7-day average (dark).')}</div>
<h2>Delivery speed</h2><div class="grid">{fig('speed', 'The dotted line marks 40 minutes, the start of a slow delivery.')}{fig('mix', 'Share of deliveries in each speed category.')}</div>
<h2>Ratings</h2><div class="grid">{fig('restaurants', 'Red: eight lowest. Teal: eight highest.')}{fig('rating_speed', 'Faster deliveries earn higher ratings.')}</div>
<h2>Data quality</h2><div class="grid"><table><tr><th>Check</th><th>Result</th><th>Detail</th></tr>{chk}</table>
<table><tr><th>Cleaning step</th><th class="r">Rows</th></tr>{clog}</table></div>
<h2>Delivery-time model</h2>
<table style="max-width:560px"><tr><th>Model</th><th class="r">MAE (min)</th><th class="r">R²</th></tr>{mdl}</table>
<p class="note">Trained on orders with observed delivery times, split by time (first 80% train, last 20% test). Rating is not a model input because it only exists after delivery. The ML-ready dataset has {shape[0]:,} rows and {shape[1]} columns.</p>
</main></body></html>"""
    return html


# ───────────────────────── Orchestration ─────────────────────────
def run(input_path=None, out="output", n=12000, seed=42):
    out = Path(out)
    for sub in ("data", "artifacts", "runs", "reports"): (out / sub).mkdir(parents=True, exist_ok=True)
    tracker = Tracker(out / "runs/experiments.jsonl")

    raw = acquire(input_path, n, seed); raw.to_csv(out / "data/raw_orders.csv", index=False)
    cleaned, log = clean(raw)
    raw_missing_pct = log["delivery_missing_raw"] / log["rows_raw"] * 100
    checks = validate(cleaned, raw_missing_pct)
    df = add_features(cleaned); df.to_csv(out / "data/clean_orders.csv", index=False)
    (out / "artifacts/validation_report.json").write_text(json.dumps(checks, indent=2))
    h = fingerprint(df)
    tracker.log("data_pipeline", {"input": input_path or f"synthetic(n={n}, seed={seed})"},
                {k: v for k, v in log.items()}, {"data": h, "checks_passed": sum(c["passed"] for c in checks)})

    results, shape = train_models(df, out, tracker, h)
    figs, insights = make_figures(df), make_insights(df)
    (out / "reports/dashboard.html").write_text(build_dashboard(df, log, checks, results, shape, insights, figs), encoding="utf-8")
    print("Cleaning log:", json.dumps(log)); print("Checks passed:", sum(c["passed"] for c in checks), "/", len(checks))
    for r in results: print(f"  {r['model']:<18} MAE={r['mae']:.2f}  R2={r['r2']:.2f}")
    print("\n".join("- " + i for i in insights)); print("Outputs in", out.resolve())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input"); ap.add_argument("--out", default="output")
    ap.add_argument("--n", type=int, default=12000); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(); run(a.input, a.out, a.n, a.seed)
