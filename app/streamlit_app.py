"""ZonePulse dashboard: city pulse, zone personas, forecast desk and model report."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from zonepulse import settings, store

CFG = settings.load()
ART = settings.artifacts_dir(CFG)
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#6B6B6B", "#B8B800"]
HORIZON_LABEL = {1: "1 hour ahead", 6: "6 hours ahead", 24: "24 hours ahead"}

st.set_page_config(page_title="ZonePulse", page_icon="🚕", layout="wide")


# ---------------------------------------------------------------- data (cached) ------------------------------------
@st.cache_resource
def connection():
    return store.connect(CFG, threads=1, memory_limit="250MB")


@st.cache_data
def daily():
    return connection().execute(
        "SELECT CAST(hour AS DATE) AS day, borough, sum(trips) AS trips FROM demand GROUP BY ALL ORDER BY 1"
    ).df()


@st.cache_data
def week_heatmap():
    return connection().execute(
        """
        SELECT isodow(hour) - 1 AS dow, hour(hour) AS hod, avg(city) AS trips
        FROM (SELECT hour, sum(trips) AS city FROM demand GROUP BY hour) GROUP BY ALL
        """
    ).df()


@st.cache_data
def zone_avg():
    return connection().execute(
        "SELECT d.zone_id, z.zone, d.borough, avg(trips) AS avg_trips_hour, sum(trips) AS trips "
        "FROM demand d JOIN zones z USING (zone_id) GROUP BY ALL"
    ).df()


@st.cache_data
def geojson():
    return json.loads(settings.path("geojson", CFG).read_text())


@st.cache_data
def personas():
    p = ART / "zone_personas.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def persona_profiles():
    p = ART / "persona_profiles.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def unusual():
    p = ART / "unusual_days.csv"
    return pd.read_csv(p, parse_dates=["day"]) if p.exists() else None


PRED = ART / "backtest_predictions.parquet"
TEST_FOLDS = ", ".join(f"'{m}'" for m in CFG["evaluation"]["test_months"])


def has_predictions() -> bool:
    return PRED.exists()


def pq(sql: str, *params) -> pd.DataFrame:
    """Runs a query on the stored forecasts; only the rows asked for are read (keeps the app small)."""
    return connection().execute(sql.replace("{PRED}", f"read_parquet('{PRED}')").replace("{FOLDS}", TEST_FOLDS), list(params)).df()


@st.cache_data
def pred_bounds():
    r = pq("SELECT min(target_hour) AS lo, max(target_hour) AS hi FROM {PRED} WHERE fold IN ({FOLDS})").iloc[0]
    return r["lo"], r["hi"]


@st.cache_data
def pred_horizons():
    return sorted(pq("SELECT DISTINCT horizon FROM {PRED}")["horizon"].astype(int).tolist())


@st.cache_data
def pred_window(zone_id: int, horizon: int, start: str):
    return pq("SELECT * FROM {PRED} WHERE fold IN ({FOLDS}) AND zone_id = ? AND horizon = ? "
              "AND target_hour >= CAST(? AS TIMESTAMP) AND target_hour < CAST(? AS TIMESTAMP) + INTERVAL 7 DAY "
              "ORDER BY target_hour", zone_id, horizon, start, start)


@st.cache_data
def pred_hours(horizon: int):
    return pq("SELECT DISTINCT target_hour FROM {PRED} WHERE fold IN ({FOLDS}) AND horizon = ? ORDER BY 1", horizon)["target_hour"]


@st.cache_data
def pred_snapshot(horizon: int, hour: str):
    return pq("SELECT * FROM {PRED} WHERE fold IN ({FOLDS}) AND horizon = ? AND target_hour = CAST(? AS TIMESTAMP)", horizon, hour)


@st.cache_data
def summary():
    p = ART / "backtest_summary.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def pooled():
    """Pooled tables written by `python -m zonepulse report` (read, not recomputed, so the app stays small)."""
    names = ["headline", "improvement", "intervals", "interval_by_size", "by_borough", "by_hour"]
    if not all((ART / f"report_{n}.csv").exists() for n in names):
        return None
    return {n: pd.read_csv(ART / f"report_{n}.csv") for n in names}


@st.cache_data
def polygons() -> dict:
    """zone_id -> (lon list, lat list) with rings separated by None, ready for a filled scatter trace."""
    out = {}
    for feat in geojson()["features"]:
        geom = feat["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        xs, ys = [], []
        for poly in polys:
            for ring in poly:
                xs += [pt[0] for pt in ring] + [None]
                ys += [pt[1] for pt in ring] + [None]
        out[int(feat["properties"]["location_id"])] = (xs, ys)
    return out


def choropleth(df, value, title, log=False, discrete=False, hover=("zone", "borough")):
    """Zone map drawn from the polygons alone: no basemap tiles and no external map assets, so it also works offline."""
    d = df.reset_index(drop=True).copy()
    polys = polygons()
    if discrete:
        cats = sorted(d[value].unique())
        colour = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(cats)}
        d["_c"] = d[value].map(colour)
    else:
        v = np.log10(d[value].clip(lower=0.1)) if log else d[value]
        lo, hi = float(v.min()), float(v.max())
        d["_c"] = px.colors.sample_colorscale("Viridis", ((v - lo) / (hi - lo or 1)).tolist())
    fig = go.Figure()
    for _, r in d.iterrows():
        xs, ys = polys[int(r["zone_id"])]
        text = "<br>".join([f"<b>{r[hover[0]]}</b>"] + [f"{r[c]}" for c in hover[1:]]
                           + ([f"{r[value]:.1f}" if not discrete else str(r[value])]))
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor=r["_c"], hoveron="fills",
                                 line=dict(width=0.4, color="#ffffff"), text=text, hoverinfo="text", showlegend=False))
    if discrete:
        for c in cats:
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=10, color=colour[c]), name=str(c)))
    else:
        ticks = [-1, 0, 1, 2, 3] if log else None
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(colorscale="Viridis", cmin=lo, cmax=hi, color=[lo], showscale=True,
                                             colorbar=dict(title=title, thickness=12, len=0.7,
                                                           tickvals=ticks if log else None,
                                                           ticktext=["0.1", "1", "10", "100", "1000"] if log else None))))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1 / np.cos(np.radians(40.7)))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=520, plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=-0.02), hoverlabel=dict(bgcolor="white"))
    return fig


# ---------------------------------------------------------------- header ------------------------------------------
st.title("ZonePulse")
st.caption("Hourly ride demand in New York City's 263 taxi zones: patterns, zone personas and a short-term forecast. "
           "Yellow, green, FHV and high-volume FHV pickups, June 2025 to July 2026.")

tab_city, tab_persona, tab_fc, tab_model = st.tabs(["City pulse", "Zone personas", "Forecast desk", "Model report"])

# ---------------------------------------------------------------- city pulse --------------------------------------
with tab_city:
    d = daily()
    total = int(d["trips"].sum())
    za = zone_avg()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pickups in the mart", f"{total/1e6:,.1f} M")
    c2.metric("Citywide pickups per hour", f"{za['avg_trips_hour'].sum():,.0f}")
    top_zone = za.loc[za["avg_trips_hour"].idxmax()]
    c3.metric(f"Busiest zone ({top_zone['avg_trips_hour']:,.0f} pickups / h)", top_zone["zone"][:28])
    c4.metric("Days covered", f"{d['day'].nunique()}")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Trips per day")
        order = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island", "EWR"]
        fig = px.area(d, x="day", y="trips", color="borough", color_discrete_sequence=PALETTE,
                      category_orders={"borough": order})
        un = unusual()
        if un is not None and len(un):
            tot = d.groupby("day")["trips"].sum()
            for _, r in un.iterrows():
                fig.add_trace(go.Scatter(x=[r["day"]], y=[tot.get(r["day"], None)], mode="markers",
                                         marker=dict(color="#D55E00", size=9, symbol="diamond"),
                                         name=f"{r['flag']} day", showlegend=False,
                                         hovertext=f"{r['day']:%a %d %b %Y}: {r['ratio']:.0%} of the usual {r['weekday']}"))
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), legend_title_text="", yaxis_title="trips")
        st.plotly_chart(fig, width="stretch")
        st.caption("Diamonds mark days whose total differs by 20% or more from the same weekday in the 4 weeks before "
                   "and after (see Limitations: no cause is claimed).")
    with right:
        st.subheader("A typical week")
        h = week_heatmap().pivot(index="dow", columns="hod", values="trips")
        h.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        fig = px.imshow(h, aspect="auto", color_continuous_scale="Viridis",
                        labels=dict(x="hour of day", y="", color="trips / h"))
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Average pickups per hour by zone")
    st.plotly_chart(choropleth(za, "avg_trips_hour", "trips / h", log=True), width="stretch")
    if un is not None and len(un):
        st.subheader("Unusual days")
        shown = un[["day", "weekday", "trips", "expected", "ratio", "is_holiday"]].copy()
        shown["day"] = shown["day"].dt.date
        shown["ratio"] = (shown["ratio"] * 100).round(1)
        st.dataframe(shown.rename(columns={"ratio": "% of usual", "expected": "usual (median)"}), hide_index=True,
                     width="stretch")

# ---------------------------------------------------------------- personas ----------------------------------------
with tab_persona:
    pz, pp = personas(), persona_profiles()
    if pz is None:
        st.info("Run `python -m zonepulse personas` first.")
    else:
        st.markdown("Zones are grouped by the *shape* of their weekly demand, not its size, using k-means on each "
                    "zone's 168-hour profile.")
        summ = (pz.groupby("persona").agg(zones=("zone_id", "count"), avg_trips_hour=("avg_trips_hour", "sum"),
                                          note=("persona_note", "first")).reset_index())
        notes = summ.set_index("persona")["note"]
        summ["share_of_demand_%"] = (100 * summ["avg_trips_hour"] / summ["avg_trips_hour"].sum()).round(1)
        summ = summ.sort_values("share_of_demand_%", ascending=False)
        st.dataframe(summ.drop(columns=["avg_trips_hour", "note"]), hide_index=True, width="stretch")
        st.markdown("\n".join(f"- **{p}**: {notes[p]}" for p in summ["persona"]))
        a, b = st.columns([3, 2])
        with a:
            st.plotly_chart(choropleth(pz, "persona", "persona", discrete=True), width="stretch")
        with b:
            st.subheader("Weekly rhythm")
            pp = pp[pp["persona"] != "Low volume"].copy()
            pp["hour_of_week"] = pp["dow"] * 24 + pp["hod"]
            fig = px.line(pp, x="hour_of_week", y="share", color="persona", color_discrete_sequence=PALETTE)
            fig.update_xaxes(tickvals=[i * 24 for i in range(7)], ticktext=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
            fig.update_layout(height=480, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="share of weekly demand",
                              xaxis_title="", legend=dict(orientation="h", y=-0.15), legend_title_text="")
            st.plotly_chart(fig, width="stretch")
        st.subheader("Look up a zone")
        options = pz.sort_values("zone").apply(lambda r: f"{r['zone']} - {r['borough']}", axis=1)
        zsel = st.selectbox("Zone", options)
        row = pz[(pz["zone"] + " - " + pz["borough"]) == zsel].iloc[0]
        st.write(f"**{row['persona']}**: {row['persona_note']}  \nAverage {row['avg_trips_hour']:.1f} pickups per hour.")

# ---------------------------------------------------------------- forecast desk -----------------------------------
with tab_fc:
    if not has_predictions():
        st.info("Run `python -m zonepulse backtest` first.")
    else:
        zones = zone_avg().sort_values("avg_trips_hour", ascending=False)
        c1, c2, c3 = st.columns([2, 1, 2])
        label = zones.apply(lambda r: f"{r['zone']} - {r['borough']}", axis=1)
        zone_name = c1.selectbox("Zone", label, index=0)
        zone_id = int(zones.loc[label == zone_name, "zone_id"].iloc[0])
        horizon = c2.selectbox("Forecast horizon", pred_horizons(), format_func=lambda h: HORIZON_LABEL.get(h, f"{h} h"))
        lo_t, hi_t = pred_bounds()
        tmin, tmax = lo_t.date(), hi_t.date()
        start = c3.date_input("Week starting", value=pd.Timestamp("2026-06-08").date(), min_value=tmin, max_value=tmax)
        w = pred_window(zone_id, int(horizon), str(start))
        if w.empty:
            st.warning("No test-period data for this selection.")
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=w["target_hour"], y=w["hi"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=w["target_hour"], y=w["lo"], fill="tonexty", line=dict(width=0),
                                     fillcolor="rgba(0,114,178,0.18)", name="80% interval", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=w["target_hour"], y=w["base_4w"], name="4-week mean", line=dict(color="#9a9a9a", dash="dot")))
            fig.add_trace(go.Scatter(x=w["target_hour"], y=w["pred"], name="Forecast", line=dict(color="#0072B2", width=2)))
            fig.add_trace(go.Scatter(x=w["target_hour"], y=w["target"], name="Actual", line=dict(color="#222222", width=1.4)))
            fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="pickups per hour",
                              legend=dict(orientation="h", y=1.08), hovermode="x unified")
            st.plotly_chart(fig, width="stretch")
            from zonepulse import metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Forecast WAPE", f"{metrics.wape(w['target'], w['pred']):.1%}")
            m2.metric("4-week-mean WAPE", f"{metrics.wape(w['target'], w['base_4w']):.1%}")
            m3.metric("Interval coverage", f"{metrics.coverage(w['target'], w['lo'], w['hi']):.0%}")
            m4.metric("Zone-hours in view", f"{len(w):,}")
        st.caption("Replay of the stored backtest: each point was forecast from data available "
                   f"{horizon} hour(s) earlier, by a model trained only on earlier months.")

        st.subheader("Where will demand be? Top zones for one hour")
        hours = pred_hours(int(horizon))
        pick = st.select_slider("Target hour", options=list(hours.dt.to_pydatetime()),
                                value=pd.Timestamp("2026-06-12 18:00").to_pydatetime(),
                                format_func=lambda x: f"{x:%a %d %b %H:00}")
        snap = pred_snapshot(int(horizon), str(pd.Timestamp(pick))).merge(zone_avg()[["zone_id", "zone"]], on="zone_id")
        k = CFG["evaluation"]["hotspot_k"]
        top = snap.nlargest(k, "pred")[["zone", "borough", "pred", "lo", "hi", "target"]].round(1)
        actual_top = set(snap.nlargest(k, "target")["zone"])
        top["in actual top %d" % k] = top["zone"].isin(actual_top).map({True: "yes", False: "no"})
        st.dataframe(top.rename(columns={"pred": "forecast", "lo": "low", "hi": "high", "target": "actual"}),
                     hide_index=True, width="stretch")
        st.caption(f"{(top['in actual top %d' % k] == 'yes').sum()} of the {k} zones the model ranks highest were "
                   f"also in the actual top {k} for this hour.")

# ---------------------------------------------------------------- model report ------------------------------------
with tab_model:
    R = pooled()
    if R is None:
        st.info("Run `python -m zonepulse backtest` and `python -m zonepulse report` first.")
    else:
        head, imp, iv = R["headline"], R["improvement"], R["intervals"]
        st.markdown(f"**Protocol.** Rolling origin: for every month the model is trained on all earlier months and then "
                    f"forecasts that month. Headline numbers pool {', '.join(CFG['evaluation']['test_months'])}; "
                    f"{CFG['evaluation']['tuning_month']} was used for tuning and is excluded.")
        st.subheader("Accuracy by horizon")
        view = head.copy()
        view["WAPE"] = (view["wape"] * 100).round(2)
        view["MAE"] = view["mae"].round(2)
        view["bias %"] = (view["bias"] * 100).round(2)
        view["hotspot hit-rate"] = (view["hotspot_at_k"] * 100).round(1)
        st.dataframe(view[["horizon", "model", "MAE", "WAPE", "bias %", "hotspot hit-rate"]], hide_index=True,
                     width="stretch")
        head_plot = head.assign(horizon=head["horizon"].map(lambda h: f"{h} h ahead"))
        fig = px.bar(head_plot, x="horizon", y="wape", color="model", barmode="group", color_discrete_sequence=PALETTE,
                     category_orders={"horizon": [f"{h} h ahead" for h in sorted(head["horizon"].unique())]},
                     labels={"wape": "WAPE", "horizon": "forecast horizon"})
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), legend_title_text="")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, width="stretch")

        st.subheader("Improvement over the baselines")
        im = imp.copy()
        im["MAE change"] = im["mae_change_pct"].round(1).astype(str) + " %"
        im["95% interval of the MAE difference"] = im.apply(lambda r: f"[{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]", axis=1)
        im["MAE difference"] = im["mae_diff"].round(2)
        st.dataframe(im[["horizon", "baseline", "MAE difference", "95% interval of the MAE difference", "MAE change"]],
                     hide_index=True, width="stretch")

        a, b = st.columns(2)
        with a:
            st.subheader("Prediction interval calibration")
            sz = R["interval_by_size"]
            szh = st.selectbox("Horizon   ", sorted(sz["horizon"].unique()), key="sz")
            szv = sz[sz["horizon"] == szh].drop(columns="horizon").copy()
            szv["coverage"] = (szv["coverage"] * 100).round(1)
            szv["mean_width"] = szv["mean_width"].round(1)
            st.caption("Coverage by forecast size (trips per zone-hour). The radius is calibrated inside each bucket, "
                       "so busy zones are not under-covered.")
            st.dataframe(szv.rename(columns={"coverage": "coverage %"}), hide_index=True, width="stretch")
            st.caption(f"Target coverage {CFG['evaluation']['interval_level']:.0%}. Each month is calibrated on the "
                       "previous month's out-of-sample errors.")
            ivv = iv.copy()
            ivv["coverage"] = (ivv["coverage"] * 100).round(1)
            ivv["mean_width"] = ivv["mean_width"].round(1)
            st.dataframe(ivv, hide_index=True, width="stretch")
        with b:
            st.subheader("Error by hour of day")
            hh = R["by_hour"]
            hsel = st.selectbox("Horizon", sorted(hh["horizon"].unique()), key="hh")
            x = hh[hh["horizon"] == hsel].melt(id_vars=["horizon", "hour_of_day"], value_vars=["wape_model", "wape_4w"],
                                               var_name="model", value_name="WAPE")
            x["model"] = x["model"].map({"wape_model": "LightGBM", "wape_4w": "4-week mean"})
            fig = px.line(x, x="hour_of_day", y="WAPE", color="model", color_discrete_sequence=[PALETTE[0], "#9a9a9a"])
            fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), legend_title_text="")
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(fig, width="stretch")

        st.subheader("By borough")
        bb = R["by_borough"]
        bsel = st.selectbox("Horizon ", sorted(bb["horizon"].unique()), key="bb")
        bshow = bb[bb["horizon"] == bsel].drop(columns="horizon").round(3)
        st.dataframe(bshow, hide_index=True, width="stretch")

        fi = ART / "feature_importance.csv"
        if fi.exists():
            st.subheader("What the model relies on")
            f = pd.read_csv(fi, index_col=0)
            hsel2 = st.selectbox("Horizon  ", [int(c) for c in f.columns], key="fi")
            top = f[str(hsel2)].sort_values(ascending=False).head(12).sort_values()
            fig = px.bar(top, orientation="h", color_discrete_sequence=[PALETTE[0]], labels={"value": "share of gain", "index": ""})
            fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
            st.plotly_chart(fig, width="stretch")

        st.subheader("Limitations")
        st.markdown(
            "- This is a **backtest**: forecasts are replayed from stored predictions, not served live.\n"
            "- Weather is not used. The model only sees demand and calendar information.\n"
            "- FHV (non-app black cars) is mostly missing a pickup zone in the source files, so the all-services "
            "total under-counts that service.\n"
            "- Timestamps are New York wall-clock time; the two daylight-saving hours are left as they are.\n"
            "- Low-volume zones are hard to forecast in relative terms.")
