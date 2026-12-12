"""SF Park Predict: how full will a San Francisco block be in an hour?

Run with:  streamlit run dashboard.py
"""

from __future__ import annotations

import base64
import contextlib
import html
import io
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

import sfpark_core as core

ASSETS = Path(__file__).resolve().parent / "assets"
ABOUT_URL = "https://isaacoliva.io/projects/sfparkpredict/"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
BAND_COLOR = {"easy": "#3f9a63", "busy": "#f0b429", "packed": "#d9432f", "none": "#b4b5b8"}
BAND_PILL = {
    "easy": "Spots should be easy to find",
    "busy": "Getting busy",
    "packed": "Likely packed",
}
DEFAULT_BLOCKS, MIN_BLOCKS, MAX_BLOCKS = 3, 1, 6

st.set_page_config(
    page_title="SF Park Predict",
    page_icon=str(ASSETS / "favicon.png"),
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ----------------------------------------------------------------- helpers
def hour_label(hour: int) -> str:
    return f"{(hour % 12) or 12}:00 {'AM' if hour < 12 else 'PM'}"


def sf_now() -> datetime:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("America/Los_Angeles"))
    except Exception:  # tzdata missing on slim images
        return datetime.now(timezone(timedelta(hours=-8)))


def inject_css() -> None:
    css = (ASSETS / "style.css").read_text()
    for weight in (400, 700, 900):
        font = base64.b64encode((ASSETS / f"Lato-{weight}.woff2").read_bytes()).decode()
        css = css.replace(f"__LATO{weight}__", font)
    css = "\n".join(line for line in css.splitlines() if line.strip())
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_assets():
    """Load the data and fit the model once, then reuse it for every visitor."""
    project = core.load_project_module()
    with contextlib.redirect_stdout(io.StringIO()):
        data = project.prepare_project_data(row_limit=core.DASHBOARD_ROW_LIMIT)
        results = project.train_and_evaluate_model(
            data["modeling"], max_rows=None, include_catboost=False
        )
    faces = core.load_blockfaces(project)
    return project, data["modeling"], results, faces


@st.cache_data(ttl=7 * 24 * 3600, show_spinner=False)
def geocode_cached(query: str) -> dict:
    return core.geocode(query, load_assets()[0].SSL_CONTEXT)


@st.cache_data(show_spinner=False)
def curve_cached(_project, _modeling, _results, block_id: int, day_index: int):
    return core.day_curve(_project, _modeling, _results, block_id, day_index)


def sync_request(force: bool = False) -> None:
    """Build the request from the controls. Once a result is showing, any control change refreshes it."""
    state = st.session_state
    query = state.get("dest_input", "").strip()
    if (force or state.get("req")) and (query or force):
        state.req = {"query": query, "day": state.day_input, "hour": state.time_input, "blocks": state.radius_input}


def choose_example(name: str) -> None:
    st.session_state.dest_input = name
    st.session_state.req = {
        "query": name,
        "day": st.session_state.get("day_input", DAYS[0]),
        "hour": st.session_state.get("time_input", 12),
        "blocks": st.session_state.get("radius_input", DEFAULT_BLOCKS),
    }


def grid_art() -> str:
    """Small street-grid illustration for the empty state."""
    xs, ys = [50, 130, 210, 290, 370], [34, 104, 174, 244]
    palette = ["#3f9a63", "#f0b429", "#f5a31c", "#3f9a63", "#f0b429", "#b4b5b8", "#f5a31c", "#3f9a63"]
    streets, blocks, n = [], [], 0
    for y in ys:
        streets.append(f'<line x1="14" y1="{y}" x2="406" y2="{y}" stroke="#ece5d9" stroke-width="16" stroke-linecap="round"/>')
    for x in xs:
        streets.append(f'<line x1="{x}" y1="14" x2="{x}" y2="264" stroke="#ece5d9" stroke-width="16" stroke-linecap="round"/>')
    for y in ys:
        for a, b in zip(xs, xs[1:]):
            blocks.append(f'<line x1="{a + 10}" y1="{y}" x2="{b - 10}" y2="{y}" stroke="{palette[n % 8]}" stroke-width="8" stroke-linecap="round"/>')
            n += 3
    for x in xs:
        for a, b in zip(ys, ys[1:]):
            blocks.append(f'<line x1="{x}" y1="{a + 10}" x2="{x}" y2="{b - 10}" stroke="{palette[n % 8]}" stroke-width="8" stroke-linecap="round"/>')
            n += 5
    pin = (
        '<circle cx="210" cy="139" r="46" fill="none" stroke="#080808" stroke-width="2" stroke-dasharray="4 6" opacity=".5"/>'
        '<circle cx="210" cy="139" r="15" fill="#ffffff"/><circle cx="210" cy="139" r="9" fill="#080808"/>'
    )
    return (
        '<svg class="grid-art" viewBox="0 0 420 278" role="img" aria-label="Street grid with blocks colored by how full they are">'
        + "".join(streets) + "".join(blocks) + pin + "</svg>"
    )


def state_card(kicker: str, title: str, copy: str, extra: str = "", art: bool = True) -> None:
    visual = f"<div>{grid_art()}</div>" if art else ""
    st.markdown(
        f'<div class="state-band" id="results"><div class="state-card" style="{"" if art else "grid-template-columns:1fr"}">'
        f'<div><div class="state-kicker">{kicker}</div><div class="state-title">{title}</div>'
        f'<div class="state-copy">{copy}</div>{extra}</div>{visual}</div></div>',
        unsafe_allow_html=True,
    )


def coverage_note() -> str:
    return (
        '<div class="cover">Forecasts cover the blocks SFpark tracked with sensors: '
        + ", ".join(core.COVERED_DISTRICTS)
        + ".</div>"
    )


# ----------------------------------------------------------------- figures
def map_zoom(radius_miles: float) -> float:
    # About 15.3 for a 3 block (0.24 mi) circle, one level tighter per halving.
    return max(13.5, min(17.2, 15.3 - math.log2(radius_miles / 0.24)))


def build_map(forecast, place, selected_id, blocks_n):
    faces, blocks = forecast["faces"], forecast["blocks"]
    info = blocks.set_index("BLOCK_ID") if not blocks.empty else None
    series = {b: {"lat": [], "lon": [], "text": []} for b in BAND_COLOR}
    sel = {"lat": [], "lon": [], "text": []}
    for row in faces.itertuples():
        if info is not None and row.block_id in info.index:
            rec = info.loc[row.block_id]
            band = rec["band"]
            text = f"<b>{html.escape(rec['name'])}</b><br>{rec['occupancy']:.0f}% full"
        else:
            band, text = "none", "No sensor history"
        mid_lat, mid_lon = (row.endpt1_latitude + row.endpt2_latitude) / 2, (row.endpt1_longitude + row.endpt2_longitude) / 2
        target = sel if row.block_id == selected_id else series[band]
        target["lat"] += [row.endpt1_latitude, mid_lat, row.endpt2_latitude, None]
        target["lon"] += [row.endpt1_longitude, mid_lon, row.endpt2_longitude, None]
        target["text"] += [text, text, text, ""]
    fig = go.Figure()
    for band in ("none", "packed", "busy", "easy"):
        s = series[band]
        if s["lat"]:
            fig.add_trace(go.Scattermap(lat=s["lat"], lon=s["lon"], mode="lines", line={"width": 7, "color": BAND_COLOR[band]},
                                         text=s["text"], hoverinfo="text", showlegend=False))
    if sel["lat"]:
        band = blocks.loc[blocks["BLOCK_ID"] == selected_id, "band"].iloc[0]
        fig.add_trace(go.Scattermap(lat=sel["lat"], lon=sel["lon"], mode="lines", line={"width": 17, "color": "#080808"}, hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scattermap(lat=sel["lat"], lon=sel["lon"], mode="lines", line={"width": 9, "color": BAND_COLOR[band]},
                                     text=sel["text"], hoverinfo="text", showlegend=False))
    c_lat, c_lon = core.radius_circle(place["latitude"], place["longitude"], forecast["radius"])
    fig.add_trace(go.Scattermap(lat=c_lat, lon=c_lon, mode="lines", line={"width": 2, "color": "rgba(28,27,25,.55)"}, hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scattermap(lat=[place["latitude"]], lon=[place["longitude"]], mode="markers", marker={"size": 24, "color": "#ffffff"}, hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scattermap(lat=[place["latitude"]], lon=[place["longitude"]], mode="markers", marker={"size": 14, "color": "#080808"},
                                 text=[place["label"]], hovertemplate="%{text}<extra></extra>", showlegend=False))
    fig.update_layout(
        height=520, margin={"l": 0, "r": 0, "t": 0, "b": 0}, paper_bgcolor="rgba(0,0,0,0)",
        map={"style": "carto-positron", "center": {"lat": place["latitude"], "lon": place["longitude"]}, "zoom": map_zoom(forecast["radius"])},
        hoverlabel={"bgcolor": "#080808", "font": {"color": "#ffffff", "family": "Lato, sans-serif", "size": 13}, "bordercolor": "#080808"},
        dragmode="pan",
    )
    return fig


CHART_FONT = {"family": "Lato, sans-serif", "size": 13, "color": "#080808"}


def build_bars(blocks, selected_id):
    top = blocks.head(8)
    names = [n if len(n) <= 26 else n[:25] + "…" for n in top["name"]]
    fig = go.Figure(go.Bar(
        x=top["occupancy"], y=names, orientation="h",
        marker={"color": [BAND_COLOR[b] for b in top["band"]],
                "opacity": [1 if i == selected_id else 0.45 for i in top["BLOCK_ID"]]},
        text=[f"<b>{v:.0f}%</b>" for v in top["occupancy"]], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>%{x:.0f}% full<extra></extra>", width=0.66,
    ))
    fig.add_vline(x=100, line={"dash": "dash", "color": "#8b8c8f", "width": 1.5})
    fig.update_layout(
        height=max(260, 44 * len(top) + 70), margin={"l": 0, "r": 30, "t": 6, "b": 0}, font=CHART_FONT,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False, bargap=0.3, dragmode=False,
        xaxis={"range": [0, 112], "title": {"text": "Predicted % full", "font": {"size": 13}}, "gridcolor": "#e6e5e1", "zeroline": False, "tickvals": [0, 25, 50, 75, 100], "fixedrange": True},
        yaxis={"autorange": "reversed", "automargin": True, "fixedrange": True, "tickfont": {"size": 12}},
    )
    return fig


def build_curve(values, hour):
    xs = list(range(24))
    fig = go.Figure(go.Scatter(x=xs, y=values, mode="lines", line={"color": "#f5a31c", "width": 5, "shape": "spline", "smoothing": 0.6},
                               hovertemplate="%{customdata}<br>%{y:.0f}% full<extra></extra>", customdata=[hour_label(h) for h in xs]))
    now = values[hour]
    fig.add_trace(go.Scatter(x=[hour], y=[now], mode="markers", marker={"size": 15, "color": "#080808", "line": {"color": "#ffffff", "width": 3}}, hoverinfo="skip"))
    flip = hour > 15
    fig.add_annotation(x=hour, y=now, text=f"<b>You arrive</b><br>{now:.0f}% full", showarrow=True, arrowhead=2, arrowwidth=2, arrowcolor="#080808",
                       ax=-70 if flip else 70, ay=-60 if now < 70 else 60, font={"size": 14, "color": "#080808"}, align="left")
    fig.update_layout(
        height=300, margin={"l": 0, "r": 8, "t": 10, "b": 0}, font=CHART_FONT, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False, dragmode=False,
        xaxis={"tickvals": [0, 6, 12, 18, 23], "ticktext": ["12 AM", "6 AM", "12 PM", "6 PM", "11 PM"], "gridcolor": "#e6e5e1", "zeroline": False, "fixedrange": True},
        yaxis={"range": [0, 105], "tickvals": [0, 25, 50, 75, 100], "gridcolor": "#e6e5e1", "zeroline": False, "fixedrange": True, "ticksuffix": "%"},
    )
    return fig


# ----------------------------------------------------------------- page
inject_css()

st.markdown(
    '<div class="topbar"><div class="brand"><div class="brand-mark">P</div>SF Park Predict</div>'
    f'<a class="about-link" href="{ABOUT_URL}" target="_blank" rel="noopener">About this project ↗</a></div>',
    unsafe_allow_html=True,
)

now_sf = sf_now()
st.session_state.setdefault("dest_input", "")
st.session_state.setdefault("day_input", DAYS[now_sf.weekday()])
st.session_state.setdefault("time_input", now_sf.hour)
st.session_state.setdefault("radius_input", DEFAULT_BLOCKS)
st.session_state.setdefault("req", None)

with st.container(key="hero"):
    st.markdown(
        '<div class="eyebrow">San Francisco · Next-hour parking forecast</div>'
        '<h1 class="hero-title">How full will this block be <em>in an hour?</em></h1>'
        '<div class="blocks-rule"><i style="opacity:1"></i><i style="opacity:.8"></i><i style="opacity:.55"></i><i style="opacity:.9"></i><i style="opacity:.35"></i><i style="opacity:.7"></i><i style="opacity:.5"></i><i style="opacity:1"></i><i style="opacity:.4"></i><i style="opacity:.75"></i></div>'
        '<div class="hero-sub">Pick a place and a time. See which blocks nearby should have room.</div>',
        unsafe_allow_html=True,
    )
    with st.container(key="finder"):
        cols = st.columns([3.3, 1.45, 1.45, 1.75, 1.45], vertical_alignment="bottom")
        cols[0].text_input("Where to", key="dest_input", placeholder="An address, landmark or neighborhood", on_change=sync_request, args=(True,))
        cols[1].selectbox("Day", DAYS, key="day_input", on_change=sync_request)
        cols[2].selectbox("Arrive", list(range(24)), key="time_input", format_func=hour_label, on_change=sync_request)
        cols[3].slider("Range (blocks)", MIN_BLOCKS, MAX_BLOCKS, key="radius_input", on_change=sync_request)
        cols[4].button("Predict parking", type="primary", width="stretch", on_click=sync_request, args=(True,), key="predict_btn")
    st.markdown('<div class="try-label">Quick picks</div>', unsafe_allow_html=True)
    with st.container(key="picks"):
        pick_cols = st.columns(len(core.EXAMPLE_PLACES))
        for i, (col, name) in enumerate(zip(pick_cols, core.EXAMPLE_PLACES)):
            col.button(name, key=f"example_{i}", on_click=choose_example, args=(name,))

req = st.session_state.req
holder = st.empty()

if not req:
    with holder.container():
        state_card(
            "Ready when you are",
            "Pick a place to see the forecast.",
            "Type where you are headed, choose a day and time, and we will color each nearby block by how full it is likely to be. "
            "Or tap a quick pick above to try it.",
            coverage_note(),
        )
    with contextlib.suppress(Exception):
        load_assets()  # warm the model so the first search is quick
else:
    sig = f"{req['query']}|{req['day']}|{req['hour']}|{req['blocks']}"
    holder.markdown(
        '<div class="state-band" id="results"><div class="state-card" style="grid-template-columns:1fr">'
        '<div class="loader"><div class="spinner"></div><div><div class="state-title" style="margin:0;font-size:28px">Reading the sensors</div>'
        '<div class="state-copy">Finding your place and forecasting nearby blocks.</div></div></div>'
        '<div style="display:grid;gap:12px"><div class="skeleton" style="width:70%"></div><div class="skeleton" style="width:90%"></div><div class="skeleton" style="width:55%"></div></div>'
        "</div></div>",
        unsafe_allow_html=True,
    )
    failure = None
    forecast = place = None
    try:
        if not req["query"]:
            raise ValueError("Type a place or address first, or tap a quick pick.")
        place = geocode_cached(req["query"])
        project, modeling, results, faces = load_assets()
        day_index = DAYS.index(req["day"])
        forecast = core.forecast_nearby(project, modeling, results, faces, place, req["blocks"], day_index, req["hour"])
    except Exception as error:  # shown as a friendly card
        failure = str(error) if isinstance(error, ValueError) else "Something went wrong while looking that up. Please try again in a moment."
    holder.empty()

    if failure:
        state_card("Hmm", "We could not look that up.", html.escape(failure), coverage_note(), art=False)
    elif forecast["blocks"].empty:
        state_card(
            "No forecast here",
            f"No sensor history within {req['blocks']} {'block' if req['blocks'] == 1 else 'blocks'} of {html.escape(place['label'])}.",
            "Try a wider range, or a place in one of the covered areas.",
            coverage_note(),
        )
    else:
        blocks = forecast["blocks"]
        day_index = DAYS.index(req["day"])
        when = f"{req['day']} · {hour_label(req['hour'])}"
        place_label = html.escape(place["label"])
        ids = blocks["BLOCK_ID"].tolist()
        closest_id = blocks.sort_values("distance").iloc[0]["BLOCK_ID"]
        lookup = blocks.set_index("BLOCK_ID")

        def option_label(block_id):
            rec = lookup.loc[block_id]
            tag = " · closest" if block_id == closest_id else ""
            return f"{rec['name']} · {rec['occupancy']:.0f}% full{tag}"

        with st.container(key="slide"):
            left, right = st.columns([5, 6])
            with left:
                head_slot = st.empty()
                st.markdown('<div class="list-title">Nearby blocks, easiest first</div>', unsafe_allow_html=True)
                with st.container(key="blocklist"):
                    chosen = st.radio("Nearby blocks", ids[:8], format_func=option_label, key=f"block_{sig}", label_visibility="collapsed")
            rec = lookup.loc[chosen]
            ctx = forecast["context"]
            level = {"same weekday and hour": f"{req['day']}s around {hour_label(req['hour'])}", "same hour": f"any day around {hour_label(req['hour'])}"}.get(ctx.get("reference_level"), "all past readings")
            head_slot.markdown(
                f'<div class="slide-eyebrow">Result · {when} · near {place_label}</div>'
                f'<div class="slide-block">{html.escape(rec["name"])}</div>'
                f'<div class="slide-meta">{rec["PM_DISTRICT_NAME"]} · {rec["distance"]:.2f} mi from {place_label}</div>'
                f'<div class="big-number">{rec["occupancy"]:.0f}<sup>% full</sup></div>'
                f'<div class="big-caption">About {rec["availability"]:.0f}% open at {hour_label(req["hour"])}</div>'
                f'<span class="pill {rec["band"]}"><i></i>{BAND_PILL[rec["band"]]}</span>'
                f'<div class="slide-note">Built from {ctx.get("matching_rows", 0):,} past sensor readings ({level}) in the 2011 to 2013 SFpark pilot. '
                "It is an estimate from historical patterns, not live availability.</div>",
                unsafe_allow_html=True,
            )
            with right:
                with st.container(key="mapcard"):
                    st.markdown(
                        '<div class="map-head"><b>Blocks within '
                        f'{req["blocks"]} {"block" if req["blocks"] == 1 else "blocks"} of {place_label}</b>'
                        '<div class="legend"><span><i style="background:#3f9a63"></i>Easy</span><span><i style="background:#f0b429"></i>Busy</span>'
                        '<span><i style="background:#d9432f"></i>Packed</span><span><i style="background:#b4b5b8"></i>No data</span></div></div>',
                        unsafe_allow_html=True,
                    )
                    st.plotly_chart(build_map(forecast, place, chosen, req["blocks"]), width="stretch", config={"displayModeBar": False, "scrollZoom": False})

        counts = blocks["band"].value_counts().to_dict()
        curve = curve_cached(project, modeling, results, int(chosen), day_index)
        with st.container(key="charts"):
            c1, c2, c3 = st.columns([5, 5, 4])
            with c1:
                with st.container(key="c1"):
                    st.markdown('<div class="chart-card"><div class="chart-kicker">Compare</div><div class="chart-title">How nearby blocks stack up</div>'
                                f'<div class="chart-sub">Predicted % full around {hour_label(req["hour"])}. Your pick is solid.</div></div>', unsafe_allow_html=True)
                    st.plotly_chart(build_bars(blocks, chosen), width="stretch", config={"displayModeBar": False})
            with c2:
                with st.container(key="c2"):
                    st.markdown('<div class="chart-card"><div class="chart-kicker">Timing</div><div class="chart-title">Your block, hour by hour</div>'
                                f'<div class="chart-sub">{html.escape(rec["name"])} on {req["day"]}s.</div></div>', unsafe_allow_html=True)
                    if any(v == v for v in curve):
                        st.plotly_chart(build_curve(curve, req["hour"]), width="stretch", config={"displayModeBar": False})
            with c3:
                total = max(len(blocks), 1)
                bar = "".join(f'<i style="flex:{counts.get(b, 0)};background:{c}"></i>' for b, c in (("easy", "#bfe3cc"), ("busy", "#f7d994"), ("packed", "#080808")) if counts.get(b, 0))
                st.markdown(
                    '<div class="mix-card"><div><div class="chart-kicker">At a glance</div><div class="chart-title">The area right now</div></div>'
                    f'<div class="mix-stats"><div class="mix-stat"><b>{counts.get("easy", 0)}</b><span>Easy</span></div>'
                    f'<div class="mix-stat"><b>{counts.get("busy", 0)}</b><span>Busy</span></div>'
                    f'<div class="mix-stat"><b>{counts.get("packed", 0)}</b><span>Packed</span></div></div>'
                    f'<div class="mix-bar">{bar}</div>'
                    f'<div class="mix-foot">{total} blocks with sensor history within {req["blocks"]} {"block" if req["blocks"] == 1 else "blocks"} of {place_label}. '
                    "Easy means 40% or more of the block should be open.</div></div>",
                    unsafe_allow_html=True,
                )
        if st.session_state.get("scrolled_sig") != sig:
            st.session_state.scrolled_sig = sig
            st.html("<script>const t=window.parent.document.getElementById('results')||window.parent.document.querySelector('.st-key-slide');if(t){t.scrollIntoView({behavior:'smooth',block:'start'});}</script>", unsafe_allow_javascript=True)

st.markdown(
    '<div class="foot"><div><b>SF Park Predict</b><br>'
    f'<a href="{ABOUT_URL}" target="_blank" rel="noopener">About this project ↗</a></div>'
    '<div class="fine">Data: SFpark pilot sensors (2011 to 2013) and SFMTA/DataSF block geometry. Map: © OpenStreetMap contributors © CARTO. '
    "Forecasts describe typical patterns from that history. They do not show live parking.</div></div>",
    unsafe_allow_html=True,
)
