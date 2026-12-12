"""SF Park Predict: a map-first parking forecast for San Francisco.

Pick a place and a time, then see which nearby blocks are predicted to have
parking open. Predictions come from the historical SFpark sensor model in
final_project.py.

Run with:
    streamlit run dashboard.py
"""

from __future__ import annotations

import base64
import contextlib
import html
import importlib.util
import io
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_FILE = PROJECT_DIR / "final_project.py"
THEME_FILE = PROJECT_DIR / "ui" / "theme.css"
IMG_DIR = PROJECT_DIR / "ui" / "img"
DASHBOARD_ROW_LIMIT = 100_000
ABOUT_URL = "https://isaacoliva.io/projects/sfparkpredict/"
BLOCK_MILES = 0.08  # one city block, approximated

# Palette taken from the SF Park Predict slide deck: asphalt charcoal, crosswalk gold.
GOLD = "#fed681"
GOLD_DEEP = "#e0a12e"
ASPHALT = "#2b2b2b"
INK = "#151515"
BAND_HIGH, BAND_MID, BAND_LOW = "#2f8f5f", "#ee8a1c", "#c9372c"
BAND_NONE = "#b9afa5"
SF_CENTER = {"lat": 37.7885, "lon": -122.4170}

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
PRESETS = {
    "Financial District": (37.7946, -122.3999),
    "Fisherman's Wharf": (37.8080, -122.4177),
    "Civic Center": (37.7793, -122.4193),
    "Marina": (37.8015, -122.4368),
    "Mission": (37.7599, -122.4148),
    "Fillmore": (37.7840, -122.4333),
}


# ---------------------------------------------------------------- model + data
def _load_project_module():
    specification = importlib.util.spec_from_file_location(
        "sfpark_final_project", MODEL_FILE
    )
    if specification is None or specification.loader is None:
        raise RuntimeError(f"Could not import {MODEL_FILE}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


project = _load_project_module()


@st.cache_resource(show_spinner=False)
def load_assets(source_size: int, source_mtime: float):
    """Load the sensor history and fit the model once per server process."""
    del source_size, source_mtime  # cache keys
    with contextlib.redirect_stdout(io.StringIO()):
        project_data = project.prepare_project_data(row_limit=DASHBOARD_ROW_LIMIT)
        model_results = project.train_and_evaluate_model(
            project_data["modeling"], max_rows=None, include_catboost=False
        )
    return project_data, model_results


def _source_signature() -> tuple[int, float]:
    source = (
        project.PARKING_FILE
        if project.PARKING_FILE.exists()
        else project.PARKING_SAMPLE_FILE
    )
    if not source.exists():
        return 0, 0.0
    status = source.stat()
    return status.st_size, status.st_mtime


@st.cache_data(show_spinner=False)
def load_blockfaces(source_size: int, source_mtime: float) -> pd.DataFrame:
    """Official SFMTA blockface geometry with midpoints and a readable label."""
    del source_size, source_mtime
    frame = pd.read_csv(project.BLOCKFACE_FILE)
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    numeric = [
        "blockface_id",
        "block_id",
        "endpt1_longitude",
        "endpt1_latitude",
        "endpt2_longitude",
        "endpt2_latitude",
    ]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=numeric).copy()
    frame["block_id"] = frame["block_id"].astype("int64")
    frame["mid_lat"] = (frame["endpt1_latitude"] + frame["endpt2_latitude"]) / 2
    frame["mid_lon"] = (frame["endpt1_longitude"] + frame["endpt2_longitude"]) / 2
    return frame


def _now_local() -> datetime:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("America/Los_Angeles"))
    except Exception:  # tzdata missing on slim images
        return datetime.now(timezone(timedelta(hours=-8)))


@st.cache_data(ttl=7 * 24 * 60 * 60, show_spinner=False)
def geocode_destination(destination: str) -> dict[str, object]:
    """Resolve a San Francisco place through OpenStreetMap Nominatim."""
    query = destination.strip()
    if not query:
        raise ValueError("empty")
    if "san francisco" not in query.casefold():
        query = f"{query}, San Francisco, CA"
    parameters = urlencode(
        {
            "format": "jsonv2",
            "limit": 1,
            "countrycodes": "us",
            "viewbox": "-122.55,37.84,-122.35,37.69",
            "bounded": 1,
            "q": query,
        }
    )
    request = Request(
        f"https://nominatim.openstreetmap.org/search?{parameters}",
        headers={"User-Agent": "SFparkAcademicDashboard/1.0"},
    )
    with urlopen(request, timeout=15, context=project.SSL_CONTEXT) as response:
        matches = json.load(response)
    if not matches:
        raise LookupError("not found")
    return {
        "latitude": float(matches[0]["lat"]),
        "longitude": float(matches[0]["lon"]),
        "display_name": matches[0]["display_name"],
    }


def distances_in_miles(lat: pd.Series, lon: pd.Series, d_lat: float, d_lon: float):
    """Great-circle distance from a point to many points."""
    la = np.radians(lat.astype(float).to_numpy())
    lo = np.radians(lon.astype(float).to_numpy())
    dla, dlo = math.radians(d_lat), math.radians(d_lon)
    h = np.sin((la - dla) / 2) ** 2 + np.cos(dla) * np.cos(la) * np.sin((lo - dlo) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(h))


def radius_circle(lat: float, lon: float, radius_miles: float, points: int = 72):
    """Geographic circle used to show the search range."""
    ang = radius_miles / 3958.8
    la, lo = math.radians(lat), math.radians(lon)
    lats, lons = [], []
    for b in np.linspace(0, 2 * math.pi, points, endpoint=True):
        c_lat = math.asin(
            math.sin(la) * math.cos(ang) + math.cos(la) * math.sin(ang) * math.cos(b)
        )
        c_lon = lo + math.atan2(
            math.sin(b) * math.sin(ang) * math.cos(la),
            math.cos(ang) - math.sin(la) * math.sin(c_lat),
        )
        lats.append(math.degrees(c_lat))
        lons.append(math.degrees(c_lon))
    return lats, lons


# -------------------------------------------------------------------- helpers
def band_of(availability: float | None) -> str:
    if availability is None or pd.isna(availability):
        return "none"
    if availability >= 40:
        return "high"
    if availability >= 20:
        return "mid"
    return "low"


BAND_COLOR = {"high": BAND_HIGH, "mid": BAND_MID, "low": BAND_LOW, "none": BAND_NONE}
BAND_LABEL = {
    "high": "Higher availability",
    "mid": "Moderate",
    "low": "Limited",
    "none": "No forecast",
}


def hour_label(hour: int) -> str:
    return f"{hour % 12 or 12} {'AM' if hour < 12 else 'PM'}"


def pretty_street(name: str) -> str:
    text = str(name).strip().title()
    text = re.sub(r"(\d)(St|Nd|Rd|Th)\b", lambda m: m.group(1) + m.group(2).lower(), text)
    return text.replace("Mcallister", "McAllister")


def split_block(label: str) -> tuple[str, str]:
    """'GROVE ST 300' -> ('Grove St', '300 block')."""
    match = re.match(r"^(.*?)[\s]+(\d+)\s*$", str(label).strip())
    if match:
        number = int(match.group(2))
        return pretty_street(match.group(1)), (f"{number} block" if number else "")
    return pretty_street(label), ""


def short_place(display_name: str) -> str:
    return str(display_name).split(",")[0].strip() or "Selected place"


def is_mobile_client() -> bool:
    try:
        agent = str(st.context.headers.get("User-Agent", "")).lower()
    except Exception:
        return False
    return any(k in agent for k in ("iphone", "android", "mobile", "ipad"))


def zoom_for(radius_miles: float) -> float:
    base = 14.7 if is_mobile_client() else 15.0
    return base - math.log2(max(radius_miles, BLOCK_MILES) / 0.24)


@st.cache_data(show_spinner=False)
def img_uri(name: str) -> str:
    """Inline a bundled image (from the project's own slide deck) as a data URI."""
    raw = (IMG_DIR / name).read_bytes()
    kind = "jpeg" if name.endswith(".jpg") else "png"
    return f"data:image/{kind};base64," + base64.b64encode(raw).decode("ascii")


def e(value: object) -> str:
    return html.escape(str(value), quote=True)


# --------------------------------------------------------------------- page
st.set_page_config(
    page_title="SF Park Predict",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(
    "<style>"
    + THEME_FILE.read_text(encoding="utf-8").replace("{{ASPHALT}}", img_uri("asphalt.jpg"))
    + "</style>",
    unsafe_allow_html=True,
)

LOADER_HTML = """
<style>
.spp-loader{position:fixed;inset:0;z-index:100;background:#2b2b2b url({{ASPHALT}});display:grid;place-items:center;font-family:Lato,Inter,system-ui,sans-serif}
.spp-loader-card{display:flex;flex-direction:column;align-items:center;gap:8px;text-align:center;padding:24px}
.spp-loader .spp-mark{width:64px;height:64px;border-radius:18px;background:#fed681;color:#151515;display:grid;place-items:center;font-weight:900;font-size:38px}
.spp-loader-title{font-size:30px;font-weight:900;letter-spacing:-0.03em;margin-top:10px;color:#fed681}
.spp-loader-sub{color:#d8d4cc;font-size:14px}
.spp-loader-bar{width:200px;height:6px;border-radius:99px;background:rgba(255,255,255,.14);overflow:hidden;margin-top:12px}
.spp-loader-bar i{display:block;width:40%;height:100%;border-radius:99px;background:#fed681;animation:spp-slide 1.2s ease-in-out infinite}
@keyframes spp-slide{from{transform:translateX(-110%)}to{transform:translateX(260%)}}
</style>
<div class="spp-loader"><div class="spp-loader-card">
  <div class="spp-mark"><span>P</span></div>
  <div class="spp-loader-title">SF Park Predict</div>
  <div class="spp-loader-sub">Loading the sensor history and warming up the model</div>
  <div class="spp-loader-bar"><i></i></div>
</div></div>
""".replace("{{ASPHALT}}", img_uri("asphalt.jpg"))
loader = st.empty()
loader.markdown(LOADER_HTML, unsafe_allow_html=True)
try:
    data, results = load_assets(*_source_signature())
    blockface_status = project.BLOCKFACE_FILE.stat()
    blockfaces = load_blockfaces(blockface_status.st_size, blockface_status.st_mtime)
except Exception as error:  # pragma: no cover - surfaced to the user
    loader.empty()
    st.markdown(
        "<div class='spp-fatal'><b>SF Park Predict could not start.</b>"
        f"<p>{e(error)}</p></div>",
        unsafe_allow_html=True,
    )
    st.stop()
loader.empty()
modeling = data["modeling"]

# ---------------------------------------------------------------------- state
now = _now_local()
DEFAULT_PRESET = "Financial District"
_default_lat, _default_lon = PRESETS[DEFAULT_PRESET]
state = st.session_state
state.setdefault(
    "dest",
    {
        "query": DEFAULT_PRESET,
        "label": DEFAULT_PRESET,
        "latitude": _default_lat,
        "longitude": _default_lon,
        "display_name": f"{DEFAULT_PRESET}, San Francisco",
    },
)
state.setdefault("pending", None)  # a place waiting to be looked up
state.setdefault("lookup_error", None)
state.setdefault("selected", None)
state.setdefault("last_map_pick", None)
state.setdefault("day", WEEKDAYS[now.weekday()][:3])
state.setdefault("hour", now.hour)
state.setdefault("blocks", 3)
state.setdefault("sort", "Most open")
state.setdefault("q", DEFAULT_PRESET)


def on_search() -> None:
    query = (state.q or "").strip()
    if query:
        state.pending = {"query": query}
        state.lookup_error = None
        state.selected = None


def pick_preset(name: str) -> None:
    lat, lon = PRESETS[name]
    state.dest = {
        "query": name,
        "label": name,
        "latitude": lat,
        "longitude": lon,
        "display_name": f"{name}, San Francisco",
    }
    state.q = name
    state.lookup_error = None
    state.pending = None
    state.selected = None


def pick_block(block_id: int) -> None:
    state.selected = int(block_id)


def clear_place() -> None:
    state.dest = None
    state.q = ""
    state.selected = None
    state.lookup_error = None


# --------------------------------------------------------------------- panel
panel = st.container(key="panel")
with panel:
    st.markdown(
        f"""
        <div class="spp-sheet-handle" id="spp-handle" role="button" aria-label="Expand or collapse panel"><i></i></div>
        <div class="spp-header">
          <div class="spp-brand">
            <div class="spp-mark"><span>P</span></div>
            <div class="spp-brand-text"><b>SF Park Predict</b><small>Street parking forecasts</small></div>
          </div>
          <span class="spp-arrow" aria-hidden="true"></span>
          <a class="spp-about" href="{ABOUT_URL}" target="_blank" rel="noopener">About this project <span aria-hidden="true">&#8599;</span></a>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.text_input(
        "Where are you headed?",
        key="q",
        placeholder="Search an address or place",
        label_visibility="collapsed",
        on_change=on_search,
    )
    st.markdown("<div class='spp-eyebrow'>When</div>", unsafe_allow_html=True)
    day_choice = st.segmented_control(
        "Day of week",
        options=[d[:3] for d in WEEKDAYS],
        key="day",
        label_visibility="collapsed",
        selection_mode="single",
    )
    if day_choice is None:
        day_choice = state.get("_last_day", WEEKDAYS[now.weekday()][:3])
    state["_last_day"] = day_choice
    ctrl_cols = st.columns(2, gap="medium", vertical_alignment="top")
    with ctrl_cols[0]:
        hour = st.select_slider(
            "Time",
            options=list(range(24)),
            key="hour",
            format_func=hour_label,
        )
    with ctrl_cols[1]:
        blocks = st.select_slider(
            "Search radius",
            options=list(range(1, 7)),
            key="blocks",
            format_func=lambda n: f"{n} block" if n == 1 else f"{n} blocks",
        )
    results_slot = st.container(key="results")

# ------------------------------------------------------------ resolve a search
if state.pending:
    with results_slot:
        st.markdown(
            "<div class='spp-skeleton'><div class='spp-sk-line w60'></div>"
            "<div class='spp-sk-hero'></div><div class='spp-sk-card'></div>"
            "<div class='spp-sk-card'></div></div>",
            unsafe_allow_html=True,
        )
    query = state.pending["query"]
    try:
        found = geocode_destination(query)
        state.dest = {
            "query": query,
            "label": short_place(found["display_name"]),
            "latitude": found["latitude"],
            "longitude": found["longitude"],
            "display_name": found["display_name"],
        }
        state.lookup_error = None
    except LookupError:
        state.lookup_error = (
            "We couldn't find that place in San Francisco",
            "Check the spelling, or try a street address or a well-known landmark.",
        )
    except Exception:
        state.lookup_error = (
            "Place search is unavailable right now",
            "Try again in a moment, or pick one of the neighborhoods below.",
        )
    state.pending = None
    results_slot.empty()
    st.rerun()

# -------------------------------------------------------------- run prediction
dest = state.dest
radius_miles = blocks * BLOCK_MILES
weekday_name = next(d for d in WEEKDAYS if d.startswith(day_choice))
anchor = pd.Timestamp("2024-01-01") + pd.Timedelta(days=WEEKDAYS.index(weekday_name))
prediction_time = anchor.replace(hour=int(hour))
when_text = f"{weekday_name[:3]} {hour_label(int(hour))}"

modeled_ids = set(int(b) for b in modeling["BLOCK_ID"].dropna().unique())
predictions = pd.DataFrame()
faces = blockfaces.iloc[0:0]
context: dict = {}
if dest is not None:
    lat0, lon0 = float(dest["latitude"]), float(dest["longitude"])
    local = blockfaces.copy()
    local["distance_miles"] = distances_in_miles(local["mid_lat"], local["mid_lon"], lat0, lon0)
    faces = local.loc[local["distance_miles"].le(radius_miles)].copy()
    ids = faces["block_id"].drop_duplicates()
    predictions, context = project.predict_nearby_blocks(
        modeling=modeling,
        model_results=results,
        block_ids=ids,
        prediction_time=prediction_time,
    )
    if not predictions.empty:
        dist = faces.groupby("block_id", as_index=False)["distance_miles"].min()
        predictions = predictions.merge(dist, left_on="BLOCK_ID", right_on="block_id", how="left")
        predictions["band"] = predictions["predicted_availability_percent"].map(band_of)
        predictions["BLOCK_ID"] = predictions["BLOCK_ID"].astype("int64")

by_open = (
    predictions.sort_values(["predicted_availability_percent", "distance_miles"], ascending=[False, True])
    if not predictions.empty
    else predictions
)
if state.selected is not None and (
    predictions.empty or state.selected not in set(predictions["BLOCK_ID"])
):
    state.selected = None

# ----------------------------------------------------------------------- map
def line_trace(lats, lons, color, width, opacity=1.0, name=""):
    return go.Scattermap(
        lat=lats, lon=lons, mode="lines", name=name,
        line={"color": color, "width": width}, opacity=opacity, hoverinfo="skip",
        showlegend=False,
    )


def segments(frame: pd.DataFrame):
    lats: list = []
    lons: list = []
    for r in frame.itertuples(index=False):
        lats += [r.endpt1_latitude, r.endpt2_latitude, None]
        lons += [r.endpt1_longitude, r.endpt2_longitude, None]
    return lats, lons


figure = go.Figure()
if dest is None:
    covered = blockfaces.loc[blockfaces["block_id"].isin(modeled_ids)]
    la, lo = segments(covered)
    figure.add_trace(line_trace(la, lo, INK, 7, 0.85))
    figure.add_trace(line_trace(la, lo, GOLD, 3.5, 1.0))
    center, zoom, view_key = SF_CENTER, 12.3, "landing"
else:
    lat0, lon0 = float(dest["latitude"]), float(dest["longitude"])
    center, zoom = {"lat": lat0, "lon": lon0}, zoom_for(radius_miles)
    view_key = f"{lat0:.5f},{lon0:.5f},{blocks}"
    c_lat, c_lon = radius_circle(lat0, lon0, radius_miles)
    figure.add_trace(
        go.Scattermap(
            lat=c_lat, lon=c_lon, mode="lines", fill="toself",
            fillcolor="rgba(254,214,129,0.22)", line={"color": INK, "width": 1.5},
            opacity=0.75, hoverinfo="skip", showlegend=False,
        )
    )
    if not faces.empty:
        mapped = faces.merge(
            predictions[["BLOCK_ID", "band"]] if not predictions.empty else pd.DataFrame(columns=["BLOCK_ID", "band"]),
            left_on="block_id", right_on="BLOCK_ID", how="left",
        )
        mapped["band"] = mapped["band"].fillna("none")
        la, lo = segments(mapped)
        figure.add_trace(line_trace(la, lo, "#ffffff", 9, 0.95))
        gray = mapped.loc[mapped["band"].eq("none")]
        if not gray.empty:
            figure.add_trace(line_trace(*segments(gray), BAND_NONE, 3, 0.9))
        for band in ("low", "mid", "high"):
            part = mapped.loc[mapped["band"].eq(band)]
            if not part.empty:
                figure.add_trace(line_trace(*segments(part), BAND_COLOR[band], 5.5, 1.0))
        if state.selected is not None:
            chosen = mapped.loc[mapped["block_id"].eq(state.selected)]
            if not chosen.empty:
                figure.add_trace(line_trace(*segments(chosen), "#201915", 11, 1.0))
                figure.add_trace(
                    line_trace(*segments(chosen), BAND_COLOR[chosen["band"].iloc[0]], 6.5, 1.0)
                )
    if not predictions.empty:
        mids = faces.groupby("block_id", as_index=False)[["mid_lat", "mid_lon"]].mean()
        dots = predictions.merge(mids, left_on="BLOCK_ID", right_on="block_id", how="left", suffixes=("", "_m"))
        titles, subs = zip(*[split_block(s) for s in dots["STREET_BLOCK"].fillna(dots["STREET_NAME"])])
        figure.add_trace(
            go.Scattermap(
                lat=dots["mid_lat"], lon=dots["mid_lon"], mode="markers",
                marker={"size": 17, "color": "#ffffff"}, hoverinfo="skip", showlegend=False,
            )
        )
        figure.add_trace(
            go.Scattermap(
                lat=dots["mid_lat"], lon=dots["mid_lon"], mode="markers",
                marker={"size": 11, "color": [BAND_COLOR[b] for b in dots["band"]]},
                customdata=np.stack(
                    [
                        dots["BLOCK_ID"].to_numpy(),
                        [f"{t} {s}".strip() for t, s in zip(titles, subs)],
                        dots["predicted_availability_percent"].round(0).astype(int).to_numpy(),
                        [BAND_LABEL[b] for b in dots["band"]],
                        dots["distance_miles"].round(2).to_numpy(),
                    ],
                    axis=-1,
                ),
                hovertemplate="<b>%{customdata[1]}</b><br>%{customdata[2]}% predicted open"
                "<br>%{customdata[3]} &middot; %{customdata[4]} mi away<extra></extra>",
                selected={"marker": {"opacity": 1}}, unselected={"marker": {"opacity": 1}},
                showlegend=False, name="blocks",
            )
        )
        if state.selected is not None:
            pick = dots.loc[dots["BLOCK_ID"].eq(state.selected)]
            if not pick.empty:
                figure.add_trace(
                    go.Scattermap(
                        lat=pick["mid_lat"], lon=pick["mid_lon"], mode="markers",
                        marker={"size": 26, "color": "#201915"}, hoverinfo="skip", showlegend=False,
                    )
                )
                figure.add_trace(
                    go.Scattermap(
                        lat=pick["mid_lat"], lon=pick["mid_lon"], mode="markers",
                        marker={"size": 16, "color": BAND_COLOR[pick["band"].iloc[0]]},
                        hoverinfo="skip", showlegend=False,
                    )
                )
    figure.add_trace(
        go.Scattermap(
            lat=[lat0], lon=[lon0], mode="markers",
            marker={"size": 42, "color": GOLD}, opacity=0.55, hoverinfo="skip", showlegend=False,
        )
    )
    figure.add_trace(
        go.Scattermap(
            lat=[lat0], lon=[lon0], mode="markers",
            marker={"size": 20, "color": "#ffffff"}, hoverinfo="skip", showlegend=False,
        )
    )
    figure.add_trace(
        go.Scattermap(
            lat=[lat0], lon=[lon0], mode="markers",
            marker={"size": 13, "color": INK},
            text=[dest["label"]], hovertemplate="<b>%{text}</b><br>Your destination<extra></extra>",
            showlegend=False,
        )
    )

figure.update_layout(
    map={"style": "carto-positron", "center": center, "zoom": zoom},
    margin={"l": 0, "r": 0, "t": 0, "b": 0},
    paper_bgcolor="rgba(0,0,0,0)",
    showlegend=False,
    uirevision=view_key,
    hoverlabel={
        "bgcolor": "#ffffff", "bordercolor": "#d9d5cc",
        "font": {"family": "Lato, system-ui, sans-serif", "size": 13, "color": "#151515"},
    },
    dragmode="pan",
    clickmode="event+select",
)

with st.container(key="mapwrap"):
    event = st.plotly_chart(
        figure,
        key="map",
        width="stretch",
        height="stretch",
        config={"displayModeBar": False, "scrollZoom": True, "responsive": True},
        on_select="rerun",
        selection_mode="points",
    )

picked = None
try:
    pts = event.selection.points if event is not None else []
    for point in pts:
        cd = point.get("customdata")
        if cd:
            picked = int(float(cd[0]))
            break
except Exception:
    picked = None
if picked is not None and picked != state.last_map_pick:
    state.last_map_pick = picked
    if state.selected != picked:
        state.selected = picked
        st.rerun()
elif picked is None:
    state.last_map_pick = None

# ------------------------------------------------------------ results (panel)
def gauge_html(pct: float, band: str, big: bool = False) -> str:
    value = max(0.0, min(100.0, float(pct)))
    cls = "spp-gauge big" if big else "spp-gauge"
    return (
        f"<div class='{cls}' role='img' aria-label='{value:.0f} percent predicted open'>"
        f"<i style='width:{value:.1f}%;background:{BAND_COLOR[band]}'></i>"
        "<b style='left:20%'></b><b style='left:40%'></b></div>"
    )


def chips_block(title: str) -> None:
    st.markdown(f"<div class='spp-eyebrow'>{e(title)}</div>", unsafe_allow_html=True)
    with st.container(key="chips", horizontal=True, gap="small"):
        for name in PRESETS:
            st.button(name, key=f"chip_{name}", on_click=pick_preset, args=(name,))


with results_slot:
    if state.lookup_error is not None:
        head, body = state.lookup_error
        st.markdown(
            f"""<div class="spp-empty spp-empty-warn"><div class="spp-empty-icon">!</div>
            <h3>{e(head)}</h3><p>{e(body)}</p></div>""",
            unsafe_allow_html=True,
        )
        chips_block("Or start with a neighborhood")
    elif dest is None:
        st.markdown(
            f"""<div class="spp-empty spp-empty-photo"><div class="spp-photo" style="background-image:url({img_uri('intersection.jpg')})"></div>
            <h3>Where are you parking?</h3>
            <p>Search a place and pick a day and time. Every nearby block lights up on the map, colored by how open it is predicted to be.</p></div>""",
            unsafe_allow_html=True,
        )
        chips_block("Try a neighborhood")
    elif predictions.empty:
        n_metered = faces["blockface_id"].nunique() if not faces.empty else 0
        body = (
            f"{n_metered:,} metered blockfaces are in range, but none have sensor history to forecast from."
            if n_metered
            else "No metered blocks from the SFpark pilot fall inside this range."
        )
        st.markdown(
            f"""<div class="spp-empty"><div class="spp-empty-icon">
            <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg></div>
            <h3>No forecast near {e(dest['label'])}</h3>
            <p>{e(body)} Try a wider radius or a covered neighborhood.</p></div>""",
            unsafe_allow_html=True,
        )
        st.button("Clear place", key="clear_place", on_click=clear_place, type="tertiary")
        chips_block("Neighborhoods with forecasts")
    else:
        top = by_open.iloc[0]
        chosen_row = (
            predictions.loc[predictions["BLOCK_ID"].eq(state.selected)].iloc[0]
            if state.selected is not None
            else top
        )
        c_title, c_sub = split_block(chosen_row["STREET_BLOCK"] if pd.notna(chosen_row["STREET_BLOCK"]) else chosen_row["STREET_NAME"])
        c_pct = float(chosen_row["predicted_availability_percent"])
        c_band = chosen_row["band"]
        tab = "Selected block" if state.selected is not None else "Best nearby"
        st.markdown(
            f"""
            <div class="spp-hero">
              <div class="spp-hero-tab">{tab}</div>
              <div class="spp-hero-top">
                <div class="spp-hero-name"><span>{e(c_title)}</span><small>{(e(c_sub) + ' &middot; ') if c_sub else ''}{e(chosen_row['PM_DISTRICT_NAME'])}</small></div>
                <div class="spp-hero-num"><span class="n">{c_pct:.0f}<sup>%</sup></span><small>predicted open</small></div>
              </div>
              {gauge_html(c_pct, c_band, big=True)}
              <div class="spp-hero-foot">
                <span class="spp-pill-dark"><i style="background:{BAND_COLOR[c_band]}"></i>{BAND_LABEL[c_band]}</span>
                <span class="spp-pill-light">{chosen_row['distance_miles']:.2f} mi from {e(dest['label'])}</span>
                <span class="spp-pill-light">{e(when_text)}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        head_cols = st.columns([5, 4], vertical_alignment="center", gap="small")
        with head_cols[0]:
            st.markdown(
                f"<div class='spp-list-title'><b>{len(predictions)} blocks</b> nearby</div>",
                unsafe_allow_html=True,
            )
        with head_cols[1]:
            st.segmented_control(
                "Sort", ["Most open", "Closest"], key="sort", label_visibility="collapsed",
                selection_mode="single",
            )
        sort_mode = state.sort or "Most open"
        ordered = (
            by_open
            if sort_mode == "Most open"
            else predictions.sort_values(["distance_miles", "predicted_availability_percent"], ascending=[True, False])
        )
        for rank, (_, row) in enumerate(ordered.head(8).iterrows(), start=1):
            t, s = split_block(row["STREET_BLOCK"] if pd.notna(row["STREET_BLOCK"]) else row["STREET_NAME"])
            pct = float(row["predicted_availability_percent"])
            is_sel = state.selected == int(row["BLOCK_ID"])
            with st.container(key=f"card_{rank}"):
                st.markdown(
                    f"""
                    <div class="spp-card{' is-selected' if is_sel else ''}">
                      <div class="spp-card-rank">{rank}</div>
                      <div class="spp-card-main">
                        <div class="spp-card-title">{e(t)} <span>{e(s)}</span></div>
                        <div class="spp-card-meta">{e(row['PM_DISTRICT_NAME'])} &middot; {row['distance_miles']:.2f} mi away</div>
                        {gauge_html(pct, row['band'])}
                      </div>
                      <div class="spp-card-score" style="color:{BAND_COLOR[row['band']]}"><span class="n">{pct:.0f}<sup>%</sup></span><small>{BAND_LABEL[row['band']].replace('Higher availability', 'Higher')}</small></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.button("Show on map", key=f"pick_{rank}", on_click=pick_block, args=(int(row["BLOCK_ID"]),))
        extra = len(predictions) - 8
        if extra > 0:
            st.markdown(
                f"<div class='spp-more'>+{extra} more on the map. Tap a dot to see it.</div>",
                unsafe_allow_html=True,
            )
        st.markdown(
            f"<div class='spp-foot-note'>Forecast one hour after {e(when_text)}, based on "
            f"{int(context.get('matching_rows', 0)):,} past sensor readings from {e(context.get('reference_level', 'similar times'))}.</div>",
            unsafe_allow_html=True,
        )
    with st.expander("Parking patterns in the data"):
        st.markdown(
            "<figure class='spp-fig'>"
            f"<img src='{img_uri('time-of-day.png')}' alt='Bar chart of average parking availability by time of day'>"
            "<figcaption>Average parking availability by time of day across the SFpark pilot sensor data.</figcaption></figure>"
            "<figure class='spp-fig'>"
            f"<img src='{img_uri('supply-by-district.png')}' alt='Bar chart of parking supply by district'>"
            "<figcaption>Monitored parking supply by district.</figcaption></figure>",
            unsafe_allow_html=True,
        )
    st.markdown(
        "<div class='spp-disclaimer'>Built on historical SFpark sensor data from 2011 to 2013, "
        "not live availability. Block geometry: SFMTA/DataSF.</div>",
        unsafe_allow_html=True,
    )

# -------------------------------------------------------------------- legend
with st.container(key="legend"):
    if dest is None:
        st.markdown(
            "<div class='spp-legend'><span class='spp-legend-title'>Map key</span>"
            f"<span class='spp-legend-item'><i style='background:{GOLD};box-shadow:0 0 0 1.5px {INK}'></i>Blocks with sensor history</span></div>"
            "<div class='spp-attrib'>&copy; OpenStreetMap contributors &copy; CARTO</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='spp-legend'><span class='spp-legend-title'>Predicted open</span>"
            f"<span class='spp-legend-item'><i style='background:{BAND_LOW}'></i>Under 20%</span>"
            f"<span class='spp-legend-item'><i style='background:{BAND_MID}'></i>20 to 39%</span>"
            f"<span class='spp-legend-item'><i style='background:{BAND_HIGH}'></i>40%+</span>"
            f"<span class='spp-legend-item'><i style='background:{BAND_NONE}'></i>No forecast</span></div>"
            "<div class='spp-attrib'>&copy; OpenStreetMap contributors &copy; CARTO</div>",
            unsafe_allow_html=True,
        )

st.html(
    """<script>
    (function () {
      const doc = window.parent && window.parent.document ? window.parent.document : document;
      if (doc.__sppSheet) return;
      doc.__sppSheet = true;
      doc.addEventListener('click', function (ev) {
        const handle = ev.target.closest && ev.target.closest('#spp-handle');
        if (!handle) return;
        doc.body.classList.toggle('spp-collapsed');
        const panel = doc.querySelector('.st-key-panel');
        if (panel) panel.scrollTop = 0;
        setTimeout(function () { window.parent.dispatchEvent(new Event('resize')); }, 60);
        setTimeout(function () { window.parent.dispatchEvent(new Event('resize')); }, 350);
      });
    })();
    </script>""",
    unsafe_allow_javascript=True,
)
# Bring the panel back to the top whenever the chosen place changes.
st.html(
    "<script>(function(){const d=window.parent&&window.parent.document?window.parent.document:document;"
    "const p=d.querySelector('.st-key-panel');if(p)p.scrollTop=0;})();</script>"
    f"<!-- place:{view_key} -->",
    unsafe_allow_javascript=True,
)
