"""SF Park Predict: a simple parking finder for San Francisco.

Pick a destination and an arrival time, then see how full nearby metered blocks
are likely to be. Predictions come from a model trained on the historical
SFpark sensor data (2011 to 2013).

Run with:
    streamlit run dashboard.py
"""

from __future__ import annotations

import base64
import contextlib
import html
import io
import json
import math
import re
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import final_project as project

APP_DIR = Path(__file__).resolve().parent
ABOUT_URL = "https://isaacoliva.io/projects/sfparkpredict/"
DASHBOARD_ROW_LIMIT = 100_000

# Availability bands (share of metered time expected to be open).
BANDS = [
    ("high", "40%+ open", "#2f8f4e"),
    ("mid", "20-39% open", "#e0952c"),
    ("low", "Under 20% open", "#b83a2c"),
    ("none", "No prediction", "#c9c4bc"),
]
BAND_COLOR = {key: color for key, _, color in BANDS}

# One tap destinations inside the area the SFpark pilot covered.
QUICK_PLACES = {
    "Financial District": (37.7946, -122.3999),
    "Civic Center": (37.7793, -122.4193),
    "Mission": (37.7600, -122.4202),
    "Fisherman's Wharf": (37.8066, -122.4165),
    "Marina": (37.7996, -122.4383),
    "Fillmore": (37.7870, -122.4326),
}
DEFAULT_PLACE = "Financial District"

st.set_page_config(
    page_title="SF Park Predict",
    page_icon=str(APP_DIR / "assets" / "favicon.png"),
    layout="centered",
    initial_sidebar_state="collapsed",
)


def inject_css() -> None:
    css = (APP_DIR / "assets" / "style.css").read_text(encoding="utf-8")
    st.markdown(
        "<style>@import url('https://fonts.googleapis.com/css2?family="
        "Lato:wght@400;700;900&display=swap');"
        + css
        + "</style>",
        unsafe_allow_html=True,
    )


def markup(fragment: str) -> None:
    """Render an HTML fragment (flattened so Markdown never treats it as code)."""
    flat = " ".join(line.strip() for line in fragment.strip().splitlines())
    st.markdown(flat, unsafe_allow_html=True)


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


DECK_DIR = APP_DIR / "assets" / "deck"
DECK_MIME = {".jpg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


@st.cache_data(show_spinner=False)
def deck_image(name: str) -> str:
    """A slide image from assets/deck as a data URI (empty if missing)."""
    path = DECK_DIR / name
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{DECK_MIME.get(path.suffix.lower(), 'image/png')};base64,{encoded}"


# ---------------------------------------------------------------- data ---


@st.cache_resource(show_spinner=False)
def load_dashboard_assets(source_size: int, source_mtime: float):
    """Load the historical data and fit the model once per server process."""
    del source_size, source_mtime  # cache keys
    with contextlib.redirect_stdout(io.StringIO()):
        data = project.prepare_project_data(row_limit=DASHBOARD_ROW_LIMIT)
        results = project.train_and_evaluate_model(
            data["modeling"], max_rows=None, include_catboost=False
        )
    return data, results


def source_signature() -> tuple[int, float]:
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
    """Official SFMTA metered blockfaces with segment midpoints."""
    del source_size, source_mtime
    blockfaces = pd.read_csv(project.BLOCKFACE_FILE)
    blockfaces.columns = [column.lower() for column in blockfaces.columns]
    numeric = [
        "blockface_id",
        "block_id",
        "endpt1_longitude",
        "endpt1_latitude",
        "endpt2_longitude",
        "endpt2_latitude",
    ]
    for column in numeric:
        blockfaces[column] = pd.to_numeric(blockfaces[column], errors="coerce")
    blockfaces = blockfaces.dropna(subset=numeric).copy()
    blockfaces["block_id"] = blockfaces["block_id"].astype("int32")
    blockfaces["mid_lat"] = (
        blockfaces["endpt1_latitude"] + blockfaces["endpt2_latitude"]
    ) / 2
    blockfaces["mid_lon"] = (
        blockfaces["endpt1_longitude"] + blockfaces["endpt2_longitude"]
    ) / 2
    return blockfaces


@st.cache_data(ttl=7 * 24 * 60 * 60, show_spinner=False)
def geocode_destination(destination: str) -> dict[str, object]:
    """Resolve a San Francisco address or place with OpenStreetMap Nominatim."""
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
        headers={"User-Agent": "SFParkPredict/1.0"},
    )
    with urlopen(request, timeout=15, context=project.SSL_CONTEXT) as response:
        matches = json.load(response)
    if not matches:
        raise ValueError("not found")
    return {
        "latitude": float(matches[0]["lat"]),
        "longitude": float(matches[0]["lon"]),
        "display_name": matches[0]["display_name"],
    }


def resolve_destination(text: str) -> dict[str, object]:
    for name, (latitude, longitude) in QUICK_PLACES.items():
        if text.strip().casefold() == name.casefold():
            return {
                "latitude": latitude,
                "longitude": longitude,
                "display_name": f"{name}, San Francisco",
            }
    return geocode_destination(text)


def distances_in_miles(lat, lon, dest_lat: float, dest_lon: float) -> np.ndarray:
    lat_r = np.radians(lat.astype(float).to_numpy())
    lon_r = np.radians(lon.astype(float).to_numpy())
    d_lat = lat_r - math.radians(dest_lat)
    d_lon = lon_r - math.radians(dest_lon)
    a = (
        np.sin(d_lat / 2) ** 2
        + math.cos(math.radians(dest_lat)) * np.cos(lat_r) * np.sin(d_lon / 2) ** 2
    )
    return 2 * 3958.8 * np.arcsin(np.sqrt(a))


def radius_circle(lat: float, lon: float, miles: float, points: int = 72):
    angular = miles / 3958.8
    lat_r, lon_r = math.radians(lat), math.radians(lon)
    lats, lons = [], []
    for bearing in np.linspace(0, 2 * math.pi, points, endpoint=True):
        new_lat = math.asin(
            math.sin(lat_r) * math.cos(angular)
            + math.cos(lat_r) * math.sin(angular) * math.cos(bearing)
        )
        new_lon = lon_r + math.atan2(
            math.sin(bearing) * math.sin(angular) * math.cos(lat_r),
            math.cos(angular) - math.sin(lat_r) * math.sin(new_lat),
        )
        lats.append(math.degrees(new_lat))
        lons.append(math.degrees(new_lon))
    return lats, lons


def nice_case(text: str) -> str:
    """Title case that keeps ordinals tidy ('23RD ST' -> '23rd St')."""
    return re.sub(r"(\d)(St|Nd|Rd|Th)\b", lambda m: m.group(1) + m.group(2).lower(), text.title())


def block_name(street_block: object) -> str:
    """'BUSH ST 200' -> 'Bush St 200-299' (SFpark blocks are numbered per 100)."""
    text = str(street_block).strip()
    head, _, tail = text.rpartition(" ")
    if tail.isdigit() and head:
        start = int(tail)
        return f"{nice_case(head)} {start}-{start + 99}"
    return nice_case(text)


def band_for(availability: float | None) -> str:
    if availability is None or pd.isna(availability):
        return "none"
    if availability >= 40:
        return "high"
    if availability >= 20:
        return "mid"
    return "low"


def hour_label(hour: int) -> str:
    return datetime.combine(date.today(), time(hour=hour)).strftime("%I:00 %p").lstrip("0")


def sf_now() -> datetime:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("America/Los_Angeles"))
    except Exception:  # tz database missing: fall back to UTC-8
        return datetime.now(timezone(timedelta(hours=-8)))


# ------------------------------------------------------------------ UI ---


def render_nav() -> None:
    markup(
        f"""
        <div class="nav-pill">
          <div class="nav-brand"><span class="nav-mark">P</span>SF Park Predict</div>
          <span class="nav-note"><i></i>Historical SFpark data</span>
          <a class="nav-link" href="{ABOUT_URL}" target="_blank" rel="noopener">About this project</a>
        </div>
        """
    )


def render_hero() -> None:
    photo = deck_image("aerial-hero.jpg")
    photo_html = (
        f'<div class="hero-photo" role="img" aria-label="Aerial view of a San Francisco crosswalk" '
        f'style="background-image:url({photo})"></div>'
        if photo
        else ""
    )
    markup(
        """
        <div class="hero-wrap">
          <div class="hero">
            <span class="road-arrow a"></span><span class="road-arrow b"></span>
            <div class="eyebrow">San Francisco parking finder</div>
            <h1>Find a spot before you drive.</h1>
            <p>Pick a destination and an arrival time. See how full nearby metered
            blocks are likely to be, and which ones are your best bet.</p>
            <div class="hero-chips">
              <span class="chip"><i></i>Based on 2011-2013 SFpark sensor data</span>
              <span class="chip ghost">Not live availability</span>
            </div>
          </div>
        """
        + photo_html
        + "</div>"
    )


def section(number: str, label: str, title: str, muted: str, sub: str = "") -> None:
    sub_html = f'<p class="sub">{esc(sub)}</p>' if sub else ""
    markup(
        f"""
        <div class="section">
          <div class="eyebrow"><span class="badge">{esc(number)}</span>{esc(label)}</div>
          <h2>{esc(title)} <span>{esc(muted)}</span></h2>
          {sub_html}
        </div>
        """
    )


def state_card(icon: str, title: str, body: str) -> None:
    markup(
        f"""
        <div class="state"><div class="ico">{icon}</div>
        <h3>{esc(title)}</h3><p>{esc(body)}</p></div>
        """
    )


def render_about_data() -> None:
    """Real charts from the project slides, tucked into one expander."""
    figures = [
        ("chart-availability-by-hour.png", "c1", "Average parking availability by time of day, from the project slides."),
        ("chart-parking-supply.png", "c2", "Parking supply by district, from the project slides."),
        ("dashboard-demo.webp", "c3 wide", "The first version of this dashboard, as shown in the final presentation."),
    ]
    tiles = "".join(
        f'<figure class="deck-fig {cls}"><img src="{deck_image(name)}" alt="{esc(caption)}" loading="lazy">'
        f"<figcaption>{esc(caption)}</figcaption></figure>"
        for name, cls, caption in figures
        if deck_image(name)
    )
    with st.expander("About the data, from the project slides"):
        markup(
            f"""
            <p class="deck-note">The model learns from SFpark parking sensor data collected on San Francisco
            metered blocks from 2011 to 2013, joined with special events and weather. The full write up,
            with the modeling and evaluation, lives on the
            <a href="{ABOUT_URL}" target="_blank" rel="noopener">project page</a>.</p>
            <div class="deck-grid">{tiles}</div>
            """
        )


def render_cta() -> None:
    photo = deck_image("aerial-side.jpg")
    style = f' style="background-image:url({photo})"' if photo else ' style="background:#080808"'
    markup(
        f"""
        <div class="cta"{style}>
          <div class="cta-body">
            <div class="eyebrow">Group project</div>
            <h3>Want the full story?</h3>
            <p>How the data was cleaned, which models were compared, and how they were evaluated.</p>
            <a href="{ABOUT_URL}" target="_blank" rel="noopener">Read about SF Park Predict &#8599;</a>
          </div>
        </div>
        """
    )


def render_footer() -> None:
    markup(
        f"""
        <div class="foot">
          Predictions are estimates from historical SFpark sensor data (2011-2013).
          They describe what usually happens on a similar weekday and hour, not
          whether a space is open today.
          <div class="row">
            <span>Map data: SFMTA / DataSF. Basemap: &copy; OpenStreetMap contributors, &copy; CARTO.
            Place search: OpenStreetMap Nominatim.</span>
            <a class="about" href="{ABOUT_URL}" target="_blank" rel="noopener">About this project &#8599;</a>
          </div>
        </div>
        """
    )


def on_quick_pick() -> None:
    choice = st.session_state.get("quick_pick")
    if choice:
        st.session_state["destination_text"] = choice


def on_text_change() -> None:
    st.session_state["quick_pick"] = None


def build_map(
    destination: dict[str, object],
    radius_miles: float,
    mapped_faces: pd.DataFrame,
    height: int,
) -> go.Figure:
    figure = go.Figure()
    dest_lat, dest_lon = float(destination["latitude"]), float(destination["longitude"])

    for key, label, color in reversed(BANDS):  # draw gray first, green last
        part = mapped_faces[mapped_faces["band"] == key]
        if part.empty:
            continue
        lats = np.column_stack(
            [part["endpt1_latitude"], part["endpt2_latitude"], np.full(len(part), np.nan)]
        ).ravel()
        lons = np.column_stack(
            [part["endpt1_longitude"], part["endpt2_longitude"], np.full(len(part), np.nan)]
        ).ravel()
        figure.add_trace(
            go.Scattermap(
                lat=lats,
                lon=lons,
                mode="lines",
                line={"color": color, "width": 4 if key == "none" else 7},
                name=label,
                hoverinfo="skip",
                showlegend=False,
            )
        )
        if key != "none":
            figure.add_trace(
                go.Scattermap(
                    lat=part["mid_lat"],
                    lon=part["mid_lon"],
                    mode="markers",
                    marker={"size": 16, "color": color, "opacity": 0.01},
                    customdata=np.column_stack(
                        [
                            part["map_block_name"],
                            part["availability_text"],
                            part["distance_miles"].round(2),
                        ]
                    ),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>%{customdata[1]} predicted open"
                        "<br>%{customdata[2]} mi away<extra></extra>"
                    ),
                    showlegend=False,
                )
            )

    circle_lat, circle_lon = radius_circle(dest_lat, dest_lon, radius_miles)
    figure.add_trace(
        go.Scattermap(
            lat=circle_lat,
            lon=circle_lon,
            mode="lines",
            line={"color": "#2862ea", "width": 2.5},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scattermap(
            lat=[dest_lat],
            lon=[dest_lon],
            mode="markers",
            marker={"size": 26, "color": "#fed681"},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scattermap(
            lat=[dest_lat],
            lon=[dest_lon],
            mode="markers",
            marker={"size": 14, "color": "#080808"},
            text=["Your destination"],
            hovertemplate="%{text}<extra></extra>",
            showlegend=False,
        )
    )
    # Frame the search circle with breathing room inside the 460px map (3 blocks is about zoom 15).
    zoom = 13.95 - math.log2(max(radius_miles, 0.05) / 0.48)
    figure.update_layout(
        height=height,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        hoverlabel={"bgcolor": "#080808", "font": {"color": "#ffffff", "size": 13, "family": "Lato, sans-serif"}, "bordercolor": "#fed681"},
        map={
            "style": "carto-positron",
            "center": {"lat": dest_lat, "lon": dest_lon},
            "zoom": zoom,
        },
    )
    return figure


def rank_cards(best: pd.DataFrame) -> str:
    rows = []
    tag_text = {"high": "Good odds", "mid": "Moderate", "low": "Tight"}
    for position, row in enumerate(best.itertuples(index=False), start=1):
        availability = float(row.predicted_availability_percent)
        band = band_for(availability)
        name = block_name(row.STREET_BLOCK)
        rows.append(
            f'<div class="rank"><div class="n">{position}</div>'
            f'<div class="head"><span class="t">{esc(name)}</span>'
            f'<span class="tag {band}">{tag_text[band]}</span></div>'
            f'<div class="v"><strong>{availability:.0f}%</strong><small>open</small></div>'
            f'<div class="bar"><i style="width:{max(availability, 2):.0f}%;background:{BAND_COLOR[band]}"></i></div>'
            f'<div class="m" style="grid-column:2/3;margin-top:2px">'
            f'{esc(row.PM_DISTRICT_NAME)} &middot; {row.distance_miles:.2f} mi from destination</div></div>'
        )
    return '<div class="rank-list">' + "".join(rows) + "</div>"


# ---------------------------------------------------------------- page ---

inject_css()
render_nav()
render_hero()

loading = st.empty()
if not st.session_state.get("assets_ready"):
    with loading.container():
        markup(
            """
            <div class="state"><div class="spinner"></div>
            <h3>Warming up the model</h3>
            <p>Loading the historical sensor data. This only takes a moment the first time.</p>
            <div class="skeleton" style="width:60%"></div><div class="skeleton" style="width:40%"></div></div>
            """
        )
try:
    data, results = load_dashboard_assets(*source_signature())
except Exception:
    loading.empty()
    state_card(
        "&#9888;",
        "The model could not start",
        "The historical data failed to load. Please refresh the page in a moment.",
    )
    render_footer()
    st.stop()
st.session_state["assets_ready"] = True
loading.empty()
modeling = data["modeling"]

# ---- 01 search
section("01", "Where and when", "Where are you headed?", "Pick a time.")

now = sf_now()
if "destination_text" not in st.session_state:
    st.session_state["destination_text"] = DEFAULT_PLACE

with st.container(key="searchcard"):
    st.text_input(
        "Destination",
        key="destination_text",
        placeholder="An address or place in San Francisco",
        on_change=on_text_change,
    )
    columns = st.columns([1, 1, 1.2])
    arrival_date = columns[0].date_input("Arrival date", value=now.date(), format="MM/DD/YYYY")
    arrival_hour = columns[1].selectbox(
        "Arrival time",
        options=list(range(24)),
        index=now.hour,
        format_func=hour_label,
    )
    search_blocks = columns[2].slider(
        "Search radius",
        min_value=1,
        max_value=6,
        value=3,
        format="%d blocks",
        help="About 0.08 mile per block, measured in a straight line.",
    )
    st.pills(
        "Popular spots",
        options=list(QUICK_PLACES),
        key="quick_pick",
        on_change=on_quick_pick,
    )

query_text = st.session_state["destination_text"].strip()
radius_miles = search_blocks * 0.08
prediction_time = pd.Timestamp.combine(arrival_date, time(hour=arrival_hour))

if not query_text:
    state_card(
        "&#128269;",
        "Where to?",
        "Type an address or place in San Francisco, or tap one of the popular spots.",
    )
    render_footer()
    st.stop()

try:
    destination = resolve_destination(query_text)
except ValueError:
    state_card(
        "&#128205;",
        "We could not find that place",
        "Try a full street address or a well-known landmark in San Francisco.",
    )
    render_footer()
    st.stop()
except Exception:
    state_card(
        "&#128268;",
        "Place search is unavailable",
        "The address lookup could not be reached. Try one of the popular spots, or try again shortly.",
    )
    render_footer()
    st.stop()

blockface_status = project.BLOCKFACE_FILE.stat()
blockfaces = load_blockfaces(blockface_status.st_size, blockface_status.st_mtime).copy()
blockfaces["distance_miles"] = distances_in_miles(
    blockfaces["mid_lat"],
    blockfaces["mid_lon"],
    float(destination["latitude"]),
    float(destination["longitude"]),
)
nearby_faces = blockfaces[blockfaces["distance_miles"].le(radius_miles)].copy()
short_name = str(destination["display_name"]).split(",")[0].strip() or "your destination"

# ---- 02 map
when_text = f"{prediction_time:%a, %b} {prediction_time.day} at {hour_label(arrival_hour)}"
section(
    "02",
    "The map",
    f"Parking near {short_name}.",
    "Colored by predicted availability.",
    f"Arriving {when_text}, within about {search_blocks} blocks. Predictions look one hour past your arrival time.",
)

if nearby_faces.empty:
    state_card(
        "&#128663;",
        "No metered blocks here",
        "There are no official metered blocks within this search radius. Try a larger radius or a different place.",
    )
    render_footer()
    st.stop()

with st.spinner("Predicting nearby blocks..."):
    block_predictions, context = project.predict_nearby_blocks(
        modeling=modeling,
        model_results=results,
        block_ids=nearby_faces["block_id"].drop_duplicates(),
        prediction_time=prediction_time,
    )

block_distances = nearby_faces.groupby("block_id", as_index=False)["distance_miles"].min()
if block_predictions.empty:
    prediction_layer = pd.DataFrame(
        columns=["BLOCK_ID", "STREET_BLOCK", "predicted_availability_percent"]
    )
else:
    block_predictions = block_predictions.merge(
        block_distances, left_on="BLOCK_ID", right_on="block_id", how="left"
    )
    prediction_layer = block_predictions[
        ["BLOCK_ID", "STREET_BLOCK", "predicted_availability_percent"]
    ]

mapped_faces = nearby_faces.merge(
    prediction_layer, left_on="block_id", right_on="BLOCK_ID", how="left"
)
official_label = (
    mapped_faces["street_name"].astype("string").map(lambda v: nice_case(v) if pd.notna(v) else v)
    + " "
    + mapped_faces["fm_addr_no"].astype("Int64").astype("string")
    + "-"
    + mapped_faces["to_addr_no"].astype("Int64").astype("string")
)
mapped_faces["map_block_name"] = (
    mapped_faces["STREET_BLOCK"].map(lambda v: block_name(v) if pd.notna(v) else pd.NA).astype("string").fillna(official_label)
)
mapped_faces["band"] = mapped_faces["predicted_availability_percent"].map(band_for)
mapped_faces["availability_text"] = mapped_faces["predicted_availability_percent"].map(
    lambda value: f"{value:.0f}%" if pd.notna(value) else "No data"
)

nearby_count = int(nearby_faces["blockface_id"].nunique())
predicted_count = len(block_predictions)

if predicted_count == 0:
    state_card(
        "&#128246;",
        "No sensor history for this area",
        f"There are {nearby_count:,} metered blockfaces nearby, but none were covered by the historical "
        "sensors, so there is nothing to predict here. Try a popular spot or a larger radius.",
    )
else:
    best_blocks = (
        block_predictions.sort_values(
            ["predicted_availability_percent", "distance_miles"], ascending=[False, True]
        )
        .head(10)
        .copy()
    )
    top = best_blocks.iloc[0]
    high_count = int((block_predictions["predicted_availability_percent"] >= 40).sum())
    markup(
        f"""
        <div class="stats">
          <div class="stat"><span class="num">{top['predicted_availability_percent']:.0f}%</span>
            <span class="lab">Best predicted availability</span>
            <span class="det">{esc(block_name(top['STREET_BLOCK']))}</span></div>
          <div class="stat s2"><span class="num">{high_count}</span>
            <span class="lab">Blocks with 40%+ open</span>
            <span class="det">of {predicted_count} blocks with sensor history</span></div>
          <div class="stat s3"><span class="num">{nearby_count:,}</span>
            <span class="lab">Metered blockfaces nearby</span>
            <span class="det">within about {radius_miles:.2f} mi</span></div>
        </div>
        """
    )

legend = "".join(
    f'<span><b style="background:{color}"></b>{esc(label)}</span>' for _, label, color in BANDS
)
markup(f'<div class="map-card"><div class="legend">{legend}<span><u></u>Search radius</span><span><em></em>Destination</span></div></div>')
figure = build_map(destination, radius_miles, mapped_faces, height=460)
st.plotly_chart(
    figure,
    width="stretch",
    config={"displayModeBar": False, "scrollZoom": False, "doubleClick": "reset"},
)
st.caption("Gray blocks have no historical sensor data. The blue circle is the search radius, measured in a straight line.")

# ---- 03 ranked list
if predicted_count:
    section(
        "03",
        "Best blocks",
        "Your best bets.",
        "Ranked by predicted availability.",
        f"Based on {context['matching_rows']:,} historical observations ({context['reference_level']}).",
    )
    markup(rank_cards(best_blocks))

render_about_data()
render_cta()
render_footer()
