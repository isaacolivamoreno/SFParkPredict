"""Data, geometry and model helpers for the SF Park Predict app.

Kept free of any Streamlit layout code so dashboard.py only handles the look.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_FILE = PROJECT_DIR / "final_project.py"
DASHBOARD_ROW_LIMIT = 100_000

# Well-known starting points, so the quick picks work without a network lookup.
EXAMPLE_PLACES: dict[str, tuple[float, float]] = {
    "Financial District": (37.7946, -122.3999),
    "Ferry Building": (37.7955, -122.3937),
    "Civic Center": (37.7793, -122.4193),
    "Fisherman's Wharf": (37.8080, -122.4177),
    "Fillmore Street": (37.7840, -122.4332),
    "Marina": (37.8004, -122.4370),
}

# Parking districts that have sensor history in the SFpark pilot data.
COVERED_DISTRICTS = [
    "Downtown",
    "South Embarcadero",
    "Civic Center",
    "Fillmore",
    "Fisherman's Wharf",
    "Inner Richmond",
    "Marina",
    "Mission",
    "Union",
    "West Portal",
]

BAND_EASY, BAND_BUSY, BAND_PACKED, BAND_NONE = "easy", "busy", "packed", "none"
BAND_LABEL = {
    BAND_EASY: "Easy",
    BAND_BUSY: "Busy",
    BAND_PACKED: "Packed",
    BAND_NONE: "No data",
}


def load_project_module():
    """Import final_project.py (the training code) as a module."""
    spec = importlib.util.spec_from_file_location("sfpark_final_project", MODEL_FILE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {MODEL_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def band_for(availability_percent: float) -> str:
    if availability_percent >= 40:
        return BAND_EASY
    if availability_percent >= 20:
        return BAND_BUSY
    return BAND_PACKED


def pretty_block(name: object) -> str:
    """Turn 'FILLMORE ST 2200' into 'Fillmore St, 2200 block'."""
    text = re.sub(r"\s+", " ", str(name or "").strip())
    if not text:
        return "Unnamed block"
    match = re.match(r"^(.*?)\s+(\d{1,4})$", text)
    base, number = (match.group(1), match.group(2)) if match else (text, None)
    base = re.sub(r"^0+(\d)", r"\1", base).title()
    base = re.sub(r"(\d)(St|Nd|Rd|Th)\b", lambda m: m.group(1) + m.group(2).lower(), base)
    return f"{base}, {int(number)} block" if number and int(number) > 0 else base


def load_blockfaces(project) -> pd.DataFrame:
    """Official SFMTA blockface geometry with segment midpoints."""
    faces = pd.read_csv(project.BLOCKFACE_FILE)
    faces.columns = [c.lower() for c in faces.columns]
    numeric = [
        "blockface_id",
        "block_id",
        "endpt1_longitude",
        "endpt1_latitude",
        "endpt2_longitude",
        "endpt2_latitude",
    ]
    for column in numeric:
        faces[column] = pd.to_numeric(faces[column], errors="coerce")
    faces = faces.dropna(subset=numeric).copy()
    faces["block_id"] = faces["block_id"].astype("int64")
    faces["mid_lat"] = (faces["endpt1_latitude"] + faces["endpt2_latitude"]) / 2
    faces["mid_lon"] = (faces["endpt1_longitude"] + faces["endpt2_longitude"]) / 2
    return faces


def geocode(destination: str, ssl_context) -> dict[str, object]:
    """Resolve a San Francisco place name or address through OpenStreetMap."""
    query = destination.strip()
    if not query:
        raise ValueError("Type a place or address to start.")
    for name, (lat, lon) in EXAMPLE_PLACES.items():
        if query.casefold() == name.casefold():
            return {"latitude": lat, "longitude": lon, "label": name}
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
        headers={"User-Agent": "SFParkPredict/2.0 (isaacoliva.io)"},
    )
    with urlopen(request, timeout=15, context=ssl_context) as response:
        matches = json.load(response)
    if not matches:
        raise ValueError("We could not find that place in San Francisco.")
    label = str(matches[0]["display_name"]).split(",")[0].strip() or destination.strip()
    return {
        "latitude": float(matches[0]["lat"]),
        "longitude": float(matches[0]["lon"]),
        "label": label,
    }


def distances_in_miles(lat: pd.Series, lon: pd.Series, d_lat: float, d_lon: float):
    """Great-circle distance from one point to many points."""
    lats = np.radians(lat.astype(float).to_numpy())
    lons = np.radians(lon.astype(float).to_numpy())
    p1, l1 = math.radians(d_lat), math.radians(d_lon)
    haversine = (
        np.sin((lats - p1) / 2) ** 2
        + np.cos(p1) * np.cos(lats) * np.sin((lons - l1) / 2) ** 2
    )
    return 2 * 3958.8 * np.arcsin(np.sqrt(haversine))


def radius_circle(lat: float, lon: float, radius_miles: float, points: int = 72):
    """Points of a geographic circle, used to show the search range."""
    angular = radius_miles / 3958.8
    p1, l1 = math.radians(lat), math.radians(lon)
    out_lat, out_lon = [], []
    for bearing in np.linspace(0, 2 * math.pi, points, endpoint=True):
        p2 = math.asin(
            math.sin(p1) * math.cos(angular)
            + math.cos(p1) * math.sin(angular) * math.cos(bearing)
        )
        l2 = l1 + math.atan2(
            math.sin(bearing) * math.sin(angular) * math.cos(p1),
            math.cos(angular) - math.sin(p1) * math.sin(p2),
        )
        out_lat.append(math.degrees(p2))
        out_lon.append(math.degrees(l2))
    return out_lat, out_lon


def weekday_timestamp(day_index: int, hour: int) -> pd.Timestamp:
    """A real timestamp on the requested weekday (Monday is 0) and hour."""
    return pd.Timestamp(2024, 1, 1) + pd.Timedelta(days=day_index, hours=hour)


def forecast_nearby(project, modeling, model_results, faces, place, blocks, day_index, hour):
    """Predict every modeled block within range of the destination."""
    radius = blocks * 0.08
    faces = faces.copy()
    faces["distance"] = distances_in_miles(
        faces["mid_lat"], faces["mid_lon"], place["latitude"], place["longitude"]
    )
    near = faces.loc[faces["distance"].le(radius)].copy()
    result = {"radius": radius, "faces": near, "blocks": pd.DataFrame(), "context": {}}
    if near.empty:
        return result
    block_ids = near["block_id"].drop_duplicates()
    predicted, context = project.predict_nearby_blocks(
        modeling=modeling,
        model_results=model_results,
        block_ids=block_ids,
        prediction_time=weekday_timestamp(day_index, hour),
    )
    result["context"] = context
    if predicted.empty:
        return result
    distance = near.groupby("block_id", as_index=False)["distance"].min()
    predicted = predicted.merge(distance, left_on="BLOCK_ID", right_on="block_id", how="left")
    predicted["name"] = predicted["STREET_BLOCK"].map(pretty_block)
    predicted["occupancy"] = predicted["predicted_occupancy_percent"].astype(float)
    predicted["availability"] = predicted["predicted_availability_percent"].astype(float)
    predicted["band"] = predicted["availability"].map(band_for)
    predicted = predicted.sort_values(["availability", "distance"], ascending=[False, True])
    result["blocks"] = predicted[
        ["BLOCK_ID", "name", "PM_DISTRICT_NAME", "occupancy", "availability", "band", "distance"]
    ].reset_index(drop=True)
    return result


def day_curve(project, modeling, model_results, block_id: int, day_index: int) -> list[float]:
    """Predicted occupancy (percent) for one block at every hour of one weekday."""
    values = []
    for hour in range(24):
        predicted, _ = project.predict_nearby_blocks(
            modeling=modeling,
            model_results=model_results,
            block_ids=[block_id],
            prediction_time=weekday_timestamp(day_index, hour),
        )
        values.append(
            float(predicted["predicted_occupancy_percent"].iloc[0])
            if not predicted.empty
            else float("nan")
        )
    return values
