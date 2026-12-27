"""
Real-Time Multi-Region Flood Prediction Web Application
Built with Streamlit and Scikit-Learn Random Forest Classifier
Loads handcrafted historical CSV sensor datasets from the local data/ directory.
Seamlessly replace any CSV file with real-world sensor records when required.
"""

import html
import json
import math
import os
import re
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
try:
    from zoneinfo import ZoneInfo
    IST_TZ = ZoneInfo("Asia/Kolkata")
except Exception:
    IST_TZ = timezone(timedelta(hours=5, minutes=30))

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Page Configuration
st.set_page_config(
    page_title="Flood Risk Information and Early Warning System",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🌊 Flood Risk Information and Early Warning System")
st.markdown(
    "Select from **14 preset geographic regions** loaded directly from physical CSV files in the `data/` folder. "
    "Each region contains historical sensor records for a **variable number of monitored rivers**. "
    "A **Random Forest Classifier** trains on the regional dataset to deliver live flood predictions based on current conditions."
)

DATA_DIR = "data"

# ---------------------------------------------------------
# 14 Preset Regions Metadata
# ---------------------------------------------------------
PRESET_REGIONS = [
    {
        "name": "Thiruvananthapuram",
        "slug": "thiruvananthapuram",
        "default_thresholds": {
        "Neyyar River": 8.0,
        "Karamana River": 10.0,
        "Vamanapuram River": 8.5
        }
    },
    {
        "name": "Thrissur",
        "slug": "thrissur",
        "default_thresholds": {
        "Chalakudy River": 8.1,
        "Karuvannur River": 5.14,
        "Keecheri River": 20.0
        }
    },
    {
        "name": "Palakkad",
        "slug": "palakkad",
        "default_thresholds": {
        "Bharathapuzha River": 64.5,
        "Gayathripuzha River": 33.3,
        "Thoothapuzha River": 16.6
        }
    },
    {
        "name": "Malappuram",
        "slug": "malappuram",
        "default_thresholds": {
        "Chaliyar River": 20.0,
        "Kadalundi River": 13.0,
        "Bharathapuzha River": 64.5
        }
    },
    {
        "name": "Pathanamthitta",
        "slug": "pathanamthitta",
        "default_thresholds": {
        "Pamba River": 100.0,
        "Achankovil River": 10.0,
        "Manimala River": 97.2
        }
    },
    {
        "name": "Wayanad",
        "slug": "wayanad",
        "default_thresholds": {
        "Kabini River": 711.25,
        "Chaliyar River": 20.0,
        "Vythiri River": 4.5
        }
    },
    {
        "name": "Kottayam",
        "slug": "kottayam",
        "default_thresholds": {
        "Meenachil River": 7.16,
        "Manimala River": 97.2,
        "Muvattupuzha River": 24.8
        }
    },
    {
        "name": "Kozhikode",
        "slug": "kozhikode",
        "default_thresholds": {
        "Chaliyar River": 20.0,
        "Kallayi River": 3.2,
        "Korapuzha River": 4.5
        }
    },
    {
        "name": "Alappuzha",
        "slug": "alappuzha",
        "default_thresholds": {
        "Pamba River": 100.0,
        "Achankovil River": 10.0,
        "Manimala River": 97.2
        }
    },
    {
        "name": "Kollam",
        "slug": "kollam",
        "default_thresholds": {
        "Kallada River": 20.0,
        "Ithikkara River": 28.0,
        "Achankovil River": 10.0
        }
    },
    {
        "name": "Kasaragod",
        "slug": "kasaragod",
        "default_thresholds": {
        "Chandragiri River": 37.2,
        "Manjeswaram River": 2.4
        }
    },
    {
        "name": "Ernakulam",
        "slug": "ernakulam",
        "default_thresholds": {
        "Periyar River": 795.2,
        "Muvattupuzha River": 24.8,
        "Chalakudy River": 8.1
        }
    },
    {
        "name": "Kannur",
        "slug": "kannur",
        "default_thresholds": {
        "Valapattanam River": 18.2,
        "Kuppam River": 6.0,
        "Anjarakandi River": 5.0
        }
    },
    {
        "name": "Idukki",
        "slug": "idukki",
        "default_thresholds": {
            "Periyar River": 795.2
        }
    },
]

REGIONS_MAP = {r["name"]: r for r in PRESET_REGIONS}
ALL_DISTRICT_NAMES = [r["name"] for r in PRESET_REGIONS]

# ---------------------------------------------------------
# Live 24-Hour Rainfall Fetching (Kerala Flood Watch)
# ---------------------------------------------------------
KERALA_FLOOD_WATCH_URLS = [
    "https://www.keralafloodwatch.in/",
    "https://www.keralafloodwatch.in/rainfall",
]
DEFAULT_RAINFALL_MM = 0.0
RAIN_KEY_HINTS = (
    "rainfall",
    "rain_mm",
    "rain24",
    "rain_24",
    "precip",
    "precipitation",
    "cumulative",
    "totalrain",
    "mm",
)
DISTRICT_KEY_HINTS = ("district", "region", "name", "city", "location", "place")
USER_AGENT = (
    "Mozilla/5.0 (compatible; KeralaFloodRiskDashboard/1.0; +https://www.keralafloodwatch.in/)"
)


def _normalize_rainfall(value) -> float | None:
    """Validates and normalizes a numeric rainfall reading (0.0 - 1000.0 mm)."""
    if isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num < 0.0 or num > 1000.0:
        return None
    return round(num, 1)


def _http_get_text(url: str, timeout: float = 6.0) -> str:
    """Fetches UTF-8 response text using the Python standard library."""
    req = Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/json;q=0.9,*/*;q=0.8",
        },
    )
    with urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        charset = resp.headers.get_content_charset() or "utf-8"
        return raw.decode(charset, errors="replace")


def _extract_rainfall_from_json(obj, district_name: str) -> float | None:
    """Recursively searches parsed JSON for a district's 24h rainfall (mm) value."""
    target = district_name.strip().lower()

    if isinstance(obj, dict):
        # Pattern 1: {"district": "Thrissur", "rainfall_mm": 42.5}
        matches_district = False
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in DISTRICT_KEY_HINTS and isinstance(v, str) and v.strip().lower() == target:
                matches_district = True
                break
        if matches_district:
            for k, v in obj.items():
                kl = str(k).lower()
                if any(h in kl for h in RAIN_KEY_HINTS):
                    norm = _normalize_rainfall(v)
                    if norm is not None:
                        return norm

        # Pattern 2: {"Thrissur": 42.5} or {"thrissur": {"rainfall_mm": 42.5}}
        for k, v in obj.items():
            kl = str(k).strip().lower()
            if kl == target:
                norm = _normalize_rainfall(v)
                if norm is not None:
                    return norm
                if isinstance(v, dict):
                    for sk, sv in v.items():
                        if any(h in str(sk).lower() for h in RAIN_KEY_HINTS):
                            norm = _normalize_rainfall(sv)
                            if norm is not None:
                                return norm

        # Recurse into child values
        for v in obj.values():
            found = _extract_rainfall_from_json(v, district_name)
            if found is not None:
                return found

    elif isinstance(obj, list):
        for item in obj:
            found = _extract_rainfall_from_json(item, district_name)
            if found is not None:
                return found

    return None


def _extract_rainfall_from_html(page_html: str, district_name: str) -> float | None:
    """Extracts a district rainfall (mm) value from embedded JSON or visible HTML text."""
    # 1. Check <script type="application/json"> or __NEXT_DATA__ blocks
    script_json_matches = re.findall(
        r'<script[^>]+(?:id="__NEXT_DATA__"|type="application/(?:ld\+)?json")[^>]*>(.*?)</script>',
        page_html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    for block in script_json_matches:
        try:
            payload = json.loads(html.unescape(block.strip()))
        except (ValueError, TypeError):
            continue
        found = _extract_rainfall_from_json(payload, district_name)
        if found is not None:
            return found

    # 2. Check inline JSON-like fragments containing the district name and a rain/precip key
    escaped_name = re.escape(district_name)
    inline_patterns = [
        rf'"?{escaped_name}"?\s*[:{{][^}}]{{0,180}}?(?:rain(?:fall)?(?:_?mm|_?24h?)?|precip(?:itation)?(?:_?mm)?)"?\s*[:=]\s*"?(\d{{1,4}}(?:\.\d{{1,2}})?)"?',
        rf'(?:district|region|name)"?\s*[:=]\s*"?{escaped_name}"?[^}}]{{0,180}}?(?:rain(?:fall)?(?:_?mm|_?24h?)?|precip(?:itation)?(?:_?mm)?)"?\s*[:=]\s*"?(\d{{1,4}}(?:\.\d{{1,2}})?)"?',
    ]
    for pattern in inline_patterns:
        match = re.search(pattern, page_html, flags=re.IGNORECASE | re.DOTALL)
        if match:
            norm = _normalize_rainfall(match.group(1))
            if norm is not None:
                return norm

    # 3. Strip scripts/styles/tags and look for "<District> ... <value> mm" before next district name
    cleaned = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", page_html, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", html.unescape(cleaned))

    other_districts = [re.escape(d) for d in ALL_DISTRICT_NAMES if d.lower() != district_name.lower()]
    for m in re.finditer(rf"\b{escaped_name}\b", cleaned, flags=re.IGNORECASE):
        snippet = cleaned[m.end() : m.end() + 140]
        # Stop at the next district mention so we don't capture a neighbor's reading
        next_match = re.search(r"\b(?:" + "|".join(other_districts) + r")\b", snippet, flags=re.IGNORECASE)
        if next_match:
            snippet = snippet[: next_match.start()]
        mm_match = re.search(r"(\d{1,4}(?:\.\d{1,2})?)\s*mm\b", snippet, flags=re.IGNORECASE)
        if mm_match:
            norm = _normalize_rainfall(mm_match.group(1))
            if norm is not None:
                return norm

    return None


def fetch_from_kerala_flood_watch(district_name: str) -> tuple[float | None, str]:
    """Attempts to retrieve 24h cumulative rainfall for a district from keralafloodwatch.in."""
    last_reason = "No matching rainfall reading found"
    for url in KERALA_FLOOD_WATCH_URLS:
        try:
            page_html = _http_get_text(url, timeout=6.0)
        except (HTTPError, URLError, TimeoutError, OSError) as ex:
            last_reason = f"{url} error: {ex}"
            continue

        value = _extract_rainfall_from_html(page_html, district_name)
        if value is not None:
            return value, f"Source: {url}"
        last_reason = "Page appears client-side rendered without static district rainfall data"

    return None, last_reason


@st.cache_data(ttl=900, show_spinner=False)
def fetch_live_rainfall_24h(slug: str, district_name: str) -> dict:
    """Fetches 24h cumulative rainfall from Kerala Flood Watch, defaulting to 0.0 mm on failure."""
    fetched_at = datetime.now(IST_TZ).strftime("%d %b %Y, %I:%M %p IST")

    kfw_value, kfw_detail = fetch_from_kerala_flood_watch(district_name)
    if kfw_value is not None:
        return {
            "rainfall_mm": kfw_value,
            "source": "keralafloodwatch",
            "source_label": "Kerala Flood Watch",
            "fetched_at": fetched_at,
            "note": kfw_detail,
        }

    return {
        "rainfall_mm": DEFAULT_RAINFALL_MM,
        "source": "default",
        "source_label": "Default fallback (0.0 mm)",
        "fetched_at": fetched_at,
        "note": f"Kerala Flood Watch unavailable ({kfw_detail}). Defaulting to 0.0 mm.",
    }


def _handle_refresh_rainfall(slug: str, district_name: str) -> None:
    """Clears cached rainfall data and refreshes the district input with the latest live reading."""
    fetch_live_rainfall_24h.clear()
    fresh = fetch_live_rainfall_24h(slug, district_name)
    st.session_state[f"live_rainfall_{slug}"] = fresh
    st.session_state[f"rainfall_input_{slug}"] = float(fresh["rainfall_mm"])


def _handle_reset_rainfall(slug: str) -> None:
    """Restores the district rainfall input back to the last fetched live value."""
    live = st.session_state.get(f"live_rainfall_{slug}")
    if live is not None:
        st.session_state[f"rainfall_input_{slug}"] = float(live["rainfall_mm"])


# ---------------------------------------------------------
# Live River Water Level Fetching (Kerala Flood Watch /rivers)
# ---------------------------------------------------------
KERALA_RIVERS_URL = "https://www.keralafloodwatch.in/rivers"
RIVER_NAME_KEY_HINTS = ("river", "basin", "station", "name", "location", "site", "gauge")
RIVER_LEVEL_KEY_HINTS = (
    "current_level",
    "currentlevel",
    "water_level",
    "waterlevel",
    "river_level",
    "riverlevel",
    "level_m",
    "level",
    "height",
    "stage",
    "gauge",
)
RIVER_THRESHOLD_KEY_EXCLUSIONS = (
    "warning",
    "danger",
    "flood",
    "alert",
    "hfl",
    "max",
    "min",
    "normal",
    "threshold",
    "mark",
    "discharge",
    "flow",
    "capacity",
    "storage",
    "rainfall",
    "rain",
    "precip",
    "temp",
)
RIVER_GENERIC_TOKENS = {
    "river",
    "mainstream",
    "basin",
    "gauge",
    "station",
    "bridge",
    "dam",
    "level",
    "m",
}


def _normalize_water_level(value) -> float | None:
    """Validates and normalizes a numeric river water level reading (0.0 - 1000.0 m)."""
    if isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num < 0.0 or num > 1000.0:
        return None
    return round(num, 2)


def _normalize_river_name(name: str) -> str:
    """Normalizes a river/station label for resilient matching."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", str(name).lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _river_core_name(name: str) -> str:
    """Strips generic river/station suffixes to get the core matching name."""
    norm = _normalize_river_name(name)
    tokens = [t for t in norm.split() if t not in RIVER_GENERIC_TOKENS]
    return " ".join(tokens) if tokens else norm


def _text_matches_river(candidate_text: str, river_name: str) -> bool:
    """Returns True if a candidate station/river label matches the target river."""
    cand_norm = _normalize_river_name(candidate_text)
    core = _river_core_name(river_name)
    if len(core) < 3 or not cand_norm:
        return False
    return bool(re.search(rf"\b{re.escape(core)}\b", cand_norm))


def _is_current_level_key(key: str) -> bool:
    """Returns True for keys representing current water level (excluding thresholds/warnings)."""
    kl = str(key).strip().lower()
    if any(ex in kl for ex in RIVER_THRESHOLD_KEY_EXCLUSIONS):
        return False
    return any(h in kl for h in RIVER_LEVEL_KEY_HINTS)


def _extract_river_levels_from_json(obj, river_name: str, levels: list[float]) -> None:
    """Recursively collects all current water level readings (m) matching a river from JSON."""
    if isinstance(obj, dict):
        matches_river = False
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in RIVER_NAME_KEY_HINTS and isinstance(v, str) and _text_matches_river(v, river_name):
                matches_river = True
                break
        if matches_river:
            for k, v in obj.items():
                if _is_current_level_key(k):
                    norm = _normalize_water_level(v)
                    if norm is not None:
                        levels.append(norm)

        # Pattern: {"Periyar": 4.2} or {"Periyar": {"current_level": 4.2}}
        for k, v in obj.items():
            if _text_matches_river(str(k), river_name):
                norm = _normalize_water_level(v)
                if norm is not None:
                    levels.append(norm)
                elif isinstance(v, dict):
                    for sk, sv in v.items():
                        if _is_current_level_key(sk):
                            norm_sub = _normalize_water_level(sv)
                            if norm_sub is not None:
                                levels.append(norm_sub)

        for v in obj.values():
            _extract_river_levels_from_json(v, river_name, levels)

    elif isinstance(obj, list):
        for item in obj:
            _extract_river_levels_from_json(item, river_name, levels)


def extract_river_levels_from_html(page_html: str, river_name: str) -> list[float]:
    """Extracts all matching water level readings (m) for a river from HTML/embedded JSON."""
    if not page_html:
        return []

    # 1. Embedded JSON blocks (__NEXT_DATA__ or application/json)
    json_levels: list[float] = []
    script_json_matches = re.findall(
        r'<script[^>]+(?:id="__NEXT_DATA__"|type="application/(?:ld\+)?json")[^>]*>(.*?)</script>',
        page_html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    for block in script_json_matches:
        try:
            payload = json.loads(html.unescape(block.strip()))
        except (ValueError, TypeError):
            continue
        _extract_river_levels_from_json(payload, river_name, json_levels)
    if json_levels:
        return json_levels

    # 2. Inline JSON-like object fragments
    core = _river_core_name(river_name)
    if len(core) < 3:
        return []
    escaped_core = re.escape(core)
    inline_levels: list[float] = []
    inline_pattern = (
        rf'(?:river|basin|station|name|location|site|gauge)"?\s*[:=]\s*"?[^"\n}}]{{0,40}}\b{escaped_core}\b[^"\n}}]{{0,40}}"'
        rf'[^}}]{{0,220}}?(?:current_?level|water_?level|river_?level|level(?:_?m)?|stage)"?\s*[:=]\s*"?(\d{{1,4}}(?:\.\d{{1,3}})?)"?'
    )
    for match in re.finditer(inline_pattern, page_html, flags=re.IGNORECASE | re.DOTALL):
        norm = _normalize_water_level(match.group(1))
        if norm is not None:
            inline_levels.append(norm)
    if inline_levels:
        return inline_levels

    # 3. Cleaned visible HTML text: capture "<river> ... <level> m" (skip warning/danger marks)
    cleaned = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", page_html, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", html.unescape(cleaned))

    text_levels: list[float] = []
    meter_pattern = re.compile(
        r"(?<!\w)(\d{1,4}(?:\.\d{1,3})?)\s*m(?![a-zA-Z0-9/²³])",
        flags=re.IGNORECASE,
    )
    for m in re.finditer(rf"\b{escaped_core}\b", cleaned, flags=re.IGNORECASE):
        snippet = cleaned[m.end() : m.end() + 140]
        for mm in meter_pattern.finditer(snippet):
            raw_prefix = snippet[max(0, mm.start() - 28) : mm.start()].lower()
            local_prefix = re.split(r"[|,:;•·]|\d\s*m\b", raw_prefix)[-1]
            if any(bad in local_prefix for bad in ("warning", "danger", "hfl", "flood mark", "threshold", "alert")):
                continue
            norm = _normalize_water_level(mm.group(1))
            if norm is not None:
                text_levels.append(norm)
                break
    return text_levels


@st.cache_data(ttl=900, show_spinner=False)
def fetch_kerala_rivers_page() -> dict:
    """Fetches and caches the Kerala Flood Watch /rivers HTML page once per 15 minutes."""
    fetched_at = datetime.now(IST_TZ).strftime("%d %b %Y, %I:%M %p IST")
    try:
        page_html = _http_get_text(KERALA_RIVERS_URL, timeout=6.0)
        return {"html": page_html, "fetched_at": fetched_at, "error": None}
    except (HTTPError, URLError, TimeoutError, OSError) as ex:
        return {"html": None, "fetched_at": fetched_at, "error": str(ex)}


def resolve_river_live_level(riv: dict, snapshot: dict) -> dict:
    """Resolves the initial water level for a river (highest live reading clamped, or CSV fallback)."""
    riv_min = float(riv["min"])
    riv_max = float(riv["max"])
    fallback_val = float(np.round(riv["mean"] * 1.1, 2))
    fallback_val = round(min(max(fallback_val, riv_min), riv_max), 2)

    page_html = snapshot.get("html")
    fetched_at = snapshot.get("fetched_at", "")
    if page_html:
        matches = extract_river_levels_from_html(page_html, riv["name"])
        if matches:
            raw_level = round(max(matches), 2)
            clamped_level = round(min(max(raw_level, riv_min), riv_max), 2)
            clamped = abs(clamped_level - raw_level) > 1e-6
            station_label = f"highest of {len(matches)} stations" if len(matches) > 1 else "1 station"
            clamp_note = f" (clamped from {raw_level:.2f}m to CSV range)" if clamped else ""
            return {
                "default_level": clamped_level,
                "raw_level": raw_level,
                "source": "keralafloodwatch",
                "clamped": clamped,
                "matches_count": len(matches),
                "fetched_at": fetched_at,
                "note": f"Kerala Flood Watch ({station_label}){clamp_note}",
            }

    reason = snapshot.get("error") or "no matching gauge station found on page"
    return {
        "default_level": fallback_val,
        "raw_level": None,
        "source": "csv_fallback",
        "clamped": False,
        "matches_count": 0,
        "fetched_at": fetched_at,
        "note": f"CSV fallback ({reason})",
    }


def _handle_refresh_rivers(slug: str, rivers_list: list[dict]) -> None:
    """Clears cached /rivers page and refreshes all river inputs for the selected district."""
    fetch_kerala_rivers_page.clear()
    snapshot = fetch_kerala_rivers_page()
    resolved = {riv["col"]: resolve_river_live_level(riv, snapshot) for riv in rivers_list}
    st.session_state[f"live_rivers_{slug}"] = resolved
    for riv in rivers_list:
        st.session_state[f"sensor_{slug}_{riv['col']}"] = float(resolved[riv["col"]]["default_level"])


def _handle_reset_rivers(slug: str, rivers_list: list[dict]) -> None:
    """Restores all river inputs in the selected district back to their stored live/fallback defaults."""
    resolved = st.session_state.get(f"live_rivers_{slug}") or {}
    for riv in rivers_list:
        info = resolved.get(riv["col"])
        if info is not None:
            st.session_state[f"sensor_{slug}_{riv['col']}"] = float(info["default_level"])

# ---------------------------------------------------------
# Dynamic CSV Loading & Schema Detection
# ---------------------------------------------------------
@st.cache_data
def load_region_csv(csv_path: str):
    """Loads a regional historical dataset directly from disk."""
    if not os.path.exists(csv_path):
        return None
    return pd.read_csv(csv_path)

def parse_river_display_name(col_name: str) -> str:
    """Extracts a clean river label from column name like 'river_level_hudson_mainstream_m'."""
    clean = col_name
    for prefix in ["river_level_", "river_", "level_"]:
        if clean.startswith(prefix):
            clean = clean[len(prefix):]
    if clean.endswith("_m"):
        clean = clean[:-2]
    return clean.replace("_", " ").title()

# ---------------------------------------------------------
# Sidebar: Region Selector & Dataset Status
# ---------------------------------------------------------
st.sidebar.header("🗺️ 1. Select Region")

region_names = [r["name"] for r in PRESET_REGIONS]
selected_region_name = st.sidebar.selectbox(
    "Choose Geographic Region:",
    region_names,
    index=0,
    help="Select one of the 14 regions. Each is backed by an editable CSV file in data/."
)

selected_region = REGIONS_MAP[selected_region_name]
csv_filename = f"{selected_region['slug']}.csv"
csv_path = os.path.join(DATA_DIR, csv_filename)

st.sidebar.markdown(f"**Data File**: `{csv_path}`")

df_region = load_region_csv(csv_path)

if df_region is None or df_region.empty:
    st.sidebar.error(f"Missing data file: `{csv_path}`. Please verify the `data/` directory.")
    st.stop()

# Auto-detect columns from the CSV file
rainfall_col = "rainfall_mm" if "rainfall_mm" in df_region.columns else df_region.columns[0]
target_col = "flood" if "flood" in df_region.columns else df_region.columns[-1]

# River columns are all columns between rainfall and flood (or starting with river_level)
river_cols = [c for c in df_region.columns if c not in [rainfall_col, target_col]]
num_rivers = len(river_cols)

# Build River Info objects
rivers_info = []
for col in river_cols:
    river_display = parse_river_display_name(col)
    # Check default threshold or infer from 90th percentile of historical data
    default_thresh = selected_region["default_thresholds"].get(
        river_display,
        float(np.round(df_region[col].quantile(0.90), 2))
    )
    col_min = float(df_region[col].min())
    col_max = float(df_region[col].max())
    rivers_info.append({
        "col": col,
        "name": river_display,
        "flood_stage": default_thresh,
        "min": max(0.5, round(col_min * 0.7, 1)),
        "max": round(col_max * 1.4, 1),
        "mean": float(np.round(df_region[col].mean(), 2))
    })

st.sidebar.markdown(f"**Monitored Rivers Detected**: `{num_rivers}`")
with st.sidebar.expander("View Rivers & Flood Stages", expanded=False):
    for riv in rivers_info:
        st.write(f"- **{riv['name']}**: Flood Stage: **{riv['flood_stage']} m**")

st.sidebar.caption("💡 **Tip**: To replace with real data, simply overwrite the CSV file at `" + csv_path + "` with your own records.")

# Hyperparameters
st.sidebar.header("⚙️ 2. Random Forest Hyperparameters")
n_estimators = st.sidebar.slider("Number of Trees (n_estimators):", min_value=10, max_value=300, value=100, step=10)
max_depth = st.sidebar.slider("Max Tree Depth (max_depth):", min_value=2, max_value=20, value=8, step=1)
test_size = st.sidebar.slider("Test Split Size:", min_value=0.10, max_value=0.40, value=0.20, step=0.05)
random_state = st.sidebar.number_input("Random Seed:", min_value=0, max_value=9999, value=42, step=1)

train_button = st.sidebar.button("🚀 Re-train Model for Region", type="primary")

# ---------------------------------------------------------
# Main Panel: Data Inspection, Training, and Prediction
# ---------------------------------------------------------
st.subheader(f"📍 {selected_region_name}")

# Regional metrics strip
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
col_m1.metric("Historical Records", len(df_region))
col_m2.metric("Monitored Rivers", num_rivers)
flood_count = int((df_region[target_col] == 1).sum())
safe_count = int((df_region[target_col] == 0).sum())
col_m3.metric("Historical Flood Events", flood_count)
col_m4.metric("Safe Baseline Events", safe_count)

# Section 1: Historical Data Inspection
with st.expander(f"Inspect CSV Records: {csv_filename} ({len(df_region)} rows)", expanded=False):
    st.write(f"First 10 records from `{csv_path}`:")
    st.dataframe(df_region.head(10), use_container_width=True)
    st.write("**Feature Summary Statistics (Rainfall in mm, River Levels in meters):**")
    st.dataframe(df_region[[rainfall_col] + river_cols].describe().T, use_container_width=True)

# Section 2: Model Training
st.markdown("---")
st.subheader("🤖 Random Forest Model Training")

model_cache_key = f"rf_model_{selected_region['slug']}"
metrics_cache_key = f"metrics_{selected_region['slug']}"

should_train = train_button or (model_cache_key not in st.session_state)

if should_train:
    try:
        feature_cols = [rainfall_col] + river_cols
        clean_df = df_region[feature_cols + [target_col]].dropna()

        X = clean_df[feature_cols].values
        y = clean_df[target_col].astype(int).values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight="balanced",
            max_depth=max_depth,
            random_state=random_state
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        st.session_state[model_cache_key] = model
        st.session_state[metrics_cache_key] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "confusion_matrix": cm,
            "feature_names": feature_cols,
            "importances": model.feature_importances_
        }
        st.success(f"✅ Random Forest model successfully trained on `{csv_filename}` ({len(feature_cols)} features: rainfall + {num_rivers} rivers).")
    except Exception as ex:
        st.error(f"Error during training: {ex}")

# Evaluation Metrics Display
metrics = st.session_state.get(metrics_cache_key)
if metrics is not None:
    eval1, eval2, eval3, eval4 = st.columns(4)
    eval1.metric("Test Accuracy", f"{metrics['accuracy']:.1%}")
    eval2.metric("Precision", f"{metrics['precision']:.1%}")
    eval3.metric("Recall", f"{metrics['recall']:.1%}")
    eval4.metric("F1-Score", f"{metrics['f1']:.1%}")

    # Feature Importance Breakdown
    with st.expander("Feature Importance Breakdown", expanded=False):
        feat_df = pd.DataFrame({
            "Feature": [f.replace("river_level_", "").replace("_m", "").replace("_", " ").title() for f in metrics["feature_names"]],
            "Importance Weight": np.round(metrics["importances"], 4)
        }).sort_values(by="Importance Weight", ascending=False)
        st.dataframe(feat_df, use_container_width=True)

    cm = metrics["confusion_matrix"]
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        st.caption(f"**Test Set Breakdown**: True Negatives: {tn} | False Positives: {fp} | False Negatives: {fn} | True Positives: {tp}")

# Section 3: Real-Time Current Sensor Inputs
st.markdown("---")
st.subheader(f"⚡ Current Data Points Input: {selected_region_name}")
st.write(
    f"Enter current rainfall and measured water levels for the **{num_rivers} monitored rivers** in `{selected_region_name}`. "
    "The model evaluates current readings in real-time."
)

rain_slug = selected_region["slug"]
live_state_key = f"live_rainfall_{rain_slug}"
rain_input_key = f"rainfall_input_{rain_slug}"

if live_state_key not in st.session_state:
    with st.spinner(f"Fetching live 24h rainfall for {selected_region_name}..."):
        st.session_state[live_state_key] = fetch_live_rainfall_24h(
            rain_slug,
            selected_region_name,
        )

live_rain = st.session_state[live_state_key]
if rain_input_key not in st.session_state:
    st.session_state[rain_input_key] = float(live_rain["rainfall_mm"])

rain_col, desc_col = st.columns([1, 2])
with rain_col:
    current_rainfall = st.number_input(
        "Current Rainfall (mm / 24h):",
        min_value=0.0,
        max_value=1000.0,
        step=0.01,
        format="%.1f",
        key=rain_input_key,
        help="Auto-filled from Kerala Flood Watch (defaults to 0.0 mm if unavailable). You may override manually.",
    )
    is_overridden = abs(current_rainfall - float(live_rain["rainfall_mm"])) > 0.05

    btn_refresh_col, btn_reset_col = st.columns(2)
    with btn_refresh_col:
        st.button(
            "🔄 Refresh Live",
            key=f"refresh_rain_{rain_slug}",
            on_click=_handle_refresh_rainfall,
            args=(rain_slug, selected_region_name),
            use_container_width=True,
        )
    if is_overridden:
        with btn_reset_col:
            st.button(
                "↩ Reset to Live",
                key=f"reset_rain_{rain_slug}",
                on_click=_handle_reset_rainfall,
                args=(rain_slug,),
                use_container_width=True,
            )

    if live_rain["source"] == "keralafloodwatch":
        st.caption(
            f":green[● Live] **{live_rain['source_label']}**: {live_rain['rainfall_mm']:.1f} mm "
            f"({live_rain['fetched_at']})"
        )
    else:
        st.caption(
            f":red[● Unavailable] **{live_rain['source_label']}**: {live_rain['rainfall_mm']:.1f} mm "
            f"({live_rain['fetched_at']})"
        )

    if is_overridden:
        st.caption(f"Manual override active (live reading: **{live_rain['rainfall_mm']:.1f} mm**).")

with desc_col:
    st.info(
        f"**Source Dataset**: `{csv_path}`\n\n"
        f"Features: `rainfall_mm` + {num_rivers} river level sensors ({', '.join([r['name'] for r in rivers_info])}).\n\n"
        f"**Live Rainfall Note**: {live_rain['note']}"
    )

live_rivers_key = f"live_rivers_{rain_slug}"
if live_rivers_key not in st.session_state:
    with st.spinner("Fetching live river levels from Kerala Flood Watch..."):
        river_snapshot = fetch_kerala_rivers_page()
        st.session_state[live_rivers_key] = {
            riv["col"]: resolve_river_live_level(riv, river_snapshot) for riv in rivers_info
        }

live_rivers_map = st.session_state[live_rivers_key]

# Ensure every river input key exists and stays within CSV min/max bounds
any_river_overridden = False
for riv in rivers_info:
    sensor_key = f"sensor_{rain_slug}_{riv['col']}"
    riv_live = live_rivers_map.get(riv["col"])
    if riv_live is None:
        riv_live = resolve_river_live_level(riv, {"html": None, "fetched_at": "", "error": "not initialized"})
        live_rivers_map[riv["col"]] = riv_live
    if sensor_key not in st.session_state:
        st.session_state[sensor_key] = float(riv_live["default_level"])
    else:
        clamped_existing = min(max(float(st.session_state[sensor_key]), float(riv["min"])), float(riv["max"]))
        if abs(clamped_existing - float(st.session_state[sensor_key])) > 1e-6:
            st.session_state[sensor_key] = clamped_existing
    if abs(float(st.session_state[sensor_key]) - float(riv_live["default_level"])) > 0.005:
        any_river_overridden = True

riv_hdr_col, riv_btn_col, riv_rst_col = st.columns([3, 1.2, 1.2])
with riv_hdr_col:
    st.write("**Monitored Rivers - Current Water Level Inputs (meters):**")
with riv_btn_col:
    st.button(
        "🔄 Refresh Live Rivers",
        key=f"refresh_rivers_{rain_slug}",
        on_click=_handle_refresh_rivers,
        args=(rain_slug, rivers_info),
        use_container_width=True,
    )
if any_river_overridden:
    with riv_rst_col:
        st.button(
            "↩ Reset Rivers",
            key=f"reset_rivers_{rain_slug}",
            on_click=_handle_reset_rivers,
            args=(rain_slug, rivers_info),
            use_container_width=True,
        )

current_river_levels = []
river_status_info = []

num_cols = min(num_rivers, 3)
river_input_cols = st.columns(num_cols)

for idx, riv in enumerate(rivers_info):
    c_idx = idx % num_cols
    sensor_key = f"sensor_{rain_slug}_{riv['col']}"
    riv_live = live_rivers_map[riv["col"]]
    with river_input_cols[c_idx]:
        level_input = st.number_input(
            f"{riv['name']} (meters):",
            min_value=float(riv["min"]),
            max_value=float(riv["max"]),
            step=0.01,
            key=sensor_key,
            help=(
                f"Normal average: {riv['mean']}m | Flood Warning Stage: {riv['flood_stage']}m | "
                "Auto-filled from Kerala Flood Watch /rivers (highest reading, clamped to CSV range) "
                "or CSV fallback if unavailable."
            ),
        )
        current_river_levels.append(level_input)

        ratio = level_input / riv["flood_stage"]
        if ratio >= 1.0:
            st.caption(f":red[🚨 Breaching Flood Stage ({level_input:.2f}m / {riv['flood_stage']}m)]")
        elif ratio >= 0.85:
            st.caption(f":orange[⚠️ Near Bankfull ({level_input:.2f}m / {riv['flood_stage']}m)]")
        else:
            st.caption(f":green[✅ Normal Level ({level_input:.2f}m / {riv['flood_stage']}m)]")

        if riv_live["source"] == "keralafloodwatch":
            clamped_suffix = f" (raw: {riv_live['raw_level']:.2f}m)" if riv_live["clamped"] else ""
            st.caption(
                f":green[● Live] {riv_live['note']}{clamped_suffix} — {riv_live['fetched_at']}"
            )
        else:
            st.caption(
                f":orange[● Fallback] {riv_live['default_level']:.2f}m ({riv_live['note']})"
            )

        if abs(level_input - float(riv_live["default_level"])) > 0.005:
            st.caption(f"Manual override active (auto value: **{riv_live['default_level']:.2f}m**).")

        river_status_info.append({"name": riv["name"], "level": level_input, "flood_stage": riv["flood_stage"], "ratio": ratio})

# Section 4: Real-Time Prediction Output
model = st.session_state.get(model_cache_key)

if model is not None:
    current_vector = np.array([[current_rainfall] + current_river_levels])
    prediction = model.predict(current_vector)[0]
    probabilities = model.predict_proba(current_vector)[0]
    classes = model.classes_
    if 1 in classes:
        flood_index = list(classes).index(1)
        flood_prob =probabilities[flood_index]
    else:
        flood_prob =0.0

    st.markdown("### 🎯 Live Flood Prediction Result")
    r1, r2 = st.columns([1, 2])

    with r1:
        st.metric("Flood Probability", f"{flood_prob * 100:.1f}%")

    with r2:
        breached = [r["name"] for r in river_status_info if r["ratio"] >= 1.0]
        near = [r["name"] for r in river_status_info if 0.85 <= r["ratio"] < 1.0]

        if flood_prob >= 0.70:
            breach_str = f" Rivers exceeding flood stage: **{', '.join(breached)}**." if breached else ""
            st.error(
                f"🚨 **CRITICAL FLOOD WARNING (Class {prediction})**\n\n"
                f"Model estimates a **{flood_prob * 100:.1f}%** probability of flooding.{breach_str} "
                "Immediate civil defense alerts and flood barrier deployments are advised."
            )
        elif flood_prob >= 0.40:
            near_str = f" Rivers near bankfull capacity: **{', '.join(near)}**." if near else ""
            st.warning(
                f"⚠️ **FLOOD WATCH / ADVISORY (Class {prediction})**\n\n"
                f"Model estimates an elevated flood risk of **{flood_prob * 100:.1f}%**.{near_str} "
                "Heightened vigilance and drainage canal monitoring recommended."
            )
        else:
            st.success(
                f"✅ **NORMAL STATUS - NO FLOOD RISK (Class {prediction})**\n\n"
                f"All water levels and rainfall readings in {selected_region_name} are within safe limits "
                f"(Flood Probability: **{flood_prob * 100:.1f}%**)."
            )

    # Detailed sensor status table
    with st.expander("Detailed Sensor Readings & Threshold Breakdown", expanded=False):
        table_data = [
            {
                "Parameter": "Catchment Rainfall",
                "Current Reading": f"{current_rainfall:.1f} mm",
                "Warning Threshold": "100.0 mm",
                "Condition": "HEAVY" if current_rainfall > 90 else "NORMAL"
            }
        ] + [
            {
                "Parameter": f"River: {r['name']}",
                "Current Reading": f"{r['level']:.2f} m",
                "Warning Threshold": f"{r['flood_stage']:.2f} m",
                "Condition": "OVER FLOOD STAGE" if r['ratio'] >= 1.0 else ("NEAR BANKFULL" if r['ratio'] >= 0.85 else "NORMAL")
            }
            for r in river_status_info
        ]
        st.dataframe(pd.DataFrame(table_data), use_container_width=True)
else:
    st.info("Train the model using the sidebar button to activate real-time prediction.")