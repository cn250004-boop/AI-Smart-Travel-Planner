"""
================================================================================
UNIVERSITI TUN HUSSEIN ONN MALAYSIA (UTHM)
FACULTY OF ENGINEERING TECHNOLOGY (FTK)
Course  : BNR28402 - Introduction to Artificial Intelligence (BDP)
Project : AI Smart Travel Planner Around Malaysia
Math    : KSSM Form 4 Mathematics (Chapter 7: Graphs of Motion)
================================================================================
"""

import datetime
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

try:
    from IPython.display import Image, display
    IN_NOTEBOOK = True
except ImportError:
    IN_NOTEBOOK = False

# Malaysia Standard Time (UTC+8)
MY_TZ = datetime.timezone(datetime.timedelta(hours=8))

# Malaysian Fuel Rates (December 2026)
BUDI95_SUBSIDISED_RM = 1.99   # Eligible Malaysians (MyKad quota)
RON95_UNSUBSIDISED_RM = 3.42  # Non-subsidised retail rate

# Optional: Add a Google Maps Platform API key for live GPS traffic;
# Leave empty ("") to use the free OpenStreetMap (OSRM) + Open-Meteo engines.
GOOGLE_MAPS_API_KEY = ""

# ==============================================================================
# 1. ALL-MALAYSIA PRESET ROUTE DATABASE (PENINSULAR, SABAH & SARAWAK)
# ==============================================================================
MALAYSIA_ROUTES = {
    1:  {"origin": "Kuala Lumpur",   "dest": "Penang",       "corridor": "PLUS North-South Expressway (E1)", "toll_rm": 43.30, "speed_limit": 110},
    2:  {"origin": "Kuala Lumpur",   "dest": "Johor Bahru",  "corridor": "PLUS North-South Expressway (E2)", "toll_rm": 41.20, "speed_limit": 110},
    3:  {"origin": "Panchor, Johor", "dest": "Kuala Lumpur", "corridor": "PLUS North-South Expressway (E2)", "toll_rm": 25.40, "speed_limit": 110},
    4:  {"origin": "Kuala Lumpur",   "dest": "Ipoh",         "corridor": "PLUS North-South Expressway (E1)", "toll_rm": 25.80, "speed_limit": 110},
    5:  {"origin": "Kuala Lumpur",   "dest": "Melaka",       "corridor": "PLUS South Expressway (E2)",       "toll_rm": 17.50, "speed_limit": 110},
    6:  {"origin": "Kuala Lumpur",   "dest": "Kuantan",      "corridor": "LPT1 East Coast Expressway (E8)",   "toll_rm": 23.60, "speed_limit": 110},
    7:  {"origin": "Kuala Terengganu", "dest": "Kota Bharu", "corridor": "Federal Route 3 (East Coast)",     "toll_rm": 0.00,  "speed_limit": 90},
    8:  {"origin": "Kota Kinabalu",  "dest": "Sandakan",     "corridor": "A4 Sabah East-West Highway",       "toll_rm": 0.00,  "speed_limit": 90},
    9:  {"origin": "Kuching",        "dest": "Sibu",         "corridor": "Pan Borneo Highway Sarawak",       "toll_rm": 0.00,  "speed_limit": 90},
    10: {"origin": "KLCC",           "dest": "Shah Alam",    "corridor": "Federal Highway (Route 2)",        "toll_rm": 2.20,  "speed_limit": 80},
}

# ==============================================================================
# 2. LIVE GEOCODING, ROUTING & WEATHER ENGINE
# ==============================================================================
def geocode_malaysia_place(place_name: str) -> tuple:
    """Converts any Malaysian town, district, or landmark into (lat, lon, clean_name)."""
    url = "https://nominatim.openstreetmap.org/search"
    params = {"q": f"{place_name}, Malaysia", "format": "json", "limit": 1}
    headers = {"User-Agent": "UTHM_BNR28402_SmartTravelPlanner/3.0"}
    resp = requests.get(url, params=params, headers=headers, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    if not data:
        raise ValueError(f"Location '{place_name}' not found in Malaysia.")
    clean_name = data[0]["display_name"].split(",")[0].strip()
    return float(data[0]["lat"]), float(data[0]["lon"]), clean_name


def get_live_weather_malaysia(lat: float, lon: float) -> tuple:
    """Fetches real-time rainfall (mm/h) at destination coordinates via Open-Meteo."""
    try:
        url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=rain"
        resp = requests.get(url, timeout=8).json()
        rain_mm = float(resp.get("current", {}).get("rain", 0.0))
        if rain_mm > 2.5:
            return 1.30, f"Heavy Rain / Hujan Lebat ({rain_mm:.1f} mm/h)"
        elif rain_mm > 0.0:
            return 1.15, f"Light Rain / Hujan Renyai ({rain_mm:.1f} mm/h)"
        return 1.00, "Fair & Dry / Cuaca Baik (0.0 mm/h)"
    except Exception:
        return 1.05, "Weather API Offline (Default Fair 1.05x)"


def get_traffic_multiplier_by_hour(hour_float: float) -> tuple:
    """Evaluates Malaysian road congestion factor based on departure hour (MYT)."""
    if 7.0 <= hour_float <= 9.5:
        return 1.60, "Morning Peak (Puncak Pagi)"
    elif 17.0 <= hour_float <= 20.0:
        return 1.75, "Evening Peak (Puncak Petang)"
    elif 12.0 <= hour_float <= 14.0:
        return 1.25, "Midday Moderate (Trafik Sederhana)"
    elif hour_float >= 22.0 or hour_float <= 5.0:
        return 1.02, "Late-Night Smooth Flow (Trafik Lancar)"
    return 1.12, "Normal Daytime Flow (Trafik Normal)"


def fetch_malaysia_route(origin_name: str, dest_name: str, now_dt: datetime.datetime, preset_speed: float = None) -> dict:
    """Fetches real road distance, base time, live traffic, and live destination weather."""
    orig_lat, orig_lon, orig_clean = geocode_malaysia_place(origin_name)
    dest_lat, dest_lon, dest_clean = geocode_malaysia_place(dest_name)
    weather_factor, weather_label = get_live_weather_malaysia(dest_lat, dest_lon)

    hour_float = now_dt.hour + now_dt.minute / 60.0
    traffic_factor, traffic_label = get_traffic_multiplier_by_hour(hour_float)

    if GOOGLE_MAPS_API_KEY:
        url = "https://routes.googleapis.com/directions/v2:computeRoutes"
        headers = {
            "Content-Type": "application/json",
            "X-Goog-Api-Key": GOOGLE_MAPS_API_KEY,
            "X-Goog-FieldMask": "routes.distanceMeters,routes.duration,routes.staticDuration",
        }
        payload = {
            "origin": {"location": {"latLng": {"latitude": orig_lat, "longitude": orig_lon}}},
            "destination": {"location": {"latLng": {"latitude": dest_lat, "longitude": dest_lon}}},
            "travelMode": "DRIVE",
            "routingPreference": "TRAFFIC_AWARE",
        }
        res = requests.post(url, json=payload, headers=headers, timeout=10).json()["routes"][0]
        dist_km = res["distanceMeters"] / 1000.0
        static_min = int(res["staticDuration"].rstrip("s")) / 60.0
        live_min = int(res["duration"].rstrip("s")) / 60.0
        traffic_factor = round(max(1.0, live_min / static_min), 2)
        source = "Google Routes API (Live GPS Traffic)"
    else:
        url = f"http://router.project-osrm.org/route/v1/driving/{orig_lon},{orig_lat};{dest_lon},{dest_lat}?overview=false"
        res = requests.get(url, timeout=10).json()["routes"][0]
        dist_km = res["distance"] / 1000.0
        static_min = res["duration"] / 60.0
        live_min = static_min * traffic_factor * weather_factor
        source = "OpenStreetMap OSRM + Open-Meteo Live Weather"

    if preset_speed:
        speed_limit = float(preset_speed)
    else:
        avg_road_speed = dist_km / (static_min / 60.0)
        speed_limit = float(min(110.0, max(60.0, round(avg_road_speed + 10, -1))))

    return {
        "origin": orig_clean,
        "dest": dest_clean,
        "dist_km": dist_km,
        "speed_limit": speed_limit,
        "static_min": static_min,
        "live_min": live_min,
        "traffic_factor": traffic_factor,
        "traffic_status": traffic_label,
        "weather_factor": weather_factor,
        "weather_status": weather_label,
        "source": source,
    }

# ==============================================================================
# 3. AI MACHINE LEARNING ENGINE (RANDOM FOREST REGRESSOR)
# ==============================================================================
def train_ai_travel_model() -> dict:
    """Trains a Random Forest model on Malaysian expressway & federal road patterns."""
    np.random.seed(42)
    n_samples = 3000

    distances = np.random.uniform(10, 650, n_samples)
    speed_limits = np.random.choice([60, 80, 90, 110], n_samples, p=[0.15, 0.20, 0.25, 0.40])
    traffic_factors = np.random.uniform(1.0, 1.85, n_samples)
    weather_factors = np.random.choice([1.0, 1.15, 1.30], n_samples, p=[0.65, 0.25, 0.10])
    is_weekend_holiday = np.random.choice([0, 1], n_samples, p=[0.70, 0.30])
    r_and_r_stops = np.floor(distances / 150.0)

    base_min = (distances / speed_limits) * 60.0
    actual_min = (
        base_min * traffic_factors * weather_factors
        + (is_weekend_holiday * distances * 0.08)
        + (r_and_r_stops * 15.0)
        + np.random.normal(0, 5.0, n_samples)
    )

    feature_cols = [
        "distance_km",
        "speed_limit",
        "traffic_factor",
        "weather_factor",
        "is_weekend_holiday",
        "r_and_r_stops",
    ]
    X = pd.DataFrame({
        "distance_km": distances,
        "speed_limit": speed_limits,
        "traffic_factor": traffic_factors,
        "weather_factor": weather_factors,
        "is_weekend_holiday": is_weekend_holiday,
        "r_and_r_stops": r_and_r_stops,
    })

    X_train, X_test, y_train, y_test = train_test_split(X, actual_min, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    importances = dict(zip(feature_cols, model.feature_importances_))

    return {
        "model": model,
        "r2": r2_score(y_test, y_pred),
        "mae": mean_absolute_error(y_test, y_pred),
        "importances": importances,
    }


def recommend_best_departure(model, dist_km: float, speed_limit: float, weather_factor: float, is_wknd: int) -> dict:
    """Simulates departure windows using the AI model to find the fastest travel time."""
    windows = [
        (6.0,  "06:00 AM (Early Morning)"),
        (10.5, "10:30 AM (Post-Peak Morning)"),
        (15.0, "03:00 PM (Afternoon Window)"),
        (22.5, "10:30 PM (Late-Night Smooth Flow)"),
    ]
    best_label, best_min = "", float("inf")
    r_and_r = np.floor(dist_km / 150.0)

    for hr, label in windows:
        tf, _ = get_traffic_multiplier_by_hour(hr)
        df_sim = pd.DataFrame([{
            "distance_km": dist_km,
            "speed_limit": speed_limit,
            "traffic_factor": tf,
            "weather_factor": weather_factor,
            "is_weekend_holiday": is_wknd,
            "r_and_r_stops": r_and_r,
        }])
        pred = float(model.predict(df_sim)[0])
        if pred < best_min:
            best_min = pred
            best_label = label

    return {"best_window": best_label, "best_ai_min": best_min}


# ==============================================================================
# 4. FORM 4 MATHEMATICS ENGINE (CHAPTER 7: GRAPHS OF MOTION)
# ==============================================================================
def compute_form4_graphs_of_motion(dist_km: float, speed_limit_kmh: float) -> dict:
    """
    Computes exact Form 4 Graphs of Motion kinematics:
      - Stage 1 (0 -> t1): Uniform acceleration from rest (v0=0 to v1)
      - Stage 2 (t1 -> t2): Constant cruising speed (v2 = speed_limit)
      - Stage 3 (t2 -> t3): Deceleration approaching toll/exit (v2 -> v3=40 km/h)
      - Stage 4 (t3 -> t4): Final deceleration to stop (v3 -> v4=0 km/h)
    """
    v0 = 0.0
    v1 = min(90.0, speed_limit_kmh * 0.8)
    v2 = float(speed_limit_kmh)
    v3 = 40.0
    v4 = 0.0

    t1, t3, t4 = 0.25, 0.25, 0.25

    d1 = 0.5 * t1 * (v0 + v1)
    d3 = 0.5 * t3 * (v2 + v3)
    d4 = 0.5 * t4 * (v3 + v4)
    d2 = max(2.0, dist_km - (d1 + d3 + d4))
    t2 = d2 / v2

    total_dist = d1 + d2 + d3 + d4
    total_time_h = t1 + t2 + t3 + t4
    total_time_min = total_time_h * 60.0
    avg_speed = total_dist / total_time_h

    accel_stage1 = (v1 - v0) / t1
    decel_stage3 = abs((v3 - v2) / t3)

    return {
        "t1": t1, "t2": t2, "t3": t3, "t4": t4,
        "v0": v0, "v1": v1, "v2": v2, "v3": v3, "v4": v4,
        "d1": d1, "d2": d2, "d3": d3, "d4": d4,
        "total_dist_km": total_dist,
        "total_time_h": total_time_h,
        "total_time_min": total_time_min,
        "avg_speed_kmh": avg_speed,
        "accel_stage1": accel_stage1,
        "decel_stage3": decel_stage3,
    }


# ==============================================================================
# 5. DUAL-PANEL VISUALIZATION ENGINE (MATPLOTLIB)
# ==============================================================================
def plot_motion_and_ai_graphs(route_title: str, m: dict, live_min: float, ai_min: float, run_id: int):
    """Generates a side-by-side Speed-Time (v-t) and Distance-Time (s-t) graph."""
    filename = f"malaysia_travel_plot_{run_id}.png"
    t_pts = np.array([0, m["t1"], m["t1"] + m["t2"], m["t1"] + m["t2"] + m["t3"], m["total_time_h"]])
    v_pts = np.array([m["v0"], m["v1"], m["v2"], m["v3"], m["v4"]])
    s_pts = np.array([0, m["d1"], m["d1"] + m["d2"], m["d1"] + m["d2"] + m["d3"], m["total_dist_km"]])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(f"UTHM BNR28402 AI Smart Travel Planner | {route_title}", fontsize=13, fontweight="bold")

    # Panel 1: Speed-Time
    ax1.plot(t_pts, v_pts, marker="o", color="#005b96", linewidth=2.5, label="Speed Profile v(t)")
    ax1.fill_between(t_pts, v_pts, color="#6497b1", alpha=0.25, label=f"Area = Distance ({m['total_dist_km']:.1f} km)")
    ax1.annotate(f"Cruising: {m['v2']:.0f} km/h", xy=(m["t1"] + m["t2"]/2, m["v2"]),
                 xytext=(m["t1"] + m["t2"]/2, m["v2"] - 18), ha="center", fontweight="bold", color="#003f6c")
    ax1.set_title("1. Speed-Time (v-t) Graph [Area = Distance]", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Time, t (hours)")
    ax1.set_ylabel("Speed, v (km/h)")
    ax1.set_ylim(0, m["v2"] + 25)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="lower right")

    # Panel 2: Distance-Time
    ax2.plot(t_pts, s_pts, marker="s", color="#008060", linewidth=2.5, label="Ideal Physics Trajectory s(t)")
    ax2.axvline(m["total_time_h"], color="#555555", linestyle="--", linewidth=1.8,
                label=f"Form 4 Math ETA: {m['total_time_min']:.0f} mins")
    ax2.axvline(live_min / 60.0, color="#e69f00", linestyle="-.", linewidth=1.8,
                label=f"Live Road API ETA: {live_min:.0f} mins")
    ax2.axvline(ai_min / 60.0, color="#d55e00", linestyle="-", linewidth=2.2,
                label=f"AI Smart ETA (+R&R): {ai_min:.0f} mins")

    ax2.set_title("2. Distance-Time (s-t) Graph [Math vs Live vs AI]", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Time, t (hours)")
    ax2.set_ylabel("Cumulative Distance, s (km)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(filename, dpi=200)
    plt.close(fig)

    if IN_NOTEBOOK:
        display(Image(filename))
    return filename


# ==============================================================================
# 6. FORMATTED REPORT PRINTER
# ==============================================================================
def print_journey_report(route_data: dict, math_res: dict, ai_min: float, advice: dict, toll_rm: float, now_dt: datetime.datetime):
    """Prints a structured, presentation-ready journey summary."""
    delay_min = ai_min - math_res["total_time_min"]
    litres_needed = route_data["dist_km"] / 13.5
    budi95_cost = litres_needed * BUDI95_SUBSIDISED_RM
    unsub_cost = litres_needed * RON95_UNSUBSIDISED_RM

    print("\n" + "=" * 80)
    print(f"  JOURNEY REPORT : {route_data['origin'].upper()}  --->  {route_data['dest'].upper()}")
    print("=" * 80)
    print(f"  Timestamp (MYT)  : {now_dt.strftime('%Y-%m-%d %H:%M:%S')} ({'Weekend/Holiday' if now_dt.weekday() >= 4 else 'Weekday'})")
    print(f"  Data Engine      : {route_data['source']}")
    print(f"  Road Distance    : {route_data['dist_km']:.1f} km  |  Speed Limit : {route_data['speed_limit']:.0f} km/h")
    print(f"  Live Traffic     : {route_data['traffic_status']} ({route_data['traffic_factor']}x)")
    print(f"  Live Weather     : {route_data['weather_status']} ({route_data['weather_factor']}x)")
    print("-" * 80)
    print("  [A] FORM 4 MATHEMATICS (CHAPTER 7: GRAPHS OF MOTION)")
    print(f"      * Stage 1 Acceleration Gradient (a = dv/dt) : +{math_res['accel_stage1']:.2f} km/h²")
    print(f"      * Stage 3 Deceleration Gradient (a = dv/dt) : -{math_res['decel_stage3']:.2f} km/h²")
    print(f"      * Area Under v-t Graph (Total Distance)     : {math_res['total_dist_km']:.1f} km")
    print(f"      * Theoretical Average Speed (v_avg = s/t)   : {math_res['avg_speed_kmh']:.2f} km/h")
    print(f"      * Ideal Physics Duration                    : {math_res['total_time_min']:.1f} mins ({math_res['total_time_h']:.2f} hrs)")
    print("-" * 80)
    print("  [B] REAL-TIME API & AI MACHINE LEARNING PREDICTIONS")
    print(f"      * Live API Road Time (Current Traffic/Rain) : {route_data['live_min']:.1f} mins ({route_data['live_min']/60:.2f} hrs)")
    print(f"      * AI Smart Predicted ETA (+R&R & Weekend)   : {ai_min:.1f} mins ({ai_min/60:.2f} hrs)")
    print(f"      * Total Real-World Delay vs Ideal Physics   : +{delay_min:.1f} mins")
    print("-" * 80)
    print("  [C] SMART TRAVEL ADVISOR & FUEL/TOLL ESTIMATOR")
    print(f"      * Optimal AI Departure Window : {advice['best_window']} (~{advice['best_ai_min']:.0f} mins)")
    print(f"      * Est. Fuel (BUDI95 @ RM1.99) : RM {budi95_cost:.2f}  (Unsubsidised @ RM3.42: RM {unsub_cost:.2f})")
    print(f"      * Est. Expressway Toll        : RM {toll_rm:.2f}")
    print("=" * 80)


if __name__ == "__main__":
    # Automated demonstration of preset routes without requiring interactive input()
    print("Initializing demonstration of Malaysian Highway Corridors...")
    ai_bundle = train_ai_travel_model()
    model = ai_bundle["model"]
    print(f"AI Random Forest model successfully trained. R² score: {ai_bundle['r2']:.4f}\n")

    now_dt = datetime.datetime.now(MY_TZ)
    demo_selections = [1, 3] # Kuala Lumpur -> Penang, and Panchor -> Kuala Lumpur

    for run_idx, key in enumerate(demo_selections, 1):
        sel = MALAYSIA_ROUTES[key]
        print(f"[DEMO RUN #{run_idx}] Evaluating: {sel['origin']} to {sel['dest']}")
        try:
            route_data = fetch_malaysia_route(sel["origin"], sel["dest"], now_dt, preset_speed=sel["speed_limit"])
            math_res = compute_form4_graphs_of_motion(route_data["dist_km"], route_data["speed_limit"])

            is_wknd = 1 if now_dt.weekday() >= 4 else 0
            r_stops = np.floor(route_data["dist_km"] / 150.0)
            
            ai_input = pd.DataFrame([{
                "distance_km": route_data["dist_km"],
                "speed_limit": route_data["speed_limit"],
                "traffic_factor": route_data["traffic_factor"],
                "weather_factor": route_data["weather_factor"],
                "is_weekend_holiday": is_wknd,
                "r_and_r_stops": r_stops
            }])

            ai_min = float(model.predict(ai_input)[0])
            advice = recommend_best_departure(model, route_data["dist_km"], route_data["speed_limit"], route_data["weather_factor"], is_wknd)
            
            print_journey_report(route_data, math_res, ai_min, advice, sel["toll_rm"], now_dt)
            plot_motion_and_ai_graphs(f"{route_data['origin']} to {route_data['dest']}", math_res, route_data["live_min"], ai_min, run_idx)
        except Exception as e:
            print(f"Error processing route {sel['origin']} -> {sel['dest']}: {e}")
