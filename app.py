import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from travel_engine import (
    MY_TZ,
    MALAYSIA_ROUTES,
    train_ai_travel_model,
    fetch_malaysia_route,
    compute_form4_graphs_of_motion,
    recommend_best_departure,
)

st.set_page_config(page_title="AI Smart Travel Planner Malaysia", page_icon="🧭", layout="wide")

st.markdown("""
<style>
.stApp {background: linear-gradient(135deg, #f5f8fc 0%, #edf4f7 100%);}
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {padding: 1.7rem 2rem; border-radius: 20px; background: linear-gradient(115deg,#102a43,#176b87); color: white; margin-bottom: 1.2rem;}
.hero h1 {color:white; margin:0; font-size:2.2rem;}
.hero p {color:#e5f4fa; margin:.45rem 0 0 0;}
.small-note {color:#526777; font-size:.9rem;}
</style>
<div class="hero">
<h1>🧭 AI Smart Travel Planner Around Malaysia</h1>
<p>Plan your journey, compare Form 4 motion mathematics with AI travel-time predictions, and explore routes across Malaysia.</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Training the Random Forest model...")
def load_ai_model():
    return train_ai_travel_model()

with st.sidebar:
    st.header("About this planner")
    st.write("Enter any Malaysian starting point and destination. You can run as many searches as you like during this session.")
    st.caption("Routing: OpenStreetMap OSRM. Weather: Open-Meteo. Traffic factor: time-of-day estimate unless a Google Routes API key is configured.")
    st.divider()
    st.write("**Project:** UTHM BNR28402")
    st.write("**Mathematics:** Form 4 – Graphs of Motion")

try:
    ai_bundle = load_ai_model()
    model = ai_bundle["model"]
except Exception as exc:
    st.error(f"The AI model could not be loaded: {exc}")
    st.stop()

if "journey_history" not in st.session_state:
    st.session_state.journey_history = []

st.subheader("Plan a journey")
route_options = {"Custom locations (enter any places in Malaysia)": None}
for key, route in MALAYSIA_ROUTES.items():
    route_options[f"{route['origin']} → {route['dest']}"] = key

selected_route = st.selectbox("Optional: choose a preset route, or select custom locations", list(route_options.keys()))
preset_key = route_options[selected_route]

with st.form("journey_form"):
    c1, c2 = st.columns(2)
    if preset_key is None:
        origin = c1.text_input("Starting location", placeholder="e.g. Muar, Johor")
        destination = c2.text_input("Destination", placeholder="e.g. Kuala Lumpur")
        speed_override = None
    else:
        preset = MALAYSIA_ROUTES[preset_key]
        origin = c1.text_input("Starting location", value=preset["origin"])
        destination = c2.text_input("Destination", value=preset["dest"])
        speed_override = preset["speed_limit"]
        st.caption(f"Preset corridor: {preset['corridor']} · Listed toll estimate: RM {preset['toll_rm']:.2f}")
    submitted = st.form_submit_button("Calculate my journey", type="primary", use_container_width=True)

if submitted:
    if not origin.strip() or not destination.strip():
        st.warning("Please enter both a starting location and a destination.")
    elif origin.strip().casefold() == destination.strip().casefold():
        st.warning("Please enter two different locations.")
    else:
        now_dt = datetime.datetime.now(MY_TZ)
        with st.spinner("Finding the route, checking destination weather, and calculating AI predictions..."):
            try:
                route = fetch_malaysia_route(origin.strip(), destination.strip(), now_dt, preset_speed=speed_override)
                motion = compute_form4_graphs_of_motion(route["dist_km"], route["speed_limit"])
                is_weekend = 1 if now_dt.weekday() >= 4 else 0
                rest_stops = np.floor(route["dist_km"] / 150.0)
                ai_input = pd.DataFrame([{
                    "distance_km": route["dist_km"],
                    "speed_limit": route["speed_limit"],
                    "traffic_factor": route["traffic_factor"],
                    "weather_factor": route["weather_factor"],
                    "is_weekend_holiday": is_weekend,
                    "r_and_r_stops": rest_stops,
                }])
                ai_minutes = float(model.predict(ai_input)[0])
                advice = recommend_best_departure(model, route["dist_km"], route["speed_limit"], route["weather_factor"], is_weekend)
                toll = MALAYSIA_ROUTES[preset_key]["toll_rm"] if preset_key is not None else None
                st.session_state.current_journey = {
                    "route": route, "motion": motion, "ai_minutes": ai_minutes,
                    "advice": advice, "toll": toll, "timestamp": now_dt.strftime("%d %b %Y, %I:%M %p MYT")
                }
                st.session_state.journey_history.append({
                    "Route": f"{route['origin']} → {route['dest']}",
                    "Distance (km)": round(route["dist_km"], 1),
                    "Math ETA (min)": round(motion["total_time_min"], 1),
                    "Live ETA (min)": round(route["live_min"], 1),
                    "AI ETA (min)": round(ai_minutes, 1),
                })
            except Exception as exc:
                st.error(f"Unable to calculate this journey. Check the place names and try again. Details: {exc}")

if "current_journey" in st.session_state:
    result = st.session_state.current_journey
    route, motion = result["route"], result["motion"]
    st.divider()
    st.subheader(f"{route['origin']}  →  {route['dest']}")
    st.caption(f"Calculated: {result['timestamp']} · Data source: {route['source']}")
    a,b,c,d = st.columns(4)
    a.metric("Road distance", f"{route['dist_km']:.1f} km")
    b.metric("Form 4 Math ETA", f"{motion['total_time_min']:.1f} min")
    c.metric("Live route ETA", f"{route['live_min']:.1f} min")
    d.metric("AI predicted ETA", f"{result['ai_minutes']:.1f} min")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Live travel conditions")
        st.write(f"**Traffic estimate:** {route['traffic_status']} ({route['traffic_factor']}×)")
        st.write(f"**Destination weather:** {route['weather_status']} ({route['weather_factor']}×)")
        st.write(f"**Assumed speed limit:** {route['speed_limit']:.0f} km/h")
        st.write(f"**Recommended departure:** {result['advice']['best_window']}")
        st.write(f"**Predicted time for that window:** {result['advice']['best_ai_min']:.1f} minutes")
        if result["toll"] is None:
            st.write("**Toll estimate:** Not available for custom routes")
        else:
            st.write(f"**Preset toll estimate:** RM {result['toll']:.2f}")
    with right:
        st.markdown("#### Form 4 mathematics")
        st.write(f"Average speed: **{motion['avg_speed_kmh']:.2f} km/h**")
        st.write(f"Acceleration gradient: **{motion['accel_stage1']:.2f} km/h²**")
        st.write(f"Deceleration gradient: **−{motion['decel_stage3']:.2f} km/h²**")
        st.write(f"AI model R²: **{ai_bundle['r2']:.3f}** · MAE: **{ai_bundle['mae']:.2f} min**")

    t = np.array([0, motion["t1"], motion["t1"]+motion["t2"], motion["t1"]+motion["t2"]+motion["t3"], motion["total_time_h"]])
    v = np.array([motion["v0"], motion["v1"], motion["v2"], motion["v3"], motion["v4"]])
    s = np.array([0, motion["d1"], motion["d1"]+motion["d2"], motion["d1"]+motion["d2"]+motion["d3"], motion["total_dist_km"]])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.suptitle("Form 4 Graphs of Motion and Journey-Time Comparison")
    ax1.plot(t, v, marker="o", linewidth=2)
    ax1.fill_between(t, v, alpha=.18)
    ax1.set_title("Speed–Time Graph")
    ax1.set_xlabel("Time (hours)"); ax1.set_ylabel("Speed (km/h)"); ax1.grid(True, alpha=.3)
    ax2.plot(t, s, marker="o", linewidth=2, label="Ideal motion distance")
    ax2.axvline(motion["total_time_h"], linestyle="--", label="Math ETA")
    ax2.axvline(route["live_min"]/60, linestyle="-.", label="Live ETA")
    ax2.axvline(result["ai_minutes"]/60, linestyle=":", linewidth=2, label="AI ETA")
    ax2.set_title("Distance–Time Graph and ETA")
    ax2.set_xlabel("Time (hours)"); ax2.set_ylabel("Distance (km)"); ax2.grid(True, alpha=.3); ax2.legend(fontsize=8)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    with st.expander("View AI model feature importance"):
        importance_df = pd.DataFrame({"Feature": list(ai_bundle["importances"].keys()), "Importance": list(ai_bundle["importances"].values())}).sort_values("Importance", ascending=False)
        st.bar_chart(importance_df.set_index("Feature"))

if st.session_state.journey_history:
    st.divider()
    st.subheader("Your journey search history")
    st.dataframe(pd.DataFrame(st.session_state.journey_history), use_container_width=True, hide_index=True)
    if st.button("Clear journey history"):
        st.session_state.journey_history = []
        if "current_journey" in st.session_state:
            del st.session_state.current_journey
        st.rerun()

st.divider()
st.caption("Note: The Random Forest model is trained on simulated data generated by the project code. Without a Google Routes API key, traffic is estimated from time-of-day patterns rather than measured live traffic.")
