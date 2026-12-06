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

# ---------------------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="AI Smart Travel Planner | Malaysia",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Destination photographs are loaded from Unsplash.
# If an image is temporarily unavailable, the destination information remains visible.
DESTINATIONS = [
    {
        "name": "Kuala Lumpur",
        "state": "Wilayah Persekutuan",
        "tag": "City & landmarks",
        "description": "Explore the Petronas Twin Towers, KLCC and the city's vibrant attractions.",
        "image": "https://images.unsplash.com/photo-1596422846543-75c6fc197f07?auto=format&fit=crop&w=1000&q=85",
        "search": "Kuala Lumpur, Malaysia",
    },
    {
        "name": "Penang",
        "state": "Pulau Pinang",
        "tag": "Heritage & food",
        "description": "Discover George Town's heritage streets, street art and famous local food.",
        "image": "https://images.unsplash.com/photo-1518005020951-eccb494ad742?auto=format&fit=crop&w=1000&q=85",
        "search": "George Town, Penang, Malaysia",
    },
    {
        "name": "Langkawi",
        "state": "Kedah",
        "tag": "Island escape",
        "description": "Enjoy island scenery, beaches, cable-car views and coastal experiences.",
        "image": "https://images.unsplash.com/photo-1518837695005-2083093ee35b?auto=format&fit=crop&w=1000&q=85",
        "search": "Langkawi, Kedah, Malaysia",
    },
    {
        "name": "Melaka",
        "state": "Melaka",
        "tag": "Culture & history",
        "description": "Visit historic buildings, riverside attractions and colourful heritage areas.",
        "image": "https://images.unsplash.com/photo-1511818966892-d7d671e672a2?auto=format&fit=crop&w=1000&q=85",
        "search": "Melaka, Malaysia",
    },
    {
        "name": "Sabah",
        "state": "Sabah",
        "tag": "Nature & adventure",
        "description": "Experience mountain scenery, islands and the natural beauty of East Malaysia.",
        "image": "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?auto=format&fit=crop&w=1000&q=85",
        "search": "Kota Kinabalu, Sabah, Malaysia",
    },
    {
        "name": "Sarawak",
        "state": "Sarawak",
        "tag": "Rainforest & culture",
        "description": "Explore Kuching, local culture and the landscapes of Borneo.",
        "image": "https://images.unsplash.com/photo-1448375240586-882707db888b?auto=format&fit=crop&w=1000&q=85",
        "search": "Kuching, Sarawak, Malaysia",
    },
]

# ---------------------------------------------------------------------
# CUSTOM DASHBOARD DESIGN
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --navy: #102a43;
        --teal: #087e8b;
        --mint: #dff5ef;
        --ink: #183247;
        --muted: #667b8b;
        --paper: #f4f8fb;
    }
    .stApp {
        background: linear-gradient(145deg, #f4f8fb 0%, #edf5f5 55%, #f7f9fc 100%);
        font-family: 'DM Sans', sans-serif;
    }
    .block-container {max-width: 1420px; padding-top: 1.4rem; padding-bottom: 3rem;}
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #102a43 0%, #164e63 100%);
    }
    [data-testid="stSidebar"] * {color: #f4fbff !important;}
    [data-testid="stSidebar"] .stRadio label {padding: 5px 0;}
    .hero {
        padding: 2.2rem 2.3rem;
        border-radius: 26px;
        color: white;
        background:
          linear-gradient(90deg, rgba(8,32,52,.94), rgba(8,65,78,.72)),
          url('https://images.unsplash.com/photo-1596422846543-75c6fc197f07?auto=format&fit=crop&w=1800&q=90');
        background-size: cover;
        background-position: center 48%;
        box-shadow: 0 16px 40px rgba(16,42,67,.16);
        margin-bottom: 1.2rem;
    }
    .hero-kicker {
        color: #a9eee0; text-transform: uppercase; letter-spacing: 2px;
        font-size: .75rem; font-weight: 800; margin-bottom: .7rem;
    }
    .hero h1 {
        color: white; font-family: 'Manrope', sans-serif; font-weight: 800;
        font-size: clamp(2rem, 4vw, 3.25rem); line-height: 1.08;
        margin: 0 0 .8rem 0;
    }
    .hero p {color: #edf8fb; font-size: 1.02rem; max-width: 760px; margin: 0;}
    .section-kicker {
        color: #087e8b; font-weight: 800; text-transform: uppercase;
        letter-spacing: 1.6px; font-size: .72rem; margin-bottom: .25rem;
    }
    .section-title {
        color: #102a43; font-family: 'Manrope', sans-serif;
        font-weight: 800; font-size: 1.65rem; margin: 0 0 .3rem 0;
    }
    .section-subtitle {color: #667b8b; margin-bottom: 1rem;}
    .info-strip {
        background: white; border: 1px solid #e1ebf0; border-radius: 16px;
        padding: 14px 17px; color: #365064; margin: .6rem 0 1rem 0;
    }
    .destination-name {font-family: 'Manrope', sans-serif; font-weight: 800; color: #102a43;}
    .destination-meta {color: #087e8b; font-size: .78rem; font-weight: 800; text-transform: uppercase; letter-spacing: .7px;}
    .metric-note {color: #667b8b; font-size: .82rem;}
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e1ebf0; border-radius: 16px;
        padding: 14px 16px; box-shadow: 0 5px 18px rgba(16,42,67,.04);
    }
    div[data-testid="stMetricLabel"] {color: #667b8b;}
    div[data-testid="stMetricValue"] {color: #102a43; font-weight: 800;}
    .stButton > button, .stFormSubmitButton > button {
        border-radius: 12px; font-weight: 700; min-height: 2.8rem;
    }
    .stTabs [data-baseweb="tab-list"] {gap: 8px;}
    .stTabs [data-baseweb="tab"] {border-radius: 10px 10px 0 0; padding: 10px 16px;}
    .footer-note {color:#708392; font-size:.8rem; text-align:center; padding:1.2rem 0;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# MODEL
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Preparing the Random Forest travel model...")
def load_ai_model():
    return train_ai_travel_model()

try:
    ai_bundle = load_ai_model()
    model = ai_bundle["model"]
except Exception as exc:
    st.error(f"The AI model could not be loaded: {exc}")
    st.stop()

if "journey_history" not in st.session_state:
    st.session_state.journey_history = []

# ---------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧭 Malaysia Explorer")
    st.caption("UTHM BNR28402 · AI Travel Project")
    page = st.radio(
        "DASHBOARD MENU",
        ["Overview", "Plan a Journey", "Explore Destinations", "My Journey History"],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("**Your travel assistant**")
    st.write("Plan routes between Malaysian towns, cities and landmarks.")
    st.caption("Route: OpenStreetMap OSRM · Weather: Open-Meteo")
    st.caption("Without a Google Routes API key, traffic is estimated from time-of-day patterns.")
    st.divider()
    st.markdown("**Learning focus**")
    st.write("Form 4 Mathematics — Chapter 7: Graphs of Motion")
    st.write("Artificial Intelligence — Random Forest Regression")

# ---------------------------------------------------------------------
# REUSABLE DESTINATION CARDS
# ---------------------------------------------------------------------
def show_destination_cards(items):
    columns = st.columns(3, gap="large")
    for index, destination in enumerate(items):
        with columns[index % 3]:
            with st.container(border=True):
                st.image(destination["image"], use_container_width=True)
                st.markdown(
                    f'<div class="destination-meta">{destination["state"]} · {destination["tag"]}</div>'
                    f'<div class="destination-name">{destination["name"]}</div>',
                    unsafe_allow_html=True,
                )
                st.write(destination["description"])
                st.link_button(
                    "Explore on Google Maps ↗",
                    "https://www.google.com/maps/search/?api=1&query="
                    + destination["search"].replace(" ", "+").replace(",", "%2C"),
                    use_container_width=True,
                )

# ---------------------------------------------------------------------
# OVERVIEW PAGE
# ---------------------------------------------------------------------
if page == "Overview":
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">Discover Malaysia · Travel smarter</div>
          <h1>Your next journey<br>starts here.</h1>
          <p>Explore destinations across Malaysia, calculate road journeys and compare
          Form 4 motion mathematics with AI-powered travel-time predictions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-kicker">Your dashboard</div><div class="section-title">Plan, explore and compare</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">A travel dashboard that combines destination discovery, route information and AI learning.</div>', unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Malaysia coverage", "All states")
    m2.metric("Preset corridors", f"{len(MALAYSIA_ROUTES)}")
    m3.metric("AI method", "Random Forest")
    m4.metric("Math topic", "Graphs of Motion")

    st.markdown("### 🌴 Featured destinations")
    st.markdown("Choose a destination to discover more, or open its map.")
    show_destination_cards(DESTINATIONS)

    st.markdown("### ⚙️ What this planner calculates")
    feature_cols = st.columns(3)
    feature_cols[0].info("**Road journey**\n\nRoad distance and estimated route duration from the routing service.")
    feature_cols[1].info("**Form 4 mathematics**\n\nSpeed–time and distance–time graphs using the project's motion model.")
    feature_cols[2].info("**AI prediction**\n\nRandom Forest travel-time prediction and a recommended departure window.")

# ---------------------------------------------------------------------
# PLAN A JOURNEY PAGE
# ---------------------------------------------------------------------
elif page == "Plan a Journey":
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">Route calculator · AI prediction</div>
          <h1>Plan your journey.</h1>
          <p>Enter any Malaysian starting point and destination. Search again whenever you want to compare another trip.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-kicker">Journey details</div><div class="section-title">Where would you like to go?</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Select a preset corridor or enter your own Malaysian locations.</div>', unsafe_allow_html=True)

    route_options = {"Custom locations — enter any places in Malaysia": None}
    for key, route_data in MALAYSIA_ROUTES.items():
        route_options[f"{route_data['origin']}  →  {route_data['dest']}"] = key

    selected_route = st.selectbox(
        "Choose a route (optional)",
        list(route_options.keys()),
        key="selected_route_dashboard",
    )
    preset_key = route_options[selected_route]

    with st.form("journey_form_dashboard", clear_on_submit=False):
        col_a, col_b = st.columns(2)
        if preset_key is None:
            origin = col_a.text_input("📍 Starting location", placeholder="Example: Muar, Johor")
            destination = col_b.text_input("🏁 Destination", placeholder="Example: Kuala Lumpur")
            speed_override = None
            st.caption("You can enter Malaysian cities, towns, districts or landmarks.")
        else:
            preset = MALAYSIA_ROUTES[preset_key]
            origin = col_a.text_input("📍 Starting location", value=preset["origin"])
            destination = col_b.text_input("🏁 Destination", value=preset["dest"])
            speed_override = preset["speed_limit"]
            st.caption(
                f"Route corridor: {preset['corridor']} · Preset toll reference: RM {preset['toll_rm']:.2f}"
            )
        submitted = st.form_submit_button(
            "🧭 Calculate my journey",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        if not origin.strip() or not destination.strip():
            st.warning("Please enter both a starting location and a destination.")
        elif origin.strip().casefold() == destination.strip().casefold():
            st.warning("Please enter two different locations.")
        else:
            now_dt = datetime.datetime.now(MY_TZ)
            with st.spinner("Finding your route, checking destination weather and calculating the AI prediction..."):
                try:
                    route = fetch_malaysia_route(
                        origin.strip(), destination.strip(), now_dt,
                        preset_speed=speed_override,
                    )
                    motion = compute_form4_graphs_of_motion(
                        route["dist_km"], route["speed_limit"]
                    )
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
                    advice = recommend_best_departure(
                        model, route["dist_km"], route["speed_limit"],
                        route["weather_factor"], is_weekend,
                    )
                    toll = MALAYSIA_ROUTES[preset_key]["toll_rm"] if preset_key is not None else None

                    st.session_state.current_journey = {
                        "route": route,
                        "motion": motion,
                        "ai_minutes": ai_minutes,
                        "advice": advice,
                        "toll": toll,
                        "timestamp": now_dt.strftime("%d %b %Y, %I:%M %p MYT"),
                        "model_r2": ai_bundle["r2"],
                        "model_mae": ai_bundle["mae"],
                    }
                    st.session_state.journey_history.append({
                        "Route": f"{route['origin']} → {route['dest']}",
                        "Distance (km)": round(route["dist_km"], 1),
                        "Math ETA (min)": round(motion["total_time_min"], 1),
                        "Live ETA (min)": round(route["live_min"], 1),
                        "AI ETA (min)": round(ai_minutes, 1),
                        "Date": now_dt.strftime("%d %b %Y %I:%M %p"),
                    })
                    st.success("Your journey has been calculated.")
                except Exception as exc:
                    st.error(
                        "Unable to calculate this journey. Check the spelling of both locations "
                        f"and try again. Technical details: {exc}"
                    )

    if "current_journey" in st.session_state:
        result = st.session_state.current_journey
        route = result["route"]
        motion = result["motion"]

        st.divider()
        st.markdown(
            f'<div class="section-kicker">Your route result</div>'
            f'<div class="section-title">{route["origin"]} → {route["dest"]}</div>',
            unsafe_allow_html=True,
        )
        st.caption(f"Calculated: {result['timestamp']} · Data source: {route['source']}")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Road distance", f"{route['dist_km']:.1f} km")
        k2.metric("Form 4 Math ETA", f"{motion['total_time_min']:.1f} min")
        k3.metric("Route ETA estimate", f"{route['live_min']:.1f} min")
        k4.metric("AI predicted ETA", f"{result['ai_minutes']:.1f} min")

        st.markdown("### 🌦️ Travel conditions and AI advice")
        info1, info2, info3 = st.columns(3)
        with info1:
            st.markdown("**Traffic estimate**")
            st.write(route["traffic_status"])
            st.metric("Traffic multiplier", f"{route['traffic_factor']:.2f}×")
        with info2:
            st.markdown("**Destination weather**")
            st.write(route["weather_status"])
            st.metric("Weather multiplier", f"{route['weather_factor']:.2f}×")
        with info3:
            st.markdown("**Recommended departure**")
            st.success(result["advice"]["best_window"])
            st.metric("AI duration for this window", f"{result['advice']['best_ai_min']:.1f} min")

        st.markdown("### 📘 Form 4 Mathematics and AI model")
        math1, math2, math3, math4 = st.columns(4)
        math1.metric("Assumed speed", f"{route['speed_limit']:.0f} km/h")
        math2.metric("Average speed", f"{motion['avg_speed_kmh']:.2f} km/h")
        math3.metric("Acceleration gradient", f"{motion['accel_stage1']:.2f} km/h²")
        math4.metric("Deceleration gradient", f"−{motion['decel_stage3']:.2f} km/h²")

        st.caption(
            f"Random Forest evaluation on the project's generated synthetic dataset: "
            f"R² = {result['model_r2']:.3f} · MAE = {result['model_mae']:.2f} minutes."
        )
        if result["toll"] is None:
            st.info("Toll estimate is not calculated for custom routes.")
        else:
            st.info(f"Preset toll reference from the project route list: RM {result['toll']:.2f}.")

        st.markdown("### 📈 Graphs of Motion")
        t = np.array([
            0,
            motion["t1"],
            motion["t1"] + motion["t2"],
            motion["t1"] + motion["t2"] + motion["t3"],
            motion["total_time_h"],
        ])
        v = np.array([motion["v0"], motion["v1"], motion["v2"], motion["v3"], motion["v4"]])
        s = np.array([
            0,
            motion["d1"],
            motion["d1"] + motion["d2"],
            motion["d1"] + motion["d2"] + motion["d3"],
            motion["total_dist_km"],
        ])

        graph1, graph2 = st.columns(2)
        with graph1:
            fig1, ax1 = plt.subplots(figsize=(7, 4))
            ax1.plot(t, v, marker="o", linewidth=2.5)
            ax1.fill_between(t, v, alpha=0.16)
            ax1.set_title("Speed–Time Graph")
            ax1.set_xlabel("Time (hours)")
            ax1.set_ylabel("Speed (km/h)")
            ax1.grid(True, alpha=0.25)
            st.pyplot(fig1, use_container_width=True)
            plt.close(fig1)
        with graph2:
            fig2, ax2 = plt.subplots(figsize=(7, 4))
            ax2.plot(t, s, marker="o", linewidth=2.5, label="Ideal motion")
            ax2.axvline(motion["total_time_h"], linestyle="--", label="Math ETA")
            ax2.axvline(route["live_min"] / 60, linestyle="-.", label="Route ETA")
            ax2.axvline(result["ai_minutes"] / 60, linestyle=":", linewidth=2, label="AI ETA")
            ax2.set_title("Distance–Time Graph and ETA")
            ax2.set_xlabel("Time (hours)")
            ax2.set_ylabel("Distance (km)")
            ax2.grid(True, alpha=0.25)
            ax2.legend(fontsize=8)
            st.pyplot(fig2, use_container_width=True)
            plt.close(fig2)

        with st.expander("🔍 View AI model feature importance"):
            importance_df = pd.DataFrame({
                "Feature": list(ai_bundle["importances"].keys()),
                "Importance": list(ai_bundle["importances"].values()),
            }).sort_values("Importance", ascending=False)
            st.bar_chart(importance_df.set_index("Feature"))

        with st.expander("🗺️ Open this route in Google Maps"):
            maps_query = f"{route['origin']} to {route['dest']}".replace(" ", "+")
            st.link_button(
                "View route map ↗",
                f"https://www.google.com/maps/dir/?api=1&origin={route['origin'].replace(' ', '+')}&destination={route['dest'].replace(' ', '+')}",
            )

# ---------------------------------------------------------------------
# DESTINATION DISCOVERY PAGE
# ---------------------------------------------------------------------
elif page == "Explore Destinations":
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">Explore Malaysia</div>
          <h1>Find a place<br>worth travelling for.</h1>
          <p>Browse destination information cards and open a map to explore each location.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    selected_region = st.selectbox(
        "Filter destinations by region",
        ["All destinations", "Peninsular Malaysia", "East Malaysia"],
    )
    if selected_region == "Peninsular Malaysia":
        visible = DESTINATIONS[:4]
    elif selected_region == "East Malaysia":
        visible = DESTINATIONS[4:]
    else:
        visible = DESTINATIONS
    show_destination_cards(visible)

# ---------------------------------------------------------------------
# JOURNEY HISTORY PAGE
# ---------------------------------------------------------------------
elif page == "My Journey History":
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">Your saved session activity</div>
          <h1>Journey history.</h1>
          <p>Review the routes you have calculated during this browser session.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.session_state.journey_history:
        history_df = pd.DataFrame(st.session_state.journey_history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)
        st.markdown("### Compare AI and mathematical travel times")
        chart_df = history_df.set_index("Route")[["Math ETA (min)", "Live ETA (min)", "AI ETA (min)"]]
        st.bar_chart(chart_df)
        if st.button("Clear journey history", type="secondary"):
            st.session_state.journey_history = []
            st.session_state.pop("current_journey", None)
            st.success("Journey history cleared.")
            st.rerun()
    else:
        st.info("No journeys have been calculated in this session yet. Open **Plan a Journey** to begin.")

# ---------------------------------------------------------------------
# FOOTER / IMPORTANT PROJECT NOTES
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="footer-note">
      UTHM BNR28402 · AI Smart Travel Planner Around Malaysia<br>
      Educational project combining Form 4 Graphs of Motion and Random Forest Regression.
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(
    "Project limitation: the Random Forest model is trained on simulated data generated by the project code. "
    "Without a Google Routes API key, the route service supplies road distance/base duration while traffic is "
    "estimated from time-of-day patterns. Destination photographs require an internet connection."
)
