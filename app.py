"""
NEMESIS — Multi-Camera Vehicle Tracker (Part 1 Streamlit Prototype)
Covers Roadmap Steps 2–5: Setup + Web UI + Real YOLOv8/EasyOCR + 2-Camera Matching.
"""

from pathlib import Path
import pandas as pd
import streamlit as st

from core.demo_data import get_demo_scenario

SAMPLE_CAM1 = Path("sample_data/cam1_junction_a.mp4")
SAMPLE_CAM2 = Path("sample_data/cam2_junction_b.mp4")

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title="NEMESIS — 2-Camera Vehicle Tracker",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle modern dashboard styling
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
        color: #f8fafc;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0;
        color: #f8fafc;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #cbd5e1;
        margin: 0.35rem 0 0 0;
    }
    .badge {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: rgba(34, 197, 94, 0.18);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.45);
        margin-bottom: 0.4rem;
    }
    .route-box {
        background: #0f172a;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.1rem 1.4rem;
        margin: 0.75rem 0 1.25rem 0;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        color: #f8fafc;
    }
    .route-node {
        background: #1e293b;
        border: 1px solid #475569;
        border-radius: 10px;
        padding: 0.65rem 1rem;
        min-width: 170px;
        text-align: center;
    }
    .route-node strong {
        display: block;
        color: #f8fafc;
        font-size: 0.95rem;
    }
    .route-node span {
        color: #94a3b8;
        font-size: 0.8rem;
    }
    .route-line {
        flex: 1;
        text-align: center;
        border-bottom: 3px dashed #22c55e;
        padding-bottom: 0.45rem;
        color: #4ade80;
        font-weight: 600;
        font-size: 0.88rem;
    }
    .match-banner {
        background: rgba(22, 163, 74, 0.12);
        border: 1px solid rgba(34, 197, 94, 0.45);
        border-radius: 12px;
        padding: 0.9rem 1.2rem;
        margin-bottom: 1rem;
    }
    .warn-banner {
        background: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.45);
        border-radius: 12px;
        padding: 0.9rem 1.2rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _save_upload(uploaded_file, prefix: str) -> Path:
    suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
    dest = UPLOAD_DIR / f"{prefix}_latest{suffix}"
    dest.write_bytes(uploaded_file.getbuffer())
    return dest


@st.cache_resource(show_spinner="Loading YOLOv8n + License Plate Detector + EasyOCR...")
def _get_cached_models_v2():
    from core.pipeline import load_models

    return load_models("yolov8n.pt", "models/license_plate_detector.pt")


def _encode_crop(crop_bgr) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".png", crop_bgr)
    return buf.tobytes() if ok else b""


# Sidebar Controls
with st.sidebar:
    st.header("⚙️ Controls")
    mode = st.radio(
        "Input Mode",
        ["Upload Your Videos", "Sample Demo Mode"],
        help="Upload 2 real videos to run YOLOv8 + EasyOCR, or pick Sample Demo Mode for instant preview.",
    )

    st.divider()
    st.subheader("Camera Setup")
    cam1_label = st.text_input("Camera 1 Name", value="CAM-01 · Junction A")
    cam2_label = st.text_input("Camera 2 Name", value="CAM-02 · Junction B")
    distance_m = st.number_input(
        "Road Distance Between Cameras (m)",
        min_value=50,
        max_value=10000,
        value=420,
        step=10,
    )

    st.divider()
    st.subheader("Match Weights (Fusion)")
    plate_weight = st.slider("Partial Plate Similarity Weight", 0.0, 1.0, 0.60, 0.05)
    color_weight = round(1.0 - plate_weight, 2)
    st.caption(f"Car Color Similarity Weight: **{color_weight:.2f}**")

    st.divider()
    st.subheader("Part 1 Roadmap (50%)")
    st.markdown(
        """
        - ✅ Step 1: Collect 2 short `.mp4` clips
        - ✅ Step 2: Project setup & packages
        - ✅ Step 3: Streamlit Web UI
        - ✅ Step 4: YOLOv8 + EasyOCR wiring
        - ✅ Step 5: Live 2-camera matching
        - ⬜ Step 6: Final demo polish
        """
    )

# Hero Header
st.markdown(
    """
    <div class="hero-card">
        <div class="badge">PART 1 PROTOTYPE • 50% MILESTONE</div>
        <h1 class="hero-title">🚘 NEMESIS — Multi-Camera Vehicle Tracker</h1>
        <p class="hero-sub">
            Detect vehicles with <strong>YOLOv8</strong>, read full or partial plates with <strong>EasyOCR</strong>,
            and match the same vehicle across two camera footages using Levenshtein similarity + HSV color matching.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_track, tab_plan = st.tabs(["🎥 Track Across 2 Cameras", "📋 Synopsis Split (50% / 50%)"])

with tab_track:
    if mode == "Sample Demo Mode":
        scenario = get_demo_scenario(
            plate_weight=plate_weight,
            color_weight=color_weight,
            distance_m=int(distance_m),
        )

        col1, col2 = st.columns(2, gap="medium")
        with col1:
            st.subheader(f"📹 {cam1_label}")
            st.image(scenario["cam1_frame"], use_container_width=True)
        with col2:
            st.subheader(f"📹 {cam2_label}")
            st.image(scenario["cam2_frame"], use_container_width=True)

        track_clicked = st.button(
            "🔍 Track Vehicle Across Cameras",
            type="primary",
            use_container_width=True,
            key="demo_track_btn",
        )

        if track_clicked or "demo_shown" not in st.session_state:
            st.session_state["demo_shown"] = True

        if st.session_state.get("demo_shown"):
            best = scenario["best"]
            st.markdown(
                f"""
                <div class="match-banner">
                    <strong>✅ MATCH FOUND — Vehicle {best['vehicle_id']}</strong><br>
                    <span>{best['note']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Overall Match Score", f"{best['fusion_score']}%")
            m2.metric("Plate Similarity", f"{best['plate_sim']}%")
            m3.metric("Color Similarity", f"{best['color_sim']}%")
            m4.metric("Est. Avg Speed", f"{scenario['avg_speed_kmh']} km/h")

            st.markdown(
                f"""
                <div class="route-box">
                    <div class="route-node">
                        <strong>{cam1_label}</strong>
                        <span>Seen at {best['cam1_time']} • {best['cam1_plate']}</span>
                    </div>
                    <div class="route-line">
                        {scenario['distance_m']} m &nbsp;•&nbsp; {best['travel_sec']} sec &nbsp;➔
                    </div>
                    <div class="route-node">
                        <strong>{cam2_label}</strong>
                        <span>Seen at {best['cam2_time']} • {best['cam2_plate']}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.subheader("Matched Vehicle Crop Comparison")
            c1, c2, c3 = st.columns([1, 1, 1.3], gap="medium")
            with c1:
                st.image(scenario["cam1_crop"], use_container_width=True)
            with c2:
                st.image(scenario["cam2_crop"], use_container_width=True)
            with c3:
                st.info(
                    f"**Partial OCR Comparison (Demo)**\n\n"
                    f"- Camera 1 Read: `{best['cam1_plate']}`\n"
                    f"- Camera 2 Read: `{best['cam2_plate']}` *(degraded)*\n"
                    f"- Vehicle Color: **{best['color_name']}**\n"
                    f"- Fusion Formula: `{plate_weight:.2f} × Plate + {color_weight:.2f} × Color`"
                )

            st.subheader("Candidate Matching Table")
            df = pd.DataFrame(
                [
                    {
                        "Vehicle ID": c["vehicle_id"],
                        "Cam 1 Plate": c["cam1_plate"],
                        "Cam 2 Plate": c["cam2_plate"],
                        "Plate Match (%)": c["plate_sim"],
                        "Color Match (%)": c["color_sim"],
                        "Fusion Score (%)": c["fusion_score"],
                        "Time Gap (s)": c["travel_sec"],
                        "Status": "✅ MATCH" if idx == 0 else "Rejected",
                    }
                    for idx, c in enumerate(scenario["candidates"])
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)

    else:
        st.caption(
            "Upload two short traffic clips (5–30 s works best on CPU), or use the built-in sample clips below. "
            "The AI will detect cars with **YOLOv8**, read license plates with **EasyOCR**, and match the same car across both cameras."
        )

        has_builtin_samples = SAMPLE_CAM1.exists() and SAMPLE_CAM2.exists()
        use_sample_clips = False
        if has_builtin_samples:
            use_sample_clips = st.checkbox(
                "📂 Use built-in real sample clips (`cam1_junction_a.mp4` & `cam2_junction_b.mp4`)",
                value=True,
                help="Derived from real public highway ANPR footage with slightly shifted framing & exposure to simulate 2 cameras.",
            )

        col1, col2 = st.columns(2, gap="medium")
        if use_sample_clips:
            path1_ready, path2_ready = SAMPLE_CAM1, SAMPLE_CAM2
            with col1:
                st.subheader(f"📹 {cam1_label}")
                st.video(str(SAMPLE_CAM1))
                st.caption("Built-in sample: `sample_data/cam1_junction_a.mp4` (8s)")
            with col2:
                st.subheader(f"📹 {cam2_label}")
                st.video(str(SAMPLE_CAM2))
                st.caption("Built-in sample: `sample_data/cam2_junction_b.mp4` (8s, shifted angle/lighting)")
        else:
            path1_ready, path2_ready = None, None
            with col1:
                st.subheader(f"📹 {cam1_label}")
                file_cam1 = st.file_uploader(
                    "Upload Camera 1 footage",
                    type=["mp4", "avi", "mov", "mkv"],
                    key="cam1_upload",
                )
                if file_cam1 is not None:
                    st.video(file_cam1)
            with col2:
                st.subheader(f"📹 {cam2_label}")
                file_cam2 = st.file_uploader(
                    "Upload Camera 2 footage",
                    type=["mp4", "avi", "mov", "mkv"],
                    key="cam2_upload",
                )
                if file_cam2 is not None:
                    st.video(file_cam2)

        with st.expander("🛠️ AI Scan Settings (defaults work well on laptops)", expanded=False):
            s1, s2, s3, s4 = st.columns(4)
            max_samples = s1.slider("Sampled Frames / Video", 6, 30, 12, 2)
            conf_thresh = s2.slider("YOLO Confidence", 0.20, 0.75, 0.35, 0.05)
            max_vehicles = s3.slider("Max Vehicles / Cam", 2, 10, 5, 1)
            min_match = s4.slider("Match Threshold (%)", 25, 80, 40, 5)

        if st.button("🔍 Track Vehicle Across Cameras", type="primary", use_container_width=True, key="live_track_btn"):
            if use_sample_clips:
                path1, path2 = path1_ready, path2_ready
            elif file_cam1 is None or file_cam2 is None:
                path1, path2 = None, None
                st.warning("Please upload **both** Camera 1 and Camera 2 videos first (or check the built-in sample clips box).")
            else:
                path1 = _save_upload(file_cam1, "cam1")
                path2 = _save_upload(file_cam2, "cam2")

            if path1 is not None and path2 is not None:

                try:
                    from core.pipeline import analyze_video

                    yolo_model, plate_model, ocr_reader = _get_cached_models_v2()
                    prog = st.progress(0.0, text="Starting AI pipeline...")

                    cam1_data = analyze_video(
                        path1,
                        cam_prefix="C1",
                        cam_label=cam1_label,
                        yolo_model=yolo_model,
                        ocr_reader=ocr_reader,
                        plate_model=plate_model,
                        max_samples=max_samples,
                        conf_threshold=conf_thresh,
                        max_vehicles=max_vehicles,
                        progress_cb=lambda p, m: prog.progress(min(0.49, p * 0.49), text=m),
                    )
                    cam2_data = analyze_video(
                        path2,
                        cam_prefix="C2",
                        cam_label=cam2_label,
                        yolo_model=yolo_model,
                        ocr_reader=ocr_reader,
                        plate_model=plate_model,
                        max_samples=max_samples,
                        conf_threshold=conf_thresh,
                        max_vehicles=max_vehicles,
                        progress_cb=lambda p, m: prog.progress(min(1.0, 0.50 + p * 0.50), text=m),
                    )
                    prog.progress(1.0, text="Matching vehicles across cameras...")
                    st.session_state["live_cam1_data"] = cam1_data
                    st.session_state["live_cam2_data"] = cam2_data
                    prog.empty()
                except Exception as exc:
                    st.error(f"Processing failed: {exc}")

        # Always re-score live when slider changes without re-running YOLO/OCR
        if "live_cam1_data" in st.session_state and "live_cam2_data" in st.session_state:
            from core.pipeline import match_vehicles_across_cameras

            res = match_vehicles_across_cameras(
                st.session_state["live_cam1_data"],
                st.session_state["live_cam2_data"],
                plate_weight=plate_weight,
                color_weight=color_weight,
                distance_m=int(distance_m),
                min_match_threshold=float(min_match),
            )

            st.divider()
            best = res["best"]
            if best is None:
                st.warning(
                    f"No cross-camera pair could be formed "
                    f"(Cam 1 vehicles found: **{res['cam1_count']}**, Cam 2 vehicles found: **{res['cam2_count']}**). "
                    "Try lowering **YOLO Confidence** or uploading clips where cars are clearly visible."
                )
                o1, o2 = st.columns(2)
                if res["cam1_overview_png"]:
                    o1.image(res["cam1_overview_png"], caption=cam1_label, use_container_width=True)
                if res["cam2_overview_png"]:
                    o2.image(res["cam2_overview_png"], caption=cam2_label, use_container_width=True)
            else:
                if best["is_match"]:
                    st.markdown(
                        f"""
                        <div class="match-banner">
                            <strong>✅ MATCH FOUND — {best['cam1_id']} ↔ {best['cam2_id']} ({best['fusion_score']}%)</strong><br>
                            <span>Method: {best['mode_note']} • Vehicle Type: {best['vehicle_type']}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="warn-banner">
                            <strong>⚠️ LOW-CONFIDENCE BEST PAIR — {best['cam1_id']} ↔ {best['cam2_id']} ({best['fusion_score']}%)</strong><br>
                            <span>Below match threshold ({min_match}%). Method: {best['mode_note']}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Overall Match Score", f"{best['fusion_score']}%")
                m2.metric("Plate Similarity", f"{best['plate_sim']}%")
                m3.metric("Color Similarity", f"{best['color_sim']}%")
                m4.metric(
                    "Clip Time Gap",
                    f"{best['time_gap_sec']} s",
                    help="Difference between sharpest frame timestamps across the two uploaded clips.",
                )

                speed_txt = f"~{best['avg_speed_kmh']} km/h" if best["avg_speed_kmh"] is not None else "same timestamp"
                st.markdown(
                    f"""
                    <div class="route-box">
                        <div class="route-node">
                            <strong>{cam1_label}</strong>
                            <span>t={best['cam1_time']} • {best['cam1_plate']}</span>
                        </div>
                        <div class="route-line">
                            {res['distance_m']} m &nbsp;•&nbsp; Δ{best['time_gap_sec']}s ({speed_txt}) &nbsp;➔
                        </div>
                        <div class="route-node">
                            <strong>{cam2_label}</strong>
                            <span>t={best['cam2_time']} • {best['cam2_plate']}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.subheader("Annotated Cross-Camera Frames")
                f1, f2 = st.columns(2, gap="medium")
                with f1:
                    st.image(res["cam1_match_png"], caption=f"{cam1_label} — {best['cam1_id']}", use_container_width=True)
                with f2:
                    st.image(res["cam2_match_png"], caption=f"{cam2_label} — {best['cam2_id']}", use_container_width=True)

                st.subheader("Matched Vehicle Crop Comparison")
                c1, c2, c3 = st.columns([1, 1, 1.3], gap="medium")
                with c1:
                    st.image(res["cam1_crop_png"], caption=f"{best['cam1_id']} Crop", use_container_width=True)
                with c2:
                    st.image(res["cam2_crop_png"], caption=f"{best['cam2_id']} Crop", use_container_width=True)
                with c3:
                    st.info(
                        f"**OCR & Visual Details**\n\n"
                        f"- Cam 1 OCR: `{best['cam1_plate']}` ({best['cam1_plate_conf']}% conf)\n"
                        f"- Cam 2 OCR: `{best['cam2_plate']}` ({best['cam2_plate_conf']}% conf)\n"
                        f"- Colors: **{best['cam1_track'].color_name}** vs **{best['cam2_track'].color_name}**\n"
                        f"- Mode: *{best['mode_note']}*"
                    )
                    pc1, pc2 = st.columns(2)
                    if best["cam1_track"].plate_crop_bgr is not None:
                        pc1.image(
                            _encode_crop(best["cam1_track"].plate_crop_bgr),
                            caption=f"Cam 1 Plate Box ({best['cam1_track'].plate_det_conf}%)",
                            use_container_width=True,
                        )
                    if best["cam2_track"].plate_crop_bgr is not None:
                        pc2.image(
                            _encode_crop(best["cam2_track"].plate_crop_bgr),
                            caption=f"Cam 2 Plate Box ({best['cam2_track'].plate_det_conf}%)",
                            use_container_width=True,
                        )

                st.subheader("Candidate Matching Table")
                df = pd.DataFrame(
                    [
                        {
                            "Cam 1 ID": c["cam1_id"],
                            "Cam 2 ID": c["cam2_id"],
                            "Type": c["vehicle_type"],
                            "Cam 1 Plate": c["cam1_plate"],
                            "Cam 2 Plate": c["cam2_plate"],
                            "Plate (%)": c["plate_sim"],
                            "Color (%)": c["color_sim"],
                            "Fusion (%)": c["fusion_score"],
                            "Mode": c["mode_note"],
                            "Status": "✅ MATCH" if (idx == 0 and c["is_match"]) else "Candidate",
                        }
                        for idx, c in enumerate(res["candidates"])
                    ]
                )
                st.dataframe(df, use_container_width=True, hide_index=True)

                with st.expander(
                    f"🔎 View All Detected Vehicles (Cam 1: {res['cam1_count']}, Cam 2: {res['cam2_count']})",
                    expanded=False,
                ):
                    g1, g2 = st.columns(2)
                    with g1:
                        st.markdown(f"**{cam1_label}**")
                        for tr in st.session_state["live_cam1_data"]["tracks"]:
                            st.image(
                                _encode_crop(tr.best_crop_bgr),
                                caption=(
                                    f"{tr.track_id} • {tr.vehicle_type} • {tr.color_name} • "
                                    f"Plate: {tr.plate_text or 'UNREADABLE'} ({tr.plate_conf}%)"
                                ),
                                width=240,
                            )
                    with g2:
                        st.markdown(f"**{cam2_label}**")
                        for tr in st.session_state["live_cam2_data"]["tracks"]:
                            st.image(
                                _encode_crop(tr.best_crop_bgr),
                                caption=(
                                    f"{tr.track_id} • {tr.vehicle_type} • {tr.color_name} • "
                                    f"Plate: {tr.plate_text or 'UNREADABLE'} ({tr.plate_conf}%)"
                                ),
                                width=240,
                            )

with tab_plan:
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.subheader("✅ Part 1 — Prototype (Now • 50%)")
        st.markdown(
            """
            1. **Streamlit Web Dashboard** — upload 2 videos, sliders, route view *(Done)*
            2. **Sample Demo Mode** — synthetic CCTV preview & fusion scorer *(Done)*
            3. **YOLOv8 Car Detection** — pre-trained vehicle detection *(Done)*
            4. **EasyOCR Partial Plate Reading** — extract plate text & conf *(Done)*
            5. **2-Camera Matching** — Levenshtein plate + HSV color fusion *(Done)*
            """
        )
    with col_b:
        st.subheader("🔬 Part 2 — Full Research System (Later • 50%)")
        st.markdown(
            """
            1. **Deep Visual Re-ID** — OSNet / ResNet50-IBN embeddings
            2. **Intra-Camera DeepSORT** — full multi-object tracking
            3. **Spatio-Temporal Road Graph** — travel-time probability model
            4. **Dataset Benchmarking** — CityFlow & VeRi-776 evaluation
            5. **Ablation & Stress Tests** — blur/occlusion, Rank-1, mAP, IDF1
            """
        )
    st.divider()
    st.caption(
        "Team NEMESIS • RNS Institute of Technology • Innovation and Design Thinking Lab (BIDTP158)"
    )
