import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
import time
from pathlib import Path

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sistem Deteksi Helm Safety",
    page_icon="⛑️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .main-header h1 { color: #e94560; font-size: 2.2rem; margin: 0; }
    .main-header p  { color: #a8b2d8; margin: 0.5rem 0 0; font-size: 1rem; }

    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }
    .metric-card .label { color: #a8b2d8; font-size: 0.85rem; margin-bottom: 0.3rem; }
    .metric-card .value { font-size: 2rem; font-weight: 700; }
    .metric-card .value.green  { color: #00d4aa; }
    .metric-card .value.red    { color: #e94560; }
    .metric-card .value.yellow { color: #ffd166; }
    .metric-card .value.blue   { color: #6cb4f5; }

    .status-safe    { background: #00d4aa22; border: 1px solid #00d4aa; border-radius: 8px;
                      padding: 0.5rem 1rem; color: #00d4aa; font-weight: 600; }
    .status-danger  { background: #e9456022; border: 1px solid #e94560; border-radius: 8px;
                      padding: 0.5rem 1rem; color: #e94560; font-weight: 600; }
    .status-warning { background: #ffd16622; border: 1px solid #ffd166; border-radius: 8px;
                      padding: 0.5rem 1rem; color: #ffd166; font-weight: 600; }

    .info-box {
        background: #16213e;
        border-left: 4px solid #e94560;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        color: #a8b2d8;
    }
    .stButton > button {
        background: linear-gradient(135deg, #e94560, #c23152);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
        width: 100%;
        transition: all 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; transform: translateY(-1px); }

    .sidebar .stSelectbox label,
    .sidebar .stSlider label { color: #a8b2d8 !important; }

    div[data-testid="stSidebarContent"] {
        background: linear-gradient(180deg, #1a1a2e, #0f3460);
    }
</style>
""", unsafe_allow_html=True)

# ─── Header ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>⛑️ Sistem Deteksi Kepatuhan Helm Safety</h1>
    <p>Real-Time Safety Helmet Compliance Detection · YOLOv8 · Computer Vision</p>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Konfigurasi Model")

    model_path = st.text_input(
        "Path Model (best.pt)",
        value="best.pt",
        help="Masukkan path ke file best.pt hasil training YOLOv8 Anda",
    )
    upload_model = st.file_uploader(
        "Atau Upload File Model (.pt)",
        type=["pt"],
        help="Upload file best.pt dari hasil training",
    )

    st.markdown("---")
    st.markdown("### 🎯 Parameter Deteksi")
    confidence = st.slider("Confidence Threshold", 0.1, 1.0, 0.5, 0.05)
    iou_thresh  = st.slider("IoU Threshold",        0.1, 1.0, 0.45, 0.05)

    st.markdown("---")
    st.markdown("### 📋 Informasi Kelas")
    st.markdown("""
    <div class="info-box">
        🟢 <b>Helmet</b> – Pekerja memakai helm<br>
        🔴 <b>No Helmet</b> – Pekerja TIDAK memakai helm<br>
        🔵 <b>Person</b> – Terdeteksi sebagai orang
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### ℹ️ Tentang")
    st.markdown("""
    <div class="info-box">
        Sistem ini mendeteksi kepatuhan penggunaan helm keselamatan
        secara real-time menggunakan model <b>YOLOv8s</b> yang telah
        dilatih pada dataset <i>Hard Hat Workers</i>.
    </div>
    """, unsafe_allow_html=True)

# ─── Model Loading ───────────────────────────────────────────────────────────
@st.cache_resource
def load_model(path):
    from ultralytics import YOLO
    return YOLO(path)

def get_model():
    """Try to load model; return None if not available."""
    # Priority 1: uploaded file
    if upload_model is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pt") as tmp:
            tmp.write(upload_model.read())
            tmp_path = tmp.name
        try:
            return load_model(tmp_path), None
        except Exception as e:
            return None, str(e)

    # Priority 2: path text input
    if os.path.exists(model_path):
        try:
            return load_model(model_path), None
        except Exception as e:
            return None, str(e)

    return None, "Model belum dimuat."

model, model_error = get_model()

# ─── Class Config ────────────────────────────────────────────────────────────
# Default class names for Hard Hat Workers dataset
DEFAULT_CLASSES = {0: "Helmet", 1: "NO-Helmet", 2: "Person"}
CLASS_COLORS = {
    "Helmet":    (0, 212, 170),   # green-teal
    "NO-Helmet": (233, 69,  96),  # red
    "Person":    (108, 180, 245), # blue
}

def get_class_names(mdl):
    if mdl is None:
        return DEFAULT_CLASSES
    return mdl.names if hasattr(mdl, "names") else DEFAULT_CLASSES

# ─── Detection Logic ─────────────────────────────────────────────────────────
def run_inference(mdl, frame_bgr, conf, iou):
    results = mdl(frame_bgr, conf=conf, iou=iou, verbose=False)
    return results[0]

def draw_detections(frame_bgr, result, class_names):
    annotated = frame_bgr.copy()
    helmets    = 0
    no_helmets = 0
    persons    = 0

    boxes = result.boxes
    if boxes is not None and len(boxes):
        for box in boxes:
            cls_id = int(box.cls[0])
            conf_v = float(box.conf[0])
            label  = class_names.get(cls_id, f"Class {cls_id}")
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color  = CLASS_COLORS.get(label, (200, 200, 200))

            # Count
            if "no" in label.lower() or "no-" in label.lower():
                no_helmets += 1
            elif "helmet" in label.lower():
                helmets += 1
            elif "person" in label.lower():
                persons += 1

            # Box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Label background
            text = f"{label} {conf_v:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(annotated, text, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    return annotated, helmets, no_helmets, persons

def compliance_rate(helmets, no_helmets):
    total = helmets + no_helmets
    if total == 0:
        return None
    return (helmets / total) * 100

def status_badge(rate):
    if rate is None:
        return '<span class="status-warning">⚠️ Tidak Ada Pekerja Terdeteksi</span>'
    if rate >= 80:
        return f'<span class="status-safe">✅ AMAN — Kepatuhan {rate:.1f}%</span>'
    if rate >= 50:
        return f'<span class="status-warning">⚠️ WASPADA — Kepatuhan {rate:.1f}%</span>'
    return f'<span class="status-danger">🚨 BAHAYA — Kepatuhan {rate:.1f}%</span>'

# ─── Metric Row ──────────────────────────────────────────────────────────────
def show_metrics(helmets, no_helmets, persons, rate):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">⛑️ Memakai Helm</div>
            <div class="value green">{helmets}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">🚫 Tanpa Helm</div>
            <div class="value red">{no_helmets}</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">👷 Total Pekerja</div>
            <div class="value blue">{helmets + no_helmets}</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        rate_str = f"{rate:.1f}%" if rate is not None else "N/A"
        color    = "green" if rate and rate >= 80 else ("yellow" if rate and rate >= 50 else "red")
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">📊 Tingkat Kepatuhan</div>
            <div class="value {color}">{rate_str}</div>
        </div>""", unsafe_allow_html=True)

# ─── Demo Mode (no model) ────────────────────────────────────────────────────
def demo_placeholder(image_array):
    """Draw fake boxes on image for demo when model is not loaded."""
    img = image_array.copy()
    h, w = img.shape[:2]
    # Fake detections
    demos = [
        (int(w*0.1), int(h*0.1), int(w*0.35), int(h*0.7), "Helmet",    0.92),
        (int(w*0.5), int(h*0.05),int(w*0.8),  int(h*0.75),"NO-Helmet", 0.87),
    ]
    for x1, y1, x2, y2, label, conf_v in demos:
        color = CLASS_COLORS.get(label, (200,200,200))
        cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
        text = f"{label} {conf_v:.2f} [DEMO]"
        (tw,th),_ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img,(x1,y1-th-8),(x1+tw+4,y1),color,-1)
        cv2.putText(img, text,(x1+2,y1-4),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,0,0),1,cv2.LINE_AA)
    return img, 1, 1, 0

# ─── Tabs ────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🖼️ Upload Gambar", "🎥 Upload Video", "📷 Webcam Real-Time"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Image Upload
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### 📤 Upload Gambar untuk Deteksi")

    uploaded_image = st.file_uploader(
        "Pilih gambar (JPG / PNG / JPEG)",
        type=["jpg", "jpeg", "png"],
        key="img_upload",
    )

    if uploaded_image:
        pil_img   = Image.open(uploaded_image).convert("RGB")
        img_array = np.array(pil_img)
        img_bgr   = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        col_orig, col_det = st.columns(2)
        with col_orig:
            st.markdown("**🖼️ Gambar Original**")
            st.image(pil_img, use_container_width=True)

        with col_det:
            st.markdown("**🔍 Hasil Deteksi**")
            with st.spinner("Mendeteksi..."):
                if model:
                    result   = run_inference(model, img_bgr, confidence, iou_thresh)
                    names    = get_class_names(model)
                    ann, h_c, nh_c, p_c = draw_detections(img_bgr, result, names)
                else:
                    ann, h_c, nh_c, p_c = demo_placeholder(img_bgr)

                ann_rgb = cv2.cvtColor(ann, cv2.COLOR_BGR2RGB)
                st.image(ann_rgb, use_container_width=True)

        st.markdown("---")
        rate = compliance_rate(h_c, nh_c)
        show_metrics(h_c, nh_c, 0, rate)
        st.markdown(status_badge(rate), unsafe_allow_html=True)

        if model is None:
            st.warning("⚠️ Model belum dimuat. Hasil di atas adalah DEMO. Upload file `best.pt` di sidebar untuk deteksi nyata.")
    else:
        st.info("⬆️ Upload gambar untuk memulai deteksi.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Video Upload
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 🎥 Upload Video untuk Deteksi")

    uploaded_video = st.file_uploader(
        "Pilih video (MP4 / AVI / MOV)",
        type=["mp4", "avi", "mov"],
        key="vid_upload",
    )

    if uploaded_video:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_vid:
            tmp_vid.write(uploaded_video.read())
            vid_path = tmp_vid.name

        cap = cv2.VideoCapture(vid_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps          = cap.get(cv2.CAP_PROP_FPS) or 25
        cap.release()

        st.markdown(f"📹 Video dimuat: **{total_frames} frame** @ **{fps:.1f} FPS**")

        frame_skip = st.slider("Proses setiap N frame", 1, 10, 3,
                               help="Nilai lebih besar = lebih cepat tapi kurang halus")

        if st.button("▶️ Mulai Analisis Video"):
            cap      = cv2.VideoCapture(vid_path)
            stframe  = st.empty()
            progress = st.progress(0)
            metrics_placeholder = st.empty()

            names = get_class_names(model)
            total_h, total_nh = 0, 0
            frame_idx = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % frame_skip == 0:
                    if model:
                        result = run_inference(model, frame, confidence, iou_thresh)
                        ann, h_c, nh_c, p_c = draw_detections(frame, result, names)
                    else:
                        ann, h_c, nh_c, p_c = demo_placeholder(frame)

                    total_h  += h_c
                    total_nh += nh_c

                    ann_rgb = cv2.cvtColor(ann, cv2.COLOR_BGR2RGB)
                    stframe.image(ann_rgb, channels="RGB", use_container_width=True)

                    rate = compliance_rate(total_h, total_nh)
                    rate_str = f"{rate:.1f}%" if rate else "N/A"
                    with metrics_placeholder.container():
                        show_metrics(total_h, total_nh, 0, rate)

                progress.progress(min(frame_idx / max(total_frames, 1), 1.0))
                frame_idx += 1

            cap.release()
            os.unlink(vid_path)

            st.success("✅ Analisis video selesai!")
            st.markdown(status_badge(compliance_rate(total_h, total_nh)), unsafe_allow_html=True)

            if model is None:
                st.warning("⚠️ Model belum dimuat. Hasil di atas adalah DEMO.")
    else:
        st.info("⬆️ Upload video untuk memulai deteksi.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Webcam
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 📷 Deteksi Real-Time via Webcam")
    st.info("Fitur webcam membutuhkan akses kamera. Klik **Mulai Webcam** untuk memulai.")

    col_ctrl, col_info = st.columns([1, 2])
    with col_ctrl:
        start_cam = st.button("🟢 Mulai Webcam")
        stop_cam  = st.button("🔴 Stop Webcam")

    cam_frame = st.empty()
    cam_metrics = st.empty()
    cam_status  = st.empty()

    if "webcam_running" not in st.session_state:
        st.session_state.webcam_running = False

    if start_cam:
        st.session_state.webcam_running = True
    if stop_cam:
        st.session_state.webcam_running = False

    if st.session_state.webcam_running:
        cap   = cv2.VideoCapture(0)
        names = get_class_names(model)

        if not cap.isOpened():
            st.error("❌ Webcam tidak dapat diakses. Pastikan kamera terhubung dan izin diberikan.")
            st.session_state.webcam_running = False
        else:
            while st.session_state.webcam_running:
                ret, frame = cap.read()
                if not ret:
                    break

                if model:
                    result = run_inference(model, frame, confidence, iou_thresh)
                    ann, h_c, nh_c, p_c = draw_detections(frame, result, names)
                else:
                    ann, h_c, nh_c, p_c = demo_placeholder(frame)

                ann_rgb = cv2.cvtColor(ann, cv2.COLOR_BGR2RGB)
                cam_frame.image(ann_rgb, channels="RGB", use_container_width=True)

                rate = compliance_rate(h_c, nh_c)
                with cam_metrics.container():
                    show_metrics(h_c, nh_c, 0, rate)
                cam_status.markdown(status_badge(rate), unsafe_allow_html=True)

                time.sleep(0.03)  # ~30 FPS target

            cap.release()
    else:
        cam_frame.markdown("""
        <div style="background:#16213e; border-radius:12px; padding:4rem;
                    text-align:center; color:#a8b2d8; border:2px dashed #0f3460;">
            <div style="font-size:3rem;">📷</div>
            <div style="font-size:1.1rem; margin-top:1rem;">Webcam belum aktif</div>
            <div style="font-size:0.85rem; margin-top:0.5rem;">Klik "Mulai Webcam" untuk memulai</div>
        </div>
        """, unsafe_allow_html=True)

# ─── Footer ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#a8b2d8; font-size:0.85rem; padding:1rem;">
    ⛑️ <b>Sistem Deteksi Helm Safety</b> · Dibangun dengan YOLOv8 + Streamlit
    · Model: YOLOv8s trained on Hard Hat Workers Dataset
</div>
""", unsafe_allow_html=True)
