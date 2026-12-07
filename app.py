import os
import tempfile
import urllib.request

import cv2
import gfpgan
import insightface
import numpy as np
import onnxruntime  # noqa: F401
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Aether AI — Face Synthesizer",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Session State Initialization ---
_DEFAULTS = {
    "active_nav": "EDITOR",
    "active_tab": "Workspace",
    "creations": [],
    "last_result": None,
    "uploader_key": 0,
    "prop_engine": "Aether Ultra (High Fidelity)",
    "prop_skin": 85,
    "prop_detail": 60,
    "prop_lighting": True,
    "prop_gaze": False,
    "export_format": "PNG",
    "library_items": [],
    "selected_source": None,
    "selected_target": None,
    "pending_preset": None,
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

def _reset_project():
    """Reset workspace inputs, output, and properties to studio defaults."""
    st.session_state.last_result = None
    st.session_state.selected_source = None
    st.session_state.selected_target = None
    st.session_state.uploader_key += 1
    st.session_state.active_nav = "EDITOR"
    st.session_state.active_tab = "Workspace"
    st.session_state.prop_engine = "Aether Ultra (High Fidelity)"
    st.session_state.prop_skin = 85
    st.session_state.prop_detail = 60
    st.session_state.prop_lighting = True
    st.session_state.prop_gaze = False
    st.session_state.toast_msg = "Started a new project"


if st.session_state.get("toast_msg"):
    st.toast(st.session_state.pop("toast_msg"), icon="✨")

if st.session_state.pending_preset is not None:
    _p = st.session_state.pending_preset
    st.session_state.prop_engine = _p["engine"]
    st.session_state.prop_skin = _p["skin"]
    st.session_state.prop_detail = _p["detail"]
    st.session_state.prop_lighting = _p["lighting"]
    st.session_state.prop_gaze = _p["gaze"]
    st.session_state.pending_preset = None

# --- Studio Dark Theme CSS ---
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --bg-canvas: #0E1113;
        --bg-panel: #111517;
        --bg-card: #15191C;
        --bg-pill: #1C2226;
        --border-subtle: rgba(255, 255, 255, 0.08);
        --border-dashed: rgba(255, 255, 255, 0.16);
        --text-primary: #F0F6FC;
        --text-muted: #7D8892;
        --accent-cyan: #7CC8D4;
        --accent-cyan-hover: #91D5DF;
        --accent-teal: #2EA8B6;
    }

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        background-color: var(--bg-canvas) !important;
        color: var(--text-primary);
    }

    /* Hide default Streamlit chrome */
    #MainMenu, footer, header[data-testid="stHeader"],
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
    }

    .block-container {
        padding: 0.75rem 1.5rem 2rem 1.25rem !important;
        max-width: 100% !important;
    }

    /* Vertical dividers between studio columns */
    div[data-testid="stHorizontalBlock"].studio-shell > div[data-testid="stColumn"]:first-child {
        border-right: 1px solid var(--border-subtle);
        padding-right: 1.25rem;
        min-height: 88vh;
    }

    div[data-testid="stHorizontalBlock"].studio-shell > div[data-testid="stColumn"]:nth-child(3) {
        border-left: 1px solid var(--border-subtle);
        padding-left: 1.5rem;
        min-height: 88vh;
    }

    /* Brand Header */
    .brand-wrap {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 6px 8px 22px 8px;
    }
    .brand-icon {
        width: 36px;
        height: 36px;
        border-radius: 10px;
        background: radial-gradient(circle at 30% 30%, #244D55, #122328);
        border: 1px solid rgba(124, 200, 212, 0.25);
        display: flex;
        align-items: center;
        justify-content: center;
        color: var(--accent-cyan);
        font-size: 16px;
    }
    .brand-title {
        font-size: 15px;
        font-weight: 700;
        color: var(--text-primary);
        line-height: 1.2;
    }
    .brand-sub {
        font-size: 11px;
        color: var(--text-muted);
        margin-top: 2px;
    }

    /* Left Navigation Buttons */
    .nav-item div.stButton > button {
        width: 100%;
        justify-content: flex-start !important;
        text-align: left !important;
        background: transparent !important;
        color: var(--text-muted) !important;
        border: 1px solid transparent !important;
        border-radius: 999px !important;
        padding: 0.6rem 1rem !important;
        font-size: 12px !important;
        font-weight: 600 !important;
        letter-spacing: 0.06em !important;
        transition: all 0.18s ease !important;
        box-shadow: none !important;
    }
    .nav-item div.stButton > button:hover {
        background: rgba(255, 255, 255, 0.04) !important;
        color: var(--text-primary) !important;
    }
    .nav-item-active div.stButton > button {
        background: #1B2326 !important;
        color: var(--text-primary) !important;
        border: 1px solid rgba(124, 200, 212, 0.18) !important;
    }

    /* Top Header Bar */
    .top-bar-divider {
        border-bottom: 1px solid var(--border-subtle);
        margin-top: 0.35rem;
        margin-bottom: 1.75rem;
    }
    .top-tab div.stButton > button {
        background: transparent !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        border-radius: 0 !important;
        color: var(--text-muted) !important;
        font-size: 13px !important;
        font-weight: 500 !important;
        padding: 0.35rem 0.25rem 0.55rem 0.25rem !important;
        box-shadow: none !important;
    }
    .top-tab div.stButton > button:hover {
        color: var(--text-primary) !important;
    }
    .top-tab-active div.stButton > button {
        color: var(--text-primary) !important;
        border-bottom: 2px solid var(--accent-cyan) !important;
    }

    /* New Project Button */
    .st-key-new_project button,
    .new-project-btn div.stButton > button {
        background: var(--accent-cyan) !important;
        color: #0B1215 !important;
        border: none !important;
        border-radius: 999px !important;
        font-size: 12.5px !important;
        font-weight: 600 !important;
        padding: 0.4rem 1rem !important;
    }
    .st-key-new_project button:hover,
    .new-project-btn div.stButton > button:hover {
        background: var(--accent-cyan-hover) !important;
    }

    /* Center Stage Hero */
    .hero-title {
        text-align: center;
        font-size: 2.35rem;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.02em;
        margin: 0.25rem 0 0.35rem 0;
    }
    .hero-sub {
        text-align: center;
        font-size: 0.92rem;
        color: var(--text-muted);
        margin-bottom: 1.75rem;
    }

    /* Main Synthesizer Card */
    .synth-card {
        background: rgba(255, 255, 255, 0.015);
        border: 1px solid var(--border-subtle);
        border-radius: 24px;
        padding: 2.25rem 2rem 2rem 2rem;
        max-width: 780px;
        margin: 0 auto;
    }

    /* Styled File Uploaders: Source (Circle) & Target (Rounded Rect) */
    .source-drop [data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] {
        width: 185px !important;
        height: 185px !important;
        border-radius: 50% !important;
        border: 1.5px dashed var(--border-dashed) !important;
        background: rgba(255, 255, 255, 0.015) !important;
        margin: 0 auto !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
        padding: 1rem !important;
        transition: border-color 0.2s ease, background 0.2s ease;
    }
    .source-drop [data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--accent-cyan) !important;
        background: rgba(124, 200, 212, 0.04) !important;
    }

    .target-drop [data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] {
        width: 215px !important;
        height: 255px !important;
        border-radius: 22px !important;
        border: 1.5px dashed var(--border-dashed) !important;
        background: rgba(255, 255, 255, 0.015) !important;
        margin: 0 auto !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
        padding: 1.25rem !important;
        transition: border-color 0.2s ease, background 0.2s ease;
    }
    .target-drop [data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--accent-cyan) !important;
        background: rgba(124, 200, 212, 0.04) !important;
    }

    /* Clean up default Streamlit uploader inner text & button */
    [data-testid="stFileUploader"] label {
        display: none !important;
    }
    [data-testid="stFileUploaderDropzoneInstructions"] div span {
        font-size: 12px !important;
        color: var(--text-primary) !important;
        font-weight: 500 !important;
    }
    [data-testid="stFileUploaderDropzoneInstructions"] div small {
        display: none !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background: transparent !important;
        border: 1px solid rgba(255, 255, 255, 0.14) !important;
        color: var(--text-muted) !important;
        font-size: 11px !important;
        border-radius: 999px !important;
        padding: 0.2rem 0.7rem !important;
        margin-top: 6px !important;
    }

    .drop-title {
        text-align: center;
        font-size: 13px;
        font-weight: 500;
        color: var(--text-primary);
        margin-bottom: 0.5rem;
    }
    .pill-badge {
        display: inline-block;
        background: var(--bg-pill);
        border: 1px solid var(--border-subtle);
        color: #B4BEC8;
        font-size: 11.5px;
        font-weight: 500;
        padding: 0.28rem 0.9rem;
        border-radius: 999px;
        margin-top: 0.65rem;
    }
    .arrow-bridge {
        display: flex;
        align-items: center;
        justify-content: center;
        height: 230px;
        color: var(--text-muted);
        font-size: 20px;
    }

    /* Generate Output Primary CTA */
    .generate-cta div.stButton > button {
        background: var(--accent-cyan) !important;
        color: #0B1215 !important;
        border: none !important;
        border-radius: 999px !important;
        padding: 0.7rem 1.8rem !important;
        font-size: 14px !important;
        font-weight: 600 !important;
        box-shadow: 0 6px 24px rgba(124, 200, 212, 0.18) !important;
        transition: all 0.2s ease !important;
    }
    .generate-cta div.stButton > button:hover {
        background: var(--accent-cyan-hover) !important;
        transform: translateY(-1px);
    }

    /* Right Properties Panel */
    .prop-header {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 14.5px;
        font-weight: 600;
        color: var(--text-primary);
        padding-bottom: 1rem;
        border-bottom: 1px solid var(--border-subtle);
        margin-bottom: 1.25rem;
    }
    .prop-row-label {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 12.5px;
        color: #C9D1D9;
        margin-bottom: 0.35rem;
        margin-top: 0.85rem;
    }
    .prop-val {
        color: var(--accent-cyan);
        font-weight: 600;
        font-size: 12px;
    }
    .prop-section-title {
        font-size: 12.5px;
        font-weight: 500;
        color: var(--text-muted);
        margin-top: 1.5rem;
        margin-bottom: 0.75rem;
        padding-top: 1rem;
        border-top: 1px solid var(--border-subtle);
    }

    /* Selectbox & Slider polish */
    div[data-baseweb="select"] > div {
        background-color: #161B1E !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 999px !important;
        color: var(--text-primary) !important;
        font-size: 13px !important;
    }
    div[data-testid="stSlider"] {
        padding-top: 0 !important;
        padding-bottom: 0.5rem !important;
    }
    div[data-testid="stToggle"] {
        margin-bottom: 0.45rem;
    }

    /* Preview images */
    .preview-circle img {
        width: 130px !important;
        height: 130px !important;
        object-fit: cover !important;
        border-radius: 50% !important;
        border: 2px solid var(--accent-cyan) !important;
        display: block;
        margin: 0.5rem auto 0 auto;
    }
    .preview-rect img {
        width: 165px !important;
        height: 205px !important;
        object-fit: cover !important;
        border-radius: 16px !important;
        border: 2px solid var(--accent-cyan) !important;
        display: block;
        margin: 0.5rem auto 0 auto;
    }
</style>
""",
    unsafe_allow_html=True,
)


class Predictor:
    def __init__(self):
        self.setup()

    def setup(self):
        os.makedirs("models", exist_ok=True)
        gfpgan_path = os.path.join("models", "GFPGANv1.4.pth")
        swapper_path = os.path.join("models", "inswapper_128.onnx")

        if not os.path.exists(gfpgan_path):
            urllib.request.urlretrieve(
                "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
                gfpgan_path,
            )
        if not os.path.exists(swapper_path):
            urllib.request.urlretrieve(
                "https://huggingface.co/ashleykleynhans/inswapper/resolve/main/inswapper_128.onnx",
                swapper_path,
            )

        self.face_swapper = insightface.model_zoo.get_model(
            swapper_path, providers=["CPUExecutionProvider"]
        )
        self.face_enhancer = gfpgan.GFPGANer(model_path=gfpgan_path, upscale=1)
        self.face_analyser = insightface.app.FaceAnalysis(name="buffalo_s")
        self.face_analyser.prepare(ctx_id=0, det_size=(640, 640))

    def get_face(self, img_data):
        analysed = self.face_analyser.get(img_data)
        if not analysed:
            return None
        return max(
            analysed, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1])
        )

    @staticmethod
    def _match_lighting(target_bgr, swapped_bgr):
        """Align luminance statistics of swapped output to target frame."""
        t_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        s_lab = cv2.cvtColor(swapped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        t_mean, t_std = t_lab[:, :, 0].mean(), t_lab[:, :, 0].std() + 1e-6
        s_mean, s_std = s_lab[:, :, 0].mean(), s_lab[:, :, 0].std() + 1e-6

        s_lab[:, :, 0] = np.clip((s_lab[:, :, 0] - s_mean) * (t_std / s_std) + t_mean, 0, 255)
        return cv2.cvtColor(s_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    def predict(
        self,
        input_image_path,
        swap_image_path,
        engine="Aether Ultra (High Fidelity)",
        skin_tone_match=85,
        detail_preservation=60,
        lighting_sync=True,
        gaze_correction=False,
    ):
        try:
            frame = cv2.imread(input_image_path)
            swap_img_cv = cv2.imread(swap_image_path)

            source_face = self.get_face(swap_img_cv)
            if source_face is None:
                return None, "No face found in Source Face (Identity A)."

            target_face = self.get_face(frame)
            if target_face is None:
                return None, "No face found in Target Canvas (Destination)."

            result = self.face_swapper.get(frame, target_face, source_face, paste_back=True)

            if "Ultra" in engine and detail_preservation > 0:
                weight = float(np.clip(detail_preservation / 100.0, 0.0, 1.0))
                _, _, result = self.face_enhancer.enhance(
                    result, paste_back=True, weight=weight
                )

            if lighting_sync:
                result = self._match_lighting(frame, result)

            if skin_tone_match < 100:
                alpha = float(np.clip(skin_tone_match / 100.0, 0.25, 1.0))
                result = cv2.addWeighted(result, alpha, frame, 1.0 - alpha, 0)

            if gaze_correction:
                gaussian = cv2.GaussianBlur(result, (0, 0), 1.5)
                result = cv2.addWeighted(result, 1.15, gaussian, -0.15, 0)

            result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
            return result_rgb, None
        except Exception as e:
            return None, str(e)


@st.cache_resource
def get_predictor():
    return Predictor()


def save_bytes_to_temp(data, suffix=".png"):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(data)
            return tmp_file.name
    except Exception as e:
        st.error(f"Error saving file: {e}")
        return None


def encode_output_image(img_rgb, fmt="PNG"):
    ext = ".jpg" if fmt == "JPEG" else ".png"
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    ok, buffer = cv2.imencode(ext, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    return (buffer.tobytes(), f"synthesized_face{ext}", mime) if ok else (None, None, None)


def add_to_library(name, raw_bytes, role):
    """Store uploaded image in session library without duplicates."""
    if not any(item["name"] == name and item["role"] == role for item in st.session_state.library_items):
        st.session_state.library_items.append({"name": name, "bytes": raw_bytes, "role": role})


# --- 3-Column Studio Shell ---
left_col, center_col, right_col = st.columns([1.15, 4.3, 1.55], gap="large")

# Mark the outer horizontal block for vertical dividers
st.markdown(
    """
<script>
const blocks = window.parent.document.querySelectorAll('div[data-testid="stHorizontalBlock"]');
if (blocks.length > 0) blocks[0].classList.add('studio-shell');
</script>
""",
    unsafe_allow_html=True,
)

# === LEFT NAVIGATION RAIL ===
with left_col:
    st.markdown(
        """
        <div class="brand-wrap">
            <div class="brand-icon">❖</div>
            <div>
                <div class="brand-title">Aether AI</div>
                <div class="brand-sub">Studio Edition</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_items = [
        ("HOME", "⌂  HOME"),
        ("EDITOR", "◐  EDITOR"),
        ("LIBRARY", "⊞  LIBRARY"),
        ("CREATIONS", "❐  CREATIONS"),
        ("SETTINGS", "⚙  SETTINGS"),
    ]
    for key, label in nav_items:
        cls = "nav-item nav-item-active" if st.session_state.active_nav == key else "nav-item"
        st.markdown(f'<div class="{cls}">', unsafe_allow_html=True)
        if st.button(label, key=f"nav_{key}", use_container_width=True):
            st.session_state.active_nav = key
            st.session_state.active_tab = "Gallery" if key == "CREATIONS" else "Workspace"
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)



# === RIGHT PROPERTIES PANEL ===
with right_col:
    st.markdown(
        '<div class="prop-header"><span>⊹</span><span>Properties</span></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="prop-row-label"><span>Engine</span><span class="prop-val">v4.2</span></div>',
        unsafe_allow_html=True,
    )
    engine = st.selectbox(
        "Engine",
        ["Aether Ultra (High Fidelity)", "Aether Fast (InSwapper 128)"],
        key="prop_engine",
        label_visibility="collapsed",
    )

    skin_placeholder = st.empty()
    skin_tone_match = st.slider(
        "Skin Tone Match", 0, 100, key="prop_skin", label_visibility="collapsed"
    )
    skin_placeholder.markdown(
        f'<div class="prop-row-label"><span>Skin Tone Match</span><span class="prop-val">{skin_tone_match}%</span></div>',
        unsafe_allow_html=True,
    )

    detail_placeholder = st.empty()
    detail_preservation = st.slider(
        "Detail Preservation", 0, 100, key="prop_detail", label_visibility="collapsed"
    )
    detail_placeholder.markdown(
        f'<div class="prop-row-label"><span>Detail Preservation</span><span class="prop-val">{detail_preservation}%</span></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="prop-section-title">Enhancements</div>', unsafe_allow_html=True)
    lighting_sync = st.toggle("💡  Lighting Sync", key="prop_lighting")
    gaze_correction = st.toggle("👁  Gaze Correction", key="prop_gaze")


# === CENTER WORKSPACE ===
with center_col:
    # Top Header Bar
    t_col1, t_col2, t_col3, t_spacer, t_new = st.columns(
        [0.9, 0.9, 0.85, 2.65, 1.35]
    )
    for col, tab_name in [
        (t_col1, "Workspace"),
        (t_col2, "Templates"),
        (t_col3, "Gallery"),
    ]:
        with col:
            cls = (
                "top-tab top-tab-active"
                if st.session_state.active_tab == tab_name
                else "top-tab"
            )
            st.markdown(f'<div class="{cls}">', unsafe_allow_html=True)
            if st.button(tab_name, key=f"tab_{tab_name}"):
                st.session_state.active_tab = tab_name
                st.session_state.active_nav = "CREATIONS" if tab_name == "Gallery" else "EDITOR"
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

    with t_new:
        st.button(
            "＋ New Project",
            key="new_project",
            on_click=_reset_project,
            use_container_width=True,
        )

    st.markdown('<div class="top-bar-divider"></div>', unsafe_allow_html=True)

    # Route views cleanly
    if st.session_state.active_nav == "HOME":
        st.markdown('<h1 class="hero-title">Studio Overview</h1>', unsafe_allow_html=True)
        st.markdown(
            '<p class="hero-sub">Neural face synthesis workspace and session summary</p>',
            unsafe_allow_html=True,
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Outputs Generated", len(st.session_state.creations))
        m2.metric("Library Assets", len(st.session_state.library_items))
        m3.metric("Active Engine", "Ultra" if "Ultra" in engine else "Fast")

        st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)
        h_col1, h_col2 = st.columns(2)
        with h_col1:
            st.markdown('<div class="generate-cta">', unsafe_allow_html=True)
            if st.button("✦  Open Face Synthesizer", key="home_to_editor", use_container_width=True):
                st.session_state.active_nav = "EDITOR"
                st.session_state.active_tab = "Workspace"
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
        with h_col2:
            if st.button("⊞  Browse Asset Library", key="home_to_library", use_container_width=True):
                st.session_state.active_nav = "LIBRARY"
                st.session_state.active_tab = "Workspace"
                st.rerun()

    elif st.session_state.active_nav == "LIBRARY":
        st.markdown('<h1 class="hero-title">Asset Library</h1>', unsafe_allow_html=True)
        st.markdown(
            '<p class="hero-sub">Save and reuse Source Faces and Target Canvases in this session</p>',
            unsafe_allow_html=True,
        )
        lib_upload = st.file_uploader(
            "Add image to Library",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"lib_up_{st.session_state.uploader_key}",
        )
        if lib_upload is not None:
            add_to_library(lib_upload.name, lib_upload.getvalue(), "Asset")

        if not st.session_state.library_items:
            st.info("Your session library is empty. Upload images above or in the Editor to save them here.")
        else:
            l_cols = st.columns(3)
            for idx, item in enumerate(st.session_state.library_items):
                with l_cols[idx % 3]:
                    st.image(item["bytes"], caption=f"{item['name']} ({item['role']})", use_container_width=True)
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("Use Source", key=f"use_src_{idx}", use_container_width=True):
                            st.session_state.selected_source = {"name": item["name"], "bytes": item["bytes"]}
                            st.session_state.active_nav = "EDITOR"
                            st.session_state.active_tab = "Workspace"
                            st.rerun()
                    with b2:
                        if st.button("Use Target", key=f"use_tgt_{idx}", use_container_width=True):
                            st.session_state.selected_target = {"name": item["name"], "bytes": item["bytes"]}
                            st.session_state.active_nav = "EDITOR"
                            st.session_state.active_tab = "Workspace"
                            st.rerun()

    elif st.session_state.active_tab == "Templates":
        st.markdown('<h1 class="hero-title">Synthesis Templates</h1>', unsafe_allow_html=True)
        st.markdown(
            '<p class="hero-sub">One-click neural transfer presets</p>',
            unsafe_allow_html=True,
        )
        presets = [
            {
                "name": "Studio Portrait",
                "desc": "Balanced skin tone with crisp GFPGAN detail restoration and lighting sync.",
                "engine": "Aether Ultra (High Fidelity)",
                "skin": 85,
                "detail": 65,
                "lighting": True,
                "gaze": False,
            },
            {
                "name": "Cinematic Ultra",
                "desc": "Maximum fidelity enhancement with gaze clarity for dramatic portraits.",
                "engine": "Aether Ultra (High Fidelity)",
                "skin": 92,
                "detail": 85,
                "lighting": True,
                "gaze": True,
            },
            {
                "name": "Natural Blend",
                "desc": "Softer identity transfer preserving original target texture and lighting.",
                "engine": "Aether Ultra (High Fidelity)",
                "skin": 70,
                "detail": 45,
                "lighting": True,
                "gaze": False,
            },
            {
                "name": "Fast Draft",
                "desc": "Quick InSwapper 128 preview without heavy post-enhancement.",
                "engine": "Aether Fast (InSwapper 128)",
                "skin": 100,
                "detail": 0,
                "lighting": False,
                "gaze": False,
            },
        ]
        p_cols = st.columns(2)
        for idx, p in enumerate(presets):
            with p_cols[idx % 2]:
                st.markdown(
                    f"""
                    <div class="synth-card" style="padding:1.25rem; margin-bottom:0.75rem;">
                        <div style="font-size:15px; font-weight:600; color:#F0F6FC; margin-bottom:4px;">{p['name']}</div>
                        <div style="font-size:12.5px; color:#7D8892; margin-bottom:10px;">{p['desc']}</div>
                        <div style="font-size:11.5px; color:#7CC8D4;">Skin {p['skin']}% · Detail {p['detail']}% · {'Lighting Sync' if p['lighting'] else 'Raw Lighting'}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(f"Apply {p['name']}", key=f"preset_{idx}", use_container_width=True):
                    st.session_state.pending_preset = p
                    st.session_state.active_nav = "EDITOR"
                    st.session_state.active_tab = "Workspace"
                    st.rerun()

    elif st.session_state.active_nav == "CREATIONS" or st.session_state.active_tab == "Gallery":
        st.markdown('<h1 class="hero-title">Creations Gallery</h1>', unsafe_allow_html=True)
        st.markdown(
            '<p class="hero-sub">Session outputs generated with Face Synthesizer</p>',
            unsafe_allow_html=True,
        )
        if not st.session_state.creations:
            st.info("No outputs generated yet in this session. Switch to Editor to create one.")
        else:
            g_cols = st.columns(3)
            total = len(st.session_state.creations)
            for idx, img in enumerate(reversed(st.session_state.creations)):
                orig_idx = total - 1 - idx
                with g_cols[idx % 3]:
                    st.image(img, use_container_width=True)
                    d_bytes, d_name, d_mime = encode_output_image(img, st.session_state.export_format)
                    c_dl, c_del = st.columns(2)
                    with c_dl:
                        if d_bytes:
                            st.download_button(
                                "⬇ Save",
                                data=d_bytes,
                                file_name=f"creation_{orig_idx + 1}_{d_name}",
                                mime=d_mime,
                                key=f"gal_dl_{orig_idx}",
                                use_container_width=True,
                            )
                    with c_del:
                        if st.button("🗑 Delete", key=f"gal_del_{orig_idx}", use_container_width=True):
                            st.session_state.creations.pop(orig_idx)
                            st.rerun()

    elif st.session_state.active_nav == "SETTINGS":
        st.markdown('<h1 class="hero-title">Studio Settings</h1>', unsafe_allow_html=True)
        st.markdown(
            '<p class="hero-sub">Runtime, export, and model configuration</p>',
            unsafe_allow_html=True,
        )
        gfpgan_ready = os.path.exists(os.path.join("models", "GFPGANv1.4.pth"))
        swapper_ready = os.path.exists(os.path.join("models", "inswapper_128.onnx"))
        st.markdown(
            f"""
            <div class="synth-card">
                <p style="color:#C9D1D9; margin:0 0 8px 0;"><strong>Face Swapper:</strong> InsightFace <code>inswapper_128.onnx</code> — {'✅ Cached' if swapper_ready else '⏳ Downloads on first run'}</p>
                <p style="color:#C9D1D9; margin:0 0 8px 0;"><strong>Face Enhancer:</strong> GFPGAN <code>v1.4</code> — {'✅ Cached' if gfpgan_ready else '⏳ Downloads on first run'}</p>
                <p style="color:#C9D1D9; margin:0;"><strong>Face Analyser:</strong> <code>buffalo_s</code> (640×640)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
        st.selectbox("Export Format", ["PNG", "JPEG"], key="export_format")
        s1, s2 = st.columns(2)
        with s1:
            if st.button("⚡ Preload / Verify Models", key="preload_models", use_container_width=True):
                with st.spinner("Loading neural models..."):
                    get_predictor()
                st.success("Models loaded and ready.")
        with s2:
            if st.button("🗑 Clear Session Creations", key="clear_creations", use_container_width=True):
                st.session_state.creations = []
                st.session_state.last_result = None
                st.toast("Session gallery cleared.")
                st.rerun()

    else:
        # Main Editor / Workspace View
        st.markdown('<h1 class="hero-title">Face Synthesizer</h1>', unsafe_allow_html=True)
        st.markdown(
            '<p class="hero-sub">Upload sources to begin neural transfer</p>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="synth-card">', unsafe_allow_html=True)

        u_left, u_mid, u_right = st.columns([2.2, 0.6, 2.4])
        ukey = st.session_state.uploader_key

        with u_left:
            st.markdown('<div class="drop-title">Source Face</div>', unsafe_allow_html=True)
            st.markdown('<div class="source-drop">', unsafe_allow_html=True)
            swap_file = st.file_uploader(
                "Source Face",
                type=["jpg", "jpeg", "png", "webp"],
                key=f"swap_{ukey}",
                label_visibility="collapsed",
            )
            st.markdown("</div>", unsafe_allow_html=True)
            if swap_file is not None:
                add_to_library(swap_file.name, swap_file.getvalue(), "Source")
                st.session_state.selected_source = {"name": swap_file.name, "bytes": swap_file.getvalue()}
            if st.session_state.selected_source is not None:
                st.markdown('<div class="preview-circle">', unsafe_allow_html=True)
                st.image(st.session_state.selected_source["bytes"])
                st.markdown("</div>", unsafe_allow_html=True)
            st.markdown(
                '<div style="text-align:center;"><span class="pill-badge">Identity A</span></div>',
                unsafe_allow_html=True,
            )

        with u_mid:
            st.markdown('<div class="arrow-bridge">→</div>', unsafe_allow_html=True)

        with u_right:
            st.markdown('<div class="drop-title">Target Canvas</div>', unsafe_allow_html=True)
            st.markdown('<div class="target-drop">', unsafe_allow_html=True)
            target_file = st.file_uploader(
                "Target Canvas",
                type=["jpg", "jpeg", "png", "webp"],
                key=f"target_{ukey}",
                label_visibility="collapsed",
            )
            st.markdown("</div>", unsafe_allow_html=True)
            if target_file is not None:
                add_to_library(target_file.name, target_file.getvalue(), "Target")
                st.session_state.selected_target = {"name": target_file.name, "bytes": target_file.getvalue()}
            if st.session_state.selected_target is not None:
                st.markdown('<div class="preview-rect">', unsafe_allow_html=True)
                st.image(st.session_state.selected_target["bytes"])
                st.markdown("</div>", unsafe_allow_html=True)
            st.markdown(
                '<div style="text-align:center;"><span class="pill-badge">Destination</span></div>',
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

        _, cta_col, _ = st.columns([1.4, 1.5, 1.4])
        with cta_col:
            st.markdown('<div class="generate-cta">', unsafe_allow_html=True)
            generate_clicked = st.button(
                "✦  Generate Output",
                key="generate_output",
                use_container_width=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        if generate_clicked:
            src_asset = st.session_state.selected_source
            tgt_asset = st.session_state.selected_target
            if not src_asset or not tgt_asset:
                st.warning("Please upload both a Source Face and a Target Canvas.")
            else:
                with st.spinner("Synthesizing neural face transfer..."):
                    tgt_ext = os.path.splitext(tgt_asset["name"])[1] or ".png"
                    src_ext = os.path.splitext(src_asset["name"])[1] or ".png"
                    target_path = save_bytes_to_temp(tgt_asset["bytes"], suffix=tgt_ext)
                    swap_path = save_bytes_to_temp(src_asset["bytes"], suffix=src_ext)
                    if target_path and swap_path:
                        predictor = get_predictor()
                        result_image, error = predictor.predict(
                            target_path,
                            swap_path,
                            engine=engine,
                            skin_tone_match=skin_tone_match,
                            detail_preservation=detail_preservation,
                            lighting_sync=lighting_sync,
                            gaze_correction=gaze_correction,
                        )
                        for p in (target_path, swap_path):
                            try:
                                os.remove(p)
                            except OSError:
                                pass

                        if error:
                            st.error(error)
                        elif result_image is not None:
                            st.session_state.last_result = result_image
                            st.session_state.creations.append(result_image)

        if st.session_state.last_result is not None:
            st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
            res_l, res_c, res_r = st.columns([1, 2.5, 1])
            with res_c:
                st.image(
                    st.session_state.last_result,
                    caption="Synthesized Output",
                    use_container_width=True,
                )
                d_bytes, d_name, d_mime = encode_output_image(
                    st.session_state.last_result, st.session_state.export_format
                )
                if d_bytes:
                    st.download_button(
                        label="⬇ Download Output",
                        data=d_bytes,
                        file_name=d_name,
                        mime=d_mime,
                        use_container_width=True,
                    )
