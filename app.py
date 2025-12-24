
import streamlit as st
import os
import time
import tempfile
import cv2
import insightface
import onnxruntime
import gfpgan
import urllib.request

# Page configuration
st.set_page_config(
    page_title="Face Swapper",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for neon/dark theme
st.markdown("""
<style>
    .stApp {
        color: white;
    }
    
    /* Title magic effect */
    .magic-text {
        background: linear-gradient(135deg, #833ab4, #1dd4fd, #60fc45);
        background-size: 400% 400%;
        -webkit-background-clip: text;
        color: transparent;
        font-weight: bold;
        animation: gradientAnimation 4s ease infinite;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #0059ff, #00ff5b, #00ccff);
        color: white;
        font-size: 18px;
        border-radius: 8px;
        border: none;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s;
        width: 100%;
        font-weight: bold;
    }
    
    .stButton > button:hover {
        transform: scale(1.02);
        color: white;
    }
    
    @keyframes gradientAnimation {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    h1 {
        text-align: center;
    }
    

</style>
""", unsafe_allow_html=True)

class Predictor:
    def __init__(self):
        self.setup()

    def setup(self):
        os.makedirs('models', exist_ok=True)
        os.chdir('models')
        if not os.path.exists('GFPGANv1.4.pth'):
            urllib.request.urlretrieve('https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth', 'GFPGANv1.4.pth')
        if not os.path.exists('inswapper_128.onnx'):
            urllib.request.urlretrieve('https://huggingface.co/ashleykleynhans/inswapper/resolve/main/inswapper_128.onnx', 'inswapper_128.onnx')
        os.chdir('..')

        # Initialize models
        # Note: Streamlit re-runs script on interaction, so we might want to cache this using st.cache_resource
        self.face_swapper = insightface.model_zoo.get_model('models/inswapper_128.onnx',
                                                            providers=onnxruntime.get_available_providers())
        self.face_enhancer = gfpgan.GFPGANer(model_path='models/GFPGANv1.4.pth', upscale=1)
        self.face_analyser = insightface.app.FaceAnalysis(name='buffalo_l')
        self.face_analyser.prepare(ctx_id=0, det_size=(640, 640))

    def get_face(self, img_data):
        analysed = self.face_analyser.get(img_data)
        try:
            largest = max(analysed, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            return largest
        except:
            return None

    def predict(self, input_image_path, swap_image_path):
        try:
            frame = cv2.imread(input_image_path)
            swap_img_cv = cv2.imread(swap_image_path)
            
            source_face = self.get_face(swap_img_cv)
            if source_face is None:
                return None, "No face found in 'Original Image' (Swap Source)."

            face = self.get_face(frame)
            if face is None:
                return None, "No face found in 'Face Image' (Target)."
            
            result = self.face_swapper.get(frame, face, source_face, paste_back=True)

            _, _, result = self.face_enhancer.enhance(
                result,
                paste_back=True
            )
            
            # Convert BGR to RGB for Streamlit/PIL
            result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
            return result_rgb, None
        except Exception as e:
            return None, str(e)

# Cache the predictor setup so it doesn't reload on every interaction
@st.cache_resource
def get_predictor():
    return Predictor()

def save_uploaded_file(uploaded_file):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            return tmp_file.name
    except Exception as e:
        st.error(f"Error saving file: {e}")
        return None

# --- Main UI ---

st.markdown("<h1>Face <span class='magic-text'>Swapper</span></h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Upload an image of the target face and the face to swap with.</p>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Face Image (Target)")
    target_placeholder = st.empty()
    target_file = st.file_uploader("Upload Target Image", type=['jpg', 'jpeg', 'png'], key="target")
    if target_file:
        target_placeholder.image(target_file, use_container_width=True)

    st.markdown("---")

    st.markdown("### Original Image (Source)")
    swap_placeholder = st.empty()
    swap_file = st.file_uploader("Upload Source Image", type=['jpg', 'jpeg', 'png'], key="swap")
    if swap_file:
        swap_placeholder.image(swap_file, use_container_width=True)

if target_file and swap_file:
    with st.spinner("Processing..."):
        # Save uploaded files to temp paths for cv2.imread
        target_path = save_uploaded_file(target_file)
        swap_path = save_uploaded_file(swap_file)

        if target_path and swap_path:
            predictor = get_predictor()
            result_image, error = predictor.predict(target_path, swap_path)
            
            # Cleanup temp files
            try:
                os.remove(target_path)
                os.remove(swap_path)
            except:
                pass

            if result_image is not None:
                st.success("Swap successful!")
                st.image(result_image, caption="Swapped Image", use_container_width=True)
                
                # Convert result to bytes for download
                is_success, buffer = cv2.imencode(".png", cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR))
                if is_success:
                    st.download_button(
                        label="Download",
                        data=buffer.tobytes(),
                        file_name="swapped_face.png",
                        mime="image/png"
                    )


