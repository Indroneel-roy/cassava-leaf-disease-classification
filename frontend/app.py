# ============================================================
# Cassava Disease Detection - Streamlit Frontend (FIXED)
# Run: streamlit run app.py
# ============================================================

import streamlit as st
import requests
from PIL import Image
import io
import json

# ============================================================
# CONFIGURATION
# ============================================================

API_URL = "http://localhost:8000"
PREDICT_ENDPOINT = f"{API_URL}/predict"
BATCH_ENDPOINT = f"{API_URL}/predict-batch"
HEALTH_ENDPOINT = f"{API_URL}/health"
CLASSES_ENDPOINT = f"{API_URL}/classes"

# Disease colors for severity
SEVERITY_COLORS = {
    "High": "🔴",
    "Medium": "🟡",
    "None": "🟢"
}

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Cassava Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 10px 0;
    }
    .healthy {
        background-color: #d4edda;
        border-left: 5px solid #28a745;
    }
    .diseased {
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
    }
    .stButton>button {
        width: 100%;
        background-color: #2E7D32;
        color: white;
        font-size: 1.1rem;
        padding: 0.5rem;
        border-radius: 5px;
    }
    .metric-card {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================
# HELPER FUNCTIONS
# ============================================================

@st.cache_data(ttl=60)
def check_api_health():
    """Check if API is running"""
    try:
        response = requests.get(HEALTH_ENDPOINT, timeout=2)
        return response.json()
    except:
        return None

@st.cache_data(ttl=300)
def get_disease_classes():
    """Get disease information from API"""
    try:
        response = requests.get(CLASSES_ENDPOINT)
        return response.json()
    except:
        return None

def predict_image(image_file):
    """Send image to API for prediction"""
    try:
        # Prepare the file for upload
        image_file.seek(0)  # Reset file pointer
        files = {"file": (image_file.name, image_file.getvalue(), image_file.type)}
        
        response = requests.post(PREDICT_ENDPOINT, files=files, timeout=30)
        
        # Check if request was successful
        if response.status_code != 200:
            error_detail = response.text
            try:
                error_json = response.json()
                error_detail = error_json.get("detail", response.text)
            except:
                pass
            return {
                "success": False, 
                "error": f"API Error {response.status_code}: {error_detail}"
            }
        
        return response.json()
        
    except requests.exceptions.Timeout:
        return {"success": False, "error": "Request timeout. API took too long to respond."}
    except requests.exceptions.ConnectionError:
        return {"success": False, "error": "Cannot connect to API. Make sure backend is running on port 8000."}
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}

def predict_batch(image_files):
    """Send multiple images to API"""
    try:
        # Prepare files for upload
        files = []
        for img in image_files:
            img.seek(0)
            files.append(("files", (img.name, img.getvalue(), img.type)))
        
        response = requests.post(BATCH_ENDPOINT, files=files, timeout=60)
        
        if response.status_code != 200:
            error_detail = response.text
            try:
                error_json = response.json()
                error_detail = error_json.get("detail", response.text)
            except:
                pass
            return {
                "success": False, 
                "error": f"API Error {response.status_code}: {error_detail}"
            }
        
        return response.json()
        
    except requests.exceptions.Timeout:
        return {"success": False, "error": "Request timeout. Batch processing took too long."}
    except requests.exceptions.ConnectionError:
        return {"success": False, "error": "Cannot connect to API. Make sure backend is running."}
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    # Custom header with gradient background
    st.markdown("""
        <div style="text-align: center; padding: 20px; background: linear-gradient(135deg, #2E7D32 0%, #4CAF50 100%); border-radius: 10px; margin-bottom: 20px;">
            <h1 style="color: white; margin: 0; font-size: 2.5rem;">🌿</h1>
            <h2 style="color: white; margin: 10px 0 0 0; font-size: 1.5rem;">Cassava AI</h2>
            <p style="color: rgba(255,255,255,0.9); margin: 5px 0 0 0; font-size: 0.9rem;">Disease Detection System</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 🌿 About")
    st.info(
        "This AI-powered system detects diseases in cassava leaves using "
        "Vision Transformer (ViT) deep learning model with 87.15% accuracy."
    )
    
    # API Status
    st.markdown("### 🔌 API Status")
    health = check_api_health()
    
    if health and health.get("model_loaded"):
        st.success("✅ Connected")
        st.caption(f"Model: Loaded")
    else:
        st.error("❌ Disconnected")
        st.caption("Make sure the backend is running")
        st.code("uvicorn backend:app --reload --port 8000")
    
    # Disease Information
    st.markdown("### 📚 Disease Classes")
    classes_info = get_disease_classes()
    
    if classes_info:
        for class_id, class_name in classes_info.get("classes", {}).items():
            severity = classes_info.get("info", {}).get(int(class_id), {}).get("severity", "Unknown")
            st.caption(f"{SEVERITY_COLORS.get(severity, '⚪')} {class_name}")

# ============================================================
# MAIN CONTENT
# ============================================================

# Header
st.markdown('<h1 class="main-header">🌿 Cassava Disease Detection</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload cassava leaf images to detect diseases using AI</p>', unsafe_allow_html=True)

# Check API connection
if not check_api_health():
    st.error("⚠️ Cannot connect to API. Please start the backend server first!")
    st.code("uvicorn backend:app --reload --port 8000", language="bash")
    st.stop()

# ============================================================
# MODE SELECTION
# ============================================================

mode = st.radio(
    "Select Mode:",
    ["🖼️ Single Image", "📁 Multiple Images"],
    horizontal=True
)

st.markdown("---")

# ============================================================
# SINGLE IMAGE MODE
# ============================================================

if mode == "🖼️ Single Image":
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📤 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a cassava leaf image",
            type=["jpg", "jpeg", "png"],
            help="Upload a clear image of a cassava leaf"
        )
        
        if uploaded_file:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image")
            
            # Image info
            st.caption(f"📏 Size: {image.size[0]} x {image.size[1]} pixels")
            st.caption(f"📦 File size: {uploaded_file.size / 1024:.2f} KB")
    
    with col2:
        st.markdown("### 🔍 Prediction Results")
        
        if uploaded_file:
            if st.button("🚀 Analyze Image", type="primary"):
                with st.spinner("🔄 Analyzing image..."):
                    
                    # Get prediction
                    result = predict_image(uploaded_file)
                    
                    if result.get("success"):
                        prediction = result["prediction"]
                        
                        # Display prediction
                        is_healthy = prediction["is_healthy"]
                        box_class = "healthy" if is_healthy else "diseased"
                        
                        st.markdown(f"""
                        <div class="prediction-box {box_class}">
                            <h2>{'✅ Healthy Leaf' if is_healthy else '⚠️ Disease Detected'}</h2>
                            <h3>{prediction['class_name']}</h3>
                            <p style="font-size: 1.5rem; margin: 10px 0;">
                                Confidence: <strong>{prediction['confidence']}%</strong>
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Disease Information
                        if not is_healthy:
                            disease_info = result["disease_info"]
                            st.markdown("#### 📋 Disease Information")
                            st.warning(f"**Severity:** {disease_info['severity']}")
                            st.info(f"**Symptoms:** {disease_info['symptoms']}")
                        
                        # Probability Distribution
                        st.markdown("#### 📊 Confidence Scores")
                        probs = result["all_probabilities"]
                        
                        for disease, prob in probs.items():
                            st.progress(prob / 100, text=f"{disease}: {prob}%")
                        
                    else:
                        st.error(f"❌ {result.get('error', 'Unknown error')}")
                        st.info("💡 **Troubleshooting:**\n- Make sure backend is running on port 8000\n- Check if the image file is valid\n- Try a different image")
        else:
            st.info("👆 Upload an image to get started")

# ============================================================
# BATCH MODE
# ============================================================

elif mode == "📁 Multiple Images":
    
    st.markdown("### 📤 Upload Multiple Images")
    uploaded_files = st.file_uploader(
        "Choose cassava leaf images (max 10)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        help="Upload up to 10 images for batch processing"
    )
    
    if uploaded_files:
        st.success(f"✅ {len(uploaded_files)} image(s) uploaded")
        
        # Preview images
        st.markdown("### 🖼️ Preview")
        cols = st.columns(5)
        for idx, file in enumerate(uploaded_files[:10]):
            with cols[idx % 5]:
                image = Image.open(file)
                st.image(image, caption=f"Image {idx+1}")
        
        # Analyze button
        if st.button("🚀 Analyze All Images", type="primary"):
            
            if len(uploaded_files) > 10:
                st.warning("⚠️ Only first 10 images will be processed")
                uploaded_files = uploaded_files[:10]
            
            with st.spinner(f"🔄 Analyzing {len(uploaded_files)} images..."):
                
                # Get predictions
                result = predict_batch(uploaded_files)
                
                if result.get("success"):
                    st.markdown("### 📊 Results")
                    
                    # Summary metrics
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Total Images", result["total"])
                    with col2:
                        st.metric("Successful", result["successful"], 
                                delta=f"{result['successful']/result['total']*100:.0f}%")
                    with col3:
                        st.metric("Failed", result["failed"])
                    
                    st.markdown("---")
                    
                    # Individual results
                    for idx, res in enumerate(result["results"]):
                        if res.get("success"):
                            pred = res["prediction"]
                            
                            with st.expander(f"🖼️ {res['filename']} - {pred['class_name']} ({pred['confidence']}%)", 
                                           expanded=False):
                                
                                col1, col2 = st.columns([1, 2])
                                
                                with col1:
                                    # Show image
                                    uploaded_files[idx].seek(0)
                                    image = Image.open(uploaded_files[idx])
                                    st.image(image)
                                
                                with col2:
                                    # Show prediction
                                    is_healthy = pred["is_healthy"]
                                    
                                    if is_healthy:
                                        st.success(f"✅ {pred['class_name']}")
                                    else:
                                        st.error(f"⚠️ {pred['class_name']}")
                                    
                                    st.metric("Confidence", f"{pred['confidence']}%")
                        else:
                            st.error(f"❌ {res['filename']}: {res.get('error')}")
                
                else:
                    st.error(f"❌ Batch prediction failed: {result.get('error')}")
                    st.info("💡 **Troubleshooting:**\n- Make sure backend is running\n- Check if all images are valid\n- Try with fewer images")

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #666; padding: 20px;">
        <p>🌿 <strong>Cassava Disease Detection System</strong></p>
        <p>Powered by Vision Transformer (ViT) | Accuracy: 87.15%</p>
        <p style="font-size: 0.8rem;">Made with ❤️ using FastAPI & Streamlit</p>
    </div>
""", unsafe_allow_html=True)