import streamlit as st
import numpy as np
from PIL import Image
import os
import json
import matplotlib.pyplot as plt
import requests
from datetime import datetime

# --- Optional imports with graceful fallback ---
try:
    import torch
    import torch.nn as nn
    from torchvision import transforms, models
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from rasterio.io import MemoryFile
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False

try:
    from scipy.ndimage import gaussian_filter
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    from pymongo import MongoClient
    from urllib.parse import quote_plus
    MONGO_AVAILABLE = True
except ImportError:
    MONGO_AVAILABLE = False

# --- App Config (MUST be first Streamlit call) ---
st.set_page_config(
    page_title="Smart Crop Advisor",
    layout="wide",
    page_icon="🌱"
)

# --- Theme Colors ---
AGRI_GREEN = "#4CAF50"
AGRI_BROWN = "#8D6E63"
AGRI_BLUE  = "#2196F3"

# ─────────────────────────────────────────────
# MongoDB helpers
# ─────────────────────────────────────────────
@st.cache_resource
def get_db():
    if not MONGO_AVAILABLE:
        return None
    try:
        username = quote_plus(st.secrets["mongo"]["username"])
        password = quote_plus(st.secrets["mongo"]["password"])
        uri = (
            f"mongodb+srv://{username}:{password}"
            "@cluster0.nnnjgtd.mongodb.net/smart_crop_advisor"
            "?retryWrites=true&w=majority"
        )
        client = MongoClient(
            uri,
            serverSelectionTimeoutMS=5000,
            connectTimeoutMS=5000,
            socketTimeoutMS=5000,
            maxPoolSize=1,
        )
        client.admin.command("ping")
        return client["smart_crop_advisor"]
    except Exception:
        return None


def get_database():
    db = get_db()
    if db is None:
        if "fallback_stats" not in st.session_state:
            st.session_state.fallback_stats = {
                "diseases_detected": 0,
                "ndvi_analyses": 0,
                "forecasts_given": 0,
            }
    return db


def update_stat(field_name, change=1):
    try:
        db = get_database()
        if db is not None:
            db["stats"].update_one(
                {"_id": "dashboard"},
                {"$inc": {field_name: change}},
                upsert=True,
            )
        else:
            if "fallback_stats" not in st.session_state:
                st.session_state.fallback_stats = {
                    "diseases_detected": 0,
                    "ndvi_analyses": 0,
                    "forecasts_given": 0,
                }
            cur = st.session_state.fallback_stats.get(field_name, 0)
            st.session_state.fallback_stats[field_name] = max(0, cur + change)
    except Exception:
        pass


# ─────────────────────────────────────────────
# Load resources (FIXED ERROR PART ONLY)
# ─────────────────────────────────────────────
def load_json_safe(path, fallback):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return fallback


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

CLASS_NAMES = load_json_safe(
    os.path.join(MODEL_DIR, "class_names.json"),
    []
)

DISEASE_KNOWLEDGE = load_json_safe(
    os.path.join(BASE_DIR, "disease_faq.json"),
    {}
)

NUM_CLASSES = len(CLASS_NAMES) if CLASS_NAMES else 16


# ─────────────────────────────────────────────
# Load PyTorch model (FIXED ERROR PART ONLY)
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not TORCH_AVAILABLE:
        return None

    MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")

    if not os.path.exists(MODEL_PATH):
        return None

    try:
        net = models.resnet50(weights=None)

        # SAME classifier used in training
        net.fc = nn.Sequential(
            nn.BatchNorm1d(2048),
            nn.Dropout(0.3),
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, NUM_CLASSES)
        )

        net.load_state_dict(
            torch.load(MODEL_PATH, map_location="cpu")
        )

        net.eval()
        return net


    except Exception as e:
        st.warning(f"⚠️ Could not load ML model: {e}")
        return None
model = load_model()
# ─────────────────────────────────────────────
# Image preprocessing & prediction
# ─────────────────────────────────────────────
def preprocess_image(img: Image.Image) -> "torch.Tensor":
    """Resize, normalise and add batch dimension."""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])
    return transform(img).unsqueeze(0)   # shape: (1, 3, 224, 224)


def predict_disease(image: Image.Image):
    """Return top-5 (class_name, confidence) pairs."""
    img_tensor = preprocess_image(image)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs   = torch.softmax(outputs, dim=1)[0]

    top5 = probs.topk(min(5, NUM_CLASSES))
    results = []
    for idx, prob in zip(top5.indices, top5.values):
        i = idx.item()
        if i < len(CLASS_NAMES):
            results.append((CLASS_NAMES[i], float(prob.item())))
    return results


# ─────────────────────────────────────────────
# Page: Home Dashboard
# ─────────────────────────────────────────────
def home_dashboard():
    st.title("🏠 Welcome to Smart Crop Advisor")
    st.markdown("### 📊 Dashboard Overview")

    try:
        db = get_database()
        if db is not None:
            stats = db["stats"].find_one({"_id": "dashboard"}) or {}
            st.success("✅ Connected to database")
        else:
            stats = st.session_state.get(
                "fallback_stats",
                {"diseases_detected": 0, "ndvi_analyses": 0, "forecasts_given": 0},
            )
            st.info("📱 Running in offline mode — data stored locally")
    except Exception:
        stats = {"diseases_detected": 0, "ndvi_analyses": 0, "forecasts_given": 0}

    col1, col2, col3 = st.columns(3)
    col1.metric("Detected Diseases",  str(stats.get("diseases_detected", 0)), "+")
    col2.metric("NDVI Analyses",      str(stats.get("ndvi_analyses", 0)),     "+")
    col3.metric("Forecasts Given",    str(stats.get("forecasts_given", 0)),   "+")

    st.markdown("---")
    st.markdown("### 🌦 Weather & Disease Alerts")
    st.success("✅ Your crops are healthy today! 🌱")

    st.markdown("### 📌 Quick Tips")
    st.info("💧 Water tomato crops every 2–3 days in hot weather.")
    st.info("🧪 Use neem oil spray to control early-stage pests.")
    st.markdown("### 👈 Navigate from the sidebar to begin.")


# ─────────────────────────────────────────────
# Page: Crop Disease Detection
# ─────────────────────────────────────────────
def crop_disease_detection_module():
    st.header("🌿 Crop Disease Detection")
    st.write("Upload a leaf image to detect potential diseases.")

    if not TORCH_AVAILABLE:
        st.error("❌ PyTorch is not installed. Please add `torch` and `torchvision` to your requirements.txt.")
        return

    if model is None:
        st.error("❌ Model file `best_model.pth` not found or could not be loaded. Please upload it to your project folder.")
        return

    if not CLASS_NAMES:
        st.error("❌ `class_names.json` not found. Please upload it to your project folder.")
        return

    # Show supported crops
    st.info(
        "🌱 Supported plants: **Pepper (Bell), Potato, Tomato** — "
        f"{NUM_CLASSES} disease/health classes total."
    )

    uploaded_file = st.file_uploader("📷 Upload Leaf Image", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Leaf", width=500)

            with st.spinner("🔍 Analysing..."):
                top_preds = predict_disease(image)

            if not top_preds:
                st.warning("⚠️ Could not determine predictions. Check your class_names.json.")
                return

            top_class, confidence = top_preds[0]
            display_name = top_class.replace("_", " ").replace("  ", " ")

            st.markdown(
                f"### 🔔 **Predicted:** {display_name}  \n"
                f"**Confidence:** {confidence * 100:.2f}%"
            )

            # Confidence bar
            st.progress(float(confidence))

            # Healthy vs diseased indicator
            if "healthy" in top_class.lower():
                st.success("✅ Plant appears healthy!")
            else:
                st.warning("⚠️ Disease detected. See advice below.")

            cure_advice = DISEASE_KNOWLEDGE.get(top_class, {}).get(
                "cure", "Cure information not available. Consult your local agriculture officer."
            )
            st.markdown(f"**💊 Cure / Management Advice:** {cure_advice}")

            if len(top_preds) > 1:
                st.markdown("---")
                st.markdown("### Other possible predictions:")
                for cls, prob in top_preds[1:]:
                    bar_val = float(prob)
                    st.markdown(f"🔸 **{cls.replace('_', ' ')}** — {prob * 100:.2f}%")
                    st.progress(bar_val)

            st.warning("⚠️ Note: AI predictions may not be 100% accurate. Always verify with an expert.")

            update_stat("diseases_detected", 1 if confidence * 100 >= 60 else -1)

        except Exception as e:
            st.error(f"Prediction error: {e}")


# ─────────────────────────────────────────────
# Page: AI Assistant
# ─────────────────────────────────────────────
def ai_assistant():
    st.header("🤖 Farming Help Assistant / शेती सहाय्यक")
    st.write("Ask any farming question and get advice from the AI assistant.")

    language = st.radio(
        "🌐 Response Language / उत्तराची भाषा:",
        ["English", "मराठी"],
        horizontal=True,
        key="lang_toggle"
    )

    question = st.text_input(
        "Type your question here / तुमचा प्रश्न लिहा:",
        key="ai_question_input"
    )

    if st.button("Get AI Advice / सल्ला मिळवा"):
        if not question.strip():
            st.warning("Please type a question. / कृपया प्रश्न लिहा.")
            return

        hf_token = None
        try:
            hf_token = st.secrets.get("hf_token") or st.secrets.get("api", {}).get("hf_token")
        except Exception:
            pass

        if not hf_token:
            st.error("❌ Hugging Face API token not found in secrets.toml")
            return

        if language == "मराठी":
            system_prompt = """तुम्ही एक मदतगार शेती सल्लागार आहात.
तुम्ही शेतकऱ्यांना पिके, रोग, खते, कीटकनाशके आणि शेती तंत्रांबद्दल सल्ला देता.
कृपया नेहमी मराठी भाषेत उत्तर द्या. उत्तर सोप्या आणि स्पष्ट मराठीत असावे."""
        else:
            system_prompt = """You are a helpful farming assistant.
Give clear, practical advice about crops, diseases, fertilizers, and farming techniques.
Keep answers concise and easy to understand."""

        API_URL = "https://router.huggingface.co/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {hf_token}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": "meta-llama/Llama-3.1-8B-Instruct:fastest",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": question}
            ],
            "max_tokens": 300,
            "temperature": 0.7
        }

        with st.spinner("💬 उत्तर तयार होत आहे..." if language == "मराठी" else "💬 Thinking..."):
            try:
                response = requests.post(API_URL, headers=headers, json=payload, timeout=30)

                if response.status_code == 200:
                    result = response.json()
                    answer = result["choices"][0]["message"]["content"].strip()
                    st.markdown("**🌾 उत्तर:**" if language == "मराठी" else "**🌾 AI Response:**")
                    st.info(answer if answer else ("उत्तर मिळाले नाही." if language == "मराठी" else "No response generated."))
                elif response.status_code == 401:
                    st.error("❌ Invalid Hugging Face token. Check your secrets.toml.")
                elif response.status_code == 402:
                    st.error("❌ No HuggingFace credits. Add billing at huggingface.co/settings/billing.")
                elif response.status_code == 503:
                    st.warning("⏳ Model is loading. Please wait 20 seconds and try again.")
                else:
                    st.error(f"❌ API error {response.status_code}: {response.text}")

            except requests.exceptions.Timeout:
                st.error("❌ Request timed out. Please try again.")
            except Exception as e:
                st.error(f"❌ Unexpected error: {e}")


# ─────────────────────────────────────────────
# Page: Crop Planner & Calculator
# ─────────────────────────────────────────────
def crop_planner_calculator():
    st.header("🌾 Crop Planner & Calculator")
    tabs = st.tabs(["🌿 Fertilizers & Pesticides", "🌾 Yield Calculator"])

    with tabs[0]:
        st.subheader("🌿 Fertilizer & Pesticide Calculator")
        crop = st.selectbox("Select Crop", ["Wheat", "Rice", "Maize", "Tomato"], key="fert_crop")
        area = st.number_input("Enter Area (in acres)", min_value=0.0, step=0.1, key="fert_area")
        if st.button("Calculate Fertilizers"):
            if area > 0:
                nitrogen   = round(area * 50, 2)
                phosphorus = round(area * 40, 2)
                potassium  = round(area * 30, 2)
                pesticide  = round(area * 5,  2)
                st.success(
                    f"Apply **{nitrogen} kg** Nitrogen, **{phosphorus} kg** Phosphorus, "
                    f"**{potassium} kg** Potassium, and **{pesticide} L** pesticide "
                    f"for {area} acres of {crop}."
                )
            else:
                st.warning("Please enter an area greater than 0.")

    with tabs[1]:
        st.subheader("🌾 Yield Calculator")
        crop_y     = st.selectbox("Crop Type", ["Wheat", "Rice", "Maize"], key="yield_crop")
        area_y     = st.number_input("Total Area (in acres)", min_value=0.0, step=0.1, key="yield_area")
        yield_rate = st.number_input("Estimated Yield per Acre (in quintals)", min_value=0.0, step=0.1, key="yield_rate")
        if st.button("Calculate Total Yield"):
            if area_y > 0 and yield_rate > 0:
                total_yield = round(area_y * yield_rate, 2)
                st.success(f"Estimated Total Yield for {crop_y} = **{total_yield} quintals**")
            else:
                st.warning("Please enter valid area and yield rate.")
# ─────────────────────────────────────────────
# Page: Farmer Work Diary
# ─────────────────────────────────────────────
def farmer_diary():
    st.title("📔 Farmer Work Diary")
    st.write("Keep a simple record of your daily farming activities here.")

    if "entries" not in st.session_state:
        st.session_state.entries = []

    with st.form("diary_form"):
        date     = st.date_input("Date of activity")
        activity = st.text_area("What did you do today?")
        weather  = st.text_input("Weather (e.g., Sunny, Rainy)")
        inputs   = st.text_input("Fertilizers / Pesticides used (if any)")
        notes    = st.text_area("Additional notes (optional)")

        if st.form_submit_button("Save Entry"):
            if not activity.strip():
                st.warning("Please describe your activity before saving.")
            else:
                st.session_state.entries.append({
                    "date":     str(date),
                    "activity": activity.strip(),
                    "weather":  weather.strip(),
                    "inputs":   inputs.strip(),
                    "notes":    notes.strip(),
                })
                st.success("✅ Your entry has been saved!")

    st.markdown("---")
    st.header("📋 Previous Diary Entries")

    if not st.session_state.entries:
        st.info("You have not added any diary entries yet.")
    else:
        for entry in reversed(st.session_state.entries):
            label = f"{entry['date']} — {entry['activity'][:50]}{'...' if len(entry['activity']) > 50 else ''}"
            with st.expander(label):
                st.write(f"**Activity:** {entry['activity']}")
                st.write(f"**Weather:**  {entry['weather'] or 'N/A'}")
                st.write(f"**Inputs used:** {entry['inputs'] or 'None'}")
                st.write(f"**Notes:** {entry['notes'] or 'None'}")


# ─────────────────────────────────────────────
# Page: NDVI Analysis
# ─────────────────────────────────────────────
# ─────────────────────────────────────────────
# Page: NDVI Analysis (FINAL - Copy-paste ready)
# Replace your existing ndvi_analysis() function
# in app.py with this entire block.
# ─────────────────────────────────────────────

def ndvi_analysis():
    st.header("🛰️ NDVI Crop Health Check")

    # --- Mode selection ---
    mode = st.radio(
        "📷 Choose your image source:",
        ["📱 Regular Photo (RGB from phone/drone)", "🛰️ Satellite Bands (RED + NIR GeoTIFF)"],
        horizontal=True,
        key="ndvi_mode"
    )

    st.markdown("---")

    # ─────────────────────────────────────────────
    # MODE 1: RGB Photo (Farmer Friendly)
    # Uses Excess Green Index (ExG) as NDVI proxy
    # Formula: ExG = 2G - R - B  (normalized)
    # Works on any regular smartphone/drone photo
    # ─────────────────────────────────────────────
    if "Regular Photo" in mode:
        st.subheader("📱 Upload a crop photo from your phone or drone")
        st.info(
            "💡 **How to take a good photo:** Stand above your crop, "
            "capture in daylight, avoid shadows. This uses green channel "
            "analysis to estimate plant health."
        )

        uploaded = st.file_uploader(
            "Upload crop image (JPG / PNG)", type=["jpg", "jpeg", "png"], key="rgb_upload"
        )

        if uploaded:
            try:
                img = Image.open(uploaded).convert("RGB")
                img_array = np.array(img, dtype=np.float32)

                # --- Resize if very large (for speed) ---
                max_dim = 800
                h, w = img_array.shape[:2]
                if max(h, w) > max_dim:
                    scale = max_dim / max(h, w)
                    new_h, new_w = int(h * scale), int(w * scale)
                    img = img.resize((new_w, new_h), Image.LANCZOS)
                    img_array = np.array(img, dtype=np.float32)

                R = img_array[:, :, 0] / 255.0
                G = img_array[:, :, 1] / 255.0
                B = img_array[:, :, 2] / 255.0

                # Excess Green Index (proxy for vegetation health)
                exg = 2 * G - R - B
                exg_norm = (exg - exg.min()) / (exg.max() - exg.min() + 1e-8)

                # Vegetation mask (remove soil/sky pixels)
                veg_mask = G > (R * 0.9)

                # Health score from vegetated pixels only
                veg_exg = exg_norm[veg_mask]
                health_score = float(np.mean(veg_exg)) if veg_mask.sum() > 0 else 0.0
                coverage_pct = float(veg_mask.sum() / veg_mask.size * 100)

                # Classify health
                if health_score > 0.65:
                    status = "🟢 Excellent Health"
                    color  = "#4CAF50"
                    advice = "Your crops look great! Maintain current irrigation and fertilization schedule."
                elif health_score > 0.45:
                    status = "🟡 Good — Minor Stress"
                    color  = "#FFC107"
                    advice = "Slight stress detected. Check soil moisture and consider a light foliar spray."
                elif health_score > 0.30:
                    status = "🟠 Moderate Stress"
                    color  = "#FF9800"
                    advice = "Moderate stress visible. Inspect for pests, check irrigation. Apply nitrogen fertilizer if needed."
                else:
                    status = "🔴 Severe Stress / Bare Soil"
                    color  = "#F44336"
                    advice = "Crops may be severely stressed or area has low vegetation. Urgent inspection recommended."

                # --- Layout: original + health map side by side ---
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("**📸 Original Image**")
                    st.image(img, use_column_width=True)

                with col2:
                    st.markdown("**🌿 Vegetation Health Map**")
                    fig, ax = plt.subplots(figsize=(5, 4))
                    cmap = plt.get_cmap("RdYlGn")

                    if SCIPY_AVAILABLE:
                        from scipy.ndimage import gaussian_filter
                        display = gaussian_filter(exg_norm, sigma=2)
                    else:
                        display = exg_norm

                    im = ax.imshow(display, cmap=cmap, vmin=0, vmax=1)
                    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    cbar.set_label("Health Index", fontsize=9)
                    ax.set_title("Green Vegetation Index", fontsize=11)
                    ax.axis("off")
                    st.pyplot(fig)
                    plt.close(fig)

                # --- Health Metrics ---
                st.markdown("---")
                st.markdown("### 📊 Health Analysis Results")

                m1, m2, m3 = st.columns(3)
                m1.metric("Overall Status", status)
                m2.metric("Health Score", f"{health_score * 100:.1f} / 100")
                m3.metric("Vegetation Coverage", f"{coverage_pct:.1f}%")

                # Colour-coded status box
                st.markdown(
                    f"""
                    <div style="background:{color}22; border-left:5px solid {color};
                                padding:14px 18px; border-radius:8px; margin-top:10px;">
                        <b style="color:{color}; font-size:1.1rem;">{status}</b><br>
                        <span style="color:#ddd;">💬 {advice}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # --- Zone breakdown bar chart ---
                st.markdown("#### 🗺️ Pixel Health Zone Distribution")
                zones = {
                    "🟢 Healthy (>0.65)":        float(np.mean(exg_norm > 0.65) * 100),
                    "🟡 Mild Stress (0.45-0.65)": float(np.mean((exg_norm > 0.45) & (exg_norm <= 0.65)) * 100),
                    "🟠 Moderate (0.30-0.45)":    float(np.mean((exg_norm > 0.30) & (exg_norm <= 0.45)) * 100),
                    "🔴 Severe / Bare (<0.30)":   float(np.mean(exg_norm <= 0.30) * 100),
                }

                fig2, ax2 = plt.subplots(figsize=(7, 3))
                fig2.patch.set_facecolor("#1e1e1e")
                ax2.set_facecolor("#1e1e1e")
                bars = ax2.barh(
                    list(zones.keys()),
                    list(zones.values()),
                    color=["#4CAF50", "#FFC107", "#FF9800", "#F44336"],
                    height=0.55,
                )
                for bar, val in zip(bars, zones.values()):
                    ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                             f"{val:.1f}%", va="center", color="white", fontsize=9)
                ax2.set_xlabel("% of Image Area", color="white")
                ax2.tick_params(colors="white")
                ax2.spines["top"].set_color("#444")
                ax2.spines["right"].set_color("#444")
                ax2.spines["left"].set_color("#444")
                ax2.spines["bottom"].set_color("#444")
                ax2.set_xlim(0, 105)
                st.pyplot(fig2)
                plt.close(fig2)

                # --- Recommendations ---
                st.markdown("---")
                st.markdown("### 🌾 Recommendations")

                recs = []
                if health_score < 0.45:
                    recs.append("💧 **Check irrigation** — soil may be too dry or waterlogged")
                if health_score < 0.35:
                    recs.append("🧪 **Apply nitrogen fertilizer** — pale/yellow crops suggest deficiency")
                if coverage_pct < 40:
                    recs.append("🌱 **Low coverage detected** — check for pest damage or poor germination")
                if health_score > 0.65 and coverage_pct > 70:
                    recs.append("✅ **Crops are thriving** — no immediate action needed")
                    recs.append("📅 **Schedule routine monitoring** every 7-10 days")
                if not recs:
                    recs.append("🔍 **Inspect field manually** to confirm moderate stress areas")

                for r in recs:
                    st.markdown(f"- {r}")

                st.warning(
                    "⚠️ This uses visible-light analysis (Excess Green Index). "
                    "For precise NDVI, use the 🛰️ Satellite Bands mode with RED+NIR images."
                )

                update_stat("ndvi_analyses", 1)

            except Exception as e:
                st.error(f"❌ Error processing image: {e}")

    # ─────────────────────────────────────────────
    # MODE 2: Satellite RED + NIR bands (Advanced)
    # True NDVI = (NIR - RED) / (NIR + RED)
    # ─────────────────────────────────────────────
    else:
        st.subheader("🛰️ Upload RED and NIR band images")
        st.info(
            "📡 Use images from **Sentinel-2** (Band 4 = RED, Band 8 = NIR) or "
            "**Landsat** (Band 3 = RED, Band 4 = NIR). Supports GeoTIFF, PNG, JPG."
        )

        if not RASTERIO_AVAILABLE:
            st.error("❌ `rasterio` is not installed. Add it to `requirements.txt` and redeploy.")
            st.code("rasterio", language="text")
            return

        red_file = st.file_uploader("🔴 RED band (Band 4)", type=["tif", "tiff", "png", "jpg"], key="red_sat")
        nir_file = st.file_uploader("🌌 NIR band (Band 8)", type=["tif", "tiff", "png", "jpg"], key="nir_sat")

        if red_file and nir_file:
            try:
                from rasterio.io import MemoryFile

                def read_band(uploaded):
                    try:
                        with MemoryFile(uploaded.read()) as mf:
                            with mf.open() as src:
                                return src.read(1).astype(np.float32)
                    except Exception:
                        uploaded.seek(0)
                        img = Image.open(uploaded).convert("L")
                        return np.array(img, dtype=np.float32)

                red = read_band(red_file)
                nir = read_band(nir_file)

                if red.shape != nir.shape:
                    st.error("❌ RED and NIR images must be the same dimensions.")
                    return

                # Normalize to 0-1
                red = red / (red.max() if red.max() > 0 else 1)
                nir = nir / (nir.max() if nir.max() > 0 else 1)

                denom = nir + red
                denom[denom == 0] = 1e-8
                ndvi = (nir - red) / denom
                ndvi = np.clip(ndvi, -1.0, 1.0)

                ndvi_score = float(np.nanmean(ndvi[np.isfinite(ndvi)]))

                # Classify
                if ndvi_score > 0.6:
                    status = "🟢 Healthy Vegetation"
                    color  = "#4CAF50"
                    advice = "Dense, healthy vegetation. Crop is in good condition."
                elif ndvi_score > 0.4:
                    status = "🟡 Moderate Vegetation"
                    color  = "#FFC107"
                    advice = "Moderate health. Monitor for water stress or nutrient deficiency."
                elif ndvi_score > 0.2:
                    status = "🟠 Sparse / Stressed"
                    color  = "#FF9800"
                    advice = "Vegetation stressed. Inspect field for irrigation issues or disease."
                else:
                    status = "🔴 Bare Soil / Severe Stress"
                    color  = "#F44336"
                    advice = "Very low NDVI. Possible crop failure, bare soil, or severe stress."

                # --- Display ---
                col1, col2 = st.columns([1, 2])

                with col1:
                    st.markdown(
                        f"""
                        <div style="background:{color}22; border-left:5px solid {color};
                                    padding:16px; border-radius:8px; margin-top:10px;">
                            <b style="color:{color}; font-size:1.1rem;">{status}</b><br><br>
                            <span style="color:#ccc; font-size:1.5rem;"><b>NDVI: {ndvi_score:.3f}</b></span><br><br>
                            <span style="color:#ddd; font-size:0.9rem;">💬 {advice}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # NDVI scale legend
                    st.markdown("#### 📏 NDVI Scale")
                    scale_data = [
                        ("0.6 - 1.0", "Dense healthy crops", "#4CAF50"),
                        ("0.4 - 0.6", "Moderate vegetation", "#8BC34A"),
                        ("0.2 - 0.4", "Sparse / stressed",   "#FF9800"),
                        ("0.0 - 0.2", "Bare soil / no crop", "#F44336"),
                        ("-1.0 - 0.0","Water / non-veg",     "#2196F3"),
                    ]
                    for rng, label, clr in scale_data:
                        st.markdown(
                            f'<div style="display:flex;align-items:center;margin:3px 0;">'
                            f'<div style="width:14px;height:14px;background:{clr};'
                            f'border-radius:3px;margin-right:8px;flex-shrink:0;"></div>'
                            f'<span style="color:#ccc;font-size:0.85rem;"><b>{rng}</b> — {label}</span></div>',
                            unsafe_allow_html=True,
                        )

                with col2:
                    st.markdown("**🗺️ NDVI Map**")
                    fig, ax = plt.subplots(figsize=(7, 5))
                    fig.patch.set_facecolor("#1e1e1e")
                    ax.set_facecolor("#1e1e1e")
                    cmap = plt.get_cmap("RdYlGn")

                    if SCIPY_AVAILABLE:
                        from scipy.ndimage import gaussian_filter
                        smoothed = gaussian_filter(ndvi, sigma=1)
                    else:
                        smoothed = ndvi

                    im = ax.imshow(smoothed, cmap=cmap, vmin=-1, vmax=1)
                    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    cbar.set_label("NDVI Value", fontsize=10, color="white")
                    cbar.ax.yaxis.set_tick_params(color="white")
                    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
                    ax.set_title(f"NDVI Map  |  Mean: {ndvi_score:.3f}", fontsize=12, color="white")
                    ax.axis("off")
                    st.pyplot(fig)
                    plt.close(fig)

                # --- Zone breakdown ---
                st.markdown("---")
                st.markdown("#### 🗂️ Field Zone Summary")

                zones = {
                    "🟢 Healthy (>0.6)":      float(np.mean(ndvi > 0.6) * 100),
                    "🟡 Moderate (0.4-0.6)":  float(np.mean((ndvi > 0.4) & (ndvi <= 0.6)) * 100),
                    "🟠 Stressed (0.2-0.4)":  float(np.mean((ndvi > 0.2) & (ndvi <= 0.4)) * 100),
                    "🔴 Bare/Severe (<0.2)":  float(np.mean(ndvi <= 0.2) * 100),
                }

                z_cols = st.columns(4)
                colors_zone = ["#4CAF50", "#FFC107", "#FF9800", "#F44336"]
                for col_w, (label, pct), clr in zip(z_cols, zones.items(), colors_zone):
                    col_w.markdown(
                        f'<div style="text-align:center; padding:10px; border-radius:8px; '
                        f'background:{clr}22; border:1px solid {clr};">'
                        f'<b style="color:{clr}; font-size:1.3rem;">{pct:.1f}%</b><br>'
                        f'<span style="color:#ccc; font-size:0.8rem;">{label}</span></div>',
                        unsafe_allow_html=True,
                    )

                # --- Recommendations ---
                st.markdown("---")
                st.markdown("### 🌾 Field Recommendations")
                recs = []
                if ndvi_score < 0.4:
                    recs.append("💧 **Check irrigation channels** — water stress is likely")
                if ndvi_score < 0.3:
                    recs.append("🧪 **Soil test recommended** — nutrient deficiency possible")
                if zones["🔴 Bare/Severe (<0.2)"] > 20:
                    recs.append("🌱 **Re-sow bare patches** — more than 20% of field has very low NDVI")
                if ndvi_score > 0.6:
                    recs.append("✅ **Healthy field** — continue current practices")
                    recs.append("📅 **Next check** — re-analyse in 10-14 days")
                if not recs:
                    recs.append("🔍 **Ground-truth inspection** advised for moderate stress areas")

                for r in recs:
                    st.markdown(f"- {r}")

                update_stat("ndvi_analyses", 1)

            except Exception as e:
                st.error(f"❌ Error processing satellite images: {e}")
        else:
            st.info("📤 Please upload both RED and NIR band images to begin analysis.")

        # How-to guide
        with st.expander("📖 How to get RED + NIR satellite images for free"):
            st.markdown("""
            **Option 1 — Sentinel-2 (Free, 10m resolution):**
            1. Go to [Copernicus Open Access Hub](https://scihub.copernicus.eu/)
            2. Draw your farm area on the map
            3. Download **Band 4** (RED) and **Band 8** (NIR)
            4. Upload both here

            **Option 2 — Google Earth Engine (Free with Google account):**
            ```javascript
            var img = ee.ImageCollection('COPERNICUS/S2')
                        .filterDate('2024-01-01', '2024-12-31')
                        .filterBounds(ee.Geometry.Point([longitude, latitude]))
                        .first();
            Export.image.toDrive({image: img.select(['B4','B8']), ...});
            ```

            **Option 3 — USGS EarthExplorer (Landsat, Free):**
            1. Visit [earthexplorer.usgs.gov](https://earthexplorer.usgs.gov/)
            2. Search your area → Download Band 3 (RED) and Band 4 (NIR)
            """)
# ─────────────────────────────────────────────
# Page: Disease Forecasting
# ─────────────────────────────────────────────
def disease_forecasting():
    st.header("🌦️ Disease Risk Forecast")
    st.write("Enter your location and crop type to see disease risk based on current weather.")

    location = st.text_input("📍 Your Location (e.g., Pune)", value="Pune")
    crop = st.selectbox("🌾 Your Crop", ["Wheat", "Rice", "Cotton", "Soybean", "Tomato", "Maize", "Chili"])

    if st.button("🔍 Show Disease Risk"):
        if not location.strip():
            st.warning("Please enter a location.")
            return

        api_key = None
        try:
            api_key = (
                st.secrets.get("weather_api_key")
                or st.secrets.get("api", {}).get("weather_api_key")
            )
        except Exception:
            pass

        if not api_key:
            api_key = "9fce5a03645bce02c9ced76ccc203f49"

        url = (
            f"https://api.openweathermap.org/data/2.5/weather"
            f"?q={location.strip()}&appid={api_key}&units=metric"
        )

        try:
            res = requests.get(url, timeout=10)
            if res.status_code == 401:
                st.error("❌ Invalid weather API key. Please check your `secrets.toml`.")
                return
            if res.status_code == 404:
                st.error(f"❌ Location '{location}' not found. Please check the spelling.")
                return
            if res.status_code != 200:
                st.error(f"❌ Weather API error {res.status_code}. Please try again later.")
                return

            data     = res.json()
            temp     = data["main"]["temp"]
            humidity = data["main"]["humidity"]
            rainfall = data.get("rain", {}).get("1h", 0.0)

            st.success(f"🌤️ Weather in **{location.title()}**:")
            col1, col2, col3 = st.columns(3)
            col1.metric("🌡️ Temperature",    f"{temp}°C")
            col2.metric("💧 Humidity",        f"{humidity}%")
            col3.metric("🌧️ Rainfall (1h)",   f"{rainfall} mm")

            if humidity > 80 and temp > 20 and rainfall > 0:
                risk = "🔴 **High Risk** — fungal or bacterial infections likely"
            elif humidity > 60:
                risk = "🟡 **Moderate Risk** — keep an eye on your crops"
            else:
                risk = "🟢 **Low Risk** — good weather conditions"

            st.subheader(f"Disease Risk for {crop}:")
            st.info(risk)
            update_stat("forecasts_given", 1)

        except requests.exceptions.Timeout:
            st.error("❌ Weather request timed out. Check your internet connection.")
        except Exception as e:
            st.error(f"Error fetching weather data: {e}")


# ─────────────────────────────────────────────
# Page: Placeholder
# ─────────────────────────────────────────────
def placeholder_module(module_name):
    st.title(f"{module_name}")
    st.info("🚧 This module is under development. Check back soon!")
    st.markdown("We are working hard to bring this tool to life for better crop decisions. Stay tuned!")


# ─────────────────────────────────────────────
# Debug: Test MongoDB
# ─────────────────────────────────────────────
def test_mongodb_connection():
    try:
        db = get_database()
        if db is not None:
            db.client.admin.command("ping")
            st.success("✅ MongoDB connection successful!")
        else:
            st.warning("⚠️ Running in offline mode (MongoDB not connected).")
    except Exception as e:
        st.error(f"❌ Connection test failed: {e}")


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
try:
    st.sidebar.image("https://img.icons8.com/ios-filled/100/4CAF50/farm-2.png", width=100)
except Exception:
    pass

if "selected_module" not in st.session_state:
    st.session_state["selected_module"] = "🏠 Home Dashboard"

menu_options = [
    "🏠 Home Dashboard",
    "🌿 Crop Disease Detector",
    "🛰️ NDVI Analysis",
    "📈 Disease Forecasting",
    "🤖 AI Assistant",
    "🌾 Crop Planner & Calculator",
    "📔 Farmer Diary",
]

selected = st.sidebar.radio(
    "📋 Main Menu",
    menu_options,
    index=menu_options.index(st.session_state["selected_module"])
          if st.session_state["selected_module"] in menu_options else 0,
    key="menu_selector_main",
)

if selected != st.session_state["selected_module"]:
    st.session_state["selected_module"] = selected
    st.rerun()

st.sidebar.caption("🔗 Internet required for weather, AI, and updates.")
st.sidebar.caption("✅ Optimised for Mobile View")
st.sidebar.markdown("---")

if st.sidebar.button("🏠 Go to Home Dashboard"):
    st.session_state["selected_module"] = "🏠 Home Dashboard"
    st.rerun()

if st.sidebar.button("🔧 Test DB Connection"):
    test_mongodb_connection()

# ─────────────────────────────────────────────
# Router
# ─────────────────────────────────────────────
module = st.session_state["selected_module"]

if   module == "🏠 Home Dashboard":              home_dashboard()
elif module == "🌿 Crop Disease Detector":       crop_disease_detection_module()
elif module == "🛰️ NDVI Analysis":               ndvi_analysis()
elif module == "📈 Disease Forecasting":         disease_forecasting()
elif module == "🤖 AI Assistant":                ai_assistant()
elif module == "🌾 Crop Planner & Calculator":   crop_planner_calculator()
elif module == "📔 Farmer Diary":                farmer_diary()
else:                                            placeholder_module(module)

# ─────────────────────────────────────────────
# CSS Styling
# ─────────────────────────────────────────────
st.markdown("""
<style>
.stApp {
    background-color: #1e1e1e;
    color: #ffffff;
    font-size: 1.05rem;
}
.stButton > button {
    background-color: #4CAF50;
    color: white;
    border-radius: 8px;
    font-size: 1rem;
    border: none;
}
.stButton > button:hover {
    background-color: #388E3C;
}
input, textarea {
    background-color: #333333 !important;
    color: white !important;
}
div[data-testid="stRadio"] label {
    font-size: 1rem;
    padding: 6px 12px;
    margin-bottom: 4px;
    border-radius: 6px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.markdown("---")
st.caption("Smart Crop Advisor © 2025 | Built for Farmers 🌾")