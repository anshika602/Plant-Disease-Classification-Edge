import io
import json
import os
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter
import streamlit as st

try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except Exception:
    GTTS_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent


def resolve_asset(filename: str) -> Path:
    root_candidate = BASE_DIR / filename
    sub_candidate = BASE_DIR / "plant_disease" / filename
    if root_candidate.exists():
        return root_candidate
    if sub_candidate.exists():
        return sub_candidate
    return root_candidate


MODEL_PATH = resolve_asset("plant_disease_edge.onnx")
CLASSES_PATH = resolve_asset("classes.json")
EDGE_BUDGET_MB = 15.0

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

st.set_page_config(
    page_title="Smart Agriculture – Plant Disease Classification | Mechaverse'26",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==========================================
# BILINGUAL DICTIONARY (ENGLISH / HINDI)
# ==========================================
I18N = {
    "en": {
        "hero_top": "Smart Agriculture –",
        "hero_main": "Plant Disease Classification",
        "hero_sub": (
            "Edge-ready computer vision leaf diagnostics built for farmers—"
            "combining live camera & image scanning, bilingual voice guidance, "
            "saliency heatmaps, weather risk alerts, and batch triage."
        ),
        "preset_healthy": "🍃 Preset: Healthy Leaf",
        "preset_spots": "🍂 Preset: Spot Lesions",
        "preset_chlorosis": "🌾 Preset: Yellowing Stress",
        "preset_blur": "🌫️ Preset: Blurry Edge Case",
        "reset_btn": "↺ Reset Session",
        "thresh_label": "Confidence Alert Threshold (%)",
        "tab_single": "🔬 Single-Leaf Diagnosis",
        "tab_batch": "📦 Batch Triage & Export",
        "tab_bench": "⚡ Edge Specs & Benchmarks",
        "upload_hdr": "1. Leaf Input (Upload / Live Camera)",
        "input_mode": "Choose Input Method",
        "mode_upload": "📁 Upload Image",
        "mode_cam": "📸 Live Camera",
        "upload_lbl": "Upload a leaf image (JPG, JPEG, PNG)",
        "cam_lbl": "Capture a leaf photo using your camera",
        "view_mode": "Visual Inspection View",
        "view_orig": "Original Leaf",
        "view_lesion": "Lesion & Chlorosis Mask",
        "view_saliency": "Saliency / Attention Heatmap",
        "qual_hdr": "Input Quality & Foliage Gate",
        "bright_lbl": "Brightness",
        "sharp_lbl": "Sharpness",
        "green_lbl": "Foliage Share",
        "upload_hint": "Upload a leaf photo, use Live Camera, or click a demo preset above.",
        "bad_img": "Unsupported or corrupted image file. Please provide a valid JPG or PNG.",
        "healthy_tag": "✅ HEALTHY LEAF DETECTED",
        "disease_tag": "🩺 DISEASE / STRESS DETECTED",
        "suspect_tag": "⚠️ UNCERTAIN / NON-LEAF WARNING",
        "sev_lbl": "Severity",
        "path_lbl": "Causal Agent",
        "m_crop": "Identified Leaf",
        "m_conf": "Confidence",
        "m_lat": "Latency",
        "m_fps": "Throughput",
        "voice_hdr": "🔊 Voice Assistant (Farmer Audio Guide)",
        "voice_btn": "Generate Audio Summary",
        "voice_unavail": "Audio synthesis unavailable in this environment.",
        "weather_hdr": "🌦️ Field Microclimate Spread Risk",
        "temp_lbl": "Field Temp (°C)",
        "hum_lbl": "Relative Humidity (%)",
        "desc_hdr": "2. Disease Description & How to Improve Crop Health",
        "what_happening": "What could be happening on the leaf:",
        "improve_steps": "How to improve & treat the plant:",
        "monitor_steps": "Field monitoring checklist:",
        "prev_lbl": "Long-term prevention:",
        "agro_lbl": "Farmer & Agronomist Note:",
        "graphs_hdr": "3. Diagnostic & Session Analytics",
        "lat_trend": "Session Inference Latency Trend (ms)",
        "field_tally": "Field Scan Summary (This Session)",
        "waiting_title": "Awaiting Leaf Sample",
        "waiting_body": "Upload a leaf photo, capture from Live Camera, or click a Preset button to view the diagnosis flash card, audio summary, heatmap, and recovery plan.",
        "batch_hdr": "Multi-Leaf Batch Triage & Report Export",
        "batch_lbl": "Upload multiple leaf images",
        "batch_hint": "Upload multiple leaf images to screen them together and download CSV or JSON.",
        "dl_csv": "⬇️ Download CSV Report",
        "dl_json": "⬇️ Download JSON Report",
        "bench_hdr": "Edge Hardware Readiness & Model Benchmarks",
        "budget_cap": "Edge Memory Budget: {sz:.2f} MB / {cap:.2f} MB (~{vgg_x:.1f}× smaller than VGG16, ~{res_x:.1f}× smaller than ResNet50)",
        "acc_f1_chart": "Test Accuracy & Macro F1-Score (%)",
        "size_chart": "Model Size Footprint (MB — Lower Is Better)",
        "prov_hdr": "📘 Dataset, Methodology & Team Synergy Provenance",
        "prov_body": (
            "- **Dataset:** PlantVillage leaf dataset (`emmarex/plantdisease`) with stratified **80:10:10** split (`random_state=42`).\n"
            "- **Edge Model:** Quantized **INT8 MobileNetV2 ONNX** (`plant_disease_edge.onnx`, 8.53 MB — under 15 MB target) running on ONNX Runtime CPU.\n"
            "- **Team Synergy (Mechaverse'26):** **Anshika Yadav** (Team Lead), **Shivangi Singh**, and **Tanu Chaudhary**."
        ),
        "footer": "Smart Agriculture – Plant Disease Classification • LeafCare Edge AI • Team Synergy (Anshika Yadav, Shivangi Singh, Tanu Chaudhary) • Mechaverse'26",
    },
    "hi": {
        "hero_top": "स्मार्ट एग्रीकल्चर –",
        "hero_main": "पौधों की पत्ती रोग पहचान",
        "hero_sub": (
            "किसानों और एज (Edge) डिवाइस के लिए स्मार्ट कंप्यूटर विज़न सिस्टम—"
            "लाइव कैमरा स्कैन, हिंदी आवाज़ में सलाह, हीटमैप विज़ुअलाइज़ेशन, "
            "मौसम जोखिम चेतावनी और बैच रिपोर्ट के साथ।"
        ),
        "preset_healthy": "🍃 नमूना: स्वस्थ पत्ती",
        "preset_spots": "🍂 नमूना: धब्बे (Spots)",
        "preset_chlorosis": "🌾 नमूना: पीलापन (Yellowing)",
        "preset_blur": "🌫️ नमूना: धुंधली पत्ती",
        "reset_btn": "↺ सत्र रीसेट करें",
        "thresh_label": "विश्वास (Confidence) चेतावनी सीमा (%)",
        "tab_single": "🔬 एक पत्ती की जाँच",
        "tab_batch": "📦 कई पत्तियों की जाँच व रिपोर्ट",
        "tab_bench": "⚡ एज डिवाइस व मॉडल तुलना",
        "upload_hdr": "1. पत्ती की फ़ोटो (अपलोड / लाइव कैमरा)",
        "input_mode": "इनपुट तरीका चुनें",
        "mode_upload": "📁 फ़ोटो अपलोड करें",
        "mode_cam": "📸 लाइव कैमरा से खींचें",
        "upload_lbl": "पत्ती की स्पष्ट फ़ोटो चुनें (JPG, JPEG, PNG)",
        "cam_lbl": "कैमरे से पत्ती की फ़ोटो लें",
        "view_mode": "विज़ुअल जाँच मोड",
        "view_orig": "असली पत्ती",
        "view_lesion": "धब्बे व पीलापन मास्क",
        "view_saliency": "फोकस / हीटमैप (Saliency)",
        "qual_hdr": "फ़ोटो गुणवत्ता व पत्ती पहचान जाँच",
        "bright_lbl": "रोशनी",
        "sharp_lbl": "स्पष्टता",
        "green_lbl": "हरा भाग",
        "upload_hint": "ऊपर से नमूना चुनें, लाइव कैमरा चलाएँ, या पत्ती की फ़ोटो अपलोड करें।",
        "bad_img": "फ़ाइल खराब या अमान्य है। कृपया सही JPG या PNG फ़ोटो दें।",
        "healthy_tag": "✅ स्वस्थ पत्ती पाई गई",
        "disease_tag": "🩺 पत्ती में रोग / तनाव की संभावना",
        "suspect_tag": "⚠️ संदिग्ध / गैर-पत्ती चेतावनी",
        "sev_lbl": "गंभीरता",
        "path_lbl": "संभावित कारण",
        "m_crop": "पौधा / फ़सल",
        "m_conf": "विश्वास स्तर",
        "m_lat": "प्रोसेसिंग समय",
        "m_fps": "स्पीड (FPS)",
        "voice_hdr": "🔊 बोलकर सुनें (किसान ऑडियो गाइड)",
        "voice_btn": "ऑडियो सलाह चलाएँ",
        "voice_unavail": "इस डिवाइस पर ऑडियो सुविधा उपलब्ध नहीं है।",
        "weather_hdr": "🌦️ मौसम के अनुसार रोग फैलने का जोखिम",
        "temp_lbl": "खेत का तापमान (°C)",
        "hum_lbl": "नमी / आर्द्रता (%)",
        "desc_hdr": "2. रोग का विवरण और फ़सल सुधारने के उपाय",
        "what_happening": "पत्ती पर क्या हो सकता है:",
        "improve_steps": "पौधे को ठीक और बेहतर बनाने के कदम:",
        "monitor_steps": "खेत में नियमित निगरानी के बिंदु:",
        "prev_lbl": "आगे के लिए बचाव:",
        "agro_lbl": "किसान व कृषि विशेषज्ञ सलाह:",
        "graphs_hdr": "3. संभाव्यता व सत्र विश्लेषण ग्राफ़",
        "lat_trend": "हर बार जाँच में लगा समय (ms)",
        "field_tally": "आज के सत्र की जाँच रिपोर्ट",
        "waiting_title": "पत्ती की फ़ोटो की प्रतीक्षा",
        "waiting_body": "बाएँ ओर फ़ोटो अपलोड करें, लाइव कैमरा चलाएँ, या ऊपर नमूना चुनें—आपको फ़्लैश कार्ड, ऑडियो सलाह, हीटमैप और सुधार के उपाय दिखेंगे।",
        "batch_hdr": "कई पत्तियों की एक साथ जाँच व रिपोर्ट डाउनलोड",
        "batch_lbl": "एक साथ कई पत्तियों की फ़ोटो चुनें",
        "batch_hint": "कई पत्तियों की फ़ोटो अपलोड करके तालिका देखें और CSV या JSON रिपोर्ट डाउनलोड करें।",
        "dl_csv": "⬇️ CSV रिपोर्ट डाउनलोड करें",
        "dl_json": "⬇️ JSON रिपोर्ट डाउनलोड करें",
        "bench_hdr": "एज हार्डवेयर क्षमता व मॉडल तुलना ग्राफ़",
        "budget_cap": "एज मेमोरी सीमा: {sz:.2f} MB / {cap:.2f} MB (VGG16 से ~{vgg_x:.1f}× छोटा, ResNet50 से ~{res_x:.1f}× छोटा)",
        "acc_f1_chart": "टेस्ट एक्यूरेसी व मैक्रो F1-स्कोर (%)",
        "size_chart": "मॉडल का आकार MB में (जितना कम, उतना बेहतर)",
        "prov_hdr": "📘 डेटासेट, कार्यप्रणाली व टीम सिनर्जी विवरण",
        "prov_body": (
            "- **डेटासेट:** PlantVillage पत्ती डेटासेट (`emmarex/plantdisease`) — **80:10:10** विभाजन (`random_state=42`)।\n"
            "- **एज मॉडल:** क्वांटाइज़्ड **INT8 MobileNetV2 ONNX** (`plant_disease_edge.onnx`, 8.53 MB — 15 MB सीमा से कम), ONNX Runtime CPU पर।\n"
            "- **टीम सिनर्जी (Mechaverse'26):** **अंशिका यादव** (टीम लीड), **शिवांगी सिंह**, और **तनु चौधरी**।"
        ),
        "footer": "स्मार्ट एग्रीकल्चर – पौधों की पत्ती रोग पहचान • LeafCare Edge AI • टीम सिनर्जी (अंशिका यादव, शिवांगी सिंह, तनु चौधरी) • Mechaverse'26",
    },
}

DISEASE_KB = {
    "healthy": {
        "en": {
            "severity": "Healthy Foliage",
            "pathogen": "No pathogen detected",
            "summary": "The leaf blade shows even green chlorophyll, clean edges, and healthy veins without spots or yellowing.",
            "actions": [
                "Water at the root base in the morning so foliage stays dry.",
                "Maintain balanced NPK and micronutrient nutrition for the crop stage.",
            ],
            "monitor": ["Check lower leaves twice a week for early insects or spots."],
            "prevention": "Keep proper spacing for airflow and sanitize pruning tools.",
            "agro": "Healthy foliage detected; consult a local agronomist only if spots or wilting appear.",
        },
        "hi": {
            "severity": "स्वस्थ पत्ती (कोई रोग नहीं)",
            "pathogen": "कोई रोगजनक नहीं मिला",
            "summary": "पत्ती का रंग एकसमान हरा है, किनारे साफ़ हैं और नसें सामान्य हैं—धब्बे या पीलापन नहीं दिख रहा।",
            "actions": [
                "सुबह के समय जड़ के पास सिंचाई करें ताकि पत्तियों पर ज़्यादा नमी न रहे।",
                "फ़सल की अवस्था के अनुसार संतुलित खाद और पोषक तत्व दें।",
            ],
            "monitor": ["हफ़्ते में दो बार निचली पत्तियों को कीड़ों या धब्बों के लिए देखें।"],
            "prevention": "पौधों के बीच हवा निकलने के लिए जगह रखें और औज़ार साफ़ रखें।",
            "agro": "पत्ती स्वस्थ है; धब्बे या मुरझाहट दिखने पर ही स्थानीय कृषि विशेषज्ञ से संपर्क करें।",
        },
    },
    "early blight": {
        "en": {
            "severity": "Moderate–High (Fungal)",
            "pathogen": "Alternaria solani",
            "summary": "Dark brown circular spots with target-like concentric rings and yellow halos, typically starting on older lower leaves.",
            "actions": [
                "Prune and remove heavily spotted lower leaves immediately (do not compost).",
                "Use base/drip watering instead of overhead spray to keep leaves dry.",
            ],
            "monitor": ["Inspect mid-canopy leaves every 3–4 days for expanding ring spots."],
            "prevention": "Rotate crops for 2–3 years, mulch soil against splash, and stake for airflow.",
            "agro": "Consult a local agronomist or extension guide for crop-approved fungicide selection.",
        },
        "hi": {
            "severity": "मध्यम से अधिक (फफूंद / Fungal)",
            "pathogen": "Alternaria solani",
            "summary": "पुरानी निचली पत्तियों पर गहरे भूरे गोल धब्बे बनते हैं जिनमें छल्ले और पीला घेरा दिखता है।",
            "actions": [
                "अधिक रोगग्रस्त निचली पत्तियों को तुरंत काटकर अलग हटा दें, खाद के ढेर में न डालें।",
                "पत्तों पर पानी पड़ने से बचाने के लिए जड़ या ड्रिप सिंचाई अपनाएँ।",
            ],
            "monitor": ["हर 3–4 दिन में बीच की पत्तियों पर नए धब्बों के फैलने की जाँच करें।"],
            "prevention": "2–3 साल का फ़सल चक्र अपनाएँ, मल्चिंग करें और हवा के लिए जगह बनाएँ।",
            "agro": "फ़सल के अनुसार सही फफूंदनाशी की पुष्टि स्थानीय कृषि विशेषज्ञ से अवश्य करें।",
        },
    },
    "late blight": {
        "en": {
            "severity": "Critical (Fast-Spreading Oomycete)",
            "pathogen": "Phytophthora infestans",
            "summary": "Water-soaked dark patches that spread quickly in cool, humid weather and can cause rapid leaf and stem collapse.",
            "actions": [
                "Remove or isolate severely affected leaves/plants promptly to slow spread.",
                "Stop overhead irrigation and boost airflow around the canopy.",
            ],
            "monitor": ["Check nearby plants daily during cool, damp conditions."],
            "prevention": "Use certified healthy seedlings, resistant varieties, and good field drainage.",
            "agro": "Escalate quickly to a local agronomist—late blight spreads fast across plots.",
        },
        "hi": {
            "severity": "अत्यंत गंभीर (तेज़ी से फैलने वाला रोग)",
            "pathogen": "Phytophthora infestans",
            "summary": "ठंडे और नमी वाले मौसम में पत्तियों पर पानी भरे जैसे गहरे धब्बे तेज़ी से फैलते हैं और पौधा कमज़ोर हो सकता है।",
            "actions": [
                "अधिक प्रभावित पत्तियों या पौधों को तुरंत अलग करें ताकि रोग आगे न फैले।",
                "ऊपर से पानी देना बंद करें और पौधों के बीच हवा का बहाव बढ़ाएँ।",
            ],
            "monitor": ["ठंडी व नम हवा के दौरान पास के पौधों की रोज़ाना जाँच करें।"],
            "prevention": "स्वस्थ प्रमाणित पौध, प्रतिरोधी किस्में और जल निकासी का ध्यान रखें।",
            "agro": "यह रोग तेज़ी से फैलता है—तुरंत स्थानीय कृषि विशेषज्ञ या कृषि केंद्र से सलाह लें।",
        },
    },
}


def get_kb(crop: str, condition: str, lang: str) -> dict:
    low = condition.lower()
    for key, entry in DISEASE_KB.items():
        if key in low:
            return entry[lang]
    if lang == "hi":
        return {
            "severity": "मध्यम (पत्ती रोग / तनाव)",
            "pathogen": f"संभावित कारण: {condition}",
            "summary": f"{crop} की पत्ती पर '{condition}' से मिलते-जुलते लक्षण (रंग बदलना या धब्बे) दिख रहे हैं।",
            "actions": [
                "प्रभावित पत्तियों को साफ़ औज़ार से हटाएँ और पानी जड़ के पास दें।",
                "पौधों के बीच हवा और धूप का संतुलन बनाए रखें।",
            ],
            "monitor": ["48–72 घंटों में पत्ती और आसपास के पौधों की स्थिति दोबारा देखें।"],
            "prevention": "संतुलित पोषण, साफ़ औज़ार और फ़सल चक्र अपनाएँ।",
            "agro": "यह प्रारंभिक जाँच है; किसी भी दवाई के प्रयोग से पहले स्थानीय कृषि विशेषज्ञ से सलाह लें।",
        }
    return {
        "severity": "Moderate (Foliar Alert)",
        "pathogen": f"Suspected cause: {condition}",
        "summary": f"Visual patterns on this {crop} leaf align with '{condition}', showing localized discoloration or tissue stress.",
        "actions": [
            "Prune severely affected leaves with clean tools and water at the root base.",
            "Improve airflow and sunlight penetration across the plant canopy.",
        ],
        "monitor": ["Re-check the leaf and neighboring plants within 48–72 hours."],
        "prevention": "Maintain balanced nutrition, clean tools, and seasonal crop rotation.",
        "agro": "Use this as an early screening aid and consult a local agronomist before treatment.",
    }


# ==========================================
# HIGH-CONTRAST READABLE CSS
# ==========================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Devanagari:wght@400;600;700;800&family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');

    html, body, .stApp, [data-testid="stAppViewContainer"], .main {
        font-family: 'Plus Jakarta Sans', 'Noto Sans Devanagari', sans-serif;
        background-color: #0b1410 !important;
        color: #f8fafc !important;
        font-size: 18px !important;
    }
    label, .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown span,
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"],
    [data-testid="stWidgetLabel"] p, [data-testid="stFileUploaderDropzone"] div,
    [data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] small {
        color: #f8fafc !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 30px !important;
        font-weight: 800 !important;
        color: #ffffff !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 16px !important;
        font-weight: 600 !important;
        color: #cbd5e1 !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background-color: #162920 !important;
        border: 1.5px dashed #4ade80 !important;
        border-radius: 14px !important;
    }
    [data-testid="stDataFrame"] {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border-radius: 12px !important;
    }
    .agri-hero {
        background: linear-gradient(135deg, #0f291e 0%, #163e2d 55%, #1e6440 100%);
        border: 1.5px solid #34d399;
        border-radius: 22px;
        padding: 32px 36px;
        margin-bottom: 20px;
        box-shadow: 0 14px 34px rgba(0, 0, 0, 0.45);
    }
    .agri-hero-top {
        font-size: 34px;
        font-weight: 800;
        color: #ffffff !important;
        line-height: 1.15;
        margin: 0;
    }
    .agri-hero-main {
        font-size: 48px;
        font-weight: 800;
        color: #7dd3fc !important;
        line-height: 1.12;
        margin: 6px 0 14px 0;
        letter-spacing: -0.02em;
    }
    .agri-hero-sub {
        font-size: 19px;
        color: #f1f5f9 !important;
        line-height: 1.55;
        max-width: 940px;
        margin: 0;
    }
    .flash-card-healthy {
        background: linear-gradient(135deg, #103322 0%, #195236 100%);
        border: 2px solid #4ade80;
        border-radius: 20px;
        padding: 26px 30px;
        margin-bottom: 18px;
    }
    .flash-card-alert {
        background: linear-gradient(135deg, #361510 0%, #572118 100%);
        border: 2px solid #fb7185;
        border-radius: 20px;
        padding: 26px 30px;
        margin-bottom: 18px;
    }
    .flash-card-suspect {
        background: linear-gradient(135deg, #33270d 0%, #523e14 100%);
        border: 2px solid #facc15;
        border-radius: 20px;
        padding: 26px 30px;
        margin-bottom: 18px;
    }
    .flash-tag {
        font-size: 15px;
        font-weight: 800;
        letter-spacing: 0.05em;
        color: #fde047 !important;
        margin-bottom: 8px;
    }
    .flash-headline {
        font-size: 36px;
        font-weight: 800;
        color: #ffffff !important;
        line-height: 1.2;
        margin: 4px 0 10px 0;
    }
    .flash-meta {
        font-size: 18px;
        color: #f8fafc !important;
        line-height: 1.5;
    }
    .edge-spec-card {
        background: #13261d;
        border: 1.5px solid #2e6b4e;
        border-radius: 16px;
        padding: 20px 24px;
        margin: 14px 0;
    }
    .site-foot {
        text-align: center;
        color: #cbd5e1 !important;
        font-size: 16px;
        border-top: 1px solid #234234;
        padding-top: 18px;
        margin-top: 26px;
    }
    .stButton > button,
    [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-primary"] {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border: 1.5px solid #cbd5e1 !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        font-size: 16px !important;
    }
    .stButton > button *,
    [data-testid="stBaseButton-secondary"] *,
    [data-testid="stBaseButton-primary"] * {
        color: #0f172a !important;
    }
    .stButton > button:hover,
    [data-testid="stBaseButton-secondary"]:hover {
        background-color: #e2e8f0 !important;
        border-color: #34d399 !important;
        color: #0f172a !important;
    }
    [data-baseweb="tab-list"] {
        gap: 10px !important;
        border-bottom: 1px solid #2b4c3d !important;
    }
    button[data-baseweb="tab"] {
        background-color: #162820 !important;
        color: #e2e8f0 !important;
        border-radius: 10px 10px 0 0 !important;
        padding: 10px 18px !important;
        font-size: 17px !important;
        font-weight: 700 !important;
    }
    button[data-baseweb="tab"] * {
        color: #e2e8f0 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #1e4633 !important;
        color: #ffffff !important;
        border-bottom: 3px solid #38bdf8 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] * {
        color: #ffffff !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# MODEL, IMAGE, HEATMAP, OOD & TTS HELPERS
# ==========================================
@st.cache_resource
def load_model_and_classes():
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = min(4, os.cpu_count() or 2)
    opts.inter_op_num_threads = 1

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at '{MODEL_PATH}'.")

    session = ort.InferenceSession(str(MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"])

    if CLASSES_PATH.exists():
        with open(CLASSES_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            classes = [raw[str(i)] if str(i) in raw else raw[i] for i in range(len(raw))]
        else:
            classes = list(raw)
    else:
        shape = session.get_outputs()[0].shape
        n_cls = shape[-1] if shape and isinstance(shape[-1], int) else 0
        classes = [f"Class {i}" for i in range(max(n_cls, 1))]

    return session, classes


def split_label(raw_label: str) -> tuple[str, str]:
    if "___" in raw_label:
        crop, cond = raw_label.split("___", 1)
        return crop.replace("_", " ").strip(), cond.replace("_", " ").strip()
    parts = raw_label.replace("_", " ").split(" ", 1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return "Plant", raw_label.replace("_", " ").strip()


def preprocess_image(image: Image.Image, target_size=(224, 224)) -> np.ndarray:
    img = image.convert("RGB").resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) * (1.0 / 255.0)
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))
    arr = np.expand_dims(arr, axis=0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    ex = np.exp(x - np.max(x))
    return ex / np.sum(ex)


def assess_quality(image: Image.Image) -> tuple[float, float]:
    rgb = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    brightness = float(np.mean(gray))
    lap = -4.0 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    sharpness = float(np.var(lap))
    return brightness, sharpness


def make_lesion_overlay(image: Image.Image) -> Image.Image:
    base = image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(base, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    mask = ((r > 135) & (g > 125) & (b < 95)) | (((r + g + b) / 3.0) < 62)
    ov = arr.copy()
    ov[mask, 0] = 245.0
    ov[mask, 1] = 75.0
    ov[mask, 2] = 60.0
    return Image.fromarray(np.clip(0.60 * arr + 0.40 * ov, 0, 255).astype(np.uint8))


def make_saliency_heatmap(image: Image.Image) -> Image.Image:
    """Generates a visual saliency / attention heatmap emphasizing lesion texture & chlorotic contrast."""
    base = image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(base, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Local texture gradient + yellow/brown pathology contrast
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    edge_energy = gx + gy
    yellow_stress = np.clip((r - b) + 0.6 * (g - b), 0, 255)
    dark_spots = np.clip(140.0 - gray, 0, 140)

    raw_map = 0.45 * edge_energy + 0.35 * yellow_stress + 0.20 * dark_spots
    # Smooth via PIL blur for Grad-CAM-like spatial blobs
    norm_uint8 = np.clip((raw_map / (np.max(raw_map) + 1e-5)) * 255.0, 0, 255).astype(np.uint8)
    smooth_pil = Image.fromarray(norm_uint8).filter(ImageFilter.GaussianBlur(radius=9.0))
    heat = np.asarray(smooth_pil, dtype=np.float32) / 255.0

    # Jet-inspired RGB colormap
    hm_r = np.clip(1.5 - np.abs(4.0 * heat - 3.0), 0.0, 1.0) * 255.0
    hm_g = np.clip(1.5 - np.abs(4.0 * heat - 2.0), 0.0, 1.0) * 255.0
    hm_b = np.clip(1.5 - np.abs(4.0 * heat - 1.0), 0.0, 1.0) * 255.0
    heatmap_rgb = np.stack([hm_r, hm_g, hm_b], axis=-1)

    blended = np.clip(0.55 * arr + 0.45 * heatmap_rgb, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def make_preset(mode: str) -> Image.Image:
    img = Image.new("RGB", (256, 256), (20, 36, 28))
    draw = ImageDraw.Draw(img)
    poly = [(128, 22), (208, 96), (186, 198), (128, 236), (70, 198), (48, 96)]
    draw.polygon(poly, fill=(56, 142, 60), outline=(129, 199, 132))
    draw.line([(128, 30), (128, 228)], fill=(165, 214, 167), width=3)
    if mode == "spots":
        for cx, cy, rad in [(105, 115, 14), (152, 138, 16), (120, 172, 12)]:
            draw.ellipse([cx - rad - 4, cy - rad - 4, cx + rad + 4, cy + rad + 4], fill=(235, 205, 52))
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(92, 52, 34))
    elif mode == "chlorosis":
        draw.pieslice([62, 65, 194, 215], start=20, end=155, fill=(224, 198, 56))
    elif mode == "blur":
        draw.ellipse([95, 100, 160, 165], fill=(110, 65, 38))
        img = img.filter(ImageFilter.GaussianBlur(radius=5.5))
    return img


def predict_leaf(session, classes, image: Image.Image) -> dict:
    inp = session.get_inputs()[0].name
    tensor = preprocess_image(image)
    t0 = time.perf_counter()
    out = session.run(None, {inp: tensor})
    lat_ms = (time.perf_counter() - t0) * 1000.0
    probs = softmax(out[0][0])
    order = np.argsort(probs)[::-1]
    top_i = int(order[0])
    sec_i = int(order[1]) if len(order) > 1 else top_i
    crop, cond = split_label(classes[top_i] if top_i < len(classes) else f"Class {top_i}")
    return {
        "crop": crop,
        "condition": cond,
        "conf": float(probs[top_i]) * 100.0,
        "sec_conf": float(probs[sec_i]) * 100.0,
        "lat_ms": lat_ms,
        "probs": probs,
        "top5": order[:5],
    }


def check_foliage_and_uncertainty(image: Image.Image, res: dict, conf_thr: float) -> dict:
    rgb = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    # Green + yellowish-leaf foliage share
    green_mask = ((g > r * 1.03) & (g > b * 1.05) & (g > 40.0)) | ((r > 120) & (g > 115) & (b < 85))
    green_ratio = float(np.mean(green_mask)) * 100.0

    margin = float(res["conf"] - res["sec_conf"])
    is_low_conf = res["conf"] < conf_thr
    is_close_margin = margin < 15.0
    is_low_foliage = green_ratio < 12.0

    return {
        "green_ratio": green_ratio,
        "margin": margin,
        "is_low_conf": is_low_conf,
        "is_close_margin": is_close_margin,
        "is_low_foliage": is_low_foliage,
        "is_suspect": is_low_foliage or is_close_margin or is_low_conf,
    }


def build_tts_audio(text: str, lang_code: str) -> tuple[bytes | None, str]:
    if not GTTS_AVAILABLE:
        return None, "gTTS package is not installed in this environment."
    try:
        buf = io.BytesIO()
        tts = gTTS(text=text, lang="hi" if lang_code == "hi" else "en", slow=False)
        tts.write_to_fp(buf)
        buf.seek(0)
        data = buf.read()
        if not data:
            return None, "Empty audio stream returned by gTTS."
        return data, ""
    except Exception as exc:
        return None, f"gTTS error: {exc}"


def compute_weather_risk(temp_c: int, humidity: int, condition: str, lang_code: str) -> tuple[str, str]:
    is_healthy = "healthy" in condition.lower()
    if humidity >= 80 and 15 <= temp_c <= 28:
        if lang_code == "hi":
            return (
                "🔴 उच्च जोखिम (High Fungal/Blight Risk)",
                "अधिक नमी (≥80%) और अनुकूल तापमान के कारण फफूंद रोग तेज़ी से फैल सकते हैं। सुबह जड़ से सिंचाई करें और हवा बनाए रखें।",
            )
        return (
            "🔴 High Spread Risk (Humid Microclimate)",
            "High humidity (≥80%) and mild temperatures accelerate fungal/blight spread. Avoid overhead watering and increase airflow.",
        )
    if humidity >= 65:
        if lang_code == "hi":
            return (
                "🟡 मध्यम जोखिम (Moderate Risk)",
                "मध्यम नमी में पत्तियों की नियमित निगरानी रखें, खासकर यदि पहले से धब्बे दिख रहे हों।",
            )
        return (
            "🟡 Moderate Spread Risk",
            "Monitor lower and mid-canopy foliage every 2–3 days, especially if early spots are present.",
        )
    if lang_code == "hi":
        return (
            "🟢 कम जोखिम (Low Fungal Risk)",
            "मौसम अपेक्षाकृत शुष्क है; नियमित संतुलित सिंचाई और पोषण जारी रखें।" if not is_healthy else "मौसम और पत्ती की स्थिति सामान्य है।",
        )
    return (
        "🟢 Low Fungal Spread Risk",
        "Drier conditions limit spore germination; continue balanced morning watering and routine scouting.",
    )


# ==========================================
# SESSION STATE & LANGUAGE TOGGLE
# ==========================================
if "lang_code" not in st.session_state:
    st.session_state.lang_code = "en"
if "sample_img" not in st.session_state:
    st.session_state.sample_img = None
if "sample_name" not in st.session_state:
    st.session_state.sample_name = None
if "lat_log" not in st.session_state:
    st.session_state.lat_log = []
if "scan_stats" not in st.session_state:
    st.session_state.scan_stats = {"Healthy": 0, "Diseased": 0, "Suspect": 0}
if "last_recorded_key" not in st.session_state:
    st.session_state.last_recorded_key = None

lang_choice = st.radio(
    "Language / भाषा Mode",
    options=["English", "हिंदी (Hindi)"],
    index=0 if st.session_state.lang_code == "en" else 1,
    horizontal=True,
)
st.session_state.lang_code = "hi" if "हिंदी" in lang_choice else "en"
L = I18N[st.session_state.lang_code]
lang = st.session_state.lang_code

session, classes = load_model_and_classes()
model_mb = MODEL_PATH.stat().st_size / (1024 * 1024) if MODEL_PATH.exists() else 8.53

# ==========================================
# HERO HEADER
# ==========================================
st.markdown(
    f"""
    <div class="agri-hero">
        <div class="agri-hero-top">{L["hero_top"]}</div>
        <div class="agri-hero-main">{L["hero_main"]}</div>
        <p class="agri-hero-sub">{L["hero_sub"]}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# PRESET BAR & CONFIDENCE THRESHOLD
# ==========================================
b1, b2, b3, b4, b5 = st.columns([1.2, 1.2, 1.2, 1.2, 1.0])
if b1.button(L["preset_healthy"], use_container_width=True):
    st.session_state.sample_img = make_preset("healthy")
    st.session_state.sample_name = "healthy_leaf_sample.png"
if b2.button(L["preset_spots"], use_container_width=True):
    st.session_state.sample_img = make_preset("spots")
    st.session_state.sample_name = "spot_lesion_sample.png"
if b3.button(L["preset_chlorosis"], use_container_width=True):
    st.session_state.sample_img = make_preset("chlorosis")
    st.session_state.sample_name = "chlorosis_sample.png"
if b4.button(L["preset_blur"], use_container_width=True):
    st.session_state.sample_img = make_preset("blur")
    st.session_state.sample_name = "blurry_sample.png"
if b5.button(L["reset_btn"], use_container_width=True):
    st.session_state.sample_img = None
    st.session_state.sample_name = None
    st.session_state.lat_log = []
    st.session_state.scan_stats = {"Healthy": 0, "Diseased": 0, "Suspect": 0}
    st.session_state.last_recorded_key = None

conf_thr = st.slider(L["thresh_label"], min_value=25, max_value=95, value=60, step=5)

# ==========================================
# MAIN WORKSPACE TABS
# ==========================================
t_single, t_batch, t_bench = st.tabs([L["tab_single"], L["tab_batch"], L["tab_bench"]])

with t_single:
    c_left, c_right = st.columns([1, 1.4], gap="large")

    with c_left:
        st.subheader(L["upload_hdr"])
        in_mode = st.radio(
            L["input_mode"],
            options=[L["mode_upload"], L["mode_cam"]],
            horizontal=True,
        )

        img_active = None
        img_title = None

        if in_mode == L["mode_upload"]:
            up = st.file_uploader(L["upload_lbl"], type=["jpg", "jpeg", "png"], key="up_single")
            if up is not None:
                try:
                    img_active = Image.open(up)
                    img_active.verify()
                    img_active = Image.open(up)
                    img_title = up.name
                except Exception:
                    st.error(L["bad_img"])
                    img_active = None
            elif st.session_state.sample_img is not None:
                img_active = st.session_state.sample_img
                img_title = st.session_state.sample_name
        else:
            cam_photo = st.camera_input(L["cam_lbl"])
            if cam_photo is not None:
                try:
                    img_active = Image.open(cam_photo)
                    img_title = "camera_capture.jpg"
                except Exception:
                    st.error(L["bad_img"])
                    img_active = None

        if img_active is not None:
            v_choice = st.radio(
                L["view_mode"],
                options=[L["view_orig"], L["view_lesion"], L["view_saliency"]],
                horizontal=True,
            )
            if v_choice == L["view_lesion"]:
                shown = make_lesion_overlay(img_active)
            elif v_choice == L["view_saliency"]:
                shown = make_saliency_heatmap(img_active)
            else:
                shown = img_active

            st.image(shown, caption=f"{img_title} ({img_active.size[0]}×{img_active.size[1]} px)", use_container_width=True)

            br, sh = assess_quality(img_active)
            rgb_tmp = np.asarray(img_active.convert("RGB").resize((224, 224)), dtype=np.float32)
            g_pct = float(np.mean((rgb_tmp[:, :, 1] > rgb_tmp[:, :, 0] * 1.03) & (rgb_tmp[:, :, 1] > rgb_tmp[:, :, 2] * 1.05))) * 100.0

            st.markdown(f"**{L['qual_hdr']}**")
            q_a, q_b, q_c = st.columns(3)
            q_a.metric(L["bright_lbl"], f"{br:.0f}/255")
            q_b.metric(L["sharp_lbl"], f"{sh:.1f}")
            q_c.metric(L["green_lbl"], f"{g_pct:.1f}%")
        else:
            st.info(L["upload_hint"])

    with c_right:
        if img_active is not None:
            res = predict_leaf(session, classes, img_active)
            diag_chk = check_foliage_and_uncertainty(img_active, res, conf_thr)
            kb = get_kb(res["crop"], res["condition"], lang)
            healthy = "healthy" in res["condition"].lower()

            scan_uid = f"{img_title}_{res['crop']}_{res['condition']}_{round(res['conf'], 1)}"
            if st.session_state.last_recorded_key != scan_uid:
                st.session_state.lat_log.append(
                    {"Run": len(st.session_state.lat_log) + 1, "Latency (ms)": round(res["lat_ms"], 2)}
                )
                if diag_chk["is_suspect"]:
                    st.session_state.scan_stats["Suspect"] += 1
                elif healthy:
                    st.session_state.scan_stats["Healthy"] += 1
                else:
                    st.session_state.scan_stats["Diseased"] += 1
                st.session_state.last_recorded_key = scan_uid

            if diag_chk["is_suspect"]:
                card_cls = "flash-card-suspect"
                tag_txt = L["suspect_tag"]
            elif healthy:
                card_cls = "flash-card-healthy"
                tag_txt = L["healthy_tag"]
            else:
                card_cls = "flash-card-alert"
                tag_txt = L["disease_tag"]

            st.markdown(
                f"""
                <div class="{card_cls}">
                    <div class="flash-tag">{tag_txt}</div>
                    <div class="flash-headline">{res["crop"]} — {res["condition"]}</div>
                    <div class="flash-meta">
                        <strong>{L["sev_lbl"]}:</strong> {kb["severity"]} &nbsp;•&nbsp;
                        <strong>{L["path_lbl"]}:</strong> {kb["pathogen"]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if diag_chk["is_suspect"]:
                if lang == "hi":
                    st.warning(
                        f"⚠️ **सावधानी (Non-Leaf / Uncertain Input):** पत्ती की पहचान पक्की नहीं है "
                        f"(विश्वास: **{res['conf']:.1f}%**, अंतर: **{diag_chk['margin']:.1f}%**, "
                        f"हरा भाग: **{diag_chk['green_ratio']:.1f}%**)। यदि यह पत्ती की फ़ोटो नहीं है, तो परिणाम पर भरोसा न करें।"
                    )
                else:
                    st.warning(
                        f"⚠️ **Advisory Warning (Possible Non-Leaf / Uncertain Input):** "
                        f"Reliability is limited (**{res['conf']:.1f}%** confidence, **{diag_chk['margin']:.1f}%** top-2 margin, "
                        f"**{diag_chk['green_ratio']:.1f}%** foliage pixels). Treat non-leaf photos as out-of-distribution."
                    )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(L["m_crop"], res["crop"])
            m2.metric(L["m_conf"], f"{res['conf']:.2f}%")
            m3.metric(L["m_lat"], f"{res['lat_ms']:.1f} ms")
            m4.metric(L["m_fps"], f"{1000.0 / max(res['lat_ms'], 0.1):.0f}")

            # Voice Output + Microclimate Spread Risk
            v_col, w_col = st.columns(2, gap="medium")
            with v_col:
                st.markdown(f"**{L['voice_hdr']}**")
                if st.button(L["voice_btn"], use_container_width=True):
                    if lang == "hi":
                        spoken = (
                            f"पहचाना गया पौधा {res['crop']}, स्थिति {res['condition']}। "
                            f"{kb['summary']} मुख्य उपाय: {kb['actions'][0]}"
                        )
                    else:
                        spoken = (
                            f"Detected {res['crop']}, {res['condition']}. "
                            f"{kb['summary']} Recommended action: {kb['actions'][0]}"
                        )
                    audio_bytes, tts_err = build_tts_audio(spoken, lang)
                    if audio_bytes:
                        st.audio(audio_bytes, format="audio/mp3")
                    else:
                        st.caption(f"ℹ️ {tts_err} — using browser speech fallback:")
                        safe_js_text = json.dumps(spoken)
                        speech_lang = "hi-IN" if lang == "hi" else "en-US"
                        st.components.v1.html(
                            f"""
                            <button onclick="
                                window.speechSynthesis.cancel();
                                const u = new SpeechSynthesisUtterance({safe_js_text});
                                u.lang = '{speech_lang}';
                                window.speechSynthesis.speak(u);
                            " style="padding:8px 14px;border-radius:8px;border:1px solid #34d399;background:#163e2d;color:#fff;font-weight:700;cursor:pointer;">
                                🔊 Speak in Browser ({speech_lang})
                            </button>
                            """,
                            height=48,
                        )

            with w_col:
                st.markdown(f"**{L['weather_hdr']}**")
                wc1, wc2 = st.columns(2)
                f_temp = wc1.number_input(L["temp_lbl"], min_value=5, max_value=48, value=24, step=1)
                f_hum = wc2.number_input(L["hum_lbl"], min_value=15, max_value=100, value=72, step=5)
                risk_title, risk_desc = compute_weather_risk(f_temp, f_hum, res["condition"], lang)
                st.markdown(f"**{risk_title}**")
                st.caption(risk_desc)

            st.subheader(L["desc_hdr"])
            st.markdown(f"**{L['what_happening']}** {kb['summary']}")

            st.markdown(f"**{L['improve_steps']}**")
            for idx, act in enumerate(kb["actions"], start=1):
                st.markdown(f"{idx}. {act}")

            st.markdown(f"**{L['monitor_steps']}**")
            for mon in kb["monitor"]:
                st.markdown(f"- {mon}")

            st.markdown(f"**{L['prev_lbl']}** {kb['prevention']}")
            st.caption(f"{L['agro_lbl']} {kb['agro']}")

            st.subheader(L["graphs_hdr"])
            rows = []
            for idx in res["top5"]:
                lbl = classes[idx] if idx < len(classes) else f"Class {idx}"
                c_n, d_n = split_label(lbl)
                rows.append({"Class": f"{c_n}: {d_n}", "Probability (%)": round(float(res["probs"][idx]) * 100.0, 2)})
            df_top = pd.DataFrame(rows)
            st.bar_chart(df_top.set_index("Class"), color="#38bdf8", height=250)
            st.dataframe(df_top, use_container_width=True, hide_index=True)

            g_sub1, g_sub2 = st.columns(2)
            with g_sub1:
                st.markdown(f"**{L['field_tally']}**")
                tally_df = pd.DataFrame(
                    {
                        "Category": list(st.session_state.scan_stats.keys()),
                        "Scans": list(st.session_state.scan_stats.values()),
                    }
                )
                st.bar_chart(tally_df.set_index("Category"), color="#facc15", height=190)
            with g_sub2:
                if len(st.session_state.lat_log) > 0:
                    st.markdown(f"**{L['lat_trend']}**")
                    st.line_chart(pd.DataFrame(st.session_state.lat_log).set_index("Run"), color="#4ade80", height=190)
        else:
            st.subheader(L["waiting_title"])
            st.markdown(L["waiting_body"])

with t_batch:
    st.subheader(L["batch_hdr"])
    b_files = st.file_uploader(L["batch_lbl"], type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="up_batch")
    if b_files:
        recs = []
        flagged_count = 0
        for f_obj in b_files:
            try:
                im = Image.open(f_obj)
                pr = predict_leaf(session, classes, im)
                chk = check_foliage_and_uncertainty(im, pr, conf_thr)
                kbi = get_kb(pr["crop"], pr["condition"], lang)

                if chk["is_suspect"]:
                    flagged_count += 1

                if lang == "hi":
                    status_flag = "⚠️ संदिग्ध / गैर-पत्ती या कम विश्वास" if chk["is_suspect"] else "✅ सामान्य"
                    action_txt = "पत्ती की पुष्टि करें / विशेषज्ञ से जाँचें" if chk["is_suspect"] else kbi["actions"][0]
                else:
                    status_flag = "⚠️ Suspect / Non-Leaf or Low Conf" if chk["is_suspect"] else "✅ Normal"
                    action_txt = "Verify leaf & re-check" if chk["is_suspect"] else kbi["actions"][0]

                recs.append(
                    {
                        "File": f_obj.name,
                        "Status": status_flag,
                        "Green (%)": round(chk["green_ratio"], 1),
                        "Margin (%)": round(chk["margin"], 1),
                        "Crop": pr["crop"],
                        "Condition": pr["condition"],
                        "Confidence (%)": round(pr["conf"], 2),
                        "Latency (ms)": round(pr["lat_ms"], 1),
                        "Action": action_txt,
                    }
                )
            except Exception:
                flagged_count += 1
                recs.append(
                    {
                        "File": f_obj.name,
                        "Status": "⚠️ Invalid File",
                        "Green (%)": 0.0,
                        "Margin (%)": 0.0,
                        "Crop": "Error",
                        "Condition": "Invalid Image",
                        "Confidence (%)": 0.0,
                        "Latency (ms)": 0.0,
                        "Action": "-",
                    }
                )

        if flagged_count > 0:
            if lang == "hi":
                st.warning(
                    f"⚠️ **{flagged_count} फ़ाइल(लें) संदिग्ध पाई गईं** (कम हरा भाग, कम अंतर, या कम विश्वास)। "
                    "गैर-पत्ती (non-leaf) फ़ोटो के परिणाम पर सीधा भरोसा न करें।"
                )
            else:
                st.warning(
                    f"⚠️ **{flagged_count} file(s) flagged as suspect / out-of-distribution** "
                    "(low green foliage share, narrow top-1/top-2 margin, or below confidence threshold)."
                )

        bdf = pd.DataFrame(recs)
        st.dataframe(bdf, use_container_width=True, hide_index=True)
        c_dl1, c_dl2 = st.columns(2)
        c_dl1.download_button(L["dl_csv"], bdf.to_csv(index=False).encode("utf-8"), "leafcare_report.csv", "text/csv")
        c_dl2.download_button(L["dl_json"], json.dumps(recs, indent=2, ensure_ascii=False).encode("utf-8"), "leafcare_report.json", "application/json")
    else:
        st.info(L["batch_hint"])

with t_bench:
    st.subheader(L["bench_hdr"])
    st.progress(min(max(model_mb / EDGE_BUDGET_MB, 0.0), 1.0))
    st.caption(
        L["budget_cap"].format(
            sz=model_mb,
            cap=EDGE_BUDGET_MB,
            vgg_x=512.41 / max(model_mb, 0.01),
            res_x=90.10 / max(model_mb, 0.01),
        )
    )

    st.markdown(
        f"""
        <div class="edge-spec-card">
            <strong>📱 Offline-First Edge Hardware Readiness (Mechaverse'26 Target &lt; 15 MB)</strong><br/>
            • <strong>ONNX Artifact Size:</strong> {model_mb:.2f} MB (INT8 Quantized MobileNetV2 — fits comfortably in L3 CPU cache and low-RAM mobile/Raspberry Pi devices)<br/>
            • <strong>Compression Gain:</strong> ~{512.41 / max(model_mb, 0.01):.1f}× smaller than VGG16 (512.41 MB) and ~{90.10 / max(model_mb, 0.01):.1f}× smaller than ResNet50 (90.10 MB) while improving Test Accuracy to <strong>97.92%</strong><br/>
            • <strong>Runtime Engine:</strong> ONNX Runtime CPUExecutionProvider with graph fusion (<code>ORT_ENABLE_ALL</code>) — zero GPU dependency required in field deployments
        </div>
        """,
        unsafe_allow_html=True,
    )

    bdf_m = pd.DataFrame(
        {
            "Model": ["MobileNetV2 INT8 ONNX", "VGG16", "ResNet50"],
            "Test Accuracy (%)": [97.92, 86.87, 86.82],
            "Macro F1 (%)": [97.86, 85.06, 84.94],
            "Size (MB)": [round(model_mb, 2), 512.41, 90.10],
        }
    )
    g1, g2 = st.columns(2)
    with g1:
        st.markdown(f"**{L['acc_f1_chart']}**")
        st.bar_chart(bdf_m.set_index("Model")[["Test Accuracy (%)", "Macro F1 (%)"]], height=260)
    with g2:
        st.markdown(f"**{L['size_chart']}**")
        st.bar_chart(bdf_m.set_index("Model")[["Size (MB)"]], color="#fb7185", height=260)
    st.dataframe(bdf_m, use_container_width=True, hide_index=True)

with st.expander(L["prov_hdr"]):
    st.markdown(L["prov_body"])

st.markdown(f'<div class="site-foot">{L["footer"]}</div>', unsafe_allow_html=True)
