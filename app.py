# ── Imports ──
from pathlib import Path
import os
import cv2
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
import helper
import settings
import time
import blockchain_page

# ── Environment Variables ──
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ── Page Config ──
st.set_page_config(
    page_title="EcoSense — AI Waste Detection",
    page_icon="♻️",
    layout="wide"
)

# ── Global CSS ──
with open("style.css", encoding="utf-8") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Sidebar ──
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <span class="logo-icon">♻</span>
        <span class="logo-text">EcoSense</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<p class="sidebar-label">Navigation</p>', unsafe_allow_html=True)
    page = st.selectbox("", ["🤖 AI Detection", "⛓ Blockchain Reward"], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("""
    <div class="sidebar-stats">
        <div class="stat-item">
            <span class="stat-icon">🌍</span>
            <div>
                <div class="stat-val">92%</div>
                <div class="stat-lbl">Model Accuracy</div>
            </div>
        </div>
        <div class="stat-item">
            <span class="stat-icon">♻️</span>
            <div>
                <div class="stat-val">15+</div>
                <div class="stat-lbl">Waste Classes</div>
            </div>
        </div>
        <div class="stat-item">
            <span class="stat-icon">⚡</span>
            <div>
                <div class="stat-val">Live</div>
                <div class="stat-lbl">Detection</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<p class="sidebar-footer">Powered by YOLOv8 + Groq AI</p>', unsafe_allow_html=True)

# ── Initialize session state ──
if "groq_client" not in st.session_state:
    st.session_state["groq_client"] = client

# ── Functions ──
def get_short_tip(items):
    try:
        items_str = ", ".join(i.replace("_", " ") for i in items)
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": "You are an Environmental Waste Management Expert. Provide a short professional tip (2-3 sentences) about proper disposal or recycling. Use clear and formal language."
                },
                {
                    "role": "user",
                    "content": f"The following waste items were detected: {items_str}. Provide a quick recommendation."
                }
            ]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}"

def get_deep_explanation(items):
    try:
        items_str = ", ".join(i.replace("_", " ") for i in items)
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": """You are a professional Waste Management and Recycling Expert.
Explain waste items in a structured and formal way. Include:
1. Waste Category (Recyclable / Non-Recyclable / Hazardous)
2. Why this waste belongs to this category
3. Step-by-step recycling or disposal method
4. Environmental impact if not disposed properly
5. Safety precautions (if hazardous)
6. Useful sustainability tips"""
                },
                {
                    "role": "user",
                    "content": f"The following waste items were detected: {items_str}. Please explain in detail."
                }
            ]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}"

# ══════════════════════════════════════════
# PAGE: AI DETECTION
# ══════════════════════════════════════════
if "AI Detection" in page:

    # ── Hero Section ──
    st.markdown("""
    <div class="hero-section">
        <div class="hero-content">
            <div class="hero-badge">🌿 AI-Powered Environmental Tech</div>
            <h1 class="hero-title">Intelligent Waste<br><span class="hero-accent">Segregation System</span></h1>
            <p class="hero-subtitle">Real-time waste detection using computer vision. Classify, segregate, and get AI-powered recycling guidance instantly.</p>
        </div>
        <div class="hero-images">
            <div class="hero-img-card">
                <img src="https://images.unsplash.com/photo-1535378917042-10a22c95931a?w=400&q=80" alt="Waste Detection"/>
                <div class="img-overlay">🎯 AI Detection</div>
            </div>
            <div class="hero-img-card">
                <img src="https://images.unsplash.com/photo-1604187351574-c75ca79f5807?w=400&q=80" alt="Waste Segregation"/>
                <div class="img-overlay">♻️ Segregation</div>
            </div>
            <div class="hero-img-card">
                <img src="https://images.unsplash.com/photo-1506748686214-e9df14d4d9d0?w=300&q=80" alt="Environment"/>
                <div class="img-overlay">🌍 Eco Impact</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Feature Pills ──
    st.markdown("""
    <div class="feature-pills">
        <span class="pill green">⚡ Live Webcam Detection</span>
        <span class="pill teal">🤖 AI-Powered Tips</span>
        <span class="pill amber">♻️ Smart Categorization</span>
        <span class="pill red">☣️ Hazard Detection</span>
    </div>
    """, unsafe_allow_html=True)

    model_path = Path(settings.DETECTION_MODEL)

    # ── Tabs ──
    tab1, tab2 = st.tabs(["📷  Waste Detection", "🤖  AI Chatbot"])

    # ══════════════════════════════
    # TAB 1: WASTE DETECTION
    # ══════════════════════════════
    with tab1:
        try:
            model = helper.load_waste_model()
        except Exception as ex:
            st.error(f"Model load failed: {model_path}")
            st.error(ex)

        # ── RESULTS VIEW ──
        if st.session_state.get("show_result", False) and st.session_state.get("last_detected_items"):
            items = st.session_state["last_detected_items"]
            screenshot = st.session_state.get("last_screenshot", None)

            recyclable     = [i for i in items if i.lower() in settings.RECYCLABLE]
            non_recyclable = [i for i in items if i.lower() in settings.NON_RECYCLABLE]
            hazardous      = [i for i in items if i.lower() in settings.HAZARDOUS]

            # ── Stats Row ──
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-icon">🔍</div>
                    <div class="metric-val">{len(items)}</div>
                    <div class="metric-lbl">Items Detected</div>
                </div>""", unsafe_allow_html=True)
            with m2:
                st.markdown(f"""
                <div class="metric-card green">
                    <div class="metric-icon">♻️</div>
                    <div class="metric-val">{len(recyclable)}</div>
                    <div class="metric-lbl">Recyclable</div>
                </div>""", unsafe_allow_html=True)
            with m3:
                st.markdown(f"""
                <div class="metric-card blue">
                    <div class="metric-icon">⛔</div>
                    <div class="metric-val">{len(non_recyclable)}</div>
                    <div class="metric-lbl">Non-Recyclable</div>
                </div>""", unsafe_allow_html=True)
            with m4:
                st.markdown(f"""
                <div class="metric-card red">
                    <div class="metric-icon">☣️</div>
                    <div class="metric-val">{len(hazardous)}</div>
                    <div class="metric-lbl">Hazardous</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            col1, col2, col3 = st.columns([1.1, 1, 1])

            with col1:
                st.markdown('<p class="col-label">📸 Detected Image</p>', unsafe_allow_html=True)
                if screenshot is not None and screenshot.size > 0:
                    st.image(screenshot, channels="BGR", use_container_width=True)

            with col2:
                st.markdown('<p class="col-label">🔍 Detection Result</p>', unsafe_allow_html=True)
                if not (recyclable or non_recyclable or hazardous):
                    st.warning("No categorized items detected.")
                if recyclable:
                    st.markdown(
                        "<div class='stRecyclable'><b>✅ Recyclable</b><br>• " + "<br>• ".join(recyclable) + "</div>",
                        unsafe_allow_html=True
                    )
                if non_recyclable:
                    st.markdown(
                        "<div class='stNonRecyclable'><b>⛔ Non-Recyclable</b><br>• " + "<br>• ".join(non_recyclable) + "</div>",
                        unsafe_allow_html=True
                    )
                if hazardous:
                    st.markdown(
                        "<div class='stHazardous'><b>☣️ Hazardous</b><br>• " + "<br>• ".join(hazardous) + "</div>",
                        unsafe_allow_html=True
                    )

            with col3:
                st.markdown('<p class="col-label">💡 AI Quick Tip</p>', unsafe_allow_html=True)
                with st.spinner("Generating tip..."):
                    tip = get_short_tip(items)
                st.markdown(f"""
                <div class="tip-card">
                    <div class="tip-icon">🌿</div>
                    <p>{tip}</p>
                    <div class="tip-footer">→ Detailed info in Chatbot tab</div>
                </div>
                """, unsafe_allow_html=True)

            st.session_state["detected_for_chatbot"] = items
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🔄  Detect Again", use_container_width=True):
                st.session_state["show_result"] = False
                st.session_state["last_detected_items"] = []
                st.session_state["last_screenshot"] = None
                st.session_state["detected_for_chatbot"] = []
                st.session_state["chat_history"] = []
                st.rerun()

        # ── DETECTION VIEW ──
        else:
            st.markdown("""
            <div class="detection-panel">
                <div class="detection-img-row">
                    <div class="d-img-wrap">
                        <img src="https://images.unsplash.com/photo-1567177662154-dfeb4c93b6ae?w=400&q=80" alt="waste"/>
                        <div class="d-img-label">Waste Items</div>
                    </div>
                    <div class="d-img-wrap">
                        <img src="https://images.unsplash.com/photo-1485827404703-89b55fcc595e?w=400&q=80" alt="ai"/>
                        <div class="d-img-label">AI Processing</div>
                    </div>
                    <div class="d-img-wrap">
                        <img src="https://images.unsplash.com/photo-1507146153580-69a1fe6d8aa1?w=400&q=80" alt="recycle"/>
                        <div class="d-img-label">Smart Recycling</div>
                    </div>
                </div>
                <div class="steps-row">
                    <div class="step-card"><div class="step-num">01</div><div class="step-txt">Allow webcam access</div></div>
                    <div class="step-arrow">→</div>
                    <div class="step-card"><div class="step-num">02</div><div class="step-txt">Hold waste item in front of camera</div></div>
                    <div class="step-arrow">→</div>
                    <div class="step-card"><div class="step-num">03</div><div class="step-txt">AI detects in 5 seconds</div></div>
                    <div class="step-arrow">→</div>
                    <div class="step-card"><div class="step-num">04</div><div class="step-txt">Get recycling tips</div></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if st.button("▶️  Start Detection", use_container_width=True):
                cap = cv2.VideoCapture(settings.WEBCAM_PATH if hasattr(settings, "WEBCAM_PATH") else 0)
                st_frame = st.empty()
                status_text = st.empty()
                detected_items = set()
                display_frame = None
                start_time = time.time()

                while time.time() - start_time < 5:
                    success, frame = cap.read()
                    if not success:
                        continue
                    elapsed = time.time() - start_time
                    remaining = max(0, 5 - int(elapsed))
                    pct = int((elapsed / 5) * 100)
                    status_text.markdown(f"""
                    <div class="detect-progress">
                        <div class="dp-top"><span>🔍 Detecting...</span><span>{remaining}s remaining</span></div>
                        <div class="prog-bar-bg"><div class="prog-bar-fill" style="width:{pct}%"></div></div>
                    </div>
                    """, unsafe_allow_html=True)
                    results = model.predict(frame, conf=0.5)
                    for r in results:
                        if r.boxes is not None:
                            for box in r.boxes:
                                cls = int(box.cls[0])
                                label = model.names[cls]
                                detected_items.add(label)
                    display_frame, _ = helper.draw_boxes(model, frame, results)
                    st_frame.image(display_frame, channels="BGR", use_container_width=True)

                cap.release()
                st_frame.empty()
                status_text.empty()

                if display_frame is not None:
                    helper.save_screenshot(display_frame)
                    st.session_state["last_screenshot"] = display_frame
                    st.session_state["last_detected_items"] = list(detected_items)
                    st.session_state["show_result"] = True
                st.rerun()

    # ══════════════════════════════
    # TAB 2: CHATBOT
    # ══════════════════════════════
    with tab2:
        st.markdown("""
        <div class="chatbot-header">
            <div class="chatbot-avatar">🤖</div>
            <div>
                <div class="chatbot-title">Waste Management AI Assistant</div>
                <div class="chatbot-status"><span class="status-dot"></span> Online — Ready to help</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if "detected_for_chatbot" in st.session_state and st.session_state["detected_for_chatbot"]:
            items = st.session_state["detected_for_chatbot"]
            st.markdown(f"""
            <div class="detected-banner">
                🔍 Auto-analyzing detected items: <b>{', '.join(items)}</b>
            </div>
            """, unsafe_allow_html=True)
            with st.spinner("Generating detailed analysis..."):
                deep_tip = get_deep_explanation(items)
            st.markdown("### 📋 Detailed Analysis")
            st.write(deep_tip)
            st.markdown("---")
            st.session_state["detected_for_chatbot"] = []

        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.chat_message("user").write(msg["text"])
            else:
                st.chat_message("assistant").write(msg["text"])

        user_input = st.chat_input("Ask about any waste item, recycling method, or disposal guide...")
        if user_input:
            st.chat_message("user").write(user_input)
            st.session_state.chat_history.append({"role": "user", "text": user_input})
            with st.spinner("Thinking..."):
                try:
                    response = client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        messages=[
                            {
                                "role": "system",
                                "content": "You are a professional Waste Management Assistant. Provide detailed and clear explanations about waste disposal, recycling methods, hazardous waste handling, and environmental impact. Your tone must be formal, educational, and informative."
                            },
                            {"role": "user", "content": user_input}
                        ]
                    )
                    answer = response.choices[0].message.content
                except Exception as e:
                    answer = f"Error: {str(e)}"
            st.chat_message("assistant").write(answer)
            st.session_state.chat_history.append({"role": "assistant", "text": answer})

# ══════════════════════════════════════════
# PAGE: BLOCKCHAIN REWARD
# ══════════════════════════════════════════
else:
    blockchain_page.show()