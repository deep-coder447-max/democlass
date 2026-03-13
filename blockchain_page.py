# blockchain_page.py

import streamlit as st
from blockchain_reward import reward_user
from web3 import Web3
from dotenv import load_dotenv
import os
import cv2
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

# ─────────────────────────────
# Load environment variables
# ─────────────────────────────
load_dotenv()
DEFAULT_WALLET = os.getenv("WALLET_ADDRESS")


# ─────────────────────────────
# Load CNN Waste Model
# ─────────────────────────────
@st.cache_resource(show_spinner=True)
def load_cnn_model():
    return load_model("models/waste_model.h5")


cnn_model = load_cnn_model()


# ─────────────────────────────
# CNN Waste Detection Function
# ─────────────────────────────
def check_waste_cnn(image):
    img = cv2.resize(image, (128, 128))
    img = img / 255.0
    img = np.reshape(img, (1, 128, 128, 3))
    prediction = cnn_model.predict(img)
    waste_confidence     = float(prediction[0][0]) * 100
    non_waste_confidence = float(prediction[0][1]) * 100
    predicted_label      = int(np.argmax(prediction))
    is_waste             = (predicted_label == 0)
    return is_waste, waste_confidence, non_waste_confidence


# ─────────────────────────────
# Token reward logic
# ─────────────────────────────
def calculate_tokens(waste_confidence):
    if waste_confidence >= 80:
        return 5
    elif waste_confidence >= 60:
        return 3
    elif waste_confidence >= 40:
        return 1
    else:
        return 0


# ─────────────────────────────
# Streamlit Page
# ─────────────────────────────
def show():

    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=DM+Mono:wght@400;500&display=swap');

    .bc-header {
        text-align: center;
        padding: 2rem 0 2rem;
    }
    .bc-header-badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 2px;
        color: #4ade80;
        background: rgba(74,222,128,0.08);
        border: 1px solid rgba(74,222,128,0.2);
        padding: 0.3rem 1rem;
        border-radius: 99px;
        margin-bottom: 1rem;
    }
    .bc-header h1 {
        font-family: 'Outfit', sans-serif !important;
        font-size: 2.4rem !important;
        font-weight: 800 !important;
        color: #e2e8f0 !important;
        margin: 0 0 0.6rem !important;
        letter-spacing: -0.5px !important;
    }
    .bc-header p {
        font-size: 0.95rem !important;
        color: #64748b !important;
        margin: 0 !important;
    }

    .how-it-works {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 6px;
        margin-bottom: 2rem;
        flex-wrap: wrap;
    }
    .hiw-step {
        display: flex;
        align-items: center;
        gap: 8px;
        background: #1c2333;
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 12px;
        padding: 0.6rem 1rem;
        font-size: 0.8rem;
        color: #94a3b8;
        font-family: 'Outfit', sans-serif;
    }
    .hiw-num {
        width: 22px; height: 22px;
        background: rgba(74,222,128,0.12);
        border: 1px solid rgba(74,222,128,0.25);
        border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        font-size: 0.68rem; font-weight: 700; color: #4ade80;
        flex-shrink: 0;
    }
    .hiw-arrow { color: #2d3748; font-size: 1rem; }

    .token-stats {
        display: flex;
        gap: 12px;
        margin-bottom: 2rem;
    }
    .ts-card {
        flex: 1;
        background: #1c2333;
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 14px;
        padding: 1rem;
        text-align: center;
        transition: border-color 0.2s, transform 0.2s;
    }
    .ts-card:hover { border-color: rgba(74,222,128,0.25); transform: translateY(-2px); }
    .ts-icon { font-size: 1.3rem; margin-bottom: 0.3rem; }
    .ts-val { font-size: 1.3rem; font-weight: 800; color: #4ade80; font-family: 'Outfit', sans-serif; line-height: 1.2; }
    .ts-lbl { font-size: 0.68rem; color: #475569; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }

    .section-label {
        font-family: 'Outfit', sans-serif;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #475569;
        margin-bottom: 0.5rem;
        display: block;
    }

    .stTextInput > div > div > input {
        background: #0e1117 !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 12px !important;
        color: #e2e8f0 !important;
        font-family: 'DM Mono', monospace !important;
        font-size: 0.85rem !important;
        padding: 0.75rem 1rem !important;
        transition: border-color 0.2s, box-shadow 0.2s !important;
    }
    .stTextInput > div > div > input:focus {
        border-color: #4ade80 !important;
        box-shadow: 0 0 0 3px rgba(74,222,128,0.1) !important;
    }

    [data-testid="stFileUploader"] > div {
        background: #0e1117 !important;
        border: 1.5px dashed rgba(74,222,128,0.2) !important;
        border-radius: 16px !important;
        transition: all 0.2s !important;
    }
    [data-testid="stFileUploader"] > div:hover {
        border-color: rgba(74,222,128,0.45) !important;
        background: rgba(74,222,128,0.02) !important;
    }

    .preview-wrap {
        background: #0e1117;
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 16px;
        overflow: hidden;
    }
    .preview-header {
        padding: 0.75rem 1rem;
        border-bottom: 1px solid rgba(255,255,255,0.05);
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .preview-title {
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #475569;
        font-family: 'Outfit', sans-serif;
    }
    .preview-ready {
        font-size: 0.65rem;
        color: #4ade80;
        background: rgba(74,222,128,0.1);
        border: 1px solid rgba(74,222,128,0.2);
        padding: 0.15rem 0.55rem;
        border-radius: 99px;
        font-family: 'Outfit', sans-serif;
        font-weight: 500;
    }
    .preview-body { padding: 0.8rem; }
    .file-info {
        display: flex;
        align-items: center;
        gap: 8px;
        margin-top: 0.7rem;
        padding: 0.55rem 0.8rem;
        background: rgba(255,255,255,0.03);
        border-radius: 8px;
        border: 1px solid rgba(255,255,255,0.05);
    }
    .file-name {
        font-family: 'DM Mono', monospace;
        font-size: 0.76rem;
        color: #94a3b8;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }

    .empty-preview {
        background: #0e1117;
        border: 1.5px dashed rgba(255,255,255,0.05);
        border-radius: 16px;
        padding: 3.5rem 1rem;
        text-align: center;
        color: #334155;
        font-family: 'Outfit', sans-serif;
        font-size: 0.83rem;
    }

    .wallet-warn {
        display: flex;
        align-items: flex-start;
        gap: 10px;
        background: rgba(146,64,14,0.12);
        border: 1px solid rgba(146,64,14,0.35);
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        margin-top: 0.5rem;
    }
    .wallet-warn-text {
        font-size: 0.84rem;
        color: #fcd34d;
        font-family: 'Outfit', sans-serif;
        line-height: 1.5;
    }

    .stButton > button {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        background: linear-gradient(135deg, #16a34a 0%, #4ade80 100%) !important;
        color: #052e16 !important;
        border: none !important;
        border-radius: 14px !important;
        padding: 0.8rem 2rem !important;
        transition: all 0.25s ease !important;
        box-shadow: 0 4px 24px rgba(74,222,128,0.2) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 32px rgba(74,222,128,0.4) !important;
    }

    .res-card {
        border-radius: 16px;
        padding: 1.5rem 1.8rem;
        margin-top: 1.2rem;
        animation: fadeSlideIn 0.35s ease forwards;
        font-family: 'Outfit', sans-serif;
    }
    .res-card.success { background: linear-gradient(135deg, #052e16, #064e24); border: 1px solid #166534; }
    .res-card.error   { background: linear-gradient(135deg, #2d0a0a, #1f0606); border: 1px solid #991b1b; }
    .res-card.warning { background: linear-gradient(135deg, #2d1f04, #1f1506); border: 1px solid #92400e; }
    .res-title { font-size: 1.1rem; font-weight: 700; margin-bottom: 1rem; }
    .res-card.success .res-title { color: #86efac; }
    .res-card.error   .res-title { color: #fca5a5; }
    .res-card.warning .res-title { color: #fcd34d; }
    .res-divider { border: none; border-top: 1px solid rgba(255,255,255,0.07); margin: 1rem 0; }

    .conf-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.4rem; }
    .conf-label { font-size: 0.82rem; color: #64748b; }
    .conf-value { font-size: 0.82rem; font-weight: 600; color: #cbd5e1; }
    .conf-bar-bg { background: rgba(255,255,255,0.05); border-radius: 99px; height: 6px; margin-bottom: 1rem; overflow: hidden; }
    .conf-bar-fill { height: 100%; border-radius: 99px; }
    .conf-bar-fill.waste     { background: linear-gradient(90deg, #16a34a, #4ade80); box-shadow: 0 0 8px rgba(74,222,128,0.3); }
    .conf-bar-fill.non-waste { background: linear-gradient(90deg, #dc2626, #f87171); }

    .token-badge {
        display: inline-flex; align-items: center; gap: 8px;
        background: rgba(74,222,128,0.1); border: 1px solid rgba(74,222,128,0.3);
        border-radius: 99px; padding: 0.5rem 1.2rem;
        font-size: 0.92rem; font-weight: 700; color: #4ade80; margin-top: 0.8rem;
    }
    .tx-box {
        background: rgba(0,0,0,0.4); border: 1px solid rgba(255,255,255,0.06);
        border-radius: 10px; padding: 0.9rem 1rem;
        font-family: 'DM Mono', monospace; font-size: 0.75rem;
        color: #5eead4; word-break: break-all; margin-top: 0.8rem; line-height: 1.6;
    }
    .tip-text { font-size: 0.82rem; color: #475569; line-height: 1.7; margin-top: 0.5rem; }

    @keyframes fadeSlideIn {
        from { opacity: 0; transform: translateY(12px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    </style>
    """, unsafe_allow_html=True)

    # ── Header ──
    st.markdown("""
    <div class="bc-header">
        <div class="bc-header-badge">⛓ Polygon Blockchain</div>
        <h1>Blockchain Waste Reward</h1>
        <p>Upload a waste image · AI verifies · Earn tokens instantly</p>
    </div>
    """, unsafe_allow_html=True)

    # ── How It Works ──
    st.markdown("""
    <div class="how-it-works">
        <div class="hiw-step"><div class="hiw-num">1</div> Enter Wallet</div>
        <div class="hiw-arrow">→</div>
        <div class="hiw-step"><div class="hiw-num">2</div> Upload Image</div>
        <div class="hiw-arrow">→</div>
        <div class="hiw-step"><div class="hiw-num">3</div> AI Verifies</div>
        <div class="hiw-arrow">→</div>
        <div class="hiw-step"><div class="hiw-num">4</div> 🎁 Earn Tokens</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Token Tiers ──
    st.markdown("""
    <div class="token-stats">
        <div class="ts-card">
            <div class="ts-icon">🎯</div>
            <div class="ts-val">40%+</div>
            <div class="ts-lbl">Min Confidence</div>
        </div>
        <div class="ts-card">
            <div class="ts-icon">🥉</div>
            <div class="ts-val">1 Token</div>
            <div class="ts-lbl">40–59%</div>
        </div>
        <div class="ts-card">
            <div class="ts-icon">🥈</div>
            <div class="ts-val">3 Tokens</div>
            <div class="ts-lbl">60–79%</div>
        </div>
        <div class="ts-card">
            <div class="ts-icon">🥇</div>
            <div class="ts-val">5 Tokens</div>
            <div class="ts-lbl">80%+</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Two Column Layout ──
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown('<span class="section-label">💳 Wallet Address</span>', unsafe_allow_html=True)
        wallet = st.text_input(
            "wallet",
            value=DEFAULT_WALLET,
            placeholder="0x...",
            label_visibility="collapsed"
        )

        if wallet and not Web3.is_address(wallet):
            st.markdown("""
            <div class="wallet-warn">
                <div>⚠️</div>
                <div class="wallet-warn-text">
                    <b>Invalid Wallet Address</b><br>
                    Enter a valid Ethereum/Polygon address starting with <code>0x</code>
                </div>
            </div>
            """, unsafe_allow_html=True)
            return

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<span class="section-label">🖼️ Upload Waste Image</span>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "upload",
            type=["png", "jpg", "jpeg"],
            label_visibility="collapsed"
        )

    with col_right:
        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.markdown("""
            <div class="preview-wrap">
                <div class="preview-header">
                    <div class="preview-title">📸 Image Preview</div>
                    <div class="preview-ready">✓ Ready</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.image(image, use_container_width=True)
            st.markdown(f"""
            <div class="file-info">
                <span>📄</span>
                <span class="file-name">{uploaded_file.name}</span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="empty-preview">
                <div style="font-size:2.5rem;margin-bottom:0.7rem;">🖼️</div>
                <div>Image preview will appear here</div>
                <div style="font-size:0.75rem;margin-top:0.3rem;color:#1e293b;">PNG, JPG, JPEG supported</div>
            </div>
            """, unsafe_allow_html=True)

    # ── Verify Button + Results ──
    if uploaded_file:
        st.markdown("<br>", unsafe_allow_html=True)
        verify_btn = st.button("🔍  Verify & Claim Tokens", use_container_width=True)

        if verify_btn:
            if not wallet:
                st.markdown("""
                <div class="res-card error">
                    <div class="res-title">❌ Wallet Address Required</div>
                    <div class="tip-text">Please enter your wallet address before verifying.</div>
                </div>
                """, unsafe_allow_html=True)
                return

            image = Image.open(uploaded_file).convert("RGB")
            img_array = np.array(image)

            with st.spinner("🧠 AI analyzing image..."):
                is_waste, waste_conf, non_waste_conf = check_waste_cnn(img_array)
                tokens = calculate_tokens(waste_conf) if is_waste else 0

            # ── NON-WASTE ──
            if not is_waste:
                st.markdown(f"""
                <div class="res-card error">
                    <div class="res-title">🚫 Non-Waste Image Detected</div>
                    <hr class="res-divider"/>
                    <div class="conf-row">
                        <span class="conf-label">Waste Probability</span>
                        <span class="conf-value">{waste_conf:.1f}%</span>
                    </div>
                    <div class="conf-bar-bg">
                        <div class="conf-bar-fill waste" style="width:{waste_conf:.1f}%"></div>
                    </div>
                    <div class="conf-row">
                        <span class="conf-label">Non-Waste Probability</span>
                        <span class="conf-value">{non_waste_conf:.1f}%</span>
                    </div>
                    <div class="conf-bar-bg">
                        <div class="conf-bar-fill non-waste" style="width:{non_waste_conf:.1f}%"></div>
                    </div>
                    <hr class="res-divider"/>
                    <div class="tip-text">
                        ❌ <b>No reward issued.</b> Only waste images qualify for blockchain tokens.<br>
                        Try uploading images of plastic bottles, paper, metal cans, or other waste items.
                    </div>
                </div>
                """, unsafe_allow_html=True)
                return

            # ── LOW CONFIDENCE ──
            if tokens == 0:
                st.markdown(f"""
                <div class="res-card warning">
                    <div class="res-title">⚠️ Low Confidence — No Reward</div>
                    <hr class="res-divider"/>
                    <div class="conf-row">
                        <span class="conf-label">Waste Confidence</span>
                        <span class="conf-value">{waste_conf:.1f}%</span>
                    </div>
                    <div class="conf-bar-bg">
                        <div class="conf-bar-fill waste" style="width:{waste_conf:.1f}%"></div>
                    </div>
                    <hr class="res-divider"/>
                    <div class="tip-text">
                        Minimum <b>40% confidence</b> required to claim tokens.<br>
                        Try uploading a clearer image with waste more prominently visible.
                    </div>
                </div>
                """, unsafe_allow_html=True)
                return

            # ── SUCCESS ──
            st.markdown(f"""
            <div class="res-card success">
                <div class="res-title">✅ Waste Verified Successfully!</div>
                <hr class="res-divider"/>
                <div class="conf-row">
                    <span class="conf-label">Waste Confidence</span>
                    <span class="conf-value">{waste_conf:.1f}%</span>
                </div>
                <div class="conf-bar-bg">
                    <div class="conf-bar-fill waste" style="width:{waste_conf:.1f}%"></div>
                </div>
                <div class="token-badge">🎁 &nbsp;{tokens} Token{'s' if tokens > 1 else ''} Eligible</div>
            </div>
            """, unsafe_allow_html=True)

            with st.spinner("⛓ Processing blockchain transaction..."):
                tx = reward_user(wallet, tokens)

            if tx.startswith("0x"):
                st.markdown(f"""
                <div class="res-card success">
                    <div class="res-title">🎉 Tokens Sent Successfully!</div>
                    <hr class="res-divider"/>
                    <span class="conf-label">Transaction Hash</span>
                    <div class="tx-box">{tx}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="res-card error">
                    <div class="res-title">❌ Transaction Failed</div>
                    <hr class="res-divider"/>
                    <div class="tip-text">{tx}</div>
                </div>
                """, unsafe_allow_html=True)