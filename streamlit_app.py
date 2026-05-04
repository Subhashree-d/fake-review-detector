"""
streamlit_app.py — Lightweight Fake Review Detector
Deployable on Streamlit Cloud (no PyTorch needed)
"""

import streamlit as st
import numpy as np
import re
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

nltk.download("vader_lexicon", quiet=True)

# ── Page config ──
st.set_page_config(
    page_title="ReviewGuard",
    page_icon="🕵️",
    layout="wide"
)

# ── Custom CSS ──
st.markdown("""
<style>
    .main { background: #0e1117; }
    .stTextArea textarea {
        background: #1a1d23;
        color: #e2e8f0;
        border: 1px solid #2d3748;
        border-radius: 10px;
        font-size: 15px;
    }
    .result-fake {
        background: rgba(248,113,113,0.1);
        border: 1px solid rgba(248,113,113,0.3);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .result-real {
        background: rgba(52,211,153,0.1);
        border: 1px solid rgba(52,211,153,0.3);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .metric-card {
        background: #1a1d23;
        border: 1px solid #2d3748;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ── Model (trained on startup) ──
@st.cache_resource
def load_model():
    """
    Train a lightweight TF-IDF + Logistic Regression model.
    Cached so it only trains once per session.
    """
    from sklearn.datasets import fetch_20newsgroups
    import pandas as pd

    # Sample training data
    fake_reviews = [
        "AMAZING!!! Best product EVER!!! I absolutely LOVE LOVE LOVE this!!!",
        "WOW incredible quality!! This is PERFECT in every single way!! Must buy now!!",
        "5 stars!!! Best product I have EVER purchased!!! Highly recommend to EVERYONE!!!",
        "Fantastic deal!!! Free shipping and amazing quality!!! Don't miss this offer!!!",
        "BEST BEST BEST product ever!!! Love love love it!!! Perfect perfect perfect!!!",
        "This product changed my life!!! Amazing quality!!! Best investment EVER!!!",
        "Wow just wow!!! Incredible product!!! Can't believe how amazing this is!!!",
        "Perfect in every way!!! Love this so much!!! Best purchase ever!!!",
        "OUTSTANDING quality!!! AMAZING price!!! BUY NOW before it sells out!!!",
        "Most amazing product I have ever seen absolutely perfect must buy!!!",
        "Best hotel ever!!! Amazing amazing amazing!!! Will definitely come back!!!",
        "Incredible experience!!! Perfect rooms!!! Best service EVER!!! Love it!!!",
        "WOW what an amazing hotel!!! Absolutely perfect in every single way!!!",
        "This hotel is INCREDIBLE!!! Best stay ever!!! Amazing staff!!! Love it!!!",
        "Fantastic hotel!!! Amazing deal!!! Perfect rooms!!! Best hotel ever!!!",
        "Absolutely love this place!!! Amazing amazing amazing!!! Best experience!!!",
        "Perfect service perfect rooms perfect everything!!! LOVE LOVE LOVE!!!",
        "This place is just WOW!!! Incredible staff!!! Amazing food!!! Best hotel!!!",
        "Outstanding hotel!!! Incredible value!!! Amazing experience!!! Recommend!!!",
        "Best product ever changed my life amazing quality perfect must buy now!!!",
        "Incredible deal love this product amazing amazing amazing highly recommend!!!",
        "Perfect outstanding quality best purchase of my life love it so much!!!",
        "WOW amazing product fantastic quality incredible price must have item!!!",
        "Best thing I ever bought perfect amazing love love love it so much!!!",
        "Absolutely perfect hotel amazing service incredible rooms best vacation ever!!!",
    ] * 4  # repeat to get more data

    real_reviews = [
        "I stayed here for a business trip. Room was clean but AC was a bit noisy. Breakfast had decent variety. Convenient location. Would stay again for the price.",
        "Bought this blender three months ago. Handles ice well and cleans easily. Motor is loud but expected. Good value for the price.",
        "Hotel was okay. Nothing special. Room was smaller than photos suggested and wifi was slow. Staff were friendly enough.",
        "Laptop stand is sturdy and does what it promises. Setup took 10 minutes. Height adjustment is stiff. Cooling improved noticeably.",
        "Stayed two nights for a conference. Room was clean. Shower pressure good but water took a while to heat up. Breakfast was average.",
        "Product works well for basic tasks. Design is simple and cleaning is straightforward. Not as powerful as expensive models.",
        "Hotel has a nice lobby and staff are helpful. Room had parking lot view rather than city view. Bed was comfortable.",
        "Second time buying this brand. Quality is consistent. Sizing runs slightly large so order down. Shipping was fast.",
        "Stayed during family vacation. Kids enjoyed the pool. Room service was slow but food was good when it arrived.",
        "Product arrived on time and matched description. Lightweight which is great for travel. Battery life is about 6 hours.",
        "Coffee maker works well for six months. Brews consistently. The carafe lid can be tricky but fine once you learn it.",
        "Hotel exceeded expectations for the price. Room was modern and clean. Gym was small but adequate. Free parking was a bonus.",
        "Headphones sound good for casual listening. Bass is a bit heavy. Comfortable for about two hours. Microphone works well.",
        "Checked in late and night staff were accommodating. Room was ready and clean. Mattress was firm which I prefer.",
        "Chair took 45 minutes to assemble and instructions were confusing. Once built it is comfortable for long work sessions.",
        "Restaurant at hotel was better than expected. Dinner was good twice. Service was attentive. Prices fair for a hotel.",
        "Bought this as a gift and recipient was pleased. Packaging was professional. Quality seems good for the price.",
        "Hotel was in good location near transport. Room was clean but showing age. Shower curtain needed replacing. Wifi worked.",
        "Vacuum cleaner has good suction on hardwood floors. On carpet it is adequate. Dustbin is easy to empty. Happy with purchase.",
        "Three nights for a work event. Conference facilities were well equipped. Guest rooms comfortable. Noise from corridor on first night.",
        "Product does exactly what it says. No surprises. Instructions were clear and setup was straightforward. Build quality feels solid.",
        "Hotel pool was well maintained. Room comfortable and housekeeping was thorough. Vending machines were out of stock often.",
        "Decent running shoes for the price. Took a few runs to break in but comfortable now. Good grip on pavement.",
        "Check in was smooth. Room had everything needed for a comfortable night. Limited parking during peak hours.",
        "Kitchen organizer solved a genuine problem in my drawer. Fits well and keeps things in place. Simple and functional.",
    ] * 4

    texts  = fake_reviews + real_reviews
    labels = [1]*len(fake_reviews) + [0]*len(real_reviews)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=5000,
                                   sublinear_tf=True, min_df=2)),
        ("clf",   LogisticRegression(max_iter=1000, C=1.0,
                                      class_weight="balanced"))
    ])
    pipeline.fit(texts, labels)
    return pipeline

sia   = SentimentIntensityAnalyzer()
model = load_model()

# ── Feature analysis ──
def analyze_review(text, rating, verified, review_count):
    words    = text.split()
    unique_w = set(w.lower() for w in words)
    excl     = text.count("!")
    caps     = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    rep      = (len(words) - len(unique_w)) / max(len(words), 1)
    lex_div  = len(unique_w) / max(len(words), 1)
    sentiment = sia.polarity_scores(text)["compound"]
    spam_words = ["buy now","free","limited","deal","must buy",
                  "offer","hurry","incredible","amazing","perfect",
                  "best ever","love love"]
    spam_hits = sum(1 for w in spam_words if w in text.lower())

    reasons = []
    rule_score = 0

    if excl > 5:       rule_score += 30; reasons.append(f"❗ Too many exclamation marks ({excl})")
    if caps > 0.25:    rule_score += 25; reasons.append(f"🔠 Excessive CAPITAL letters ({int(caps*100)}%)")
    if rep > 0.35:     rule_score += 20; reasons.append("🔁 High word repetition")
    if spam_hits > 0:  rule_score += spam_hits*15; reasons.append(f"📣 {spam_hits} spam keyword(s) found")
    if lex_div < 0.4:  rule_score += 10; reasons.append("📚 Low vocabulary variety")
    if sentiment > 0.85: rule_score += 10; reasons.append("😊 Suspiciously positive sentiment")
    if len(words) < 10: rule_score += 10; reasons.append("✂️ Very short review")
    if rating == 5 and rule_score > 20: reasons.append("⭐ 5-star with other suspicious signals")
    if review_count < 3: reasons.append("👤 Reviewer has very few reviews")

    # Rule-based override
    if rule_score >= 50:
        conf = min(0.97, 0.60 + rule_score/200)
        return 1, conf, reasons

    # ML prediction
    prob = model.predict_proba([text])[0][1]
    pred = 1 if prob >= 0.5 else 0

    if not reasons:
        if pred == 0:
            reasons.append("✅ No suspicious patterns found")
        else:
            reasons.append(f"🤖 ML model flagged as likely fake ({int(prob*100)}%)")

    return pred, prob, reasons

# ── UI ──────────────────────────────────────────────────

st.markdown("# 🕵️ ReviewGuard")
st.markdown("**Detect fake product reviews** using NLP and machine learning.")
st.divider()

col1, col2 = st.columns([2, 1])

with col1:
    review = st.text_area(
        "Review Text",
        placeholder="Paste a product review here…",
        height=160
    )

    # Quick examples
    ex_col1, ex_col2 = st.columns(2)
    with ex_col1:
        if st.button("⚠️ Load Fake Example"):
            st.session_state["example"] = "fake"
    with ex_col2:
        if st.button("✅ Load Real Example"):
            st.session_state["example"] = "real"

    if st.session_state.get("example") == "fake":
        review = "AMAZING!!! Best product EVER!!! I absolutely LOVE LOVE LOVE this!!! Everyone needs to buy this NOW! Free shipping!! Incredible deal! Perfect in every single way! Must buy!!! Limited time offer!!"
        st.session_state["example"] = None
    elif st.session_state.get("example") == "real":
        review = "I bought this for my morning commute. Build quality is decent for the price. The lid fits snugly and doesn't leak. My only gripe is it's not fully dishwasher safe. Coffee stayed warm for about 4 hours. Would recommend if on a budget."
        st.session_state["example"] = None

with col2:
    rating       = st.slider("⭐ Star Rating", 1.0, 5.0, 5.0, 0.5)
    verified     = st.toggle("✅ Verified Purchase")
    review_count = st.number_input("📊 Reviewer's Total Reviews", 0, 10000, 10)
    account_age  = st.number_input("📅 Account Age (days)", 0, 5000, 180)

st.divider()

if st.button("🔍 Analyze Review", use_container_width=True, type="primary"):
    if not review or len(review.strip()) < 5:
        st.warning("Please enter a review with at least 5 characters.")
    else:
        with st.spinner("Analyzing…"):
            pred, conf, reasons = analyze_review(
                review, rating, verified, review_count)

        conf_pct  = int(conf * 100)
        real_pct  = 100 - conf_pct

        st.divider()

        if pred == 1:
            st.markdown(f"""
            <div class="result-fake">
                <h2 style="color:#f87171;margin:0">🚨 Fake Review Detected</h2>
                <p style="color:#fca5a5;margin-top:8px">{conf_pct}% probability of being fake or misleading</p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-real">
                <h2 style="color:#34d399;margin:0">✅ Genuine Review</h2>
                <p style="color:#6ee7b7;margin-top:8px">{real_pct}% probability of being authentic</p>
            </div>""", unsafe_allow_html=True)

        st.markdown("###")

        m1, m2, m3 = st.columns(3)
        m1.metric("Confidence",   f"{conf_pct}%")
        m2.metric("Fake Prob",    f"{conf_pct}%")
        m3.metric("Real Prob",    f"{real_pct}%")

        st.progress(conf_pct)

        st.markdown("#### Why this verdict?")
        for r in reasons:
            st.markdown(f"- {r}")

        # History
        if "history" not in st.session_state:
            st.session_state.history = []
        st.session_state.history.insert(0, {
            "review": review[:80],
            "result": "Fake" if pred == 1 else "Real",
            "confidence": f"{conf_pct}%"
        })

st.divider()

# History table
st.markdown("### 📈 Recent Predictions")
if "history" in st.session_state and st.session_state.history:
    import pandas as pd
    df = pd.DataFrame(st.session_state.history[:10])
    st.dataframe(df, use_container_width=True)

    fake_count = sum(1 for h in st.session_state.history if h["result"]=="Fake")
    real_count = sum(1 for h in st.session_state.history if h["result"]=="Real")

    c1,c2,c3 = st.columns(3)
    c1.metric("Total Analyzed", len(st.session_state.history))
    c2.metric("Fake Detected",  fake_count)
    c3.metric("Genuine",        real_count)
else:
    st.info("No predictions yet. Analyze a review above!")
