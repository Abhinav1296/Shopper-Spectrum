import streamlit as st
import numpy as np
import joblib
import pickle
import difflib
from PIL import Image

# ------------- SETTINGS AND LOADS -------------
st.set_page_config(
    page_title="🛍️ Shopper Spectrum AI",
    layout="centered",
    page_icon="🛒"
)

# Custom CSS for glowing headers and section backgrounds
st.markdown("""
    <style>
    .stApp {
        background-image: linear-gradient(to bottom right,#f9fffa,#fef7fb 90%);
    }
    .title-main {
        font-size: 2.6rem; font-weight: 800; letter-spacing:.06em;
        background: linear-gradient(90deg,#028174,#00c1d6 80%); -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3em;
        text-shadow: 1px 3px 19px #81f9e5ac;
    }
    .ai-tip {
        color: #33b8b6;
        background: #fffdf6cc;
        border-left: 4px solid #81c784;
        padding: 10px 26px;
        border-radius: 8px;
        margin: 16px 0 24px 0;
        font-size: 1.08rem;
    }
    .card {
        border-radius: 12px;
        background: #f7faf9;
        box-shadow: 0px 3px 24px #c2edda42;
        padding: 24px 36px 18px 36px;
        margin-bottom: 1.5em;
        border: 1px solid #e2fef7;
    }
    </style>
""", unsafe_allow_html=True)

# ------------- LOAD PIPELINE COMPONENTS -------------
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")
pt = joblib.load("powertransformer.pkl")
kmeans = joblib.load("kmeans_model.pkl")
try:
    with open("similarity_matrix.pkl", "rb") as f:
        similarity_matrix = pickle.load(f)
except Exception:
    similarity_matrix = None

cluster_labels = {
    0: "Potential Loyalist",
    1: "New Customer",
    2: "High-Value",
    3: "Occasional",
    4: "At-Risk",
    5: "Regular",
    6: "Churned",
    7: "Loyal",
    8: "Seasonal",
    9: "VIP / Premium"
}

# ------------- STUNNING TITLE -------------
st.markdown('<div class="title-main">🛍️ Shopper Spectrum AI Dashboard</div>', unsafe_allow_html=True)
st.caption("Unlocking business intelligence with AI-driven segmentation and recommendation")

# ------------- SIDEBAR NAVIGATION -------------
st.sidebar.image("https://img.icons8.com/3d-fluency/94/shopping-cart-loaded.png", width=78)
module = st.sidebar.selectbox(
    "💡 Choose a Module",
    ["Customer Segmentation", "Product Recommendation"],
    help="Switch between customer clustering and product recommendations powered by AI."
)

st.sidebar.markdown("---")
st.sidebar.write("✨ [Tip] For best predictions, input real purchase data! Test extreme or moderate RFM values for fun.")

# ------------- CUSTOMER SEGMENTATION MODULE -------------
if module == "Customer Segmentation":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("Customer Segmentation Input & AI Insights")
    st.write("Get instant, AI-powered cluster predictions with business explanation for your customers!")

    with st.form("rfm_form"):
        recency = st.number_input(
            "Recency (days since last purchase)",
            min_value=0,
            value=30,
            step=1,
            help="How many days since the last purchase? Lower means more recently active."
        )
        frequency = st.number_input(
            "Frequency (number of purchases)",
            min_value=0,
            value=5,
            step=1,
            help="Total number of distinct purchases."
        )
        monetary_input = st.text_input(
            "Monetary (total spend in ₹)",
            value="500",
            help="How much has the customer spent in total?"
        )

        submitted = st.form_submit_button("🔮 Predict Segment")

    st.markdown('</div>', unsafe_allow_html=True)

    if submitted:
        try:
            monetary = float(monetary_input)
            if monetary < 0:
                st.error("Please enter a non-negative value for Monetary.")
            else:
                input_data = np.array([[recency, frequency, monetary]], dtype=float)
                input_data[:, 1] = np.log1p(input_data[:, 1])
                input_data[:, 2] = np.log1p(input_data[:, 2])
                input_data = pt.transform(input_data)
                input_data = pca.transform(input_data)
                input_data = scaler.transform(input_data)
                cluster = int(kmeans.predict(input_data)[0])
                segment = cluster_labels.get(cluster, f"Cluster {cluster}")

                st.success(f"🎯 **Segment: {segment}**  &nbsp; _(Cluster {cluster})_")
                segment_desc = {
                    "Potential Loyalist": "Moderate recency, solid frequency/spend—nurture these rising stars.",
                    "New Customer": "Engage now! Recent joins, show onboarding offers.",
                    "High-Value": "Your absolute best! Reward and retain at all costs.",
                    "Occasional": "Sporadic buyers—remind them to return more often.",
                    "At-Risk": "They’re slipping—send win-back campaigns.",
                    "Regular": "Reliable core customers—keep their loyalty.",
                    "Churned": "Inactive for too long—send special re-activation.",
                    "Loyal": "Consistent and valuable—give them special treatment.",
                    "Seasonal": "Respond around events/festivals. Plan targeted seasonal offers.",
                    "VIP / Premium": "Elite, spend-happy customers—offer exclusive perks."
                }
                st.markdown(
                    f"<div class='ai-tip'><b>AI Insight:</b> {segment_desc.get(segment, 'Segment definition not available.')}</div>",
                    unsafe_allow_html=True)
        except ValueError:
            st.error("Please enter a valid (numeric) value for Monetary.")
        except Exception as e:
            st.error(f"⚠️ Prediction failed: {e}")

# ------------- PRODUCT RECOMMENDATION MODULE -------------
elif module == "Product Recommendation":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("🎯 Product Recommendation Engine")
    st.write(
        "Enter a product name (or part of it)—the AI will auto-correct and recommend 5 best matches."
    )

    product_name = st.text_input(
        "Product name or keyword (e.g., 'beaker', 'heart')",
        help="No need for exact match—AI will match close names or suggest alternatives!"
    )

    if st.button("🔎 Get Recommendations"):
        if similarity_matrix is None:
            st.error("Recommendations unavailable (no similarity matrix file found).")
        else:
            # Case-insensitive, typo-tolerant matching
            all_products = [name.strip() for name in similarity_matrix.columns]
            all_lower = {name.lower(): name for name in all_products}
            input_key = product_name.lower().strip()
            matched = all_lower.get(input_key, None)

            if not matched:
                close = difflib.get_close_matches(input_key, all_lower.keys(), n=1, cutoff=0.7)
                matched = all_lower[close[0]] if close else None

            if matched:
                similar_items = (
                    similarity_matrix[matched]
                    .drop(matched)
                    .sort_values(ascending=False)
                    .head(5)
                )
                st.success(f"Top 5 similar products for: **{matched}**")
                for i, (desc, score) in enumerate(similar_items.items(), start=1):
                    st.markdown(
                        f"<div style='"
                        f"background:linear-gradient(88deg,#e0f7fa 60%,#fff6fa); "
                        f"border-left:6px solid #00b894;padding:13px 20px;"
                        f"margin-bottom:6px;border-radius:7px;'>"
                        f"<span style='font-size:1.12em;font-weight:500'>{i}. {desc}</span>"
                        f"<span style='float:right;color:#009688'>Similarity: <b>{score:.2f}</b></span>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
            else:
                st.error("❌ Product not found or too ambiguous. Try a different name, or check spelling.")
    st.markdown('</div>', unsafe_allow_html=True)

else:
    st.markdown(
        "<div class='ai-tip'>👈 Choose a module from the sidebar to get started. "
        "You'll unlock smart segmentation and instant recommendations with just a few clicks!</div>",
        unsafe_allow_html=True
    )

# ------------- FOOTER with flair -------------
st.markdown(
    """
    <hr style="margin-top:40px">
    <center>
      <small>✨ <b>Shopper Spectrum AI</b> powered by Machine Learning — Transform your business throughout the world.<br>
     <i>© 2025 Shopper Spectrum Team.</i></small>
    </center>
    <center>
    <span style='font-size:1.1em;color:#8b7dff;font-weight:bold'>Made with 💗 by Abhinav Viswanathula.</span></i>
    </center>
    """,
    unsafe_allow_html=True
)
