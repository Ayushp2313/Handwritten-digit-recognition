import streamlit as st
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
from PIL import Image
from predict import predict_digit
from streamlit_drawable_canvas import st_canvas

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# Custom CSS
# -----------------------------

st.markdown("""
<style>

.main{
background:#0E1117;
color:white;
}

.block-container{
padding-top:2rem;
padding-bottom:2rem;
}

.card{
background:#1b1f27;
padding:20px;
border-radius:18px;
box-shadow:0px 0px 15px rgba(0,0,0,.35);
}

.metric{
font-size:30px;
font-weight:bold;
color:#00D4FF;
}

.big-font{
font-size:45px;
font-weight:bold;
text-align:center;
}

.prediction{
font-size:100px;
text-align:center;
color:#00E676;
font-weight:bold;
}

.subtitle{
text-align:center;
color:#BBBBBB;
font-size:18px;
}

hr{
border:1px solid #333;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Header
# -----------------------------

st.markdown(
    """
    <div class='big-font'>
    🤖 Handwritten Digit Recognition
    </div>

    <div class='subtitle'>
    Deep Learning • CNN • TensorFlow • OpenCV • Streamlit
    </div>

    <br>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Sidebar
# -----------------------------

st.sidebar.title("Project")
st.sidebar.success("CNN Digit Recognition")
st.sidebar.markdown("---")

st.sidebar.write("### Model")
st.sidebar.info("Convolutional Neural Network")

st.sidebar.write("### Dataset")
st.sidebar.info("MNIST")

st.sidebar.write("### Classes")
st.sidebar.info("0 - 9 Digits")



# -----------------------------
# Metric Cards
# -----------------------------

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown("""
    <div class='card'>
    Accuracy<br>
    <div class='metric'>99%+</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class='card'>
    Model<br>
    <div class='metric'>CNN</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class='card'>
    Dataset<br>
    <div class='metric'>MNIST</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown("""
    <div class='card'>
    Classes<br>
    <div class='metric'>10</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

prediction = None
confidence = None
probabilities = None
preview = None

# ==========================
# Upload Section
# ==========================

st.markdown("## 📤 Upload a Digit")

tab1, tab2 = st.tabs(["📁 Upload Image", "✍️"])

with tab1:

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is not None:

        file_bytes = np.asarray(
            bytearray(uploaded_file.read()),
            dtype=np.uint8
        )

        image = cv2.imdecode(file_bytes, 1)

        preview = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if st.button("🔍 Predict Uploaded Image"):

            digit, confidence, probabilities = predict_digit(image)
            prediction = digit


with tab2:

    st.write("Draw a white digit on the black canvas.")

    canvas = st_canvas(
        fill_color="black",
        stroke_width=18,
        stroke_color="white",
        background_color="black",
        width=300,
        height=300,
        drawing_mode="freedraw",
        key="canvas"
    )

    if canvas.image_data is not None:

        raw = canvas.image_data.astype(np.uint8)
        img = cv2.cvtColor(raw, cv2.COLOR_RGBA2RGB)

        
        has_drawing = np.sum(img) > 10000

        if has_drawing:

            preview = img

            st.caption("Live preview of your drawing:")
            st.image(preview, width=150)

            if st.button("🤖 Predict Drawing"):

                digit, confidence, probabilities = predict_digit(img)
                prediction = digit

        else:
            st.info("✏️ Draw a digit above — nothing detected yet.")


st.markdown("---")

# ==========================
# Prediction Area
# ==========================

if prediction is not None:

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("## 🖼 Preview")
        st.image(
            preview,
            use_container_width=True
        )

    with col2:
        st.markdown("## 🤖 Prediction")

        st.markdown(
            f"""
            <div class='prediction'>
            {prediction}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.progress(float(confidence))
        st.success(f"Confidence : {confidence * 100:.2f}%")

        st.markdown("### Model Confidence")

        st.metric("Predicted Digit", prediction)
        st.metric("Accuracy", f"{confidence * 100:.2f}%")

    st.markdown("---")

    st.markdown("## 📊 Probability Distribution")

    df = pd.DataFrame({
        "Digit": list(range(10)),
        "Probability": probabilities
    })

    fig = px.bar(
        df,
        x="Digit",
        y="Probability",
        text="Probability",
        color="Probability",
        color_continuous_scale="Turbo"
    )

    fig.update_layout(
        template="plotly_dark",
        height=450,
        xaxis_title="Digit",
        yaxis_title="Probability",
        font=dict(size=16),
        title="Prediction Probability"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}",
        textposition="outside"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.markdown("### 📋 Probability Table")

    table = pd.DataFrame({
        "Digit": range(10),
        "Probability (%)": np.round(probabilities * 100, 2)
    })

    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True
    )

else:
    st.info("Upload an image or draw a digit to begin prediction.")

# ==========================================================
# Prediction History
# ==========================================================

if "history" not in st.session_state:
    st.session_state.history = []

if prediction is not None:

    st.session_state.history.insert(
        0,
        {
            "Digit": prediction,
            "Confidence": round(confidence * 100, 2)
        }
    )

    st.session_state.history = st.session_state.history[:10]

st.markdown("---")

st.subheader("🕘 Recent Predictions")

if len(st.session_state.history) > 0:

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "📥 Download Prediction History",
        csv,
        "prediction_history.csv",
        "text/csv"
    )

else:
    st.info("No predictions yet.")

# ==========================================================
# Clear Button
# ==========================================================

col1, col2, col3 = st.columns([1, 1, 1])

with col2:
    if st.button("🗑 Clear Prediction History"):
        st.session_state.history = []
        st.rerun()

st.markdown("<br>", unsafe_allow_html=True)

# ==========================================================
# About Project
# ==========================================================

with st.expander("ℹ About This Project"):

    st.markdown("""
### Handwritten Digit Recognition using Deep Learning

This application recognizes handwritten digits using a
Convolutional Neural Network (CNN) trained on the MNIST dataset.

### Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- Streamlit
- Plotly
- NumPy
- Pandas

### Workflow

1. Upload or Draw a digit.
2. Image preprocessing.
3. CNN Prediction.
4. Display confidence scores.
5. Show probability chart.

### Model

CNN Architecture

Conv2D (32)
↓
MaxPool
↓
Conv2D (64)
↓
MaxPool
↓
Dense (128)
↓
Output (10 Classes)

Dataset: MNIST
Accuracy: ~99%

Developed as a Final Year AI Project.
""")

st.markdown("<br><br>", unsafe_allow_html=True)

# ==========================================================
# Footer
# ==========================================================

st.markdown("""
<hr>

<div style='text-align:center;'>

<h3>🤖 Handwritten Digit Recognition</h3>



</div>
""", unsafe_allow_html=True)
