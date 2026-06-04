
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Car Price AI Predictor",
    page_icon="🚗",
    layout="wide"
)

# =========================
# UI DESIGN
# =========================
st.markdown("""
<style>

[data-testid="stAppViewContainer"]{
    background:
    linear-gradient(rgba(0,0,0,0.70), rgba(0,0,0,0.70)),
    url("https://images.unsplash.com/photo-1503376780353-7e6692767b70");
    background-size:cover;
    background-position:center;
}

.main-title{
    font-size:75px;
    font-weight:900;
    text-align:center;
    color:white;
}

.sub-title{
    font-size:28px;
    text-align:center;
    color:#ddd;
    margin-bottom:20px;
}

.card{
    background:rgba(255,255,255,0.12);
    padding:20px;
    border-radius:15px;
    backdrop-filter:blur(10px);
    color:white;
    font-size:22px;
}

label{
    font-size:22px !important;
    color:white !important;
    font-weight:bold !important;
}

.stButton>button{
    width:100%;
    height:70px;
    font-size:28px;
    font-weight:bold;
    background:#1976D2;
    color:white;
    border-radius:15px;
}

.result{
    background:#1B5E20;
    color:white;
    padding:25px;
    font-size:42px;
    text-align:center;
    border-radius:15px;
}

</style>
""", unsafe_allow_html=True)

# =========================
# TITLE
# =========================
st.markdown("<div class='main-title'>🚗 AI Car Price Predictor</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Machine Learning Powered Price Estimation System</div>", unsafe_allow_html=True)

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("carprice.csv")

# fix dataset issues
df.replace("?", np.nan, inplace=True)
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

df["price"] = df["price"].astype(float)

# =========================
# ENCODING
# =========================
encoders = {}

for col in df.select_dtypes(include="object").columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# =========================
# FEATURES
# =========================
X = df.drop("price", axis=1)
y = df["price"]

# =========================
# TRAIN MODEL (IMPROVED)
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=300,      # improved accuracy
    max_depth=12,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# PERFORMANCE
# =========================
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

col1, col2 = st.columns(2)

with col1:
    st.metric("R² Score (Accuracy)", f"{r2:.2f}")

with col2:
    st.metric("Mean Error (MAE)", f"{mae:,.0f}")

# =========================
# INFO BOX
# =========================
st.markdown("""
<div class='card'>
📌 This AI model predicts car price based on:
<ul>
<li>Engine Type</li>
<li>Horsepower</li>
<li>Fuel Type</li>
<li>City/Highway Mileage</li>
<li>Peak RPM</li>
</ul>
</div>
""", unsafe_allow_html=True)

# =========================
# INPUT
# =========================
st.markdown("### 📝 Enter Car Details")

user_input = {}

c1, c2 = st.columns(2)

for i, col in enumerate(X.columns):

    with [c1, c2][i % 2]:

        if col in encoders:

            options = list(encoders[col].classes_)
            val = st.selectbox(col, options)
            user_input[col] = encoders[col].transform([val])[0]

        else:
            user_input[col] = st.number_input(
                col,
                value=float(df[col].mean())
            )

# =========================
# PREDICTION
# =========================
if st.button("🔮 Predict Car Price"):

    input_df = pd.DataFrame([user_input])

    pred = model.predict(input_df)[0]

    # Convert to INR
    inr = pred * 85

    st.markdown(f"""
    <div class='result'>
    💰 Estimated Price<br><br>
    ₹ {inr:,.0f}
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class='card'>
    🤖 How AI Works:<br><br>

    Random Forest creates multiple decision trees and compares your car features
    with historical cars in dataset.<br><br>

    <b>Raw Prediction:</b> ${pred:,.0f}<br>
    <b>Converted Price:</b> ₹ {inr:,.0f}<br><br>

    ✔ Higher horsepower → higher price<br>
    ✔ Better fuel efficiency → lower cost impact<br>
    ✔ Engine type affects market value
    </div>
    """, unsafe_allow_html=True)

# =========================
# FEATURE IMPORTANCE
# =========================
st.markdown("### 📊 Feature Importance")

feat = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

fig, ax = plt.subplots(figsize=(10,5))
sns.barplot(data=feat, x="Importance", y="Feature", ax=ax)

st.pyplot(fig)

# =========================
# FOOTER
# =========================
st.markdown("---")
st.markdown("<center style='color:white;'>🚗 AI Car Price Prediction System</center>", unsafe_allow_html=True)