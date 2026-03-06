import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

@st.cache_data
def load_and_prepare():
    df = pd.read_csv('dataset/Fitbit_dataset.csv')
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    # encode categorical columns
    encoders = {}
    for col in df.select_dtypes(include='object').columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
    X = df.drop(columns=['Calories_Burned (kcal)'])
    y = df['Calories_Burned (kcal)']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    # train models
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(),
        "Random Forest": RandomForestRegressor(),
        "SVR": SVR(),
        "KNN": KNeighborsRegressor()
    }
    for m in models.values():
        m.fit(X_scaled, y)
    # clustering for visualization
    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(X_scaled)
    kmeans = KMeans(n_clusters=4, random_state=42).fit(pca_data)
    return df, scaler, models, pca, pca_data, kmeans, encoders

# load data and models
(df, scaler, models, pca, pca_data, kmeans, encoders) = load_and_prepare()

st.title("Fitbit Calorie Burn Predictor & Cluster Explorer")

if st.sidebar.checkbox("Show raw data"):
    st.dataframe(df.head())

# prediction interface
st.sidebar.header("Prediction Input")
use_sample = st.sidebar.checkbox("Use a row from dataset")
if use_sample:
    idx = st.sidebar.slider("Select index", 0, len(df) - 1, 0)
    row = df.iloc[idx:idx+1].copy()
else:
    # manual input
    data = {}
    for col in df.drop(columns=['Calories_Burned (kcal)']).columns:
        if df[col].dtype in [np.int64, np.float64]:
            data[col] = st.sidebar.number_input(col, float(df[col].min()), float(df[col].max()), float(df[col].mean()))
        else:
            opts = sorted(df[col].unique())
            data[col] = st.sidebar.selectbox(col, opts)
    row = pd.DataFrame([data])

st.subheader("Input data")
st.write(row)

# predict
scaled_row = scaler.transform(row)
preds = {name: model.predict(scaled_row)[0] for name, model in models.items()}
st.subheader("Model Predictions")
for name, val in preds.items():
    st.write(f"{name}: {val:.2f} kcal")

# clustering visualization
st.subheader("Workout Pattern Clusters")
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
scatter = ax.scatter(pca_data[:, 0], pca_data[:, 1], c=kmeans.labels_, cmap='tab10', alpha=0.6)
ax.set_xlabel('PCA1')
ax.set_ylabel('PCA2')
ax.set_title('Clusters (k=4)')
legend1 = ax.legend(*scatter.legend_elements(), title="Cluster")
ax.add_artist(legend1)
st.pyplot(fig)

 # show cluster of current row
if not row.empty:
    # transform the input row using the same PCA
    pca_point = pca.transform(scaler.transform(row))
    cluster_label = kmeans.predict(pca_point)[0]
    st.write(f"Selected sample belongs to cluster {cluster_label}")

st.markdown("---")
st.write("**Note:** models are trained on full dataset on load. Scroll back to input to change values and see updated predictions.")
