import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

print('Loading dataset...')
df = pd.read_csv('dataset/Fitbit_dataset.csv')
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])
print('Preprocessing...')
for col in df.select_dtypes(include='object').columns:
    df[col] = LabelEncoder().fit_transform(df[col])
X = df.drop(columns=['Calories_Burned (kcal)'])
y = df['Calories_Burned (kcal)']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

models = {"Linear Regression":LinearRegression(),
          "Decision Tree":DecisionTreeRegressor(),
          "Random Forest":RandomForestRegressor(),
          "SVR":SVR(),
          "KNN":KNeighborsRegressor()}

results = []
for name, model in models.items():
    print('Training', name)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    results.append((name, mae, rmse, r2))

print('Results:')
for r in results:
    print(r)

# write a brief summary to report folder
import os
os.makedirs('report', exist_ok=True)
with open('report/summary.md', 'w') as f:
    f.write('# Fitbit Project Summary\n')
    f.write('## Regression Metrics\n')
    for name, mae, rmse, r2 in results:
        f.write(f'- {name}: MAE={mae:.2f}, RMSE={rmse:.2f}, R2={r2:.4f}\n')

# clustering
print('Clustering...')
cluster_df = df.drop(columns=['Calories_Burned (kcal)'])
scaled_cluster = scaler.fit_transform(cluster_df)
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

pca = PCA(n_components=2)
pca_data = pca.fit_transform(scaled_cluster)
kmeans = KMeans(n_clusters=4, random_state=42)
clusters = kmeans.fit_predict(pca_data)
sil = silhouette_score(pca_data, clusters)
print('Silhouette', sil)
with open('report/summary.md', 'a') as f:
    f.write(f"\nSilhouette score (k=4): {sil:.4f}\n")
