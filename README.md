
# Fitbit: Calorie Burn Prediction & Workout Pattern Clustering

## Project Overview
This project predicts calories burned during workouts using machine learning regression models
and discovers hidden workout behavior patterns using clustering.

## Technologies
Python, Pandas, NumPy, Scikit‑learn, Matplotlib, Seaborn

## Steps
1. Data preprocessing
2. Feature encoding and scaling
3. Regression models for calorie prediction
4. PCA dimensionality reduction
5. KMeans clustering for workout patterns

## Models Used
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- KNN Regressor
- Support Vector Regression

## Evaluation Metrics
Regression:
- MAE
- RMSE
- R² Score

Clustering:
- Silhouette Score

## Run the Project

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. The notebook loads the dataset from `dataset/Fitbit_dataset.csv`. If you move the data, adjust the path in the first code cell.

3. Open and execute `notebook/Fitbit_ML_Project.ipynb` in Jupyter or VS Code. All steps from preprocessing through modeling and visualization are included.

Alternatively, you can run the standalone script:
4. To launch the Streamlit app:

```bash
streamlit run streamlit_app.py
```

The web interface lets you inspect the dataset, input feature values (or select a row), and see calorie predictions from each model as well as a PCA-based cluster plot.

### Publishing as a repository

1. Create a new GitHub repository (e.g. `fitbit-ml-streamlit`).
2. In your local workspace run:

```bash
git init
git add .
git commit -m "Initial Fitbit ML project with Streamlit UI"
git branch -M main
git remote add origin https://github.com/<your-username>/fitbit-ml-streamlit.git
git push -u origin main
```

Adjust the remote URL above to match the repository you created.

The provided `.gitignore` excludes environment files, dataset, and caches; you should keep the dataset private or upload a sanitized version if needed.

```bash
python run_analysis.py
```

The script will also create a brief markdown summary under `report/summary.md` with the key metrics.
which performs the same pipeline and prints model metrics & silhouette score to the terminal.
