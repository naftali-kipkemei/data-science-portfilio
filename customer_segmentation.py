import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def main():
    df = pd.read_csv("customer_data.csv")
    print("Dataset shape:", df.shape)
    print("Columns:", list(df.columns))

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if len(numeric_cols) >= 2:
        features = numeric_cols[:2]
        X = df[features].dropna()
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = KMeans(n_clusters=3, random_state=42, n_init=10)
        clusters = model.fit_predict(X_scaled)
        X = X.copy()
        X["Cluster"] = clusters
        print("\nCluster counts:\n", X["Cluster"].value_counts())
        print("\nCluster means:\n", X.groupby("Cluster")[features].mean())
    else:
        print("Need at least two numeric columns for K-Means clustering.")


if __name__ == "__main__":
    main()
  
