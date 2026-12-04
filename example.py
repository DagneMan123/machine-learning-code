import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans

#create dataset
data = {
    "maths": [85, 90, 78, 92, 88, 80, 87, 91, 79],
    "c++ programming": [88, 85, 82, 90, 87, 84, 89, 86, 81]
}
df = pd.DataFrame(data)
x = df[["maths", "c++ programming"]]
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(x)
print(df)
y_pred = kmeans.predict(x)
plt.scatter(
    x['maths'], 
    x['c++ programming'],
 c=df['cluster'], 
s=100
)
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    marker='X',
    s=250,
    label='Centroids',
)
plt.xlabel('Maths')
plt.ylabel('C++ Programming')
plt.title('K-Means Clustering of Students Based on Maths and C++ Programming Scores')
plt.legend()
plt.show()