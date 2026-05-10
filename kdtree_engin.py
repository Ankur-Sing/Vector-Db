from scipy.spatial import KDTree
import numpy as np

class KDTreeEngine:
    def __init__(self):
        self.vectors = []
        self.metadata = []
        self.tree = None

    def insert(self, vector, meta):
        self.vectors.append(vector)
        self.metadata.append(meta)

        self.tree = KDTree(self.vectors)

    def search(self, vector, k=5):
        dist, idx = self.tree.query(vector, k=k)

        results = []

        for d, i in zip(dist, idx):
            results.append({
                "distance": float(d),
                "metadata": self.metadata[i]
            })

        return results