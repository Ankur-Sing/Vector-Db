import hnswlib
import numpy as np

class HNSWEngine:
    def __init__(self, dim=768):
        self.dim = dim

        self.index = hnswlib.Index(
            space='cosine',
            dim=dim
        )

        self.index.init_index(
            max_elements=10000,
            ef_construction=200,
            M=16
        )

        self.data = {}
        self.count = 0

    def insert(self, vector, metadata):
        idx = self.count

        self.index.add_items(
            np.array([vector]),
            np.array([idx])
        )

        self.data[idx] = metadata
        self.count += 1

    def search(self, vector, k=5):
        labels, distances = self.index.knn_query(
            np.array([vector]),
            k=k
        )

        results = []

        for lbl, dist in zip(labels[0], distances[0]):
            results.append({
                "id": int(lbl),
                "distance": float(dist),
                "metadata": self.data[lbl]
            })

        return results