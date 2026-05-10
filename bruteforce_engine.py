import numpy as np

class BruteForceEngine:
    def __init__(self):
        self.vectors = []
        self.metadata = []

    def insert(self, vector, meta):
        self.vectors.append(vector)
        self.metadata.append(meta)

    def search(self, vector, k=5):
        scores = []

        for i, v in enumerate(self.vectors):
            dist = np.linalg.norm(
                np.array(v) - np.array(vector)
            )

            scores.append((dist, i))

        scores.sort()

        results = []

        for dist, idx in scores[:k]:
            results.append({
                "distance": float(dist),
                "metadata": self.metadata[idx]
            })

        return results