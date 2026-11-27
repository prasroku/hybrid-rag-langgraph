import numpy as np


# caches by meaning instead of exact text match
class SemanticCache:
    def __init__(self, threshold=0.92, max_size=200):
        self.threshold = threshold
        self.max_size = max_size
        self.embeddings = []
        self.entries = []
        self.last_hit = False
        self.last_match = None

    def get(self, query_embedding):
        self.last_hit = False
        self.last_match = None

        if not self.embeddings:
            return None

        matrix = np.array(self.embeddings)
        query = np.array(query_embedding)

        # cosine sim against every cached embedding at once
        sims = matrix @ query / (
            np.linalg.norm(matrix, axis=1) * np.linalg.norm(query) + 1e-8
        )

        best_idx = int(np.argmax(sims))
        if sims[best_idx] >= self.threshold:
            self.last_hit = True
            self.last_match = self.entries[best_idx][0]
            return self.entries[best_idx][1]

        return None

    def set(self, query_embedding, question, result):
        if len(self.entries) >= self.max_size:
            # drop oldest, not a real LRU
            self.embeddings.pop(0)
            self.entries.pop(0)

        self.embeddings.append(query_embedding)
        self.entries.append((question, result))

    def __len__(self):
        return len(self.entries)
