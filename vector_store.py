import json
import os
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

OUTPUT_DIR = "outputs"
INDEX_PATH = os.path.join(OUTPUT_DIR, "faiss_index.faiss")
METADATA_PATH = os.path.join(OUTPUT_DIR, "database.pkl")
MODEL_NAME = "BAAI/bge-base-en-v1.5"

class LocalVectorStore:
    def __init__(self):
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        self.model = SentenceTransformer(MODEL_NAME)
        self.dimension = 768

        if os.path.exists(INDEX_PATH) and os.path.exists(METADATA_PATH):
            self.index = faiss.read_index(INDEX_PATH)
            with open(METADATA_PATH, "rb") as f:
                self.metadata_map = pickle.load(f)
        else:
            self.index = faiss.IndexFlatL2(self.dimension)
            self.metadata_map = {}

    def search(self, query, top_k=6, threshold=1.1):
        if self.index.ntotal == 0:
            return []

        query_vec = self.model.encode([query], normalize_embeddings=True)
        query_vec = np.array(query_vec).astype("float32")

        distances, indices = self.index.search(query_vec, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and dist < threshold:
                chunk = self.metadata_map.get(idx)
                if chunk:
                    chunk["score"] = float(dist)
                    results.append(chunk)
        return results

    def add_processed_chunks(self, new_chunks):
        if not new_chunks:
            return

        existing_uids = {m["chunk_uid"] for m in self.metadata_map.values()}
        valid_chunks = [c for c in new_chunks if c["chunk_uid"] not in existing_uids]

        if not valid_chunks:
            return

        texts = [c["content"] for c in valid_chunks]

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=16   # memory control
        )

        embeddings = np.array(embeddings).astype("float32")

        start_id = self.index.ntotal
        self.index.add(embeddings)

        for i, chunk in enumerate(valid_chunks):
            self.metadata_map[start_id + i] = chunk

        self.save()

    def delete_document(self, document_name):
        remaining_chunks = [
            chunk for chunk in self.metadata_map.values()
            if chunk["document"] != document_name
        ]

        self.index = faiss.IndexFlatL2(self.dimension)
        self.metadata_map = {}

        if not remaining_chunks:
            self.save()
            return "All documents removed."

        texts = [c["content"] for c in remaining_chunks]
        embeddings = self.model.encode(texts, normalize_embeddings=True, batch_size=16)
        embeddings = np.array(embeddings).astype("float32")

        self.index.add(embeddings)

        for i, chunk in enumerate(remaining_chunks):
            self.metadata_map[i] = chunk

        self.save()
        return f"Deleted {document_name} successfully."

    def save(self):
        faiss.write_index(self.index, INDEX_PATH)
        with open(METADATA_PATH, "wb") as f:
            pickle.dump(self.metadata_map, f)