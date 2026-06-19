import os
from typing import List, Dict
from .config import CHROMA_DB_DIR, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL

try:
    from google import genai
    _HAS_GEMINI = True
except Exception:
    _HAS_GEMINI = False

try:
    import chromadb
    from chromadb.config import Settings
    _HAS_CHROMADB = True
except Exception:
    _HAS_CHROMADB = False

try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

import importlib

try:
    langchain_text_splitter = importlib.import_module("langchain.text_splitter")
    RecursiveCharacterTextSplitter = getattr(langchain_text_splitter, "RecursiveCharacterTextSplitter", None)
except Exception:
    RecursiveCharacterTextSplitter = None


class LocalRAGPipeline:
    def __init__(self, db_dir: str = CHROMA_DB_DIR):
        self.db_dir = db_dir
        self._in_memory = []  # fallback store of (id, text, metadata, embedding)
        self._local_embedding_model = None
        self._local_embedding_failed = False

        if _HAS_CHROMADB:
            self.chroma_client = chromadb.PersistentClient(path=db_dir)
            self.collection = self.chroma_client.get_or_create_collection(name="support_kb")
        else:
            self.collection = None

    def _get_embedding(self, text: str) -> List[float]:
        if _HAS_GEMINI and os.environ.get("GEMINI_API_KEY"):
            client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
            try:
                resp = client.models.embed_content(model=EMBEDDING_MODEL, contents=text)
                return resp.embeddings[0].values
            except Exception as e:
                print(f"Gemini embedding failed: {e}. Falling back to local embeddings.")

        # Fallback: use sentence-transformers if installed
        if not self._local_embedding_failed:
            if self._local_embedding_model is None:
                try:
                    from sentence_transformers import SentenceTransformer
                    self._local_embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
                except Exception:
                    self._local_embedding_failed = True
            if self._local_embedding_model is not None:
                try:
                    return self._local_embedding_model.encode(text).tolist()
                except Exception:
                    self._local_embedding_failed = True

        # last resort: shallow length-based vector when all embedding providers fail
        return [float(len(text) % 100), float(len(text) // 100)]

    def _split_text(self, text: str) -> List[str]:
        if RecursiveCharacterTextSplitter:
            splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
            return splitter.split_text(text)
        # simple fallback split
        chunks = []
        start = 0
        while start < len(text):
            chunks.append(text[start:start+CHUNK_SIZE])
            start += CHUNK_SIZE - CHUNK_OVERLAP
        return chunks

    def ingest_document(self, doc_name: str, content: str):
        chunks = self._split_text(content)
        for idx, chunk in enumerate(chunks):
            emb = self._get_embedding(chunk)
            chunk_id = f"{doc_name}_chunk_{idx}"
            metadata = {"source": doc_name, "chunk_index": idx}
            if self.collection:
                try:
                    self.collection.add(ids=[chunk_id], embeddings=[emb], documents=[chunk], metadatas=[metadata])
                except Exception:
                    # fallback to in-memory append
                    self._in_memory.append((chunk_id, chunk, metadata, emb))
            else:
                self._in_memory.append((chunk_id, chunk, metadata, emb))

    def ingest_directory(self, path: str = "data"):
        for root, _, files in os.walk(path):
            for fn in files:
                fp = os.path.join(root, fn)
                content = None
                if fn.lower().endswith('.pdf') and PdfReader:
                    try:
                        reader = PdfReader(fp)
                        pages = [p.extract_text() or "" for p in reader.pages]
                        content = "\n".join(pages)
                    except Exception:
                        content = None
                if content is None:
                    try:
                        with open(fp, 'r', encoding='utf-8') as f:
                            content = f.read()
                    except Exception:
                        content = ""
                self.ingest_document(fn, content)

    def retrieve_context(self, query: str, top_k: int = 3) -> List[Dict]:
        qvec = self._get_embedding(query)
        results = []
        if self.collection:
            res = self.collection.query(query_embeddings=[qvec], n_results=top_k, include=['documents', 'metadatas', 'distances'])
            docs = res.get('documents', [[]])[0]
            metas = res.get('metadatas', [[]])[0]
            dists = res.get('distances', [[]])[0] if res.get('distances') else [0.0]*len(docs)
            for i, d in enumerate(docs):
                score = 1.0 - dists[i] if dists else 1.0
                results.append({'text': d, 'source': metas[i].get('source'), 'score': score})
            return results

        # simple in-memory cosine-like scoring using dot product
        import math
        def cosine(a, b):
            try:
                dot = sum(x*y for x,y in zip(a,b))
                na = math.sqrt(sum(x*x for x in a))
                nb = math.sqrt(sum(x*x for x in b))
                return dot/(na*nb) if na and nb else 0.0
            except Exception:
                return 0.0

        scored = []
        for _id, doc, meta, emb in self._in_memory:
            sc = cosine(qvec, emb)
            scored.append((sc, doc, meta))
        scored.sort(key=lambda x: x[0], reverse=True)
        for sc, doc, meta in scored[:top_k]:
            results.append({'text': doc, 'source': meta.get('source'), 'score': float(sc)})
        return results


if __name__ == '__main__':
    p = LocalRAGPipeline()
    p.ingest_directory('data')
    print(p.retrieve_context('How do I reset my password?', top_k=2))
