

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import faiss
import numpy as np




def read_document(name: str, data: bytes) -> str:

    ext = Path(name).suffix.lower()
    if ext == ".txt" or ext == ".md":
        for enc in ("utf-8", "cp1251"):
            try:
                return data.decode(enc)
            except UnicodeDecodeError:
                continue
        return data.decode("utf-8", errors="ignore")
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if ext == ".docx":
        import docx

        d = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in d.paragraphs)
    raise ValueError(f"Непідтримуваний формат: {ext}")


@dataclass
class Chunk:
    chunk_id: str      
    source: str        
    index_in_doc: int  
    text: str


_SENT_RE = re.compile(r"(?<=[.!?…])\s+")


def split_into_chunks(text: str, chunk_size: int = 500, overlap: int = 1) -> list[str]:
   
    text = re.sub(r"[ \t]+", " ", text).strip()
    sentences: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if para:
            sentences.extend(s for s in _SENT_RE.split(para) if s)

    chunks: list[str] = []
    current: list[str] = []
    for sent in sentences:
        if current and len(" ".join(current + [sent])) > chunk_size:
            chunks.append(" ".join(current))
            current = current[-overlap:] if overlap > 0 else []
        current.append(sent)
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(docs: dict[str, str], chunk_size: int, overlap: int) -> list[Chunk]:
    result: list[Chunk] = []
    n = 1
    for name, text in docs.items():
        for i, part in enumerate(split_into_chunks(text, chunk_size, overlap), start=1):
            result.append(Chunk(f"chunk_{n:02d}", name, i, part))
            n += 1
    return result


# ---------------------------------------------------------------- кеш API

CACHE_FILE = Path(__file__).parent / "api_cache.json"


def _cache_key(*parts) -> str:
    import hashlib

    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()


def _load_cache() -> dict:
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_cache(cache: dict) -> None:
    CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")


def friendly_error(e: Exception) -> str:
    """Зрозуміле пояснення типових помилок Gemini API."""
    msg = str(e)
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return (
            "Вичерпано безкоштовну квоту для цієї моделі (на Free Tier — кілька десятків запитів на день "
            "для КОЖНОЇ моделі окремо). Виберіть у бічній панелі іншу LLM-модель (наприклад, "
            "flash-lite або іншу версію flash) і повторіть — вже отримані відповіді беруться з кешу."
            f"\n\nДеталі: {msg[:300]}"
        )
    if "404" in msg or "NOT_FOUND" in msg:
        return f"Модель недоступна для вашого ключа — виберіть іншу в бічній панелі.\n\nДеталі: {msg[:300]}"
    return f"Помилка API: {msg}"


# ---------------------------------------------------------------- Gemini


class GeminiClient:
    """Обгортка над google-genai: embeddings + генерація тексту."""

    def __init__(self, api_key: str, embed_model: str, llm_model: str, dim: int = 768):
        from google import genai

        self._genai = genai
        self.client = genai.Client(api_key=api_key)
        self.embed_model = embed_model
        self.llm_model = llm_model
        self.dim = dim

    def embed(self, texts: list[str], task_type: str) -> np.ndarray:
      
        from google.genai import types

        cache = _load_cache()
        keys = [_cache_key("emb", self.embed_model, self.dim, task_type, t) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in cache]
        for start in range(0, len(missing), 100): 
            idx = missing[start : start + 100]
            res = self.client.models.embed_content(
                model=self.embed_model,
                contents=[texts[i] for i in idx],
                config=types.EmbedContentConfig(
                    task_type=task_type, output_dimensionality=self.dim
                ),
            )
            for i, e in zip(idx, res.embeddings):
                cache[keys[i]] = list(e.values)
        if missing:
            _save_cache(cache)
        return np.asarray([cache[k] for k in keys], dtype="float32")

    def generate(self, prompt: str, temperature: float = 0.2) -> str:
      
        from google.genai import types

        key = _cache_key("gen", self.llm_model, temperature, prompt)
        cache = _load_cache()
        if key in cache:
            return cache[key]
        res = self.client.models.generate_content(
            model=self.llm_model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature),
        )
        text = (res.text or "").strip()
        cache[key] = text
        _save_cache(cache)
        return text


def list_gemini_models(api_key: str) -> tuple[list[str], list[str]]:

    from google import genai

    client = genai.Client(api_key=api_key)
    llm, emb = [], []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        name = m.name.removeprefix("models/")
        if "embedContent" in actions:
            emb.append(name)
        if "generateContent" in actions and "gemini" in name:
            llm.append(name)
    return sorted(llm), sorted(emb)





class VectorStore:
   

    def __init__(self, dim: int):
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray = np.zeros((0, dim), dtype="float32")

    @staticmethod
    def _normalize(v: np.ndarray) -> np.ndarray:
        v = np.array(v, dtype="float32", copy=True)
        faiss.normalize_L2(v)
        return v

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        v = self._normalize(vectors)
        self.index.add(v)
        self.chunks.extend(chunks)
        self.vectors = np.vstack([self.vectors, v])

    def search(self, query_vec: np.ndarray, k: int = 3) -> list[tuple[Chunk, float]]:
        q = self._normalize(query_vec.reshape(1, -1))
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]

    def __len__(self) -> int:
        return len(self.chunks)

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "index.faiss"))
        np.save(folder / "vectors.npy", self.vectors)
        (folder / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, folder: str | Path) -> "VectorStore":
        folder = Path(folder)
        index = faiss.read_index(str(folder / "index.faiss"))
        store = cls(index.d)
        store.index = index
        store.vectors = np.load(folder / "vectors.npy")
        store.chunks = [
            Chunk(**c) for c in json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        ]
        return store





PROMPT_TEMPLATE = """Використовуючи наведений контекст, дай відповідь на запитання користувача.
Відповідай українською мовою, лише на основі контексту. Наприкінці вкажи джерела (назви документів).

Контекст:
{retrieved_context}

Запитання:
{question}

Якщо відповіді на запитання немає в контексті, повідом про це фразою
"У наданих документах немає інформації для відповіді на це запитання." і нічого не вигадуй."""

NO_RAG_TEMPLATE = """Дай відповідь українською мовою на запитання:
{question}"""


def format_context(hits: list[tuple[Chunk, float]]) -> str:
    return "\n\n".join(
        f"[{c.chunk_id} | {c.source}]\n{c.text}" for c, _ in hits
    )


def build_prompt(question: str, hits: list[tuple[Chunk, float]]) -> str:
    context = format_context(hits) if hits else "(релевантних фрагментів не знайдено)"
    return PROMPT_TEMPLATE.format(retrieved_context=context, question=question)
