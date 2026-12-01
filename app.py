


import os
from pathlib import Path

import pandas as pd
import streamlit as st

from rag import (
    NO_RAG_TEMPLATE,
    GeminiClient,
    VectorStore,
    build_chunks,
    build_prompt,
    friendly_error,
    list_gemini_models,
    read_document,
)

BASE = Path(__file__).parent
DOCS_DIR = BASE / "docs"
STORE_DIR = BASE / "vector_store"

DEFAULT_LLM = "gemini-3.8-flash"
DEFAULT_EMB = "gemini-embedding-001"

DEFAULT_QUESTIONS = """Що таке нейронна мережа?
Які види машинного навчання існують?
Хто запропонував тест Тюрінга і в чому він полягає?
Що таке перенавчання і як з ним боротися?
Чим RAG відрізняється від fine-tuning?
Яка столиця Австралії?"""

st.set_page_config(page_title="Лаб 5 — RAG", page_icon="📚", layout="wide")
ss = st.session_state
ss.setdefault("docs", {})
ss.setdefault("chunks", [])
ss.setdefault("store", None)



with st.sidebar:
    st.header("⚙️ Налаштування")

    default_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    try:
        default_key = default_key or st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        pass
    api_key = st.text_input(
        "Gemini API key",
        value=default_key,
        type="password",
        help="Безкоштовний ключ: https://aistudio.google.com/apikey",
    )

    llm_options, emb_options = [DEFAULT_LLM], [DEFAULT_EMB]
    if api_key:
        try:
            llm_list, emb_list = st.cache_data(list_gemini_models, show_spinner=False)(api_key)
            llm_options = llm_list or llm_options
            emb_options = emb_list or emb_options
        except Exception as e:
            st.warning(f"Не вдалося отримати список моделей: {e}")

    llm_model = st.selectbox(
        "LLM-модель", llm_options,
        index=llm_options.index(DEFAULT_LLM) if DEFAULT_LLM in llm_options else 0,
    )
    emb_model = st.selectbox(
        "Embedding-модель", emb_options,
        index=emb_options.index(DEFAULT_EMB) if DEFAULT_EMB in emb_options else 0,
    )
    dim = st.select_slider("Розмірність embedding", [256, 512, 768, 1536, 3072], value=768)

    st.divider()
    chunk_size = st.slider("Розмір chunk (символів)", 200, 1500, 500, 50)
    overlap = st.slider("Перекриття (речень)", 0, 3, 1)
    top_k = st.slider("Top-k фрагментів", 1, 10, 3)
    threshold = st.slider(
        "Поріг схожості", 0.0, 1.0, 0.55, 0.01,
        help="Фрагменти зі схожістю нижче порогу не передаються в LLM (перевірка контексту).",
    )
    temperature = st.slider("Температура LLM", 0.0, 1.0, 0.2, 0.05)


def get_client() -> GeminiClient | None:
    if not api_key:
        st.error("Введіть Gemini API key у бічній панелі.")
        return None
    return GeminiClient(api_key, emb_model, llm_model, dim)


def retrieve(client: GeminiClient, question: str):
    """Запит -> embedding -> пошук у FAISS. Повертає (усі хіти, хіти вище порогу, вектор запиту)."""
    qv = client.embed([question], task_type="RETRIEVAL_QUERY")[0]
    hits = ss.store.search(qv, top_k)
    good = [(c, s) for c, s in hits if s >= threshold]
    return hits, good, qv


def need_store() -> bool:
    if ss.store is None or len(ss.store) == 0:
        st.info("Спочатку створіть векторне сховище на вкладці «3–4. Embeddings і FAISS».")
        return False
    return True



st.title("📚 Проста RAG-система")
st.caption(
    "Документи → Chunks → Embeddings → FAISS → Запит → Retrieval → Контекст → LLM → Відповідь"
)

tabs = st.tabs([
    "1–2. Документи",
    "3–4. Embeddings і FAISS",
    "5. Пошук",
    "6. RAG-відповідь",
    "7–8. Тестування",
    "★ Без RAG vs з RAG",
])


with tabs[0]:
    st.subheader("Завдання 1–2. Набір документів і розбиття на фрагменти")
    c1, c2 = st.columns(2)
    with c1:
        use_folder = st.checkbox(f"Використати документи з папки `{DOCS_DIR.name}/`", value=True)
        if use_folder:
            st.write([p.name for p in sorted(DOCS_DIR.glob("*")) if p.is_file()])
    with c2:
        uploads = st.file_uploader(
            "або завантажте свої (TXT / PDF / DOCX)",
            type=["txt", "pdf", "docx", "md"],
            accept_multiple_files=True,
        )

    if st.button("📥 Завантажити та розбити на chunks", type="primary"):
        docs: dict[str, str] = {}
        if use_folder:
            for p in sorted(DOCS_DIR.glob("*")):
                if p.suffix.lower() in {".txt", ".pdf", ".docx", ".md"}:
                    docs[p.name] = read_document(p.name, p.read_bytes())
        for f in uploads or []:
            docs[f.name] = read_document(f.name, f.getvalue())
        ss.docs = docs
        ss.chunks = build_chunks(docs, chunk_size, overlap)
        ss.store = None

    if ss.chunks:
        m1, m2, m3 = st.columns(3)
        m1.metric("Документів", len(ss.docs))
        m2.metric("Фрагментів (chunks)", len(ss.chunks))
        m3.metric("Середня довжина chunk", f"{sum(len(c.text) for c in ss.chunks) // len(ss.chunks)} симв.")

        left, right = st.columns([1, 2])
        with left:
            st.markdown("**Структура**")
            lines = []
            for name in ss.docs:
                lines.append(name)
                own = [c for c in ss.chunks if c.source == name]
                for j, c in enumerate(own):
                    branch = "└──" if j == len(own) - 1 else "├──"
                    lines.append(f"  {branch} Chunk {c.index_in_doc}  ({c.chunk_id})")
                lines.append("")
            st.code("\n".join(lines), language=None)
        with right:
            st.markdown("**Джерело кожного фрагмента**")
            st.dataframe(
                pd.DataFrame(
                    [{"chunk": c.chunk_id, "→ джерело": c.source, "№ у документі": c.index_in_doc,
                      "довжина": len(c.text), "текст": c.text} for c in ss.chunks]
                ),
                hide_index=True, width="stretch", height=420,
            )
    else:
        st.info("Натисніть кнопку, щоб завантажити документи.")


with tabs[1]:
    st.subheader("Завдання 3–4. Embeddings та векторне сховище FAISS")
    b1, b2 = st.columns(2)
    with b1:
        if st.button("🔢 Створити embeddings і FAISS-індекс", type="primary", disabled=not ss.chunks):
            client = get_client()
            if client:
                try:
                    with st.spinner(f"Обчислюю embeddings для {len(ss.chunks)} фрагментів…"):
                        vecs = client.embed([c.text for c in ss.chunks], task_type="RETRIEVAL_DOCUMENT")
                    store = VectorStore(vecs.shape[1])
                    store.add(ss.chunks, vecs)
                    store.save(STORE_DIR)
                    ss.store = store
                    st.success(f"Готово. Індекс збережено у `{STORE_DIR.name}/`.")
                except Exception as e:
                    st.error(friendly_error(e))
    with b2:
        if st.button("📂 Завантажити збережене сховище", disabled=not (STORE_DIR / "index.faiss").exists()):
            ss.store = VectorStore.load(STORE_DIR)
            ss.chunks = ss.store.chunks
            st.success("Сховище завантажено з диска.")

    if ss.store is not None and len(ss.store):
        s = ss.store
        m1, m2, m3 = st.columns(3)
        m1.metric("Векторів у FAISS", s.index.ntotal)
        m2.metric("Розмірність", s.index.d)
        m3.metric("Тип індексу", "IndexFlatIP (cosine)")

        st.markdown("**Що зберігається для кожного вектора:** текст фрагмента, embedding, назва документа")
        st.dataframe(
            pd.DataFrame(
                [{"chunk": c.chunk_id, "джерело": c.source, "текст": c.text[:120] + "…",
                  "embedding (перші 6)": "[" + ", ".join(f"{x:.3f}" for x in s.vectors[i][:6]) + ", …]"}
                 for i, c in enumerate(s.chunks)]
            ),
            hide_index=True, width="stretch",
        )

        st.markdown("**Приклад: текст фрагмента → embedding**")
        pick = st.selectbox("Фрагмент", [c.chunk_id for c in s.chunks])
        i = [c.chunk_id for c in s.chunks].index(pick)
        st.write(s.chunks[i].text)
        st.markdown("↓ embedding")
        st.code("[" + ", ".join(f"{x:.4f}" for x in s.vectors[i][:12]) + f", …]  ({s.index.d} чисел)")
        st.bar_chart(pd.DataFrame({"значення": s.vectors[i][:64]}), height=180)

        st.markdown("**Косинусна подібність між фрагментами** (embedding порівнює зміст текстів)")
        sim = s.vectors @ s.vectors.T
        ids = [c.chunk_id for c in s.chunks]
        st.dataframe(
            pd.DataFrame(sim, index=ids, columns=ids).style.background_gradient(cmap="Blues").format("{:.2f}"),
            width="stretch",
        )


with tabs[2]:
    st.subheader("Завдання 5. Пошук релевантних фрагментів")
    if need_store():
        q = st.text_input("Запит", "Що таке нейронна мережа?", key="search_q")
        if st.button("🔍 Шукати", type="primary"):
            client = get_client()
            if client:
                try:
                    hits, good, qv = retrieve(client, q)
                    st.markdown("**1. Запит → embedding:**")
                    st.code("[" + ", ".join(f"{x:.4f}" for x in qv[:10]) + ", …]")
                    st.markdown(f"**2–3. Пошук у FAISS, top-{top_k}:**")
                    for rank, (c, score) in enumerate(hits, 1):
                        mark = "✅" if score >= threshold else "⚠️ нижче порогу"
                        with st.expander(f"#{rank}  {c.chunk_id} — {c.source} — схожість {score:.3f} {mark}", expanded=rank == 1):
                            st.write(c.text)
                    st.markdown("**4. Джерела:** " + ", ".join(sorted({c.source for c, _ in good})) if good else "**4. Релевантних фрагментів вище порогу не знайдено.**")
                except Exception as e:
                    st.error(friendly_error(e))


with tabs[3]:
    st.subheader("Завдання 6. Формування відповіді за допомогою LLM")
    if need_store():
        q = st.text_input("Запитання", "Що таке нейронна мережа і як вона навчається?", key="rag_q")
        if st.button("🤖 Отримати відповідь", type="primary"):
            client = get_client()
            if client:
                try:
                    with st.status("Запит → Embedding → Retrieval → Context → LLM", expanded=True) as status:
                        hits, good, _ = retrieve(client, q)
                        st.write(f"Знайдено {len(hits)} фрагментів, вище порогу {threshold}: {len(good)}")
                        prompt = build_prompt(q, good)
                        st.write("Prompt сформовано, надсилаю в LLM…")
                        answer = client.generate(prompt, temperature)
                        status.update(label="Готово", state="complete", expanded=False)
                    st.markdown("### Відповідь")
                    st.success(answer)
                    st.markdown("**Використані фрагменти:**")
                    st.dataframe(
                        pd.DataFrame([{"chunk": c.chunk_id, "джерело": c.source, "схожість": round(s, 3),
                                       "у контексті": s >= threshold, "текст": c.text} for c, s in hits]),
                        hide_index=True, width="stretch",
                    )
                    with st.expander("Повний prompt, надісланий LLM"):
                        st.code(prompt, language=None)
                except Exception as e:
                    st.error(friendly_error(e))


with tabs[4]:
    st.subheader("Завдання 7–8. Перевірка роботи RAG-системи та її обмежень")
    st.caption("Останнє запитання за замовчуванням — те, відповіді на яке немає в базі (завдання 8).")
    if need_store():
        questions_text = st.text_area("Запитання (по одному в рядку)", DEFAULT_QUESTIONS, height=170)
        if st.button("🧪 Запустити тест", type="primary"):
            client = get_client()
            if client:
                rows = []
                questions = [q.strip() for q in questions_text.splitlines() if q.strip()]
                bar = st.progress(0.0)
                for n, q in enumerate(questions, 1):
                    try:
                        hits, good, _ = retrieve(client, q)
                        answer = client.generate(build_prompt(q, good), temperature)
                    except Exception as e:
                        hits, good, answer = [], [], friendly_error(e)
                    best = hits[0] if hits else None
                    rows.append({
                        "№": n,
                        "Запит": q,
                        "Знайдений фрагмент": best[0].text if best else "—",
                        "Джерело": ", ".join(sorted({c.source for c, _ in good})) or "немає (нижче порогу)",
                        "Макс. схожість": round(best[1], 3) if best else None,
                        "Відповідь LLM": answer,
                    })
                    bar.progress(n / len(questions))
                ss.test_results = pd.DataFrame(rows)

        if "test_results" in ss:
            df = ss.test_results
            st.dataframe(df, hide_index=True, width="stretch", height=420)
            st.download_button(
                "💾 Завантажити таблицю (CSV для звіту)",
                df.to_csv(index=False).encode("utf-8-sig"),
                "rag_results.csv", "text/csv",
            )
            st.markdown("##### Аналіз (завдання 8)")
            for _, r in df.iterrows():
                no_info = "немає інформації" in str(r["Відповідь LLM"]).lower()
                st.markdown(
                    f"- **{r['Запит']}** — схожість {r['Макс. схожість']}, "
                    + ("модель **повідомила про відсутність інформації** ✅" if no_info else "модель дала відповідь на основі контексту")
                )


with tabs[5]:
    st.subheader("Додаткове завдання. LLM без RAG vs LLM з RAG")
    if need_store():
        q = st.text_input("Запитання", "Хто і коли запропонував RAG?", key="cmp_q")
        if st.button("⚖️ Порівняти", type="primary"):
            client = get_client()
            if client:
                try:
                    with st.spinner("Генерую дві відповіді…"):
                        plain = client.generate(NO_RAG_TEMPLATE.format(question=q), temperature)
                        hits, good, _ = retrieve(client, q)
                        rag_answer = client.generate(build_prompt(q, good), temperature)
                    a, b = st.columns(2)
                    with a:
                        st.markdown("#### 1. LLM без RAG")
                        st.info(plain)
                    with b:
                        st.markdown("#### 2. LLM з RAG")
                        st.success(rag_answer)
                        st.caption("Джерела: " + (", ".join(sorted({c.source for c, _ in good})) or "—"))
                    st.markdown(
                        "**Критерії порівняння для звіту:** точність · повнота · відповідність наданим документам · "
                        "наявність вигаданої інформації"
                    )
                except Exception as e:
                    st.error(friendly_error(e))
