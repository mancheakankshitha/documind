import streamlit as st

from documind import chain
from documind.config import SETTINGS
from documind.export import chat_to_markdown
from documind.ingest import file_digest, ingest_pdf
from documind.models import get_embeddings, get_llm, test_mode
from documind.retriever import Retriever
from documind.store import Library

st.set_page_config(page_title="DocuMind", page_icon="🧠", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{--bg:#090d12;--s1:#101722;--s2:#151e2c;--line:#1f2b3d;--text:#e7edf5;--muted:#8696ab;--em:#2dd4a7;--amb:#f5b942;}
html,body,[class*="css"]{font-family:'Plus Jakarta Sans',sans-serif;}
.stApp{background:radial-gradient(1100px 520px at 85% -10%,rgba(45,212,167,.10),transparent 60%),radial-gradient(900px 480px at -5% 0%,rgba(245,185,66,.07),transparent 55%),var(--bg);}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer{visibility:hidden;}
.block-container{max-width:1080px;padding-top:2.2rem;}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0d141e,#090d12);border-right:1px solid var(--line);}
.brand{display:flex;align-items:center;gap:12px;margin:2px 0 14px 0;}
.brand .logo{width:42px;height:42px;border-radius:12px;display:grid;place-items:center;font-size:1.3rem;background:linear-gradient(135deg,var(--em),#1aa883);box-shadow:0 6px 24px rgba(45,212,167,.35);}
.brand .name{font-weight:800;font-size:1.25rem;letter-spacing:-.4px;}
.brand .tag{font-size:.74rem;color:var(--muted);margin-top:-2px;}
.topbar{display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:14px;margin-bottom:18px;}
.topbar h1{font-size:2rem;font-weight:800;letter-spacing:-.8px;margin:0;}
.topbar h1 span{background:linear-gradient(90deg,var(--em),var(--amb));-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.topbar p{margin:4px 0 0 0;color:var(--muted);font-size:.95rem;}
.pill{display:inline-block;padding:5px 13px;margin-left:8px;border-radius:999px;font-size:.78rem;font-weight:600;background:var(--s1);border:1px solid var(--line);color:var(--text);}
.pill b{color:var(--em);}
.step{display:flex;gap:16px;align-items:flex-start;padding:18px 20px;margin-bottom:12px;border-radius:16px;background:var(--s1);border:1px solid var(--line);}
.step .n{flex:0 0 36px;height:36px;border-radius:50%;display:grid;place-items:center;font-weight:800;color:#06241c;background:linear-gradient(135deg,var(--em),var(--amb));}
.step h4{margin:0 0 4px 0;font-size:1.02rem;} .step p{margin:0;color:var(--muted);font-size:.9rem;line-height:1.55;}
.docname{font-weight:700;font-size:.9rem;word-break:break-word;} .docmeta{color:var(--muted);font-size:.76rem;margin:-6px 0 6px 0;}
.srcrow{margin-top:10px;display:flex;flex-wrap:wrap;gap:8px;}
.src{padding:4px 12px;border-radius:8px;font-size:.78rem;font-weight:600;background:rgba(45,212,167,.10);border:1px solid rgba(45,212,167,.35);color:#7be9cd;}
.note{padding:10px 14px;border-radius:12px;background:var(--s1);border:1px solid var(--line);color:var(--muted);font-size:.82rem;margin:2px 0 10px 0;}
[data-testid="stChatMessage"]{background:var(--s1);border:1px solid var(--line);border-radius:16px;padding:14px 18px;margin-bottom:12px;}
.stButton>button,.stDownloadButton>button{border-radius:12px;border:1px solid var(--line);background:var(--s2);font-weight:600;transition:all .18s ease;}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--em);color:var(--em);transform:translateY(-1px);}
[data-testid="stFileUploader"] section{border-radius:14px;border:1.5px dashed rgba(45,212,167,.45);background:rgba(45,212,167,.05);}
[data-testid="stExpander"]{background:var(--s1);border:1px solid var(--line);border-radius:12px;}
button[data-baseweb="tab"]{font-weight:700;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ resources and state
@st.cache_resource(show_spinner="Loading the embedding model (the first run downloads MiniLM)...")
def load_library() -> Library:
    return Library(get_embeddings(), persist=not test_mode())


library = load_library()
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("briefs", {})
ss.setdefault("suggestions", [])
ss.setdefault("retrievers", {})
ss.setdefault("pending", None)


def get_retriever(mode: str, top_k: int) -> Retriever:
    key = (mode, top_k)
    if key not in ss.retrievers:
        ss.retrievers[key] = Retriever(library, mode=mode, top_k=top_k, fetch_k=SETTINGS.fetch_k)
    return ss.retrievers[key]


def render_sources(sources):
    if not sources:
        return
    chips = "".join(f'<span class="src">📄 {s["source"]} · p.{s["page"]}</span>' for s in sources)
    st.markdown(f'<div class="srcrow">{chips}</div>', unsafe_allow_html=True)
    with st.expander(f"Evidence ({len(sources)} excerpts)"):
        for s in sources:
            st.markdown(f"**[{s['label']}] {s['source']}, page {s['page']}**")
            st.caption(s["text"])


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown('<div class="brand"><div class="logo">🧠</div><div><div class="name">DocuMind</div>'
                '<div class="tag">Chat with your PDFs, locally</div></div></div>', unsafe_allow_html=True)

    uploads = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True, label_visibility="collapsed")
    for f in uploads or []:
        data = f.getvalue()
        doc_id = file_digest(data)
        if library.has(doc_id):
            continue
        with st.status(f"Indexing {f.name}", expanded=True) as status:
            st.write("Reading and cleaning pages...")
            _, n_pages, chunks = ingest_pdf(data, f.name)
            if not chunks:
                status.update(label=f"{f.name}: no readable text (scanned PDF?)", state="error")
                continue
            st.write(f"Embedding {len(chunks)} chunks...")
            library.add(chunks)
            status.update(label=f"{f.name}: {n_pages} pages, {len(chunks)} chunks", state="complete")
        ss.retrievers.clear()

    docs = library.documents()
    st.markdown("##### 📚 Library")
    if not docs:
        st.caption("No documents yet. Upload one or more PDFs above.")
    for doc_id, info in docs.items():
        st.markdown(f'<div class="docname">{info["source"]}</div>'
                    f'<div class="docmeta">{info["pages"]} pages · {info["chunks"]} chunks</div>', unsafe_allow_html=True)
        c1, c2 = st.columns([3, 2])
        c1.checkbox("Search this", value=True, key=f"sel_{doc_id}")
        if c2.button("Remove", key=f"rm_{doc_id}"):
            library.remove(doc_id)
            ss.briefs.pop(doc_id, None)
            ss.retrievers.clear()
            st.rerun()

    with st.expander("⚙️ Retrieval settings"):
        mode = st.selectbox("Retrieval mode", Retriever.MODES, index=0,
                            help="hybrid = vector search + BM25 keyword search merged with Reciprocal Rank Fusion")
        top_k = st.slider("Excerpts sent to the model", 1, 10, SETTINGS.top_k)
        temperature = st.slider("Temperature", 0.0, 1.0, SETTINGS.temperature, 0.05)

    if ss.messages:
        st.download_button("⬇️ Export chat (Markdown)", chat_to_markdown(ss.messages), "documind_chat.md")
        if st.button("🗑 Clear chat"):
            ss.messages, ss.suggestions = [], []
            st.rerun()

selected_ids = [d for d in docs if ss.get(f"sel_{d}", True)]
total_chunks = sum(i["chunks"] for i in docs.values())

# ------------------------------------------------------------------ header
st.markdown(f"""
<div class="topbar">
  <div><h1>Doc<span>Mind</span></h1><p>Ask questions across your documents and get answers with page-level citations.</p></div>
  <div><span class="pill"><b>{len(docs)}</b> documents</span><span class="pill"><b>{total_chunks}</b> chunks</span>
  <span class="pill">{SETTINGS.llm_model}</span><span class="pill">MiniLM · Chroma</span></div>
</div>""", unsafe_allow_html=True)

chat_tab, docs_tab = st.tabs(["💬 Chat", "📚 Documents"])

# ------------------------------------------------------------------ input (pinned to the bottom)
question = st.chat_input("Ask about your documents...") if docs else None
if not question and ss.pending:
    question, ss.pending = ss.pending, None

# ------------------------------------------------------------------ chat tab
with chat_tab:
    if not docs:
        for n, (title, text) in enumerate([
            ("Upload", "Drop one or more text-based PDFs in the sidebar. They are cleaned, split page by page and embedded locally."),
            ("Ask", "Ask anything. Follow-up questions work too: DocuMind rewrites them using the chat history."),
            ("Verify", "Every answer lists the exact files and pages it used, with the excerpts one click away.")], start=1):
            st.markdown(f'<div class="step"><div class="n">{n}</div><div><h4>{title}</h4><p>{text}</p></div></div>',
                        unsafe_allow_html=True)
    else:
        if not ss.messages and not question:
            st.markdown('<div class="note">Try one of these, or type your own question below.</div>', unsafe_allow_html=True)
            ideas = ss.suggestions or ["Summarize the key points of these documents.",
                                       "What methods or approaches are described?",
                                       "List the important terms and their definitions."]
            cols = st.columns(len(ideas[:3]))
            for i, (col, idea) in enumerate(zip(cols, ideas[:3])):
                if col.button(idea, key=f"idea_{i}", use_container_width=True):
                    ss.pending = idea
                    st.rerun()
            if st.button("✨ Suggest questions from my documents"):
                try:
                    with st.spinner("Reading your documents..."):
                        ss.suggestions = chain.suggest_questions(get_llm(), library.all_chunks(selected_ids or None)) or []
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not reach the language model: {e}")

        for m in ss.messages:
            with st.chat_message(m["role"], avatar="🧠" if m["role"] == "assistant" else None):
                st.markdown(m["content"])
                if m["role"] == "assistant":
                    render_sources(m.get("sources"))

        if question:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant", avatar="🧠"):
                try:
                    llm = get_llm(temperature=temperature)
                    standalone = chain.condense_question(llm, question, ss.messages)
                    if standalone != question:
                        st.caption(f"🔎 Searching for: {standalone}")
                    with st.spinner("Searching your documents..."):
                        found = get_retriever(mode, top_k).retrieve(standalone, selected_ids or None)
                    if not found:
                        answer, sources = "I could not find anything relevant in the selected documents.", []
                        st.markdown(answer)
                    else:
                        answer = st.write_stream(chain.stream_answer(llm, standalone, found))
                        sources = [{"label": f"S{i}", "source": found[i - 1].metadata["source"],
                                    "page": found[i - 1].metadata["page"], "text": found[i - 1].page_content}
                                   for i in chain.cited_sources(answer, found)]
                        render_sources(sources)
                    ss.messages += [{"role": "user", "content": question},
                                    {"role": "assistant", "content": answer, "sources": sources}]
                except Exception as e:
                    st.error("The language model did not respond. Make sure Ollama is running "
                             f"(`ollama serve`) and the model is installed (`ollama pull {SETTINGS.llm_model}`).")
                    st.caption(f"Details: {e}")

# ------------------------------------------------------------------ documents tab
with docs_tab:
    if not docs:
        st.info("Your library is empty.")
    for doc_id, info in docs.items():
        with st.expander(f"📄 {info['source']}  ·  {info['pages']} pages  ·  {info['chunks']} chunks", expanded=False):
            if st.button("Generate brief", key=f"brief_{doc_id}"):
                try:
                    with st.spinner("Summarising..."):
                        ss.briefs[doc_id] = chain.make_brief(get_llm(), library.all_chunks([doc_id]))
                except Exception as e:
                    st.error(f"Could not reach the language model: {e}")
            if ss.briefs.get(doc_id):
                st.markdown(ss.briefs[doc_id])
            first = library.all_chunks([doc_id])[:2]
            for c in first:
                st.caption(f"Preview, page {c.metadata['page']}: {c.page_content[:300]}...")
