"""Streamlit interface for the AMYPO RAG assistant (single-process cloud edition)."""
from pathlib import Path
import streamlit as st

from app import llm, rag, store, sql_assistant
from app.chunking import SUPPORTED_EXTENSIONS
from app.config import settings

st.set_page_config(page_title="AMYPO Knowledge Assistant", page_icon="📚", layout="wide")

@st.cache_resource(show_spinner="Preparing the AMYPO knowledge base...")
def initialize_index():
    return store.ensure_indexed()

try:
    indexed_count = initialize_index()
    index_error = None
except Exception as exc:
    indexed_count = 0
    index_error = str(exc)

st.session_state.setdefault("messages", [])
st.session_state.setdefault("upload_key", 0)

with st.sidebar:
    st.title("📚 AMYPO Knowledge Assistant")
    st.caption("RAG + ChromaDB + hosted Groq inference")
    if index_error:
        st.error(f"Could not prepare the vector index: {index_error}")
    elif not llm.status()["reachable"]:
        st.warning("Add GROQ_API_KEY in Streamlit Secrets to enable answers.")
    else:
        st.success(f"Ready · {indexed_count} passages indexed · {settings.llm_model}")

    st.subheader("Knowledge base")
    try:
        docs = store.list_documents()
        if docs:
            for doc in docs:
                st.markdown(f"- {doc['source']} ({doc['chunks']} passages)")
        else:
            st.caption("No documents indexed yet.")
    except Exception as exc:
        st.error(f"Could not read the index: {exc}")

    uploads = st.file_uploader(
        "Add documents", type=[x.lstrip(".") for x in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True, key=f"uploader-{st.session_state.upload_key}"
    )
    if uploads and st.button("Index uploaded files", use_container_width=True):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        for uploaded in uploads:
            safe_name = Path(uploaded.name).name
            destination = settings.data_dir / safe_name
            try:
                destination.write_bytes(uploaded.getvalue())
                count = store.ingest_file(destination)
                if count:
                    st.success(f"{safe_name}: indexed {count} passages")
                else:
                    destination.unlink(missing_ok=True)
                    st.error(f"{safe_name}: no readable text found")
            except Exception as exc:
                destination.unlink(missing_ok=True)
                st.error(f"{safe_name}: {exc}")
        st.cache_resource.clear()
        st.session_state.upload_key += 1
        st.rerun()

    st.caption("Supported: TXT, Markdown, PDF, DOCX, CSV")
    st.divider()
    st.caption("Hosted model: Groq · Local embeddings and ChromaDB retrieval")
    st.caption("Privacy: query logging is disabled by default. Uploaded files on free cloud hosting may not persist across restarts.")

with st.sidebar:
    st.divider()
    st.subheader("SQL database assistant")
    sql_upload = st.file_uploader("Upload SQLite database", type=["db", "sqlite", "sqlite3"], key="sqlite-upload")
    if sql_upload is not None:
        db_dir = settings.data_dir / "databases"
        db_dir.mkdir(parents=True, exist_ok=True)
        db_name = Path(sql_upload.name).name
        db_path = db_dir / db_name
        db_path.write_bytes(sql_upload.getvalue())
        st.success(f"Database ready: {db_name}")
        st.session_state["active_sql_database"] = db_name
    if st.session_state.get("active_sql_database"):
        st.caption(f"Active database: {st.session_state['active_sql_database']}")

st.title("Ask about courses, policies and records")
st.write("Ask a question. Answers are grounded in matching document passages and include validated source references. If the documents do not support an answer, the assistant will say so.")

examples = [
    "What is the minimum attendance required?",
    "What is the program fee and how is it paid?",
    "What are the placement eligibility criteria?",
    "Who is the principal of AMYPO?",
]
with st.expander("Try a sample question"):
    cols = st.columns(2)
    for i, example in enumerate(examples):
        if cols[i % 2].button(example, use_container_width=True):
            st.session_state.pending_question = example

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            st.progress(float(msg.get("confidence", 0)), text=f"Retrieval strength (heuristic): {msg.get('confidence', 0):.0%}")
            with st.expander(f"Sources ({len(msg['sources'])})"):
                for source in msg["sources"]:
                    st.markdown(f"**{source['record_id']}**")
                    st.caption(source["snippet"])

question = st.chat_input("Ask a question about the indexed documents")
if not question:
    question = st.session_state.pop("pending_question", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching ChromaDB and generating a grounded answer..."):
            try:
                result = rag.answer(question.strip())
                st.markdown(result["answer"])
                reply = {
                    "role": "assistant", "content": result["answer"],
                    "sources": result["sources"], "confidence": result["confidence"],
                }
                if result["sources"]:
                    st.progress(float(result["confidence"]), text=f"Retrieval strength (heuristic): {result['confidence']:.0%}")
                    with st.expander(f"Sources ({len(result['sources'])})"):
                        for source in result["sources"]:
                            st.markdown(f"**{source['record_id']}**")
                            st.caption(source["snippet"])
                else:
                    st.caption("No supporting passage found - the indexed documents do not answer this question.")
            except llm.LLMUnavailable as exc:
                reply = {"role": "assistant", "content": str(exc), "sources": [], "confidence": 0}
                st.error(str(exc))
            except Exception as exc:
                reply = {"role": "assistant", "content": f"Application error: {exc}", "sources": [], "confidence": 0}
                st.error(reply["content"])
    st.session_state.messages.append(reply)


with st.expander("Ask questions about a SQLite database", expanded=False):
    active_db = st.session_state.get("active_sql_database")
    if not active_db:
        st.info("Upload a .db, .sqlite or .sqlite3 file in the sidebar to enable natural-language SQL questions.")
    else:
        sql_question = st.text_input("What would you like to know from the database?", key="sql-question")
        if st.button("Query database", key="run-sql-query", disabled=not bool(sql_question.strip())):
            with st.spinner("Inspecting schema and running a read-only query..."):
                try:
                    output = sql_assistant.ask_database(settings.data_dir / "databases" / active_db, sql_question)
                    st.code(output["sql"], language="sql")
                    if output["rows"]:
                        st.dataframe([dict(zip(output["columns"], row)) for row in output["rows"]], use_container_width=True)
                    else:
                        st.info("The query returned no rows.")
                    if output["truncated"]:
                        st.caption("Showing the first 100 rows.")
                except Exception as exc:
                    st.error(f"Database query failed: {exc}")
