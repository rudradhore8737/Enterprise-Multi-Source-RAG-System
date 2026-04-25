import streamlit as st
import os
import sys
import shutil

# Add the root directory to sys.path to allow imports from rag/ and utils/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.config import setup_environment
from utils.logger import get_logger
from rag.ingestion import load_documents_from_dir, load_documents_from_url, load_documents_from_csv
from rag.indexing import create_vector_index, create_sentence_window_index, create_knowledge_graph_index
from rag.pipeline import RAGPipeline
from llama_index.core import Settings

logger = get_logger(__name__)

# Try setting up the environment
try:
    setup_environment()
    env_status = "✅ Environment connected (Google API Key found)"
    env_setup_success = True
except Exception as e:
    env_status = f"❌ Environment error: {e}"
    env_setup_success = False

st.set_page_config(page_title="Enterprise Multi-Source RAG", layout="wide")

st.title("Enterprise Multi-Source RAG System 🏢")
st.markdown("Powered by **Google Gemini** and **LlamaIndex**")
st.sidebar.markdown(env_status)

# Session State Initialization
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "documents" not in st.session_state:
    st.session_state.documents = []
if "index_built" not in st.session_state:
    st.session_state.index_built = False

DATA_DIR = "data/"
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

def clear_data_dir():
    """Removes all files from the data directory to prevent session mixing."""
    if os.path.exists(DATA_DIR):
        for filename in os.listdir(DATA_DIR):
            file_path = os.path.join(DATA_DIR, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                logger.error(f'Failed to delete {file_path}. Reason: {e}')

# --- SIDEBAR: DATA INGESTION ---
st.sidebar.header("1. Data Ingestion")

# File Upload
uploaded_files = st.sidebar.file_uploader("Upload PDF or CSV", type=["pdf", "csv"], accept_multiple_files=True)

col1, col2 = st.sidebar.columns(2)
with col1:
    process_btn = st.button("Process Files")
with col2:
    clear_btn = st.button("Clear All Data")

if clear_btn:
    clear_data_dir()
    st.session_state.documents = []
    st.session_state.index_built = False
    st.session_state.pipeline = None
    st.session_state.chat_history = []
    st.sidebar.success("Data cleared!")

if process_btn:
    if uploaded_files:
        with st.spinner("Processing files..."):
            # Clear previous session data to avoid mixing documents
            clear_data_dir()
            st.session_state.documents = []
            
            # Save new files
            for file in uploaded_files:
                file_path = os.path.join(DATA_DIR, file.name)
                with open(file_path, "wb") as f:
                    f.write(file.getbuffer())
                
            # Load PDFs and text files from directory
            dir_docs = load_documents_from_dir(DATA_DIR)
            st.session_state.documents.extend(dir_docs)
            
            # Load CSVs separately (they are handled differently in ingestion.py)
            for file in uploaded_files:
                if file.name.endswith(".csv"):
                    file_path = os.path.join(DATA_DIR, file.name)
                    csv_docs = load_documents_from_csv(file_path)
                    st.session_state.documents.extend(csv_docs)
                    
            st.sidebar.success(f"Loaded {len(st.session_state.documents)} documents.")
    else:
        st.sidebar.warning("Please upload a file first.")

# URL Input
url_input = st.sidebar.text_input("Add Web Page URL")
if st.sidebar.button("Scrape URL"):
    if url_input:
        with st.spinner("Scraping..."):
            url_docs = load_documents_from_url(url_input)
            st.session_state.documents.extend(url_docs)
            st.sidebar.success(f"Scraped URL. Total docs: {len(st.session_state.documents)}")
    else:
        st.sidebar.warning("Please enter a URL.")

# --- SIDEBAR: INDEX BUILDING ---
st.sidebar.header("2. Build Indices")
build_kg = st.sidebar.checkbox("Build Knowledge Graph (Slow)", value=False)

if st.sidebar.button("Build Indices & Pipeline", disabled=not env_setup_success):
    if not st.session_state.documents:
        st.sidebar.error("No documents loaded! Ingest data first.")
    else:
        with st.spinner("Building Indices... This may take a while."):
            docs = st.session_state.documents
            
            # Build Vector Index
            st.sidebar.text("Building Vector Index...")
            v_index = create_vector_index(docs, Settings.embed_model)
            
            # Build Sentence Window Index
            st.sidebar.text("Building Sentence Window Index...")
            s_index = create_sentence_window_index(docs)
            
            # Build KG Index (Optional)
            k_index = None
            if build_kg:
                st.sidebar.text("Building Knowledge Graph... (Go grab coffee ☕)")
                k_index = create_knowledge_graph_index(docs, Settings.llm)
                
            # Initialize Pipeline
            st.session_state.pipeline = RAGPipeline(v_index, s_index, k_index)
            st.session_state.pipeline.setup_engines()
            st.session_state.index_built = True
            
            st.sidebar.success("✅ Indices built and pipeline ready!")

# --- MAIN AREA: QUERY & CHAT ---
st.header("Query the System")

# Mode Toggle
query_mode = st.radio("Select Retrieval Mode:", ["fast", "accurate"], horizontal=True, 
                     help="Fast: Vector Search only. Accurate: Vector + Sentence Window + Graph Fusion + Re-ranking.")

query_input = st.chat_input("Ask a question based on the provided data...")

if query_input:
    # Display user message
    st.chat_message("user").markdown(query_input)
    st.session_state.chat_history.append({"role": "user", "content": query_input})
    
    if not st.session_state.index_built or st.session_state.pipeline is None:
        error_msg = "Please ingest data and build indices first."
        st.chat_message("assistant").error(error_msg)
        st.session_state.chat_history.append({"role": "assistant", "content": error_msg})
    else:
        with st.chat_message("assistant"):
            with st.spinner(f"Processing in {query_mode} mode..."):
                result = st.session_state.pipeline.query(query_input, mode=query_mode)
                
                # Display Answer
                st.markdown("### Answer")
                st.write(result["answer"])
                
                # Display Metrics & Sources
                col1, col2 = st.columns(2)
                with col1:
                    st.info(f"⏱️ **Latency:** {result['latency']} seconds")
                    st.info(f"🔍 **Mode:** {result['mode'].capitalize()}")
                with col2:
                    st.markdown("**📚 Sources:**")
                    if result["sources"]:
                        for source in result["sources"]:
                            st.caption(source)
                    else:
                        st.caption("No specific sources identified.")
                
                # Save to history
                st.session_state.chat_history.append({
                    "role": "assistant", 
                    "content": result["answer"],
                    "latency": result["latency"],
                    "mode": result["mode"],
                    "sources": result["sources"]
                })

# Display Chat History (except the latest one handled above)
if len(st.session_state.chat_history) > 2:
    st.markdown("---")
    st.subheader("Chat History")
    for i, msg in enumerate(st.session_state.chat_history[:-2]): # Exclude the latest user-assistant pair
        if msg["role"] == "user":
            st.markdown(f"**You:** {msg['content']}")
        else:
            st.markdown(f"**Assistant:** {msg['content']}")
            st.caption(f"Mode: {msg.get('mode', 'N/A')} | Latency: {msg.get('latency', 'N/A')}s")
