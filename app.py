import streamlit as st
from rag_engine import RAG
from loaders import load_documents

st.set_page_config(page_title="RAG App", layout="wide")
st.title("📄 RAG Document Chatbot")

# ✅ VERY IMPORTANT (prevents db=None bug)
if "rag" not in st.session_state:
    st.session_state.rag = RAG()

rag = st.session_state.rag

# ---- Upload Section ----
uploaded_files = st.file_uploader(
    "Upload PDF or TXT files",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

if st.button("📥 Build Vector Database"):
    if uploaded_files:
        with st.spinner("Processing documents..."):
            docs = load_documents(uploaded_files)
            rag.build_index(docs)
        st.success("✅ Vector DB built successfully")
    else:
        st.warning("Please upload files first")

# ---- Chat Section ----
question = st.text_input("Ask a question from your documents")

if st.button("🤖 Ask"):
    if question:
        with st.spinner("Thinking..."):
            answer = rag.ask(question)
        st.write("### Answer:")
        st.write(answer)
    else:
        st.warning("Enter a question")
