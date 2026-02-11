from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os


def load_documents(uploaded_files):
    documents = []

    for file in uploaded_files:
        temp_path = f"temp_{file.name}"

        with open(temp_path, "wb") as f:
            f.write(file.getbuffer())

        if file.name.endswith(".pdf"):
            loader = PyPDFLoader(temp_path)
            documents.extend(loader.load())

        elif file.name.endswith(".txt"):
            loader = TextLoader(temp_path)
            documents.extend(loader.load())

        os.remove(temp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    return splitter.split_documents(documents)
