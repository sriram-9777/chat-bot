from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import pipeline


class RAG:

    def __init__(self):
        self.db = None

        # embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # ✅ LOCAL LLM (no ollama needed)
        self.llm = pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
            max_new_tokens=256
        )

    # -------------------------
    # build db
    # -------------------------
    def build_index(self, documents):
        self.db = Chroma.from_documents(
            documents,
            embedding=self.embeddings,
            persist_directory="db"
        )

    # -------------------------
    # ask question
    # -------------------------
    def ask(self, question):

        if self.db is None:
            return "⚠️ Please build index first."

        retriever = self.db.as_retriever(search_kwargs={"k": 3})
        docs = retriever.invoke(question)

        context = "\n\n".join([d.page_content for d in docs])

        prompt = f"""
Answer using only the context below.

Context:
{context}

Question:
{question}
"""

        result = self.llm(prompt)[0]["generated_text"]

        return result
