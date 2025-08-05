import os
import streamlit as st
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.documents import Document
from langchain_groq import ChatGroq

from dotenv import load_dotenv
load_dotenv()  # This loads .env automatically from the project root

# UI settings
st.set_page_config(page_title="Groq Multi PDF RAG", layout="wide")
st.title("📄💬 Chat with your PDF(s) — Groq RAG App")

uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)

query = None
ask_button = None
with st.form("ask_form"):
    query = st.text_input("Ask a question about the PDFs", placeholder="E.g., Can you explain the contents of this document?")
    ask_button = st.form_submit_button("💬 Ask")

if uploaded_files:
    all_docs = []
    for uploaded_file in uploaded_files:
        with open(uploaded_file.name, "wb") as f:
            f.write(uploaded_file.getvalue())

        # Load and split the document
        loader = PyMuPDFLoader(uploaded_file.name)
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        docs = loader.load_and_split(text_splitter=text_splitter)
        all_docs.extend(docs)

    # View parsed chunks for debugging
    with st.expander("📄 View Parsed Document Chunks"):
        for i, doc in enumerate(all_docs):
            st.markdown(f"**Chunk {i+1}:**")
            st.write(doc.page_content)

    # Embeddings and vector store
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma.from_documents(all_docs, embedding=embeddings)

    # Set up retriever and Groq LLM
    retriever = vectordb.as_retriever()
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        st.error("❌ Please set the GROQ_API_KEY environment variable.")
    else:
        llm = ChatGroq(temperature=0.2, model_name="llama3-8b-8192", api_key=groq_api_key)

        # Set up chain
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        def format_prompt(inputs):
            return f"""Based ONLY on the following context, answer the question. If the context doesn't contain enough information to answer the question, say "I don't have enough information in the provided documents to answer this question."

Context:
{inputs['context']}

Question:
{inputs['question']}

Answer:"""

        def check_relevance(inputs):
            context = inputs['context']
            question = inputs['question']
            
            # If context is empty or very short, it means no relevant documents were found
            if not context or len(context.strip()) < 50:
                return "I'm sorry, I don't have enough information in the provided documents to answer your question. Please make sure your question relates to the content in the uploaded PDF(s)."
            
            # Check if the context actually contains relevant information
            question_words = question.lower().split()
            context_lower = context.lower()
            
            # Simple relevance check - if none of the key words from the question appear in context
            relevant_words = [word for word in question_words if len(word) > 3 and word in context_lower]
            if not relevant_words:
                return "I'm sorry, I don't have specific information about this topic in the provided documents. Please ask a question related to the content in your uploaded PDF(s)."
            
            return format_prompt(inputs)

        rag_chain = (
            {"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()}
            | RunnableLambda(check_relevance)
            | llm
        )

        if ask_button and query:
            with st.spinner("🤖 Thinking..."):
                answer = rag_chain.invoke(query)
                st.success("✅ Answer")
                st.write(answer.content)
