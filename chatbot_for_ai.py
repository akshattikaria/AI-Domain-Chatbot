import os

from dotenv import load_dotenv

# Reads GOOGLE_API_KEY from a .env file
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma


def build_chatbot(file_path):

    # Load PDF
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    # Split text into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    texts = splitter.split_documents(docs)

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Create vector database
    vectorstore = Chroma.from_documents(
        documents=texts,
        embedding=embeddings
    )

    retriever = vectorstore.as_retriever()

    # LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        temperature=0.3,
        api_key=os.environ["GOOGLE_API_KEY"],
    )

    return retriever, llm


if __name__ == "__main__":

    if not os.getenv("GOOGLE_API_KEY"):
        raise SystemExit("Set GOOGLE_API_KEY in a .env file first (see README).")

    pdf_file = "Data_for chatbot_AI_ASSIGNMENT_UNLOX.pdf"

    if os.path.exists(pdf_file):

        retriever, llm = build_chatbot(pdf_file)

        print("\n--- AI Domain Chatbot is Ready ---")

        while True:

            query = input("\nAsk a question (or type exit): ")

            if query.lower() == "exit":
                break

            # Retrieve relevant documents
            docs = retriever.invoke(query)

            context = "\n".join([doc.page_content for doc in docs])

            prompt = f"""
Use the context below to answer the question.

Context:
{context}

Question: {query}
"""

            response = llm.invoke(prompt)

            print("\nAnswer:", response.content)

    else:
        print("Error: PDF file not found.")
