# Development of a PDF-Based Question-Answering Chatbot Using LangChain

## AIM:
To design and implement a question-answering chatbot capable of processing and extracting information from a provided PDF document using LangChain, and to evaluate its effectiveness by testing its responses to diverse queries derived from the document's content.

## PROBLEM STATEMENT:
To develop a system that allows users to query information from a PDF document naturally. The system must parse the PDF, convert the text into searchable vector embeddings, and use a Large Language Model (LLM) to generate accurate, context-aware answers to user questions while maintaining conversation history.

## DESIGN STEPS:
**STEP 1:** Load the PDF document using `PyPDFLoader` and split the text into smaller chunks using `RecursiveCharacterTextSplitter` to fit the context window of the LLM.
**STEP 2:** Generate vector embeddings for the text chunks using `GoogleGenerativeAIEmbeddings` and store them in a `FAISS` vector database for efficient semantic search and retrieval.
**STEP 3:** Initialize the `ChatGoogleGenerativeAI` model (Gemini) and create a retriever from the FAISS database. Develop a query mechanism that provides relevant document chunks and chat history to the LLM to generate precise answers.

## PROGRAM:
```python
import os

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

# Gemini API key
google_api_key = "YOUR_GOOGLE_API_KEY"


# --------------------------------------------------
# 1. LOAD PDF + CREATE VECTOR DATABASE
# --------------------------------------------------

def load_pdf_to_db(file_path):

    print("Loading PDF...")

    loader = PyPDFLoader(file_path)
    documents = loader.load()

    print(f"Loaded {len(documents)} pages.")

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    docs = text_splitter.split_documents(documents)

    print(f"Created {len(docs)} text chunks.")

    # Gemini embeddings
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=google_api_key
    )

    # FAISS vector database
    vector_db = FAISS.from_documents(
        docs,
        embeddings
    )

    print("Vector database created.")

    return vector_db


# --------------------------------------------------
# 2. CREATE GEMINI MODEL
# --------------------------------------------------

def create_chatbot(vector_db):

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        google_api_key=google_api_key
    )

    retriever = vector_db.as_retriever(
        search_kwargs={"k": 3}
    )

    return llm, retriever


# --------------------------------------------------
# 3. ASK QUESTION
# --------------------------------------------------

def ask_question(llm, retriever, question, chat_history):

    # Retrieve relevant PDF chunks
    documents = retriever.invoke(question)

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    # Create conversation history
    history_text = ""

    for user_message, assistant_message in chat_history:
        history_text += f"""
User: {user_message}
Assistant: {assistant_message}
"""

    prompt = f"""
You are a helpful assistant answering questions about a PDF.

Answer the user's question using the PDF context below.

If the answer cannot be found in the PDF, say:
"I couldn't find that information in the PDF."

Do not make up information.

Previous conversation:
{history_text}

PDF context:
{context}

Current question:
{question}
"""

    response = llm.invoke(prompt)

    return response.content


# --------------------------------------------------
# 4. MAIN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":

    pdf_file_path = "docs/cs229_lectures/MachineLearning-Lecture01.pdf"

    # Create vector database
    vector_db = load_pdf_to_db(pdf_file_path)

    # Create Gemini + retriever
    llm, retriever = create_chatbot(vector_db)

    # Conversation history
    chat_history = []

    print("\n======================================")
    print(" PDF Question-Answering Chatbot")
    print("======================================")
    print("Type 'exit' to quit.\n")

    while True:

        user_query = input("You: ")

        if user_query.lower() == "exit":

            print("Chatbot: Thanks for chatting! Goodbye!")
            break

        answer = ask_question(
            llm,
            retriever,
            user_query,
            chat_history
        )

        print("\nChatbot:", answer)
        print()

        # Save conversation
        chat_history.append(
            (user_query, answer)
        )
```

## OUTPUT:
```text
Loading PDF...
Loaded 22 pages.
Created 54 text chunks.
Vector database created.

======================================
 PDF Question-Answering Chatbot
======================================
Type 'exit' to quit.

You: What is machine learning?

Chatbot: According to the provided document, Arthur Samuel defined machine learning informally as "the field of study that gives computers the ability to learn without being explicitly programmed." Tom Mitchell provided a more modern definition: "A computer program is said to learn from experience E with respect to some class of tasks T and performance measure P, if its performance at tasks in T, as measured by P, improves with experience E."

You: exit
Chatbot: Thanks for chatting! Goodbye!
```
<img width="1092" height="64" alt="image" src="https://github.com/user-attachments/assets/b4aa206a-2f5f-46bc-ac0e-c5f8381c31f5" />


## RESULT:
A PDF-based question-answering chatbot was successfully designed, implemented, and tested. The chatbot accurately extracts information from the given PDF document and provides context-aware answers to user queries by leveraging LangChain, FAISS, and the Gemini language model.
