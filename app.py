from flask import Flask, render_template, request
from src.helper import download_hugging_face_embeddings
from langchain_pinecone import PineconeVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq   # ✅ Use Groq instead of HuggingFace
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from src.prompt import *
import os

# ---------------- Flask App ----------------
app = Flask(__name__)
load_dotenv()

# ---------------- API Keys ----------------
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")  # ✅ Add Groq API key

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY

# ---------------- Embeddings ----------------
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

index_name = "medical-chatbot"
docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings
)

retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 3})

# ---------------- Groq LLM ----------------
chatModel = ChatGroq(
    model="llama-3.3-70b-versatile",   # ✅ Fast + powerful Groq model
    groq_api_key=GROQ_API_KEY,
    temperature=0.7,
    max_tokens=512
)

# Test model once at startup
try:
    test_response = chatModel.invoke("Hello, how are you?")
    print("✅ Groq test response:", test_response.content)
except Exception as e:
    print("❌ Groq connection failed:", str(e))

# ---------------- RAG Pipeline ----------------
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

question_answer_chain = create_stuff_documents_chain(chatModel, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# ---------------- Routes ----------------
@app.route("/")
def index():
    return render_template('chat.html')

@app.route("/get", methods=["POST"])
def chat():
    msg = request.form["msg"]
    print("User Input:", msg)
    
    try:
        response = rag_chain.invoke({"input": msg})
        answer = response.get("answer", "Sorry, I couldn’t generate a response.")
        print("Bot Response:", answer)
        return str(answer)
    except Exception as e:
        print("❌ Error in RAG pipeline:", str(e))
        return "Error: " + str(e)

# ---------------- Run App ----------------
if __name__ == '__main__':
    app.run(host="0.0.0.0", port=8080, debug=True)
