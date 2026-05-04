import os
import oracledb
from dotenv import load_dotenv
from langchain_google_vertexai import VertexAIEmbeddings, ChatVertexAI
from langchain_community.vectorstores.oraclevs import OracleVS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT")
LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")

DB_USER = os.getenv("DB_USER")
DB_PASS = os.getenv("DB_PASS")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_SERVICE = os.getenv("DB_SERVICE")

dsn = f"{DB_HOST}:{DB_PORT}/{DB_SERVICE}"
try:
    connection = oracledb.connect(user=DB_USER, password=DB_PASS, dsn=dsn)
    print("Conectare la baza de date reusita.")
except Exception as e:
    print(f"Eroare la conectarea cu baza de date: {e}")
    exit(1)

embeddings_model = VertexAIEmbeddings(
    model_name="text-embedding-005",
    project=PROJECT_ID,
    location=LOCATION
)

llm = ChatVertexAI(
    model_name="gemini-2.5-flash", 
    temperature=0.3,
    project=PROJECT_ID,
    location=LOCATION
)

TABLE_NAME = "chat_memory"

vector_store = OracleVS(
    client=connection,
    table_name=TABLE_NAME,
    embedding_function=embeddings_model,
    distance_strategy=DistanceStrategy.COSINE
)


MEMORY_PROMPT_TEMPLATE = """Esti un asistent AI prietenos. Ai acces la urmatoarele fragmente din conversatiile tale anterioare cu utilizatorul. 
Foloseste acest istoric pentru a oferi context si continuitate raspunsului tau. Daca istoricul nu este relevant pentru intrebarea curenta, ignora-l.

ISTORIC CONVERSATIE:
{history}

INTREBARE CURENTA:
{question}

RASPUNS:"""

prompt = PromptTemplate.from_template(MEMORY_PROMPT_TEMPLATE)
chain = prompt | llm | StrOutputParser()

def chat_with_oracle_memory(user_input: str) -> str:

    docs_and_scores = vector_store.similarity_search_with_score(user_input, k=3)
    
    filtered_docs = []
    
    print("\n=== SCORURI VECTORIALE ===")
    
    for doc, score in docs_and_scores:
        full_text_for_display = doc.page_content.replace('\n', ' | ')
        print(f"Similitudine: {score:.4f} | Text: {full_text_for_display}")
        
        if score < 0.45: 
            filtered_docs.append(doc)
            
    print("==========================\n")

    if filtered_docs:
        history_text = "\n\n".join([d.page_content for d in filtered_docs])
        print(f"Context trimis catre LLM: {len(filtered_docs)} documente relevante.\n")
    else:
        history_text = "Niciun istoric relevant gasit pentru aceasta interogare."
        print(" Context gol. Niciun document nu a atins pragul minim.\n")

    response = chain.invoke({
        "history": history_text,
        "question": user_input
    })

    memory_content = f"Utilizator: {user_input}\nAsistent AI: {response}"
    memory_doc = Document(page_content=memory_content)
    vector_store.add_documents([memory_doc])

    return response

if __name__ == "__main__":
    print("\nChatbot cu Oracle AI Vector Search. Scrie 'exit' pentru a opri.\n")
    
    while True:
        user_msg = input("Tu: ")
        if user_msg.lower() in ['exit', 'quit']:
            break
        
        bot_reply = chat_with_oracle_memory(user_msg)
        print(f"ChatBot: {bot_reply}\n")

    connection.close()