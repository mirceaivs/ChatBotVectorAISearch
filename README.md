# Tema 4. Chatbot cu memorie bazată pe Vector Search

<br>

## 0. Configurații tehnice

- Aplicația utilizează Docker pentru rularea bazei de date Oracle 23ai, iar pentru a o instala rulati comanda `docker-compose up -d` pentru a crea baza de date si a initializa-o cu scriptul `setup_script.sql` ce va crea automat utilizatorul bazei de date pentru aplicatie.
- Este necesar un proiect Google Cloud Platform (GCP) cu API-ul Vertex AI activat și un Service Account JSON Key pentru a accesa Vertex AI Embeddings și Gemini 2.5 Flash.
- **Important:** Accesul la modelele Google (Gemini și Embeddings) necesită un Service Account în GCP.

Aplicația necesită configurarea corectă a mediului prin variabile de mediu stocate într-un fișier `.env`.

### Configurare Baza de Date Oracle 23ai
- **DB_USER**: Numele utilizatorului creat special pentru aplicație în baza de date Oracle.
- **DB_PASS**: Parola aferentă utilizatorului de bază de date.
- **DB_HOST**: Adresa IP sau host name unde rulează baza de date (standard `localhost` pentru rulare locală prin Docker).
- **DB_PORT**: Portul bazei de date (standard `1521` pentru Oracle).
- **DB_SERVICE**: Identificatorul serviciului bazei de date (standard `FREEPDB1`).

### Configurare Google Cloud (Vertex AI)
- **GOOGLE_CLOUD_PROJECT**: ID-ul unic al proiectului configurat în Google Cloud Console.
- **GOOGLE_CLOUD_LOCATION**: Regiunea geografică unde sunt accesate modelele Gemini și Embeddings (ex: `us-central1`).
- **GOOGLE_APPLICATION_CREDENTIALS**: Calea din sistemul de fișiere către cheia JSON sau TXT a Service Account-ului din GCP. Aceasta este esențială pentru autorizarea apelurilor către modelele Vertex AI.

<br>

## 1. Tehnologii folosite

Datele aplicației sunt stocate într-o bază de date Oracle 23ai pentru a folosi funcționalitatea nativă AI Vector Search.

---

Chatbot-ul utilizează modelele Google Cloud Vertex AI pentru procesare:
- **gemini-2.5-flash** => modelul LLM care generează răspunsurile folosind contextul recuperat[cite: 9].
- **text-embedding-005** => modelul de embedding folosit pentru transformarea conversațiilor în vectori numerici[cite: 9].

---

Aplicația este dezvoltată în Python, utilizând framework-ul LangChain pentru orchestrare. Modulele principale utilizate sunt:
- **langchain-google-vertexai** => interfața pentru modelele Gemini și Embeddings.
- **langchain-community (OracleVS)** => modulul care gestionează operațiunile de Vector Search în baza de date Oracle.
- **oracledb** => driver-ul pentru conexiunea cu baza de date.
- **python-dotenv** => pentru gestionarea securizată a variabilelor de mediu și a credențialelor.

<br>

## 2. Prezentare concisă a bazei de date

Baza de date gestionează stocarea prin tabelul definit în aplicație:
- **chat_memory** => stochează conținutul textual al conversației (perechi întrebare-răspuns) și reprezentarea vectorială asociată acestora.

Sistemul salvează istoricul la finalul fiecărei interacțiuni, asigurând persistența datelor între sesiuni de utilizare.

<br>

## 3. Aspecte de AI Vector Search

Funcția de bază a aplicației transformă interogarea curentă a utilizatorului într-un vector și caută în Oracle cele mai relevante 3 fragmente din trecut (k=3). Pentru a asigura acuratețea, a fost implementat un filtru manual bazat pe scorul de distanță Cosinus(cât de apropiate sunt două texte ca înțeles).

```python
def chat_with_oracle_memory(user_input: str) -> str:
    # 1. Cautare similitudine in baza de date
    docs_and_scores = vector_store.similarity_search_with_score(user_input, k=3)
    
    filtered_docs = []
    for doc, score in docs_and_scores:
        # Pragul de 0.45 asigura ca sunt folosite doar date relevante
        if score < 0.45: 
            filtered_docs.append(doc)
            
    # 2. Daca exista context sub pragul stabilit, acesta este extras
    if filtered_docs:
        history_text = "\n\n".join([d.page_content for d in filtered_docs])
    else:
        history_text = "Niciun istoric relevant gasit pentru aceasta interogare."

    # 3. Injectarea contextului si generarea raspunsului prin modelul Gemini
    response = chain.invoke({
        "history": history_text,
        "question": user_input
    })

    # 4. Salvarea noii interactiuni sub forma de vectori in baza de date
    memory_content = f"Utilizator: {user_input}\nAsistent AI: {response}"
    memory_doc = Document(page_content=memory_content)
    vector_store.add_documents([memory_doc])

    return response
```

## 4. Capturi de ecran și Testarea Scenariilor

### Conversație #1 - Persistența Memoriei și Căutarea Semantică
(1/2) - Utilizatorul introduce date specifice: "Salut, numele meu este Mircea si imi place foarte mult culoarea verde". Fiind prima interacțiune, consola indică un "Context gol". La final, aplicația este oprită complet (`exit`) pentru a demonstra că datele nu sunt reținute temporar în memoria RAM a programului, ci sunt scrise în baza de date.
<img width="1022" height="278" alt="1" src="https://github.com/user-attachments/assets/87e360f8-eb6d-4bcc-97dd-459501bdb718" />


(2/2) - După repornirea aplicației, utilizatorul întreabă: "Mai tii minte cum ma cheama si ce culoare imi place?". Baza de date Oracle AI Vector Search identifică interacțiunea anterioară cu un scor excelent de similitudine (0.3478). Documentul este recuperat și trimis drept context către modelul LLM, care generează un răspuns corect, demonstrând succesul procesului de regăsire.
<img width="1600" height="283" alt="2" src="https://github.com/user-attachments/assets/d3914b68-1d66-4d75-ad12-f051b3415c61" />


### Conversație #2 - Filtrarea contextului irelevant (Threshold Testing)
(1/2) - Utilizatorul pune o întrebare de cultură generală fără legătură cu istoricul: "Care este capitala Franței?". Aplicația aduce cele mai apropiate 3 fragmente din baza de date, dar scorurile de similitudine sunt ridicate (distanță mare). Filtrul manual de 0.45 respinge aceste documente, iar Modelul primește un context gol și răspunde natural din baza proprie de cunoștințe, evitând halucinațiile.
<img width="1612" height="267" alt="3" src="https://github.com/user-attachments/assets/1166fdec-f6d9-424a-bc6d-152aeb43e915" />



## 5. Bibliografie, surse, referințe citate

- *Oracle AI Vector Search User's Guide* https://docs.oracle.com/en/database/oracle/oracle-database/23/vecse/
- *LangChain Google Vertex AI Documentation* https://python.langchain.com/v0.2/docs/integrations/chat/google_vertex_ai_lite/
- *Google Cloud Vertex AI Embeddings API* https://cloud.google.com/vertex-ai/generative-ai/docs/embeddings/get-text-embeddings
- *LangChain OracleVS Integration* https://python.langchain.com/v0.2/docs/
```markdown
