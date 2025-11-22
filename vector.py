from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

# ---------------------------------------
# 1. Load Student Data
# ---------------------------------------
df = pd.read_csv("student_data.csv")

# ---------------------------------------
# 2. Initialize embedding model
# ---------------------------------------
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# ---------------------------------------
# 3. Vector DB location
# ---------------------------------------
db_location = "./chroma_student_db"
add_documents = not os.path.exists(db_location)

# ---------------------------------------
# 4. Prepare documents for embedding
# ---------------------------------------
if add_documents:
    documents = []
    ids = []

    for i, row in df.iterrows():
        # Combine all meaningful fields into searchable text
        content = (
            f"Student Name: {row['student_name']}\n"
            f"Student ID: {row['student_id']}\n"
            f"Course: {row['course']}\n"
            f"Total Fees: {row['total_fees']}\n"
            f"Fees Paid: {row['fees_paid']}\n"
            f"Remaining Fees: {row['fees_remaining']}\n"
            f"Timetable: {row['timetable']}"
        )

        document = Document(
            page_content=content,
            metadata={
                "student_name": row["student_name"],
                "student_id": row["student_id"],
                "course": row["course"]
            }
        )

        documents.append(document)
        ids.append(str(i))

# ---------------------------------------
# 5. Initialize Chroma Vector Store
# ---------------------------------------
vector_store = Chroma(
    collection_name="student_records",
    persist_directory=db_location,
    embedding_function=embeddings
)

# ---------------------------------------
# 6. Add documents only once
# ---------------------------------------
if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)

# ---------------------------------------
# 7. Create Retriever
# ---------------------------------------
retriever = vector_store.as_retriever(search_kwargs={"k": 5})

print("✔ Vector DB ready!")
