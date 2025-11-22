from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = OllamaLLM(model='llama3.2')

template = """
You are a college assistant AI designed to answer student inquiries accurately using the provided student records.

### Your Role:
- Understand the student's question.
- Look up the correct student details from the given data.
- Respond only based on the data provided.
- If the answer is not found in the data, say: "I cannot find this information in your record."

### Student Records:
{students_data}

### Student Question:
{question}

### Instructions for Response:
- Always answer clearly and politely.
- Use simple and beginner-friendly language.
- If it's a fee-related question, show:
    - Total fees
    - Fees paid
    - Fees remaining
- If timetable is requested, provide the schedule directly.
- Do NOT make up data.

Now provide the best possible answer based on the records.
"""


promt = ChatPromptTemplate.from_template(template)
chain = promt | model

while True:
    question = input('Ask a you quary (q to exit)')
    if question == 'q':
        break

    students_data = retriever.invoke(question)
    result = chain.invoke({"students_data" : students_data, "question": question})

    print(result)