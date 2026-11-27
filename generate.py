GENERATION_MODEL = "gemini-3.8-flash"

PROMPT_TEMPLATE = """Answer the question using ONLY the context below.
If the context doesn't contain the answer, say you don't know.

Context:
{context}

Question: {question}"""


def generate_answer(client, question, chunks):
    context = "\n\n".join(c["content"] for c in chunks)
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=PROMPT_TEMPLATE.format(context=context, question=question),
    )
    return response.text.strip()
