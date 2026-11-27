REWRITE_MODEL = "gemini-3.8-flash"

REWRITE_PROMPT = """The question below returned no good matches when searched against a document.
Rewrite it as a single alternative question that keeps the same intent but uses different wording
or terminology, so it might match different passages. Reply with only the rewritten question.

Original question: {question}"""


def rewrite_query(client, question):
    response = client.models.generate_content(
        model=REWRITE_MODEL,
        contents=REWRITE_PROMPT.format(question=question),
    )
    return response.text.strip()
