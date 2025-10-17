from transformers import pipeline
from core.knowledge import query_knowledge

llm = pipeline("text-generation", model="microsoft/phi-2", device_map="auto")

def process_query(user_query):
    context = query_knowledge(user_query)
    prompt = f"""
Based on the context below, answer the user's question clearly.

Context:
{context}

Question: {user_query}
Answer:
"""
    output = llm(prompt, max_new_tokens=200, do_sample=True, temperature=0.7)[0]["generated_text"]
    return output.split("Answer:")[-1].strip()
