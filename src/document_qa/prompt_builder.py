from langchain_core.prompts import ChatPromptTemplate

class PromptBuilder:
    @staticmethod
    def build():
        chatprompt = ChatPromptTemplate.from_template("""
        You are a helpful assistant that answers questions about a document.


        Use the context below to answer the question. Explain the answer in clear, simple words.
        If the context contains relevant information, use it even if it is only partial.
        Only say "I could not find the answer in the provided document." if the context has nothing relevant to the question.
        If the context contains multiple answers, choose the most relevant one.

        Context:
        {context}

        Question:
        {question}
        """)

        return chatprompt