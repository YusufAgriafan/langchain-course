import os

from dotenv import load_dotenv
from operator import itemgetter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = ChatOllama(model="qwen3:8b")

vector_store = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"],
    embedding=embeddings,
)

retriever = vector_store.as_retriever(search_kwargs={"k": 3})

def get_context(question):
    """
    Retrieve the context for the given question.
    """
    docs = retriever.get_relevant_documents(question)
    return format_docs(docs)

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only of the following context:
    
    {context}

    Question: {question}

    Provide a detailed answer:"""
)

def format_docs(docs):
    """
    Format retrieved documents into a string for the prompt.
    """
    return "\n\n".join([doc.page_content for doc in docs])

def retrieval_chain_without_lcel(query:str):
    """
    Simple retrieval chain without LCEL (Language Chain Execution Layer).
    Manually retreives documents, formats them, and generates a response.

    Limitations:
    - Manual step-by-step excecution.
    - No build-in streaming support.
    - No async support without additional code.
    - Harder to compose with other chains.
    - More verbase and error-prone.
    """
    # Step 1: Retrieve relevant documents
    docs = retriever.invoke(query)
    # Step 2: Format the documents into context string
    context = format_docs(docs)
    # Step 3: Format the prompt with context and question, then generate response
    messages = prompt_template.format(context=context, question=query)
    # Step 4: Invoke LLM with the formatted messages to get the answer
    response = llm.invoke(messages)
    # Step 5: Return the response
    return response.content

# =============================================================================
# IMPLEMENTATION 2: With LCEL (Language Chain Execution Layer) - BETTER APROACH
# =============================================================================
def create_retrieval_chain_with_lcel():
    """
    Create a retrieval chain using LCEL (Language Chain Execution Layer).
    This approach is more modular, supports streaming, async, and easier composition.
    
    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain with pipe operator {|}
    - Built-in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() works out of the box
    - Batch processing: chain.batch() for multiple inputs
    - Type safety: Better integration with LangChain's type system
    - Less code: More consine and readable
    - Reusable: Chain can be saved, shared, and composed with other chains
    - Better debugging: LangChain porvides better observability tools
    """

    retrieval_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template 
        | llm 
        | StrOutputParser()
    )
    return retrieval_chain

   
if __name__ == '__main__':
    print("Retrieving...")

    # Query
    query = "whats is Pinecone in machine learning?"

    # ============================================================================
    # Option 0: Raw invocation without RAG
    # ============================================================================
    print("/n" + "=" * 70)
    print("IMPEMENTATION 0: Raw invocation without RAG")
    print("=" * 70)
    result_raw = llm.invoke([HumanMessage(content=query)])
    print(result_raw.content)

    # ============================================================================
    # Option 1: Use implementation without LCEL (Language Chain Execution Layer)
    # ============================================================================
    print("/n" + "=" * 70)
    print("IMPEMENTATION 1: Without LCEL")
    print("=" * 70)
    result_without_lcel = retrieval_chain_without_lcel(query)
    print(result_without_lcel)

        # ============================================================================
    # Option 2: With LCEL
    # ============================================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 2: With LCEL")
    print("=" * 70)
    retrieval_chain = create_retrieval_chain_with_lcel()
    result_with_lcel = retrieval_chain.invoke({"question": query})
    print(result_with_lcel)