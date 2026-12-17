import os
from dotenv import load_dotenv
from operator import itemgetter
from langchain_core import messages
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langsmith import traceable


load_dotenv()

print("Initializing Components...")
embeddings = OpenAIEmbeddings()
llm = ChatOpenAI(model="gpt-5.2")

vectorstore = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"], embedding=embeddings
)

retriever = vectorstore.as_retriever(seach_kwargs={"k":3})

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:
    {context}
    
    Question: {question}
    
    Provide a detailed answer:"""
)

@traceable
def format_docs(docs):
    """Format retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)

def retrieval_chain_without_lcel(query: str):
    """Simple retrieval without LCEL """
    #step1: retrieve related documents
    docs = retriever.invoke(query)
    #step2: format document
    context = format_docs(docs)
    #step 3: Format the prompt with a context
    messages = prompt_template.format_messages(context=context, question=query)
    #step 4 : Invoke LLm with the formatted messages
    response = llm.invoke(messages)
    #step 5:
    return response.content

#Implementation 2: With LCEL
def create_retrieval_chain_with_lcel():
    """ Create a retrieval chain with LCEL
    Retruns a chain that can be invoked with {question"""

    retrieval_chain = (
        RunnablePassthrough.assign(
            context = itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return retrieval_chain

if __name__ == "__main__":
    print("Retrieving...")
    query = "what is pinecone in Agentic AI"

    # Option 0 : Implement without RAG
    print("\n" + "=" * 70)
    print("Implementation 0: Raw LLM(no RAG)")
    print("=" * 70)
    #result_raw = llm.invoke([HumanMessage(content=query)])
    print("\n Answer")
    #print(result_raw.content)

    # Option 1 : Use implementation without LCEL
    print("\n" + "=" * 70)
    print("Implementation 1: Wthout LCEL")
    print("=" * 70)
    #result_without_lcel = retrieval_chain_without_lcel(query)
    print("\n Answer")
    #print(result_raw.content)

    # Option 2 : Use implementation with LCEL
    print("\n" + "=" * 70)
    print("Implementation 2: Wth LCEL")
    print("=" * 70)
    chain_with_lcel = create_retrieval_chain_with_lcel()
    result_with_lcel = chain_with_lcel.invoke({"question": query})
    print("\n Answer")
    print(result_with_lcel)