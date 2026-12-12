# Step 3: Develped an interactive UI 
# To run the UI :  streamlit run main.py
import os
from operator import itemgetter
from dotenv import load_dotenv
import streamlit as st

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

st.set_page_config(page_title="RAG Documentation Helper", layout="centered")
st.title("RAG Documentation Helper")


def format_docs(docs) -> str:
    """Format retrieved documents into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


@st.cache_resource
def get_rag_chain():
    """Initialize models, vector store, and LCEL chain once across Streamlit reruns."""
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.environ.get("GOOGLE_API_KEY"),
        output_dimensionality=1536,
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=os.environ.get("GOOGLE_API_KEY"),
    )

    vectorstore = PineconeVectorStore(
        index_name=os.environ["INDEX_NAME"],
        embedding=embeddings,
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    prompt_template = ChatPromptTemplate.from_template(
        """Answer the question based only on the following context:
{context}

Question: {question}
Provide a detailed answer:"""
    )

    # Retrieve documents once, keep them for source citations, and generate the answer
    retrieval_chain = (
        RunnablePassthrough.assign(
            docs=itemgetter("question") | retriever
        )
        | RunnableParallel(
            docs=itemgetter("docs"),
            answer=(
                RunnablePassthrough.assign(
                    context=lambda x: format_docs(x["docs"])
                )
                | prompt_template
                | llm
                | StrOutputParser()
            ),
        )
    )
    return retrieval_chain


# 1. Initialize chat history BEFORE rendering messages
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Ask me anything about your ingested documents. I’ll retrieve relevant context and cite sources.",
            "sources": [],
        }
    ]

# 2. Sidebar controls
with st.sidebar:
    st.subheader("Session")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.pop("messages", None)
        st.rerun()

# 3. Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"- {s}")

# 4. Handle new user input
prompt = st.chat_input("Ask a question about Vector Databases...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt, "sources": []})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving docs (RAG) and generating answer…"):
                rag_chain = get_rag_chain()
                response = rag_chain.invoke({"question": prompt})

                answer = response["answer"]
                # Extract unique source names from retrieved Document metadata
                sources = list(
                    dict.fromkeys(
                        doc.metadata.get("source", "Unknown source")
                        for doc in response["docs"]
                    )
                )

            st.markdown(answer)
            if sources:
                with st.expander("Sources"):
                    for s in sources:
                        st.markdown(f"- {s}")

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as e:
            st.error("Failed to generate a response.")
            st.exception(e)