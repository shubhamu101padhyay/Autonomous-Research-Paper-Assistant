import streamlit as st
import requests

st.set_page_config(page_title="GraphRAG Research Assistant", page_icon="🔬", layout="wide")

st.title("Autonomous Research Paper Assistant")
st.markdown("### Powered by GraphRAG (Neo4j + ChromaDB)")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "context" in message and message["context"]:
            with st.expander("View Retrieved Context (Graph + Vector)"):
                st.markdown(message["context"])

# Accept user input
if prompt := st.chat_input("Ask a question about the research papers..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(prompt)

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("Searching Knowledge Graph and Vector Database...")
        
        try:
            import os
            backend_url = os.getenv("BACKEND_URL", "http://localhost:8000")
            # Call FastAPI Backend
            res = requests.post(f"{backend_url}/ask", json={"query": prompt}, timeout=120)
            if res.status_code == 200:
                data = res.json()
                answer = data.get("answer", "No answer generated.")
                citations = data.get("citations", [])
                graph_context = data.get("graph_context", "")
                
                # Format context for expander
                context_str = f"**Graph Context:**\n\n```text\n{graph_context}\n```\n\n**Sources ({data.get('num_chunks_retrieved', 0)} chunks retrieved):**\n\n"
                for i, c in enumerate(citations, 1):
                    authors = ", ".join(c.get("authors", []))
                    context_str += f"{i}. [{c['title']}]({c.get('abs_url', '')}) (arXiv:{c['arxiv_id']})\n   - Authors: {authors}\n   - Relevance: {c['relevance_score']:.4f}\n\n"
                
                message_placeholder.markdown(answer)
                with st.expander("View Retrieved Context (Graph + Vector)"):
                    st.markdown(context_str)
                    
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": answer,
                    "context": context_str
                })
            else:
                error_msg = f"Error: API returned {res.status_code} - {res.text}"
                message_placeholder.markdown(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
        except requests.exceptions.RequestException as e:
            error_msg = f"Error connecting to backend: {e}\n\nEnsure the FastAPI server is running on http://localhost:8000"
            message_placeholder.markdown(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
