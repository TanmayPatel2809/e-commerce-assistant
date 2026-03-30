from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from graph import app


def render_chat() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    st.title("ABC E-Commerce Assistant")

    for msg in st.session_state.messages:
        if isinstance(msg, HumanMessage):
            with st.chat_message("user"):
                st.markdown(msg.content)
        elif isinstance(msg, AIMessage):
            with st.chat_message("assistant"):
                st.markdown(msg.content)

    user_input = st.chat_input("How can I help you?")

    if user_input:
        st.session_state.messages.append(HumanMessage(content=user_input))

        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = app.invoke({"messages": st.session_state.messages})
                assistant_message = result["messages"][-1]
                st.markdown(assistant_message.content)

        st.session_state.messages = result["messages"]


def render_about() -> None:
    st.title("About")
    st.write(
        "Hello! I'm **Tanmay Patel**, and I built this e-commerce assistant to help customers get fast, "
        "accurate answers about products and company policies. This system intelligently routes queries "
        "to the right agent—whether you need support on a policy question or product recommendations."
    )

    st.subheader("How It Works")
    st.markdown(
        "- **Classifier Agent**: Understands your query and decides if you need support or product recommendations.\n"
        "- **Support Agent**: Answers questions about policies, refunds, shipping, returns, and account issues.\n"
        "- **Recommendation Agent**: Uses tools (ReAct-style vector search over the catalog) to fetch relevant products and suggest best matches."
    )

    st.subheader("Knowledge Base")
    st.write("Explore the data that powers this assistant:")
    base_dir = Path(__file__).resolve().parent / "knowlege_base"
    files = [
        ("ABC FAQ (Markdown)", base_dir / "abc_knowledge_base.md", "text/markdown"),
        ("Company Info (Markdown)", base_dir / "company_info.md", "text/markdown"),
        ("Product Catalog (JSON)", base_dir / "product_catalog.json", "application/json"),
    ]

    for label, file_path, mime in files:
        if file_path.exists():
            st.download_button(
                label=f"Download {label}",
                data=file_path.read_bytes(),
                file_name=file_path.name,
                mime=mime,
            )
        else:
            st.info(f"Missing file: {file_path.name}")

    st.divider()
    st.subheader("Get in Touch")
    st.write(
        "Have feedback, questions, or ideas? I'd love to hear from you!"
    )
    st.write("📧 **Email:** tanmaykpatel03@gmail.com")


def main() -> None:
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Chat", "About"], index=0)

    if page == "About":
        render_about()
    else:
        render_chat()


if __name__ == "__main__":
    main()