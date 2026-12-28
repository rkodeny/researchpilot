
import streamlit as st
import tempfile
import os

from sentence_transformers import SentenceTransformer
from app.embeddings import MODEL_NAME, process_pdf, answer_question

st.set_page_config(
    page_title="ResearchPilot",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 ResearchPilot")
st.caption("Your AI-powered research assistant")

# Initialize session state
if "model" not in st.session_state:
    st.session_state.model = None

if "resources" not in st.session_state:
    st.session_state.resources = {}

if "history" not in st.session_state:
    st.session_state.history = []

# Sidebar
with st.sidebar:
    st.header("Research Workspace")

    uploaded_files = st.file_uploader(
        "Upload research papers",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process PDFs", type="primary"):
        if not uploaded_files:
            st.warning("Please upload a PDF first.")
        else:
            try:
                with st.spinner("Loading embedding model..."):
                    if st.session_state.model is None:
                        st.session_state.model = SentenceTransformer(MODEL_NAME)

                for uploaded_file in uploaded_files:
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=".pdf"
                    ) as temp_file:
                        temp_file.write(uploaded_file.getvalue())
                        temp_path = temp_file.name

                    try:
                        with st.spinner(f"Processing {uploaded_file.name}..."):
                            resource = process_pdf(
                                temp_path,
                                st.session_state.model
                            )

                        st.session_state.resources[
                            resource["document_id"]
                        ] = resource

                    finally:
                        os.unlink(temp_path)

                st.success("PDFs ready for research!")

            except Exception as error:
                st.error(f"Processing failed: {error}")

# Main area
st.subheader("Ask your research question")

question = st.text_area(
    "Question",
    placeholder="Ask something about your research papers...",
    height=100
)

if st.button("Research", type="primary"):
    if not st.session_state.resources:
        st.warning("Please process a PDF first.")

    elif not question.strip():
        st.warning("Please enter a question.")

    else:
        try:
            with st.spinner("ResearchPilot is researching..."):
                answer, results = answer_question(
                    query=question,
                    model=st.session_state.model,
                    resources=st.session_state.resources,
                    conversation_history=st.session_state.history
                )

            st.session_state.history.extend([
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer}
            ])

            st.markdown("### Research Answer")
            st.markdown(answer)

            with st.expander("Retrieved Evidence"):
                for rank, result in enumerate(results, start=1):
                    st.markdown(
                        f"**{rank}. {result['source']} "
                        f"— Page {result['page']}**"
                    )
                    st.write(result["text"])
                    st.divider()

        except Exception as error:
            st.error(f"Research failed: {error}")
