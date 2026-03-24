from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st

from main import complete_document


st.set_page_config(page_title="Document Completion MVP", page_icon=":page_facing_up:", layout="wide")
st.title("Document Comparison and Completion MVP")
st.write("Upload a source PDF and a DOCX quotation template. Missing sections in the DOCX will be filled from the PDF.")

api_key = st.text_input("Gemini API Key", type="password", help="Required for section generation.")
pdf_file = st.file_uploader("Specification / Tender PDF", type=["pdf"])
docx_file = st.file_uploader("Quotation Template DOCX", type=["docx"])


def save_uploaded_file(uploaded_file, suffix: str) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        return temp_file.name


if st.button("Generate", type="primary", disabled=not (pdf_file and docx_file and api_key)):
    os.environ["GEMINI_API_KEY"] = api_key
    pdf_path = save_uploaded_file(pdf_file, ".pdf")
    docx_path = save_uploaded_file(docx_file, ".docx")
    output_path = str(Path(tempfile.gettempdir()) / "completed_quotation.docx")

    with st.spinner("Processing documents..."):
        result = complete_document(pdf_path=pdf_path, docx_path=docx_path, output_path=output_path)

    st.success("Document completed.")
    st.write(f"Completed sections: {len(result['completed_sections'])}")
    st.write(f"Skipped sections: {len(result['skipped_sections'])}")

    with open(output_path, "rb") as output_file:
        st.download_button(
            label="Download completed DOCX",
            data=output_file.read(),
            file_name="completed_quotation.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
