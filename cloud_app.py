import os
import threading
import sqlite3

import streamlit as st
import pandas as pd

os.environ["SQL_CLOUD"] = "1"

from model_engine import SQLModel
from database import run_sql


st.set_page_config(
    page_title="AI Database Assistant",
    page_icon="🤖",
    layout="wide"
)


@st.cache_resource
def load_model():
    return SQLModel(), threading.Lock()


st.title("AI Database Assistant")

st.caption(
    "Natural Language to SQL | Fine-tuned Qwen2.5-0.5B"
)

with st.spinner("Loading language model..."):
    engine, lock = load_model()


with st.sidebar:

    st.header("Model Information")

    st.success("Model connected")

    st.write("Model:", engine.name)
    st.write("Device:", engine.device)

    st.header("Database Schema")

    st.code("""
employees
├── id
├── name
├── department
└── salary
    """)

    st.header("Example Questions")

    st.write("Find the highest salary.")
    st.write("Count all employees.")
    st.write("Show employees in IT.")
    st.write("Calculate the average salary.")

    st.markdown(
        "[Hugging Face Model]"
        "(https://huggingface.co/codewith-ram/qwen-sql-trained)"
    )


question = st.text_input(
    "Ask a question about employees",
    placeholder="Find the highest salary.",
    max_chars=500
)


if st.button("Generate SQL", type="primary"):

    if len(question.strip()) < 3:

        st.warning("Please enter a valid question.")

    else:

        try:

            with st.spinner("Generating SQL..."):

                with lock:

                    sql, latency = engine.generate_sql(
                        question.strip()
                    )

            st.subheader("Generated SQL")

            st.code(sql, language="sql")

            result = run_sql(sql)

            col1, col2 = st.columns(2)

            col1.metric(
                "Inference Time",
                f"{latency:.3f} s"
            )

            col2.metric(
                "Rows Returned",
                len(result["rows"])
            )

            st.subheader("Query Results")

            df = pd.DataFrame(
                result["rows"],
                columns=result["columns"]
            )

            st.dataframe(df)

            st.download_button(
                "Download Results",
                df.to_csv(index=False),
                "results.csv",
                "text/csv"
            )

            if result["truncated"]:
                st.info("Showing the first 100 rows.")

        except (sqlite3.Error, ValueError):

            st.error(
                "Generated SQL is invalid or unauthorized."
            )

        except Exception:

            st.error("Model inference failed.")