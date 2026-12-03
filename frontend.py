
import os
import requests
import pandas as pd
import streamlit as st

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)

st.set_page_config(
    page_title="AI Database Assistant",
    page_icon="🗄️",
    layout="wide"
)

st.title("AI Database Assistant")

st.caption(
    "Natural Language to SQL using fine-tuned Qwen"
)

with st.sidebar:

    st.header("Database schema")

    st.code("""
employees
├── id
├── name
├── department
└── salary
    """)

    try:

        health = requests.get(
            API_URL + "/health",
            timeout=5
        )

        health.raise_for_status()

        st.success("Backend connected")

        st.write(
            "Model:", health.json()["model"]
        )

    except requests.RequestException:

        st.error("Backend unavailable")


question = st.text_input(
    "Ask a question about the employees",
    placeholder="Find the highest salary.",
    max_chars=500
)

if st.button(
    "Generate SQL",
    type="primary"
):

    if len(question.strip()) < 3:

        st.warning("Please enter a question.")

    else:

        try:

            with st.spinner("Generating SQL..."):

                response = requests.post(
                    API_URL + "/query",
                    json={"question": question},
                    timeout=120
                )

            data = response.json()

            if response.status_code == 200:

                st.subheader("Generated SQL")

                st.code(
                    data["sql"],
                    language="sql"
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Inference time",
                    f"{data['inference_seconds']:.3f}s"
                )

                col2.metric(
                    "Rows returned",
                    len(data["rows"])
                )

                col3.metric(
                    "Model",
                    data["model"]
                )

                st.subheader("Query results")

                frame = pd.DataFrame(
                    data["rows"],
                    columns=data["columns"]
                )

                st.dataframe(frame)

                if data["truncated"]:
                    st.info("Showing first 100 rows.")

                st.download_button(
                    "Download results as CSV",
                    frame.to_csv(index=False),
                    "query_results.csv",
                    "text/csv"
                )

            else:

                st.error(
                    str(data.get("detail", data))
                )

        except (requests.RequestException, ValueError):

            st.error(
                "Could not communicate with the API."
            )
