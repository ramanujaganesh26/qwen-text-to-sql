\# AI Database Assistant — Text-to-SQL



An end-to-end LLM engineering project that converts natural language questions into executable SQLite queries using a fine-tuned Qwen2.5-0.5B language model.



\## Features



\- Natural language to SQL generation

\- Locally fine-tuned language model

\- Restricted read-only SQL execution

\- Interactive Streamlit interface

\- FastAPI REST API

\- Inference latency measurement

\- CSV export

\- Hugging Face model integration



\## Training experiments



\- Full fine-tuning

\- LoRA from scratch

\- PEFT LoRA

\- QLoRA

\- Supervised fine-tuning

\- Direct Preference Optimization (DPO)

\- Reward modelling

\- PPO from scratch

\- Automated SQL evaluation



\## Technology stack



Python, PyTorch, Transformers, PEFT, TRL, FastAPI, Streamlit, SQLite and Docker.



\## Trained model



\[Hugging Face — Fine-tuned Qwen2.5-0.5B](https://huggingface.co/codewith-ram/qwen-sql-trained)



\## Run locally



```bash

pip install -r requirements.txt

python -m streamlit run cloud\_app.py

```



\## Example



\*\*Question:\*\* Find the highest salary.



```sql

SELECT MAX(salary) FROM employees;

```



\## Limitations



This project is an educational LLM engineering prototype trained on a small dataset. It uses fictional employee records and is not intended for unrestricted production database access.

