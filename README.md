# Text-to-SQL Using Fine-Tuned Qwen2.5-0.5B

## Overview

This project implements a Natural Language to SQL (Text-to-SQL) system using a fine-tuned Qwen2.5-0.5B language model.

The system accepts natural language questions, generates SQLite-compatible SQL queries, executes them against a structured database, and displays the results through a web interface.

The project covers model fine-tuning, parameter-efficient training, preference alignment, inference, backend development, and cloud deployment.

## Project Links

- [Live Application](https://qwen-text-to-sql-foddmh9wlbx6b8ruh9udqn.streamlit.app)
- [Trained Model — Hugging Face](https://huggingface.co/codewith-ram/qwen-sql-trained)
- [Source Code — GitHub](https://github.com/ramanujaganesh26/qwen-text-to-sql)

## Project Objectives

- Fine-tune a pretrained language model for domain-specific SQL generation.
- Study full fine-tuning and parameter-efficient fine-tuning methods.
- Explore preference alignment and reinforcement learning techniques.
- Implement a model inference pipeline.
- Integrate generated SQL queries with a relational database.
- Deploy the application in a cloud environment using CPU inference.

## Model Information

| Parameter | Description |
|---|---|
| Base model | Qwen2.5-0.5B |
| Model architecture | Decoder-only Transformer |
| Model type | Causal Language Model |
| Parameters | Approximately 494 million |
| Task | Natural Language to SQL |
| SQL dialect | SQLite |
| Training framework | PyTorch |
| Local inference precision | FP32 on CPU |
| Cloud inference precision | BF16 on CPU |
| Generation strategy | Greedy decoding |
| Model storage | Hugging Face |

## Training Experiments

The project explores the following model training and alignment techniques.

| Method | Description |
|---|---|
| Full Fine-Tuning | Updating pretrained model parameters for SQL generation |
| LoRA from Scratch | Implementing low-rank adaptation using PyTorch |
| PEFT LoRA | Parameter-efficient fine-tuning using the PEFT library |
| QLoRA | Low-rank adaptation with quantized model weights |
| Supervised Fine-Tuning | Training using instruction and response pairs |
| DPO | Direct Preference Optimization using preferred and rejected responses |
| Reward Modelling | Learning reward scores from preference data |
| PPO from Scratch | Implementing Proximal Policy Optimization for policy updates |
| Model Evaluation | Evaluating generated SQL and query execution results |

The deployed model is loaded from a full model checkpoint hosted on Hugging Face.

## System Architecture

```text
User Input
    |
    v
Streamlit User Interface
    |
    v
Model Inference Engine
    |
    v
Fine-Tuned Qwen2.5-0.5B
    |
    v
Generated SQL Query
    |
    v
SQL Execution Restrictions
    |
    v
SQLite Database
    |
    v
Query Results
```

The project also provides a FastAPI backend for API-based inference. The cloud application accesses the inference engine directly without requiring a separate backend server.

## Application Features

- Natural language to SQL conversion
- Schema-based prompt construction
- Deterministic text generation
- Restricted read-only database execution
- Inference latency measurement
- Tabular query results
- CSV result export
- Local and cloud model loading
- CPU and GPU device detection
- Memory-optimized cloud inference
- REST API support

## Database Schema

The application uses a SQLite database containing fictional employee records.

**Table: employees**

| Column | Data Type |
|---|---|
| id | INTEGER |
| name | TEXT |
| department | TEXT |
| salary | INTEGER |

The database schema is included in the model input prompt to provide context during SQL generation.

## Prompt Structure

The inference engine uses an instruction-based prompt format.

```text
### Instruction:
Convert the question into SQLite SQL.

### Schema:
employees(id, name, department, salary)

### Question:
Find the highest salary.

### SQL:
```

The generated tokens are extracted from the model output and passed to the SQL execution module.

## Example Queries

### Find the highest salary

```sql
SELECT MAX(salary) FROM employees;
```

### Count all employees

```sql
SELECT COUNT(*) FROM employees;
```

### Calculate the average salary

```sql
SELECT AVG(salary) FROM employees;
```

### List employees in the IT department

```sql
SELECT * FROM employees
WHERE department = 'IT';
```

### Find the employee with the highest salary

```sql
SELECT name, salary
FROM employees
ORDER BY salary DESC
LIMIT 1;
```

These queries illustrate the intended behaviour of the application. Generated results may vary depending on the input question.

## Project Structure

```text
qwen-text-to-sql/
│
├── cloud_app.py
├── frontend.py
├── main.py
├── model_engine.py
├── model_config.json
├── database.py
├── employees.db
├── requirements.txt
├── Dockerfile
├── .gitignore
└── README.md
```

| File | Description |
|---|---|
| cloud_app.py | Standalone Streamlit application for cloud deployment |
| frontend.py | Streamlit frontend for the FastAPI backend |
| main.py | FastAPI application and API endpoints |
| model_engine.py | Model loading, prompt construction and inference |
| model_config.json | Model configuration and checkpoint information |
| database.py | Restricted SQL execution and result processing |
| employees.db | SQLite database |
| requirements.txt | Python dependencies |
| Dockerfile | Container configuration |

Model weights are stored separately on Hugging Face to avoid including large checkpoint files in the GitHub repository.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Deep learning framework | PyTorch |
| Model framework | Hugging Face Transformers |
| Parameter-efficient training | PEFT |
| Alignment experiments | PyTorch, TRL |
| Backend | FastAPI |
| Frontend | Streamlit |
| Database | SQLite |
| Data processing | Pandas |
| Containerization | Docker |
| Version control | Git |
| Source code hosting | GitHub |
| Model hosting | Hugging Face |
| Cloud deployment | Streamlit Community Cloud |

## Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Internet connection for the initial model download

### Clone the repository

```bash
git clone https://github.com/ramanujaganesh26/qwen-text-to-sql.git
cd qwen-text-to-sql
```

### Create a virtual environment

```bash
python -m venv venv
```

Activate the environment on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the standalone application

```bash
python -m streamlit run cloud_app.py
```

Access the application at:

```text
http://localhost:8501
```

The model is automatically downloaded from Hugging Face if a local checkpoint is unavailable.

## FastAPI Backend

Install the additional backend dependencies if required.

```bash
pip install fastapi uvicorn requests
```

Start the backend server:

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Application and model status |
| GET | /schema | Database schema information |
| POST | /query | Generate and execute SQL from natural language |

To run the API-connected frontend, open a separate terminal and execute:

```bash
python -m streamlit run frontend.py
```

## Model Deployment

The application is deployed on Streamlit Community Cloud using CPU-based inference.

The model checkpoint is hosted on Hugging Face and downloaded during application initialization.

BF16 precision is used in the cloud environment to reduce model weight memory requirements compared with FP32 inference.

The model runs within the application environment without relying on a commercial LLM inference API.

## SQL Execution Restrictions

The database execution module implements the following restrictions:

- Read-only database connections
- SELECT query execution
- Restricted table access
- Restricted SQL functions
- Query execution timeout
- Maximum result row limit
- Rejection of unauthorized database operations

These restrictions reduce the risk of executing destructive SQL statements generated by the model.

## Evaluation

The model is evaluated using the following criteria:

- SQL syntax validity
- Query execution success
- SQL result correctness
- Schema adherence
- Inference latency
- Generalization to unseen natural language questions

A larger independent evaluation dataset is required to establish reliable accuracy benchmarks across different SQL operations.

## Limitations

- The model was trained using a limited dataset.
- The application currently supports a fixed employee database schema.
- Complex SQL queries may not be generated correctly.
- Natural language ambiguity can affect query accuracy.
- CPU inference performance depends on available system resources.
- Cloud application initialization requires downloading and loading the model.
- The application is not intended for unrestricted production database access.

## Future Improvements

- Expand the training and evaluation datasets.
- Support multiple database schemas.
- Improve complex SQL query generation.
- Add JOIN, nested queries and advanced aggregation support.
- Implement schema-aware dynamic prompting.
- Evaluate different fine-tuning methods using a common test dataset.
- Explore model quantization for reduced memory consumption.
- Extend support to PostgreSQL and MySQL.
- Add automated testing and continuous integration.

## Author

Developed as an applied LLM engineering project focused on model fine-tuning, preference alignment, inference optimization, application development and deployment.

GitHub: [ramanujaganesh26](https://github.com/ramanujaganesh26)

Hugging Face: [codewith-ram](https://huggingface.co/codewith-ram)
