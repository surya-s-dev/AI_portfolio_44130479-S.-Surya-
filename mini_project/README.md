# Research Abstract Topic Classifier

## Project Description
The Research Abstract Topic Classifier is a Python-based application that uses Artificial Intelligence to classify research paper abstracts into different technical topics.

Users can upload a CSV file containing research paper details and a PDF research paper. The application previews CSV data, classifies abstracts, generates summaries, and creates literature survey paragraphs.

## Features
- Upload and preview research paper CSV files.
- Validate required CSV columns.
- Classify research abstracts using the Groq AI API.
- Generate short summaries for research papers.
- Filter papers by topic.
- Display year-wise and venue-wise statistics.
- Generate literature survey paragraphs.
- Upload PDF research papers.
- Extract and download text from PDF files.

## Technologies Used
- Python
- Streamlit
- Pandas
- Groq API
- Python-dotenv
- PyPDF

## Required CSV Columns
- paper_id
- title
- year
- venue
- abstract
- keywords

## Installation

Install the required packages:

```bash
py -m pip install -r requirements.txt
```

## API Key Setup

Create a `.env` file in the project folder and add:

```text
GROQ_API_KEY=your_groq_api_key_here
```

Replace the placeholder with your own Groq API key.

## Run the Application

Open the terminal inside the project folder and execute:

```bash
py -m streamlit run app.py
```

Open the local Streamlit address shown in the terminal.

## Project Structure

```text
mini_project/
│
├── app.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── README.md
│
└── data/
    └── paper_abstracts.csv
```

## Note
PDF text extraction works for PDFs containing selectable text. Scanned PDFs may require OCR support, which is not currently included.

The Groq API key must be kept private and must not be uploaded to public repositories.