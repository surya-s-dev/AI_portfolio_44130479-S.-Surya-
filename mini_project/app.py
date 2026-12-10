
import streamlit as st
import pandas as pd
import os
import json
import re
import time
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from io import BytesIO

# ==========================================
# 1. LOAD GROQ API KEY
# ==========================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL = "openai/gpt-oss-20b"

client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None


# ==========================================
# 2. FIXED TOPIC TAXONOMY
# ==========================================

TOPICS = [
    "Artificial Intelligence & Machine Learning",
    "Networking & Communication",
    "Internet of Things & Embedded Systems",
    "Cybersecurity & Privacy",
    "Data Science & Big Data",
    "Cloud & Edge Computing",
    "Software Engineering & Information Systems",
    "Signal Processing & Electronics",
    "Robotics & Automation",
    "Other"
]


# ==========================================
# 3. HELPER FUNCTION: EXTRACT JSON
# ==========================================

def extract_json(text):

    if not text:
        raise ValueError("The AI returned an empty response.")

    text = text.strip()
    text = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE)
    text = text.replace("```", "").strip()

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("No valid JSON object found.")

    return json.loads(text[start:end + 1])


# ==========================================
# 4. HELPER FUNCTION: GROQ REQUEST WITH RETRY
# ==========================================

def call_groq(prompt, max_tokens=1200):

    last_error = None

    for attempt in range(3):

        try:

            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                reasoning_format="hidden",
                max_completion_tokens=max_tokens
            )

            answer = response.choices[0].message.content

            if not answer:
                raise ValueError("Groq returned an empty answer.")

            return answer

        except Exception as e:

            last_error = e
            error_text = str(e).lower()

            if "429" in error_text or "rate_limit" in error_text:
                time.sleep(20 * (attempt + 1))

            else:
                if attempt < 2:
                    time.sleep(5)
                else:
                    break

    raise Exception(str(last_error))


# ==========================================
# 5. PDF TEXT EXTRACTION FUNCTION
# ==========================================

def extract_pdf_text(uploaded_pdf):

    pdf_reader = PdfReader(BytesIO(uploaded_pdf.getvalue()))

    extracted_text = []

    for page_number, page in enumerate(pdf_reader.pages, start=1):

        page_text = page.extract_text()

        if page_text:
            extracted_text.append(
                f"--- Page {page_number} ---\n{page_text}"
            )

    return "\n\n".join(extracted_text), len(pdf_reader.pages)


# ==========================================
# 6. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Research Abstract Topic Classifier",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Research Abstract Topic Classifier")

st.write(
    "Upload research paper CSV files and PDF research papers. "
    "Use Groq AI to classify and summarize research abstracts."
)

st.divider()


# ==========================================
# 7. PDF RESEARCH PAPER UPLOAD
# ==========================================

st.header("📄 Upload Research Paper PDF")

uploaded_pdf = st.file_uploader(
    "Choose a research paper PDF",
    type=["pdf"],
    key="pdf_uploader"
)

if uploaded_pdf is not None:

    try:

        extracted_text, total_pages = extract_pdf_text(uploaded_pdf)

        st.success("PDF uploaded successfully!")

        col1, col2 = st.columns(2)

        col1.metric("PDF Pages", total_pages)
        col2.metric("Extracted Characters", len(extracted_text))

        if extracted_text.strip():

            st.subheader("📖 Extracted Research Paper Text")

            st.text_area(
                "PDF Content",
                value=extracted_text,
                height=350
            )

            st.download_button(
                label="⬇️ Download Extracted Text",
                data=extracted_text,
                file_name="research_paper_text.txt",
                mime="text/plain"
            )

        else:

            st.warning(
                "No selectable text was found. "
                "This PDF may contain scanned images. "
                "OCR support is not included yet."
            )

    except Exception as e:

        st.error(f"Unable to read the PDF: {e}")


st.divider()


# ==========================================
# 8. REQUIRED CSV COLUMNS
# ==========================================

required_columns = [
    "paper_id",
    "title",
    "year",
    "venue",
    "abstract",
    "keywords"
]


# ==========================================
# 9. CSV UPLOAD
# ==========================================

st.header("📂 Upload Research Paper CSV")

uploaded_file = st.file_uploader(
    "Choose your research paper CSV file",
    type=["csv"],
    key="csv_uploader"
)

if uploaded_file is not None:

    try:

        df = pd.read_csv(uploaded_file)

        if df.empty:

            st.error("The uploaded CSV file is empty.")

        else:

            missing_columns = [
                col for col in required_columns
                if col not in df.columns
            ]

            if missing_columns:

                st.error(
                    f"Missing required columns: {missing_columns}"
                )

            else:

                st.success("CSV uploaded successfully!")

                st.metric("Total Research Papers", len(df))

                st.subheader("📊 Research Paper Dataset")

                st.dataframe(df, use_container_width=True)

                # ==========================================
                # 10. PAPERS BY YEAR
                # ==========================================

                st.subheader("📅 Papers by Publication Year")

                year_counts = (
                    df["year"]
                    .value_counts()
                    .sort_index()
                )

                st.bar_chart(year_counts)

                # ==========================================
                # 11. PAPERS BY VENUE
                # ==========================================

                st.subheader("🏛️ Papers by Venue")

                venue_counts = df["venue"].value_counts()

                st.bar_chart(venue_counts)

                st.divider()

                # ==========================================
                # 12. AI TOPIC CLASSIFICATION
                # ==========================================

                st.header("🤖 AI Topic Classification")

                st.write(
                    "Groq AI assigns 1–3 topic tags and "
                    "generates a short summary for each paper."
                )

                if not client:

                    st.error(
                        "Groq API key not found. "
                        "Please check your .env file."
                    )

                else:

                    if st.button(
                        "🚀 Classify All Research Papers",
                        type="primary"
                    ):

                        results = []

                        progress = st.progress(0)
                        status_message = st.empty()

                        for index, row in df.iterrows():

                            status_message.write(
                                f"Analyzing paper {index + 1} "
                                f"of {len(df)}..."
                            )

                            prompt = f"""
You are a research paper classification assistant.

Choose between 1 and 3 topics from this exact list:

{json.dumps(TOPICS)}

Return ONLY one JSON object in this format:

{{
    "tags": [
        "Networking & Communication"
    ],
    "summary": "A simple summary of the research paper."
}}

Rules:
1. Tags must exactly match the supplied topic names.
2. Select only 1 to 3 relevant topics.
3. Use Other if no topic fits.
4. Write a beginner-friendly summary of approximately 40 words.
5. Do not invent information.
6. Do not include Markdown or explanations outside the JSON.

Paper title:
{str(row['title'])}

Abstract:
{str(row['abstract'])[:3000]}

Keywords:
{str(row['keywords'])}
"""

                            try:

                                data = None
                                last_error = None

                                for json_attempt in range(2):

                                    answer = call_groq(
                                        prompt,
                                        max_tokens=1200
                                    )

                                    try:

                                        data = extract_json(answer)
                                        break

                                    except Exception as e:
                                        last_error = e

                                if data is None:
                                    raise ValueError(
                                        f"Invalid AI JSON response: {last_error}"
                                    )

                                tags = data.get("tags", [])
                                summary = data.get("summary", "")

                                if not isinstance(tags, list):
                                    tags = []

                                tags = [
                                    tag.strip()
                                    for tag in tags
                                    if isinstance(tag, str)
                                    and tag.strip() in TOPICS
                                ]

                                tags = list(dict.fromkeys(tags))[:3]

                                if not tags:
                                    tags = ["Other"]

                                if not isinstance(summary, str):
                                    summary = ""

                                if not summary.strip():
                                    summary = "Summary was not generated."

                                results.append({
                                    "paper_id": row["paper_id"],
                                    "title": row["title"],
                                    "year": row["year"],
                                    "venue": row["venue"],
                                    "tags": ", ".join(tags),
                                    "summary": summary,
                                    "status": "Success"
                                })

                            except Exception as e:

                                results.append({
                                    "paper_id": row["paper_id"],
                                    "title": row["title"],
                                    "year": row["year"],
                                    "venue": row["venue"],
                                    "tags": "Not classified",
                                    "summary": "AI analysis failed.",
                                    "status": str(e)[:500]
                                })

                            progress.progress(
                                (index + 1) / len(df)
                            )

                            if index < len(df) - 1:
                                time.sleep(10)

                        st.session_state["ai_results"] = pd.DataFrame(
                            results
                        )

                        status_message.success(
                            "Classification process completed!"
                        )

                    # ==========================================
                    # 13. DISPLAY RESULTS
                    # ==========================================

                    if "ai_results" in st.session_state:

                        results_df = st.session_state["ai_results"]

                        st.subheader("🏷️ Classified Research Papers")

                        st.dataframe(
                            results_df,
                            use_container_width=True
                        )

                        successful = (
                            results_df["status"] == "Success"
                        ).sum()

                        failed = (
                            results_df["status"] != "Success"
                        ).sum()

                        col1, col2 = st.columns(2)

                        col1.metric(
                            "Successfully Classified",
                            int(successful)
                        )

                        col2.metric(
                            "Failed Classifications",
                            int(failed)
                        )

                        # ==========================================
                        # 14. ERROR DETAILS
                        # ==========================================

                        if failed > 0:

                            st.subheader("🔍 Classification Error Details")

                            failed_results = results_df[
                                results_df["status"] != "Success"
                            ]

                            with st.expander("View error messages"):

                                st.dataframe(
                                    failed_results[
                                        ["paper_id", "title", "status"]
                                    ],
                                    use_container_width=True
                                )

                        # ==========================================
                        # 15. TOPIC FILTER
                        # ==========================================

                        st.subheader("🔎 Filter by Topic")

                        available_topics = sorted(
                            set(
                                tag
                                for tags in results_df["tags"]
                                for tag in tags.split(", ")
                                if tag in TOPICS
                            )
                        )

                        if available_topics:

                            selected_topic = st.selectbox(
                                "Choose a research topic",
                                available_topics
                            )

                            filtered_results = results_df[
                                results_df["tags"].str.contains(
                                    re.escape(selected_topic),
                                    na=False
                                )
                            ]

                            st.dataframe(
                                filtered_results,
                                use_container_width=True
                            )

                            # ==========================================
                            # 16. TOPIC DISTRIBUTION
                            # ==========================================

                            st.subheader("📈 Topic Distribution")

                            topic_counts = {}

                            for tags in results_df["tags"]:

                                for tag in tags.split(", "):

                                    if tag in TOPICS:

                                        topic_counts[tag] = (
                                            topic_counts.get(tag, 0) + 1
                                        )

                            if topic_counts:
                                st.bar_chart(pd.Series(topic_counts))

                            st.divider()

                            # ==========================================
                            # 17. LITERATURE SURVEY GENERATOR
                            # ==========================================

                            st.header("📝 Literature Survey Generator")

                            st.write(
                                "Generate a literature survey using "
                                "papers from your uploaded dataset."
                            )

                            if st.button("Generate Literature Survey"):

                                selected_papers = filtered_results[
                                    filtered_results["status"] == "Success"
                                ]

                                if selected_papers.empty:

                                    st.warning(
                                        "No successfully classified "
                                        "papers are available for this topic."
                                    )

                                else:

                                    papers_for_survey = (
                                        selected_papers.head(10)
                                    )

                                    paper_details = []

                                    for _, paper in papers_for_survey.iterrows():

                                        original = df[
                                            df["paper_id"].astype(str)
                                            == str(paper["paper_id"])
                                        ].iloc[0]

                                        paper_details.append({
                                            "paper_id": str(paper["paper_id"]),
                                            "title": str(paper["title"]),
                                            "abstract": str(original["abstract"])[:2000]
                                        })

                                    survey_prompt = f"""
Write one literature-survey paragraph about:

{selected_topic}

Use ONLY the research papers supplied below.

Do not invent outside papers, authors, or facts.

Cite every paper discussed using its exact paper_id
inside square brackets.

Example: [P001]

Use the supplied paper IDs only.

Research papers:

{json.dumps(paper_details, ensure_ascii=False)}

Write a clear academic paragraph.
"""

                                    try:

                                        survey_answer = call_groq(
                                            survey_prompt,
                                            max_tokens=1500
                                        )

                                        survey_text = survey_answer.strip()

                                        valid_ids = {
                                            str(paper["paper_id"])
                                            for paper in paper_details
                                        }

                                        cited_ids = re.findall(
                                            r"\[([^\]]+)\]",
                                            survey_text
                                        )

                                        invalid_ids = [
                                            paper_id
                                            for paper_id in cited_ids
                                            if paper_id not in valid_ids
                                        ]

                                        if invalid_ids:

                                            st.error(
                                                "The AI returned citations "
                                                "that are not in the selected "
                                                "dataset papers."
                                            )

                                        elif not cited_ids:

                                            st.error(
                                                "No paper ID citations were found."
                                            )

                                        else:

                                            st.subheader(
                                                f"Survey: {selected_topic}"
                                            )

                                            st.write(survey_text)

                                            st.caption(
                                                "Citations are checked against "
                                                "the selected uploaded papers."
                                            )

                                    except Exception as e:

                                        st.error(
                                            f"Survey generation failed: {e}"
                                        )

                        else:

                            st.warning(
                                "No valid topic classifications are available."
                            )

    except pd.errors.EmptyDataError:

        st.error("The uploaded CSV file has no data.")

    except pd.errors.ParserError:

        st.error("Invalid CSV format. Please upload a valid CSV.")

    except UnicodeDecodeError:

        st.error("Unable to read the file encoding.")

    except Exception as e:

        st.error(f"An unexpected error occurred: {e}")

else:

    st.info("Please upload a CSV file to get started.")
