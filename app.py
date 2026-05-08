# ============================================
# AI FINANCIAL REPORT ANALYZER - RAG + Gen AI
# LangChain + Groq + ChromaDB + Streamlit
# ============================================

import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import os
import PyPDF2
import docx

# --- LOAD API KEY ---
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# --- SET UP AI MODEL ---
llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama-3.3-70b-versatile",
    temperature=0.3
)

# --- READ PDF ---
def read_pdf(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

# --- READ WORD DOC ---
def read_docx(file):
    doc = docx.Document(file)
    text = ""
    for paragraph in doc.paragraphs:
        text += paragraph.text + "\n"
    return text

# --- CHUNK TEXT ---
def chunk_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    return splitter.split_text(text)

# --- CREATE VECTOR DB ---
def create_vector_db(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    vector_db = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings
    )
    return vector_db

# --- SEARCH CHUNKS ---
def search_chunks(vector_db, question, k=4):
    results = vector_db.similarity_search(question, k=k)
    context = "\n\n".join([doc.page_content for doc in results])
    return context

# --- FULL FINANCIAL ANALYSIS ---
def analyze_financial_report(chunks, company_name):
    context = "\n\n".join(chunks[:10])

    prompt = PromptTemplate(
        input_variables=["context", "company"],
        template="""
        You are an expert Chartered Accountant and Financial Analyst.
        Analyze this financial report for {company} and give a detailed report.

        Financial Report Content:
        {context}

        Give complete analysis in this exact format:

        🏢 COMPANY OVERVIEW:
        (brief description of the company and its business)

        📊 REVENUE & PROFIT ANALYSIS:
        - Total Revenue: 
        - Net Profit:
        - Profit Margin:
        - Revenue Growth:
        - Profit Growth:

        📈 KEY FINANCIAL RATIOS:
        - Current Ratio:
        - Debt to Equity Ratio:
        - Return on Equity (ROE):
        - Return on Assets (ROA):
        - Earnings Per Share (EPS):

        ✅ FINANCIAL STRENGTHS:
        (list 3-5 strong points)

        ⚠️ FINANCIAL RISKS:
        (list 3-5 risk areas)

        💡 KEY OBSERVATIONS:
        (list 5 important observations from the report)

        📉 AREAS OF CONCERN:
        (list any concerning trends or issues)

        🏆 INVESTMENT RECOMMENDATION:
        (Should an investor buy/hold/sell? Explain why with data)

        📝 OVERALL SUMMARY:
        (3-4 sentence overall financial health summary)
        """
    )

    chain = prompt | llm
    result = chain.invoke({
        "context": context,
        "company": company_name
    }).content
    return result

# --- ANSWER FINANCIAL QUESTION ---
def answer_question(vector_db, question, company_name):
    context = search_chunks(vector_db, question)

    prompt = PromptTemplate(
        input_variables=["context", "question", "company"],
        template="""
        You are an expert Chartered Accountant analyzing {company}'s financial report.

        Report Content:
        {context}

        Question: {question}

        Give a detailed answer with:
        📊 ANSWER:
        (direct answer to the question)

        📈 DATA FROM REPORT:
        (specific numbers or data supporting the answer)

        💡 ANALYSIS:
        (your expert interpretation)

        🎯 RECOMMENDATION:
        (actionable advice based on this finding)
        """
    )

    chain = prompt | llm
    result = chain.invoke({
        "context": context,
        "question": question,
        "company": company_name
    }).content
    return result

# --- RATIO CALCULATOR ---
def calculate_ratios(vector_db, company_name):
    context = search_chunks(vector_db, "revenue profit assets liabilities equity")

    prompt = PromptTemplate(
        input_variables=["context", "company"],
        template="""
        You are an expert CA analyzing {company}'s financials.
        
        Extract all numbers from this report and calculate:

        Report:
        {context}

        Calculate and show ALL of these ratios with formulas:

        📊 LIQUIDITY RATIOS:
        1. Current Ratio = Current Assets / Current Liabilities = 
        2. Quick Ratio = (Current Assets - Inventory) / Current Liabilities =
        3. Cash Ratio = Cash / Current Liabilities =

        📈 PROFITABILITY RATIOS:
        4. Gross Profit Margin = Gross Profit / Revenue × 100 =
        5. Net Profit Margin = Net Profit / Revenue × 100 =
        6. Return on Assets = Net Profit / Total Assets × 100 =
        7. Return on Equity = Net Profit / Shareholders Equity × 100 =

        ⚖️ LEVERAGE RATIOS:
        8. Debt to Equity = Total Debt / Shareholders Equity =
        9. Debt Ratio = Total Debt / Total Assets =
        10. Interest Coverage = EBIT / Interest Expense =

        🔄 EFFICIENCY RATIOS:
        11. Asset Turnover = Revenue / Total Assets =
        12. Inventory Turnover = COGS / Average Inventory =

        For each ratio also say if it is: 🟢 Good / 🟡 Average / 🔴 Poor
        """
    )

    chain = prompt | llm
    result = chain.invoke({
        "context": context,
        "company": company_name
    }).content
    return result

# ============================================
# STREAMLIT UI
# ============================================

st.set_page_config(
    page_title="AI Financial Analyzer",
    page_icon="📊",
    layout="centered"
)

st.title("📊 AI Financial Report Analyzer")
st.subheader("Upload any financial report and get instant CA-level analysis!")
st.divider()

# --- FILE UPLOAD ---
st.markdown("### 📂 Step 1 — Upload Financial Report")
input_method = st.radio(
    "Choose file type:",
    ["📄 PDF Report", "📝 Word Report", "✍️ Paste Text"]
)

extracted_text = ""

if input_method == "📄 PDF Report":
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
    if uploaded_file:
        with st.spinner("Reading report..."):
            extracted_text = read_pdf(uploaded_file)
        st.success(f"✅ Report loaded! ({len(extracted_text)} characters)")

elif input_method == "📝 Word Report":
    uploaded_file = st.file_uploader("Upload Word Doc", type=["docx"])
    if uploaded_file:
        with st.spinner("Reading report..."):
            extracted_text = read_docx(uploaded_file)
        st.success(f"✅ Report loaded! ({len(extracted_text)} characters)")

elif input_method == "✍️ Paste Text":
    extracted_text = st.text_area(
        "Paste financial report text here",
        height=250,
        placeholder="Paste your financial report content here..."
    )

# --- COMPANY NAME ---
if extracted_text:
    st.divider()
    st.markdown("### 🏢 Step 2 — Enter Company Name")
    company_name = st.text_input(
        "Company name:",
        placeholder="e.g. Reliance Industries, TCS, Infosys..."
    )

    if company_name:
        st.divider()
        st.markdown("### 🔄 RAG Pipeline")

        with st.spinner("⚙️ Step 1: Chunking report..."):
            chunks = chunk_text(extracted_text)
        st.success(f"✅ Created {len(chunks)} chunks")

        with st.spinner("⚙️ Step 2: Creating embeddings + vector DB..."):
            vector_db = create_vector_db(chunks)
        st.success("✅ Vector database ready!")

        st.divider()

        # --- 3 OPTIONS ---
        st.markdown("### 🎯 Choose Analysis Type")

        tab1, tab2, tab3 = st.tabs([
            "📊 Full Analysis",
            "📈 Ratio Calculator",
            "💬 Ask Questions"
        ])

        # --- TAB 1 - FULL ANALYSIS ---
        with tab1:
            st.markdown("### 📊 Full Financial Analysis")
            st.caption("Complete CA-level analysis of the report")

            if st.button("🚀 Analyze Report", use_container_width=True):
                with st.spinner("🤖 AI is analyzing the financial report..."):
                    result = analyze_financial_report(chunks, company_name)

                st.success("✅ Analysis Complete!")
                st.divider()
                st.markdown(result)

                st.download_button(
                    label="⬇️ Download Analysis",
                    data=result,
                    file_name=f"{company_name}_analysis.txt",
                    mime="text/plain"
                )

        # --- TAB 2 - RATIO CALCULATOR ---
        with tab2:
            st.markdown("### 📈 Financial Ratio Calculator")
            st.caption("Calculate all important financial ratios")

            if st.button("📈 Calculate Ratios", use_container_width=True):
                with st.spinner("🤖 Calculating financial ratios..."):
                    result = calculate_ratios(vector_db, company_name)

                st.success("✅ Ratios Calculated!")
                st.divider()
                st.markdown(result)

                st.download_button(
                    label="⬇️ Download Ratios",
                    data=result,
                    file_name=f"{company_name}_ratios.txt",
                    mime="text/plain"
                )

        # --- TAB 3 - ASK QUESTIONS ---
        with tab3:
            st.markdown("### 💬 Ask Financial Questions")
            st.caption("Ask anything about the financial report")

            question = st.text_input(
                "Your question:",
                placeholder="e.g. What is the revenue growth? Is the company profitable? What are the main risks?"
            )

            if st.button("💬 Get Answer", use_container_width=True):
                if not question.strip():
                    st.warning("⚠️ Please type a question!")
                else:
                    with st.spinner("🔍 Searching report + generating answer..."):
                        result = answer_question(
                            vector_db, question, company_name
                        )

                    st.success("✅ Answer Ready!")
                    st.divider()
                    st.markdown(result)

                    with st.expander("🔍 Report sections used"):
                        context = search_chunks(vector_db, question)
                        st.write(context)

                    st.download_button(
                        label="⬇️ Download Answer",
                        data=result,
                        file_name="answer.txt",
                        mime="text/plain"
                    )

st.divider()
st.caption("Built with LangChain + Groq + ChromaDB + HuggingFace 🚀")


# 
# streamlit run app.py