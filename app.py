# app.py
import streamlit as st
from utils import load_model_and_tokenizer, generate_with_model, load_example_datasets
import pandas as pd

st.set_page_config(page_title="Drug Assistant", layout="wide")

# Load model and datasets once (cached)
with st.spinner("Loading model & datasets (may take a while)..."):
    tokenizer, model, device = load_model_and_tokenizer()
dosages_df, alternatives_df = load_example_datasets()

# Sidebar navigation
st.sidebar.title("Drug Assistant")
page = st.sidebar.radio("Navigate", ["Home", "Drug Comparison", "Prescription Analyzer", "Precautionary"])

# Home page
if page == "Home":
    st.title("Drug Assistant — Home")
    st.markdown("""
    Welcome! This app has three separate pages:
    - **Drug Comparison** — compare a drug against alternatives and suggest options.
    - **Prescription Analyzer** — analyze a prescription text for issues, allergies, dosing.
    - **Precautionary** — gives tailored precaution advice by age and comorbidities.
    
    **Important:** This tool is for research/demonstration only — not a substitute for clinical judgment.
    """)
    st.markdown("### Quick demo dataset preview")
    st.dataframe(dosages_df.head())

# Drug Comparison page
elif page == "Drug Comparison":
    st.title("Drug Comparison")
    st.write("Compare a drug to alternatives and get suggestions.")
    col1, col2 = st.columns([2,1])
    with col1:
        drug = st.text_input("Enter drug name (brand or generic)", "")
        alt_input = st.text_area("List candidate alternatives (one per line)", "")
        clinical_context = st.text_area("Clinical context (indication, age, allergies, comorbidities)", "")
    with col2:
        max_tokens = st.slider("Max tokens for model output", 64, 1024, 256)
        run = st.button("Compare")

    if run:
        # gather alternatives from CSV if user left blank
        alternatives = [a.strip() for a in alt_input.splitlines() if a.strip()]
        if not alternatives:
            # simple fallback: check alternatives_df
            row = alternatives_df[alternatives_df['drug'].str.lower() == drug.lower()]
            if not row.empty:
                alternatives = row['alternative'].dropna().tolist()
        prompt = f"""Compare the drug '{drug}' with alternatives: {', '.join(alternatives)}.
Clinical context: {clinical_context}
Give:
1) best alternative(s) with brief reasoning,
2) known interaction or important contraindications,
3) recommended monitoring or safety concerns.
Answer succinctly and list any assumptions.""" 
        messages = [{"role":"user","content":prompt}]
        with st.spinner("Generating comparison..."):
            out = generate_with_model(tokenizer, model, device, messages, max_new_tokens=max_tokens)
        st.subheader("Model output")
        st.write(out)

# Prescription Analyzer page
elif page == "Prescription Analyzer":
    st.title("Prescription Analyzer")
    st.write("Paste a prescription or medication list to analyze for dose issues, interactions, and red flags.")
    prescription_text = st.text_area("Prescription / Medication list", height=250)
    patient_age = st.number_input("Patient age (years)", min_value=0, max_value=130, value=45)
    allergies = st.text_input("Known allergies (comma separated)", "")
    run_analyze = st.button("Analyze Prescription")

    if run_analyze and prescription_text.strip():
        prompt = f"""You are a medication safety assistant. Patient age: {patient_age}. Allergies: {allergies}.
Analyze the following prescription text for:
- possible drug-drug interactions,
- dose issues (overdose/underdose) relative to age,
- allergy conflicts,
- suggestions for safer alternatives or monitoring.
Prescription:
{prescription_text}
List findings as numbered items and mark items requiring urgent clinician review."""
        messages = [{"role":"user","content":prompt}]
        with st.spinner("Analyzing..."):
            out = generate_with_model(tokenizer, model, device, messages, max_new_tokens=400)
        st.subheader("Analysis")
        st.write(out)

# Precautionary page
elif page == "Precautionary":
    st.title("Precautionary Advice")
    st.write("Tailored precautionary instructions by user type and age.")
    drug = st.text_input("Drug name", "")
    age = st.number_input("Age (years)", min_value=0, max_value=130, value=30)
    comorbidities = st.text_area("Comorbidities (one per line)", "")
    run_prec = st.button("Get Precautions")
    if run_prec and drug.strip():
        prompt = f"""Provide user-friendly precaution instructions for a patient of age {age} with comorbidities: {comorbidities}.
Drug: {drug}
Include: dose reminders, monitoring signs that require medical attention, interactions to watch for, and special instructions for elderly or pediatric patients. Keep it concise and clear."""
        messages = [{"role":"user","content":prompt}]
        with st.spinner("Generating precautions..."):
            out = generate_with_model(tokenizer, model, device, messages, max_new_tokens=300)
        st.subheader("Precautions")
        st.write(out)

# Footer / disclaimer
st.markdown("---")
st.markdown("""
**Disclaimer:** This app is a demonstration. Drug dosing and interaction checks must be verified against authoritative clinical sources and a qualified healthcare professional. Do not rely on model outputs for clinical decisions.
""")
