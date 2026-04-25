@echo off
echo Starting Streamlit using the virtual environment...
call .\.venv\Scripts\activate.bat
streamlit run app/main.py
