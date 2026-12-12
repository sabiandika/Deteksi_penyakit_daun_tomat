@echo off
cd /d "%~dp0"

if exist ".venv\Scripts\streamlit.exe" (
    echo Menggunakan environment lokal .venv...
    ".venv\Scripts\python.exe" -m streamlit run streamlit_app/app.py
) else if exist "%~dp0..\..\citra_digital\.venv\Scripts\streamlit.exe" (
    echo Menggunakan environment CUDA citra_digital\.venv...
    "%~dp0..\..\citra_digital\.venv\Scripts\python.exe" -m streamlit run streamlit_app/app.py
) else (
    echo Menggunakan Python/Streamlit global...
    python -m streamlit run streamlit_app/app.py
)
pause
