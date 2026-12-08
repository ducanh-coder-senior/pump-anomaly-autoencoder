@echo off
rem Bam dup file nay de chay ung dung va tu dong mo trinh duyet.
rem Dong cua so den nay de tat ung dung.
cd /d "%~dp0"
start "" cmd /c "timeout /t 6 /nobreak >nul & start http://localhost:8501"
python -m streamlit run app.py --server.port 8501
pause
