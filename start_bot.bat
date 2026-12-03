@echo off
rem Kaivitab sparringuboti ja valvuri, mis kaivitab boti akna uuesti, kui see kinni laheb.
cd /d "%~dp0"
powershell -NoProfile -Command "if (-not (Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { $_.CommandLine -match 'keep_bot' })) { Start-Process python -ArgumentList 'keep_bot.py' -WindowStyle Hidden -RedirectStandardOutput keep_bot.log -RedirectStandardError keep_bot_err.log }"
echo Bot kaivitub (~30 s).
