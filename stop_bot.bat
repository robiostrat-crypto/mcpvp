@echo off
rem Paneb sparringuboti kinni (valvur, mudel ja boti Minecrafti aken).
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'keep_bot|play.py|mod_link|botclient' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
echo Bot on kinni.
