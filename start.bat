@echo off
echo Starting IRIS...
if not exist .env copy .env.example .env
if not exist data\experience_store mkdir data\experience_store
if not exist results mkdir results

echo Freeing port 8000 if already in use...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr LISTENING ^| findstr :8000 2^>nul') do (
    taskkill /F /PID %%a >nul 2>&1
)

echo Starting IRIS API Server...
start "IRIS API Server" cmd /k "python -m iris.cli serve"

echo Starting Dashboard...
start "IRIS Dashboard" cmd /k "cd dashboard && npm run dev"

echo IRIS started!
echo API: http://localhost:8000
echo Dashboard: http://localhost:3000

