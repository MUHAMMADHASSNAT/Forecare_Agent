@echo off
rem Builds and opens the ForeCare-Agents website at http://localhost:4173
cd /d "%~dp0dashboard"
if not exist node_modules call npm install
call npm run build
start "" http://localhost:4173
call npx vite preview --port 4173
