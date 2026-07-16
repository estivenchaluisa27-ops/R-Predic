@echo off
title Detector de Fraude - Lead.AI v2
echo ============================================
echo   Detector de Fraude - Lead.AI v2
echo   Iniciando aplicacion web...
echo ============================================
echo.

cd /d "C:\Users\HP VICTUS\Documents\R-Predic"

"C:\Program Files\R\R-4.5.3\bin\Rscript.exe" -e "shiny::runApp('03_app.R', launch.browser=TRUE, port=3838)"

echo.
echo ============================================
echo   Presione una tecla para cerrar
echo ============================================
pause >nul
