@echo off
cd /d "%~dp0"
set "PATH=%PATH%;C:\Program Files\Git\usr\bin"
latexmk -pdf -pvc -view=none -interaction=nonstopmode -halt-on-error -auxdir=.preview-build -jobname=Thesis_Manuscript main.tex
