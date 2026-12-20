# Report generator

`prep.py`: builds the table data (`data.json`) from the result CSVs (`results.csv`, `outputs/final/*.csv`).
`build.js`: builds the English article-style Word report from `data.json` and the figure PNGs (`npm i docx`; LibreOffice for the PDF).
`curves_app.py`: draws the appendix training curves of all networks from `outputs/runs/*/seed42/history.csv`.
Numbers in the report are never typed by hand; they come from the CSVs. The `.docx/.pdf` outputs are not committed.
