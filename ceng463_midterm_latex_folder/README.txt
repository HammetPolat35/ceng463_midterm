CENG 463 — Machine Learning Takehome Midterm Report

Compile main.tex with XeLaTeX (run twice).
For Overleaf, upload this ZIP as a new project, select main.tex as the main document and choose XeLaTeX as the compiler.
Local build: xelatex main.tex && xelatex main.tex

main.tex contains the complete report and editable LaTeX tables.
figures/ contains the 11 original embedded PNG graphics, renamed to the original captions.
tables/ contains 26 source tables plus the new Section 5 summary table in CSV form, including their original numerical precision. The displayed LaTeX tables round some long decimals for readability and present wide tables as complete tables on landscape pages; all data columns are retained.

Conversion notes:
- The Q3e regression performance table was recovered from the source document's embedded table text.
- The Q5a screenshot was reconstructed using the previously supplied Q5a CSV, retaining the columns visible in the ODT.
- The Q5d weight-sensitivity table had a missing header in its embedded spreadsheet; the header was restored from the previously supplied Q5d CSV.
- Captions, labels, and layout were added; original report prose and scientific claims were retained except for the requested Section 5 expansion.
- Table CSVs retain source values (except for joined audit-note text columns and the recovered screenshot/header noted above).

Revision: all 12 previously split tables are now single landscape tables. Section 5 includes a short interpretation and a representative validation-results table. All source CSVs and figures are retained.

In the widest error tables, some column headings and error labels are abbreviated with explanatory notes. Original full values remain in the source CSVs.
