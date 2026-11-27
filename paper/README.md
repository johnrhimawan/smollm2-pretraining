# Technical report

Build with `latexmk main.tex` from this directory; the PDF is written to
`build/main.pdf` and copied to `main.pdf`, which is committed. `latexmk -c` removes intermediate files.

Each file in `sections/` corresponds to a project phase and is written when
that phase finishes, from measured results. Figures go in `figures/` and
generated tables in `tables/`.
