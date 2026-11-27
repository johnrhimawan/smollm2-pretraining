$pdf_mode = 1;
$out_dir = 'build';
$pdflatex = 'pdflatex -interaction=nonstopmode -halt-on-error %O %S';
# Keep a compiled copy next to the sources; it is committed to the repository.
$success_cmd = 'cp build/main.pdf main.pdf';
