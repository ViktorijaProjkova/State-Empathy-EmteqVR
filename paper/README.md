# ICAIIT 2027 manuscript

This is the revised named seven-page draft for co-author review of *A Three-Stage Multimodal Architecture Integrating Valence Prediction for State Empathy Recognition in Virtual Reality*.

## Build and review

- Open [manuscript.pdf](manuscript.pdf) for the compiled draft.
- Upload `icaiit_overleaf.zip` as a new Overleaf project. The root document is `main.tex`. Select pdfLaTeX. Overleaf runs BibTeX as needed.
- In this directory, run `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` locally. The source uses PGF/TikZ, the standard LaTeX `multicol` package for final-page balancing, and the supplied statistical figure PDFs. No shell escape is required.
- See [revision_summary.md](revision_summary.md) for the author-feedback changes by section.
- See [manuscript_evidence.md](manuscript_evidence.md) for the claim-to-source mapping and author checks. The supplementary computation is in [the paired comparison notebook](../notebooks/experiments/11_paired_valence_comparison.ipynb). Its aggregate tables and figure are in `outputs/experiments/11_paired_valence_comparison/`.

## Reproduce the figures

- Run `python3 paper/figures/generate.py` from the repository root with NumPy, pandas and Matplotlib to regenerate the seven statistical and ML figures as vector PDFs and 600 dpi PNGs. This reads the local cohort, archived result tables and saved predictions.
- Figure 4 is typeset in the manuscript by `figures/three_stage_architecture.tex`. To reproduce its independent PDF and PNG exports, run the following from `paper/figures/` with pdfLaTeX and Poppler installed.

  ```sh
  pdflatex -halt-on-error -jobname=figure_04_three_stage_architecture render_architecture.tex
  pdftoppm -r 600 -png -singlefile figure_04_three_stage_architecture.pdf figure_04_three_stage_architecture
  ```

## ICAIIT template and submission differences

The public [ICAIIT Overleaf example](https://www.overleaf.com/latex/templates/icaiit-template/vqjdfmwwkyqq) credits Kirill Karpov and uses [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The example exposes its main source and rendered PDF. The standalone stylesheet source was not retrievable through the public download. The included `template/icaiit-layout.sty` implements the documented layout using standard packages. It uses A4, 33 mm top and 42 mm bottom margins, 26 mm side margins, 75 mm columns with an 8 mm gutter, a Times-family text face, continuous two-column body text, numbered references in citation order and empty headers and footers. The public LaTeX example uses a camera-ready author block and calls for at least one keyword. The current Word template asks for four or more, and the draft uses six.

The current conference instructions require one Word `.docx` file using the official template and anonymisation for double-blind review, including removal of names, affiliations and identifying document metadata. Seven single-spaced pages is the standard allowance including references and figures. The guidelines also specify a five-page minimum. The 2027 conference page gives a per-page surcharge for longer accepted papers. The supplied LaTeX project uses the requested named internal-review format. [ICAIIT submission guidelines](https://www.icaiit.org/submission.shtml) · [ICAIIT 2027 conference instructions](https://icaiit.org/Easychair-Conf.shtml) · [Official Word template](https://icaiit.org/download/Template2026_Word.docx)

The layout uses an 11-point author line with 13-point leading, 9-point affiliations and emails, 10-point justified body text, and 9-point captions. Affiliations use numbered superscripts and the six comma-separated addresses wrap across two printable lines at 9 points. Figure captions sit below the figures and table captions above their tables. Result table entries use regular weight. Figures and equations are numbered in order. The final page has balanced columns. The abstract is accompanied by six keywords. [Author formatting guide](https://www.icaiit.org/download/ICAIIT_Mandatory%20corrections_for%20authors.pdf)

The [author-review notes](manuscript_evidence.md#items-for-author-review) document the corresponding-author designation, the organisation limit and the self-citation cap. The named affiliations, author order and source citations follow the revision brief. The main author guidelines also request double-blind handling of identifying references and manuscript metadata in the submission version. [Current call for papers](https://www.icaiit.org/download/Call_for_Papers_ICAIIT_2027_v3.pdf)
