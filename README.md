# Understanding World Models: Spectral Forensics of World-Model Rollouts

EE 102A final project. Learned world models (here [DIAMOND](https://github.com/eloialonso/diamond)) degrade over
long open-loop rollouts. We treat the rollouts as sampled 2D signals and ask:

1. **RQ1:** where do rollouts fail spectrally, and which radial frequency bands drift from ground truth first?
2. **RQ2:** is spectral drift an early warning that fires before pixel MSE does?
3. **RQ3 (stretch):** does a zero-phase spectral correction filter extend the stable horizon?
4. **Extension:** temporal aliasing (the wagon-wheel effect) learned by a small next-frame CNN.

## Layout
```
spectral_forensics/   python package (spectra, metrics, early warning, correction, DIAMOND I/O, aliasing)
scripts/              00_validate … 06_spectral_correction (run in order)
tests/                pytest
results/              small committed outputs (CSV / npz / json)
figures/              figures used in the report
report/               LaTeX report (report.tex → report.pdf)
docs/CONTRACT.md      interface contract between modules
docs/sessions/        work-package instructions for the parallel implementation sessions
```

## Reproduce
```bash
bash setup_env.sh            # uv venv (py3.11), CPU torch, DIAMOND clone, pip install -e .
source .venv/bin/activate
pytest
python scripts/00_validate_toolkit.py
python scripts/01_generate_rollouts.py      # DIAMOND + ALE paired rollouts → data/ (gitignored)
python scripts/02_compute_metrics.py
python scripts/03_label_breaks.py
python scripts/04_figures_core.py
python scripts/05_aliasing_extension.py
python scripts/06_spectral_correction.py
cd report && latexmk -pdf report.tex
```
