# abm-exogenous-inputs
Builds exogenous and special-market inputs (border, airport, IE/EI) for SANDAG ABM.

## Site

https://sandag.github.io/abm-exogenous-inputs/

Building the site requires [uv](https://docs.astral.sh/uv/) and
[Quarto](https://quarto.org) 1.10 or later, installed separately.

```powershell
uv sync
$env:QUARTO_PYTHON = "$PWD\.venv\Scripts\python.exe"
$env:ABM_DIR = "C:\code\ABM"    # only if your ABM clone is elsewhere
quarto preview
```

To update the published site:

```powershell
quarto render xborder/tour-scheduling.qmd   # re-run a page after its inputs or code change
quarto render
git add _freeze
git commit -m "Update rendered results"
git push
quarto publish gh-pages --no-render
```
