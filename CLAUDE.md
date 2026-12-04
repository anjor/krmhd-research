# CLAUDE.md — Instructions for AI-Assisted Research

## Project Context

This repo orchestrates numerical experiments using the GANDALF KRMHD spectral solver. You are helping a plasma physicist run simulations, analyze data, and write papers. The physicist provides physics judgment; you handle implementation.

## Research context

### GANDALF facts
- GANDALF can be changed, through issues or PRs on https://github.com/anjor/gandalf (Critical Rule 1). "Read-only" means never edit the installed package from this repo. It does not mean GANDALF is frozen.
- The physics the group relies on, such as what the G± hierarchies are, is in `lab/known-results.md`.

## Critical Rules

### 1. GANDALF is read-only
GANDALF is installed as a Python package (`import krmhd` or `from krmhd import ...`). **Never modify GANDALF source code from this repo.** If GANDALF needs changes, file an issue or open a PR on https://github.com/anjor/gandalf.

### 2. Physics validation before science
Every simulation must pass the gates in `lab/checks/gates.py`, whose header gives the limits in use, before extracting any scientific result.

If a gate fails, **stop and report**. Do not proceed to analysis.

### 3. Config-driven runs
All simulation parameters live in YAML config files under `studies/XX/configs/`. No hardcoded physics values in Python scripts. Scripts read configs and produce outputs deterministically.

### 4. Run identification
Every run gets a unique ID: `{study_number}_{parameter_label}_{YYYYMMDD_HHMMSS}`
Example: `01_M032_20260301_143022`

Log every run to `docs/run_log.md` with: ID, config path, hardware, wall time, outcome (pass/fail), notes.

### 5. Idempotent analysis
Analysis scripts read saved diagnostic data and produce figures. They must be re-runnable without re-running simulations. Save diagnostic data in standard formats (HDF5 or NumPy .npz).

## Environment

### Environment & permissions
- The shell is zsh. Unquoted variables do NOT word-split, so use arrays or `${=var}` explicitly.
- These actions are blocked by the permission classifier:
  - deleting branches or secrets
  - merging PRs without review
  - changing branch protection/repo settings
  - bulk issue triage
- Don't attempt them. Collect them into a "Needs your action" checklist with exact commands or URLs at the end of the task.
- For stuck git operations, prefer `git am --abort` / `git rebase --abort` over deleting `.git` internals.

## Code Style

- Type hints on all functions
- Docstrings with physics context (what quantity, what units, what equation)
- JAX idioms: prefer `jax.vmap`, `jax.lax.scan` over Python loops
- NumPy for post-processing, JAX for anything touching GANDALF

## Figure Standards

The figure standards are in `lab/house-style.md`.

## Writing papers

Papers go out under Anjor's name, so he has to be able to follow and defend every line. These rules apply to every paper in `paper/`.

### Argument first
- Before drafting or redrafting a paper or a major section, write `paper/<name>/ARGUMENT.md`. Keep it to one page: the claim in two sentences, the heuristic ("twiddle-algebra") argument for it, the key figure, and what is new against Chandran, Mallet & Meyrand (2026) and Schekochihin et al.
- Anjor signs off `ARGUMENT.md` before any prose. Every section must serve that claim. Move anything that doesn't to a companion paper or to `sections/parked/`.

### Review rounds
- Record each of Anjor's review comments in `paper/<name>/REVIEW.md` as a numbered rule for the whole paper, with the date and his words.
- Before handing a draft back, check every open rule across the whole paper, not only where he pointed. Close a rule only when no instance is left.
- Run each review round in a fresh session that starts from `REVIEW.md`, `ARGUMENT.md` and the paper's checkpoint file. Long sessions compact, and comments can get lost in the summary.
- The paper's checkpoint file is `paper/<name>/.loop/STATE.md`. Update it after each step: the step done, the next step, and open questions with Anjor's answers.
- Before Anjor reads a draft, run the `paper-referee` agent on the paper folder. Fix what it finds, or list what you left and why.

### Style
- The writing rules and the style checker are in `lab/house-style.md`.

## Directory Conventions

- `data/` — Simulation outputs (**.gitignored**, stored on Modal volumes or S3)

## What NOT to do

- Don't modify GANDALF
- Don't hardcode parameters in scripts
- Don't skip validation gates
- Don't start Study N+1 before Study N validation is complete
- Don't chase the helicity barrier — it's out of scope
- Don't over-engineer infrastructure — simple scripts that work > elegant frameworks that don't
- Don't generate synthetic data. Always run simulations.

## Agent skills

### Issue tracker

GitHub Issues on `anjor/krmhd-research`, via `gh`. GANDALF changes go to `anjor/gandalf`. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: root `GLOSSARY.md` and `docs/adr/`, plus each study's `decisions.md`. See `docs/agents/domain.md`.

## labstack

This repo is a labstack lab. Before your first reply in every session, load the `labstack:student` skill with the Skill tool, then work as the student it describes.

- `lab/` holds what the group knows. `lab/handbook.md` says how the PI runs the lab.
- `studies/` holds one folder per study. Each study's `STATE.md` is its front page.
