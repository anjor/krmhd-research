# House style

Papers go to the Journal of Plasma Physics, under Anjor's name, so he has to be able to follow and defend every line.

## Papers that set the style

- Kanekar, Schekochihin, Dorland & Loureiro (2015, JPP 81, 305810104): results derived in running prose, and Hermite hierarchies written out moment by moment (eqs 4.3 to 4.5).
- Schekochihin et al. (2016, JPP 82, 905820212): each result followed by what it means physically. Don't copy the jokes.
- Schekochihin et al. (2009, ApJS 182, 310): §6.3 states the whole frozen-line (Lagrangian-linearity) result in about 15 lines.
- Adkins & Schekochihin (2018, JPP 84, 905840107), Plunk et al. (2010, JFM 664, 407) and Meyrand et al. (2019, PNAS 116, 1185): no theorem, corollary or proof environment between them.
- In this repo, P1's section 3 at commit 5eb738b is the worked example.

## Rules

- Write the maths the way Kanekar, Schekochihin and Dorland write in JPP. Derive results in running prose ("We multiply ... by ... and integrate; we get ..."), then say what the result means physically.
- State conditions in words where they are used. Put technical caveats in footnotes.
- Use no theorem, proposition, corollary, lemma or proof environments.
- Keep these terms out of the main text: Borel, diffeomorphism, self-adjoint, L², spectral projection, Itô, classical solution.
- Write Hermite hierarchies out moment by moment, as in Kanekar et al. (2015, eqs 4.3 to 4.5), not in matrix language.
- State resolution checks once, plainly. Don't show the work of trying to resolve. A statement about resolution is not a physics result.
- Write plain, flat prose in complete sentences. No stacked fragments and no crafted closing lines.
- Papers say nothing about GANDALF's issue tracker, bugs, version defects, docstring errors or what a diagnostic omits. Describe GANDALF neutrally, as the code that integrates the equations. Fix a defect in GANDALF instead (`lab/handbook.md`, Git). Anjor fills in the GANDALF version after his release.
- Anjor decides who the acknowledgements thank.
- Run `uv run python paper/check_style.py paper/<name>` before handing back a draft, and fix what it flags. It flags theorem-style environments and the terms above, and exits 1 when it finds any.

## Figures

- Single column 3.4 inches wide; double column 7.0 inches wide.
- Font 10 pt, matching the LaTeX document; `matplotlib.pyplot` with `text.usetex = True`.
- Colormap viridis for 2D data, a qualitative palette for line plots.
- Label axes with physics notation, such as $k_\perp \rho_i$ and $W(m)$.
- Save as both PDF, for the paper, and PNG, for quick inspection.
