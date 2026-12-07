#!/bin/zsh
# Reviewer, round 2: rerun the committed check (a4a0109) as it stands; the outputs/ files predate its last edit.
set -u
WT=/var/folders/xv/zygc0k2d0ld7547qvntds4gm0000gn/T/tmp.qFXacOczU4/krmhd-v092
NEW=/private/tmp/claude-501/s/921319572661/scratchpad/venv092/bin/python
SNAP=/Users/anjor/repos/anjor/krmhd-research/paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656/snap_003.npz
OUT=/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-code-reviewer-gandalf-v092-r2
S=paper/phase-velocity-slices/scripts/test_gandalf_cross_version.py
cd $WT
case $1 in
  version) uv run python $S --new-python $NEW --cases bound --new-version 0.9.1 > $OUT/rev_version.txt 2>&1; echo "exit $?" >> $OUT/rev_version.txt;;
  m64) uv run python $S --new-python $NEW --cases bound --m64-state $SNAP > $OUT/rev_m64.txt 2>&1; echo "exit $?" >> $OUT/rev_m64.txt;;
esac
