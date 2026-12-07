#!/bin/zsh
# Run the changed driver on the test's bound config, pausing after every step (--max-wall-hours 1e-7) and continuing
# with --resume until it finishes; then compare with the reference driver's uninterrupted run from the test's scratch.
mkdir -p /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-code-reviewer-driver-overhead-r1/resume_run
/Users/anjor/repos/anjor/krmhd-research/.venv/bin/python /var/folders/xv/zygc0k2d0ld7547qvntds4gm0000gn/T/tmp.92xdO0ESQL/krmhd-research/paper/phase-velocity-slices/scripts/run_forced_turbulence.py /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-code-reviewer-driver-overhead-r1/tmp/driver_equiv_3_7680lf/equiv_bound.yaml --base /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-code-reviewer-driver-overhead-r1/resume_run --max-wall-hours 1e-7 > /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-code-reviewer-driver-overhead-r1/resume_chain.log 2>&1
for i in {1..40}; do
  st=0; /Users/anjor/repos/anjor/krmhd-research/.venv/bin/python /var/folders/xv/zygc0k2d0ld7547qvntds4gm0000gn/T/tmp.92xdO0ESQL/krmhd-research/paper/phase-velocity-slices/scripts/run_forced_turbulence.py /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-code-reviewer-driver-overhead-r1/tmp/driver_equiv_3_7680lf/equiv_bound.yaml --base /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-code-reviewer-driver-overhead-r1/resume_run --resume --max-wall-hours 1e-7 >> /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-code-reviewer-driver-overhead-r1/resume_chain.log 2>&1 || st=$?
  [ $st -eq 3 ] || break
done
echo "chain done after $i resumes, last status $st" >> /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-code-reviewer-driver-overhead-r1/resume_chain.log
