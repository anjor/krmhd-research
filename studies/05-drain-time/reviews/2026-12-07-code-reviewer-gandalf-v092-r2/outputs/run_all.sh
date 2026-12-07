#!/bin/zsh
set -u
WT=/var/folders/xv/zygc0k2d0ld7547qvntds4gm0000gn/T/tmp.qFXacOczU4/krmhd-v092
NEW=/private/tmp/claude-501/s/921319572661/scratchpad/venv092/bin/python
SNAP=/Users/anjor/repos/anjor/krmhd-research/paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656/snap_003.npz
cd $WT
S=paper/phase-velocity-slices/scripts/test_gandalf_cross_version.py
uv run python $S --new-python $NEW --m64-state $SNAP > /private/tmp/claude-501/s/921319572661/scratchpad/xver/full.txt 2>&1; echo "exit $?" >> /private/tmp/claude-501/s/921319572661/scratchpad/xver/full.txt
# planted bugs, each in a scratch copy of the check (scripts and configs copied; the branch untouched)
plant() {  # name, python edit applied to the copy, extra args
  local d=$(mktemp -d)/p; mkdir -p $d; cp -R paper/phase-velocity-slices/scripts paper/phase-velocity-slices/configs $d/
  uv run python -c "$2" $d/scripts/test_gandalf_cross_version.py
  (cd $WT && uv run python $d/scripts/test_gandalf_cross_version.py --new-python $NEW ${=3} > /private/tmp/claude-501/s/921319572661/scratchpad/xver/plant_$1.txt 2>&1; echo "exit $?" >> /private/tmp/claude-501/s/921319572661/scratchpad/xver/plant_$1.txt)
}
plant eta 'import sys,re; p=sys.argv[1]; s=open(p).read(); old="    base.mkdir(parents=True)\n    cmd = [python, str(DRIVER), str(cfg)"; assert s.count(old)==1
new="    base.mkdir(parents=True)\n    if base.name.startswith(\"new_\"):\n        t = re.sub(r\"\\n  eta: ([0-9.e+-]+)\", lambda m: \"\\n  eta: \" + repr(float(m.group(1)) * 1.01), cfg.read_text(), count=1)\n        cfg = base / cfg.name; cfg.write_text(t)\n    cmd = [python, str(DRIVER), str(cfg)"
open(p,"w").write(s.replace(old,new))' "--cases bound streaming --m64-state $SNAP"
plant version 'import sys; p=sys.argv[1]' "--cases bound --new-version 0.9.1"
plant paths 'import sys; p=sys.argv[1]; s=open(p).read(); a="KH.HERMITE_IN_PLACE_ENTRIES = 0\""; b="KS.IRFFTN_MAX_ENTRIES = 2 * 64**3\""; assert s.count(a)==1 and s.count(b)==1
open(p,"w").write(s.replace(a,"KH.HERMITE_IN_PLACE_ENTRIES = 2**62\"").replace(b,"KS.IRFFTN_MAX_ENTRIES = 2**31 - 1\""))' "--cases bound --m64-state $SNAP"
echo done > /private/tmp/claude-501/s/921319572661/scratchpad/xver/done
