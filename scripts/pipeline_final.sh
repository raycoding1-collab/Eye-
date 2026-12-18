#!/usr/bin/env bash
# Watchdog + finishing pipeline for the final frame. Safe to re-run: every step skips work already done.
#  1. keep the resumable strip render alive until all 8 strips exist
#  2. stitch beauty / key / fill   3. finish the 4K still   4. cut the video   5. commit + push each result
set -u
cd "$(dirname "$0")/.."
PY=/home/user/bvenv/bin/python
D=renders/final_4k
LOG=/tmp/claude-0/s/223755349560/log_final.txt
ARGS="--res 3840 --strips 8 --overlap 48 --samples 256 --rig ajar --quality final --threshold 0.01 --lightgroups"
commit() { local msg="$1"; shift; [ $# -gt 0 ] && git add -A "$@" >/dev/null 2>&1; git commit -q -m "$msg

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01TN6JeCY5EjruoZFnjfCQnz" >/dev/null 2>&1; for i in 1 2 3 4; do git push -q origin claude/determined-franklin-7mn3z1 && break; sleep $((i*5)); done; }
while true; do
  n=$(ls $D/strip_0?.exr.json 2>/dev/null | wc -l)
  for f in $D/strip_0?.exr.json; do
    [ -e "$f" ] || continue
    if ! git ls-files --error-unmatch "$f" >/dev/null 2>&1 || ! git diff --quiet -- "$f" 2>/dev/null; then
      git add $D/$(basename "$f" .exr.json)* ; commit "Final 4K: $(basename "$f" .exr.json)"
    fi
  done
  [ "$n" -ge 8 ] && break
  if ! pgrep -f "scripts.render_final" >/dev/null; then
    echo "$(date -u) watchdog: (re)starting render_final with $n strips done" >> $LOG
    nohup $PY -m scripts.render_final $D $ARGS >> $LOG 2>&1 &
  fi
  sleep 120
done
S=$(ls $D/strip_0?.exr | sort)
[ -e $D/full.exr ] || $PY -m scripts.post stitch $D/full.exr $S
[ -e $D/full_key.exr ] || $PY -m scripts.post stitch $D/full_key.exr $(for s in $S; do echo ${s%.exr}_key.exr; done)
[ -e $D/full_fill.exr ] || $PY -m scripts.post stitch $D/full_fill.exr $(for s in $S; do echo ${s%.exr}_fill.exr; done)
mkdir -p renders/final
[ -e renders/final/eye_4k.png ] || $PY -m scripts.post finish $D/full.exr renders/final/eye_4k --exposure -1.15 --look "AgX - Medium High Contrast"
commit "Final 4K still (stitched, finished)" renders/final   # full-frame EXRs stay local (>100 MB); strips are in git
[ -e renders/final/eye_film.mp4 ] || $PY -m scripts.video $D/full.exr $D/full_key.exr $D/full_fill.exr renders/final/eye_film.mp4 --seconds 7 --fps 24 --size 1920 --exposure -1.15 --look "AgX - Medium High Contrast"
commit "Short film from the final render" renders/final/eye_film.mp4
echo "$(date -u) pipeline complete" >> $LOG
