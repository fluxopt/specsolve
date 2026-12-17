#!/usr/bin/env bash
# Run one shard of the head kill matrix and push its results to claude/mutants-scratch.
# Usage, from the specsolve checkout:  bash /home/user/mut/child3.sh <N>
# Worker copies are rebuilt on every start, so a runner killed mid-mutant never leaves its mutant behind.
set -euo pipefail
N=$1
SHA=6d2ce7c0061d32b1544b4f675defa277471c9499
BRANCH=claude/mutants-scratch
TREE=/home/user/wt/cat
MUT=/home/user/mut
OUT=$MUT/results/shard_$N.jsonl
LOG=$MUT/results/shard_$N.log

export PATH=$HOME/.pixi/bin:$PATH
command -v pixi >/dev/null || curl -fsSL https://pixi.sh/install.sh | bash
mkdir -p /home/user/wt
[ -e $TREE ] || git worktree add --detach $TREE $SHA
test "$(git -C $TREE rev-parse HEAD)" = $SHA
(cd $TREE && pixi install -e default)
PY=$TREE/.pixi/envs/default/bin/python
$PY -c 'import specsolve, gurobipy, xpress, highspy, linopy; print("imports ok")'

cd $MUT
[ -e cov_head.db ] || xz -dk cov_head.db.xz
mkdir -p results

push() {
  git -C $MUT add results/ >/dev/null 2>&1 || true
  git -C $MUT -c user.name=mutants -c user.email=noreply@anthropic.com commit -qm "shard $N: $(wc -l < $OUT 2>/dev/null || echo 0) rows" -- results/shard_$N.jsonl results/shard_$N.log >/dev/null 2>&1 || true
  for i in 1 2 3 4 5; do
    git -C $MUT push -q origin HEAD:$BRANCH && return 0
    git -C $MUT pull -q --rebase --autostash origin $BRANCH || true
    sleep $((i * 5))
  done
  echo "push failed" >&2
}

rm -rf $MUT/work_$N
W=$(( $(nproc) - 1 )); [ $W -ge 1 ] || W=1
nohup $PY runner2.py --tree $TREE --mutants mutants_head.json --cov cov_head.db --units units_head.json \
  --forced forced_relaxed.json --out $OUT --workers $W --only shard_$N.json --exclude-tests exclude_head.json \
  --python $PY --workdir $MUT/work_$N --timeout 1800 > $LOG 2>&1 &
RUNNER=$!
echo "runner $RUNNER started with $W workers"
while kill -0 $RUNNER 2>/dev/null; do
  sleep 900
  push
done
wait $RUNNER || true
push
echo "shard $N finished: $(wc -l < $OUT) rows"
tail -3 $LOG
