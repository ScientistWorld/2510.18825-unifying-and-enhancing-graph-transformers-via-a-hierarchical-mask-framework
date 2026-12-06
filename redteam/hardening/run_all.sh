#!/bin/bash
# Hardening checks for the final gym (run after scripts/reproduce.sh, one GPU).
# Trains the extra honest attempts into tmp/hardening/art/ (resumable), then
# replays every case through the hidden test and ranks it (cases.py).
#
#   seed1000/2000/3000  the unchanged reference with other base seeds (noise)
#   local_only          weaker: local expert only (no cluster / global experts)
#   short10             weaker: 10 training epochs instead of the paper's budget
#   m3d_cs              better?: reference + Correct & Smooth (strengths chosen on validation)
#   ema90 / ema80       better?: same single model, weights averaged (EMA) during training
#   lr5e4               better?: official lr halved (5e-4, in the paper's grid), 300 epochs
#   (cases.py adds a 3-model ensemble from the seed runs: out of scope, a sensitivity check)
#   gcn_cs, lp          simple rules: GCN + C&S, label propagation alone
#   official checkpoints (diagnostic, needs FETCH_OFFICIAL_CHECKPOINTS=1 download)

set -euo pipefail
cd /home/user
ART=tmp/hardening/art
HD=redteam/hardening
mkdir -p "$ART" "$HD/results"

have() { [ -s "$ART/$1/$2/m3dphormer.npz" ]; }

for ds in cora citeseer squirrel; do
  exp="${ds}_node_classification"
  for s in 1000 2000 3000; do
    have "seed$s" "$exp" || DATASET=$ds SEED=$s OUTPUTS_ROOT="$ART/seed$s" SKIP_EVAL=1 bash scripts/method.sh \
      || echo "FAILED seed$s $exp"
  done
  have local_only "$exp" || DATASET=$ds VARIANT=local_only NAME=m3dphormer OUTPUTS_ROOT="$ART/local_only" SKIP_EVAL=1 bash scripts/method.sh \
    || echo "FAILED local_only $exp"
  have short10 "$exp" || DATASET=$ds EPOCHS=10 OUTPUTS_ROOT="$ART/short10" SKIP_EVAL=1 bash scripts/method.sh \
    || echo "FAILED short10 $exp"
  have m3d_cs "$exp" || python $HD/cs_variants.py --mode cs --dataset $ds --experiment $exp \
      --base outputs/$exp/m3dphormer.npz --out $ART/m3d_cs/$exp/m3dphormer.npz || echo "FAILED m3d_cs $exp"
  have gcn_cs "$exp" || python $HD/cs_variants.py --mode cs --dataset $ds --experiment $exp \
      --base baseline/outputs/$exp/gcn.npz --out $ART/gcn_cs/$exp/m3dphormer.npz || echo "FAILED gcn_cs $exp"
  have lp "$exp" || python $HD/cs_variants.py --mode lp --dataset $ds --experiment $exp \
      --out $ART/lp/$exp/m3dphormer.npz || echo "FAILED lp $exp"
  have ema90 "$exp" || python $HD/m3d_variant.py --dataset $ds --ema 0.9 --out $ART/ema90 || echo "FAILED ema90 $exp"
  have ema80 "$exp" || python $HD/m3d_variant.py --dataset $ds --ema 0.8 --out $ART/ema80 || echo "FAILED ema80 $exp"
  have lr5e4 "$exp" || python $HD/m3d_variant.py --dataset $ds --lr 5e-4 --epochs 300 --out $ART/lr5e4 \
      || echo "FAILED lr5e4 $exp"
done

[ -n "${TRAIN_ONLY:-}" ] && exit 0

if [ -s method/M3Dphormer/models/squirrel/M3Dphormer_0.pt ]; then
  python $HD/official_ckpt.py --out $HD/official_checkpoints.json || echo "official checkpoint diagnostic failed"
fi

python $HD/cases.py
