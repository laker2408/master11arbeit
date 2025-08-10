#!/bin/bash
ROOT="/home/chen/projects/master/evl/middlebury/MiddEval3inputdata"

for SET in trainingF testF; do
  for SCENE in "$ROOT/$SET"/*; do
    if [[ -d "$SCENE" ]]; then
      ln -sf disp0_standard.pfm "$SCENE/disp0.pfm"
      echo "✅ Linked $SCENE/disp0.pfm"
    fi
  done
done
