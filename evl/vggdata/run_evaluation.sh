#!/bin/bash
# VGG Descriptor Evaluation Script

# Dataset path
DATASET_PATH="/home/chen/projects/master/evl/vggdata"

# Models path
MODELS_PATH="/home/chen/projects/mymodelpth"

# Output directory
OUTPUT_DIR="evaluation_results"
mkdir -p $OUTPUT_DIR

# Run evaluation
python vgg_descriptor_evaluation.py \
    --dataset $DATASET_PATH \
    --models $MODELS_PATH \
    --output $OUTPUT_DIR/results.json

echo "Evaluation complete! Results saved to $OUTPUT_DIR/"
