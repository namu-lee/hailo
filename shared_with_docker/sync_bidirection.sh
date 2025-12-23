#!/usr/bin/env bash

SCRIPT_DIR="$(realpath "$(dirname "$0")")"

REMOTE_DATASETS="hailo:/home/capp/SHLEE/AI_BMT_GUI_Submitter_Linux_ARM64/build/Dataset"
REMOTE_MODELS="hailo:/home/capp/SHLEE/AI_BMT_GUI_Submitter_Linux_ARM64/build/Model"

echo "Sync datasets (remote <--> host):"
rsync -rltgoD -zO --info=progress2 "$REMOTE_DATASETS" "$SCRIPT_DIR"
rsync -rltgoD -zO --info=progress2 "$SCRIPT_DIR/$(basename "$REMOTE_DATASETS")/" "$REMOTE_DATASETS"
if [[ "$?" -ne 0 ]]; then echo "Failed."; fi

echo ""
echo "Sync models (remote <--> host):"
rsync -rltgoD -zO --info=progress "$REMOTE_MODELS" "$SCRIPT_DIR"
rsync -rltgoD -zO --info=progress "$SCRIPT_DIR/$(basename "$REMOTE_MODELS")/" "$REMOTE_MODELS" 
if [[ "$?" -ne 0 ]]; then echo "Failed."; fi
