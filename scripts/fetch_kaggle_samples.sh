#!/usr/bin/env bash
# Download Golden Eval WAVs + benchmark_report.json from the Kaggle benchmark kernels
# into the git-ignored outputs/ folder. Needs the Kaggle CLI and your own Kaggle credentials.
set -euo pipefail

OWNER="${KAGGLE_OWNER:-eliotalderson00}"
OUT_DIR="${1:-outputs}"
KAGGLE_BIN="${KAGGLE_BIN:-kaggle}"
PATTERN='(benchmark_report\.json|tk_[0-9]+\.wav)$'

for kernel in tk-tts-bench-mms-baseline tk-tts-bench-chatterbox tk-tts-bench-qwen3; do
  dest="${OUT_DIR}/${kernel}"
  mkdir -p "${dest}"
  echo "== ${OWNER}/${kernel} -> ${dest}"
  "${KAGGLE_BIN}" kernels output "${OWNER}/${kernel}" -p "${dest}" --file-pattern "${PATTERN}" -q
done
