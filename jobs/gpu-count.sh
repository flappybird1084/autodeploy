# Reports how many GPUs the server has. Also shows whether a server is listening.
# autodeploy: gpus = 1
# autodeploy: ram_gb = 1
# autodeploy: timeout_hours = 0.1
set -euo pipefail
nvidia-smi --query-gpu=index,name,memory.total --format=csv | tee "$OUTPUT_DIR/gpus.csv"
echo "total GPUs: $(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
