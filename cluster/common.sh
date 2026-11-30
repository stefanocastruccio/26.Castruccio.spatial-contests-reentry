# Sourced by every cluster job: environment, threads, repository directory.
# Set GEO_REPO (path of this repository) and GEO_ENV (its conda environment, see requirements.txt) for your cluster.
module load conda >/dev/null 2>&1 || true
source activate "${GEO_ENV:?set GEO_ENV to the conda environment}" 2>/dev/null || conda activate "$GEO_ENV"
export TORCH_THREADS=${NSLOTS:-4} OMP_NUM_THREADS=${NSLOTS:-4} MKL_NUM_THREADS=${NSLOTS:-4} OMP_THREAD_LIMIT=${NSLOTS:-4}
cd "${GEO_REPO:?set GEO_REPO to the path of this repository}"
echo "host $(hostname) job ${JOB_ID}.${SGE_TASK_ID:-0} start $(date -u +%FT%TZ)"
