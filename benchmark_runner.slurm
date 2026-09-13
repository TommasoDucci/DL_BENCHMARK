#!/bin/bash
#SBATCH --job-name=benchmark_runner
#SBATCH --partition=boost_usr_prod     
#SBATCH --account=IscrC_MIMIR         
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1            
#SBATCH --cpus-per-task=20             
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=0:30:00
#SBATCH --qos=boost_qos_lprod
#SBATCH --output=benchmark_runner_logs/debug.out
#SBATCH --error=benchmark_runner_logs/debug.err
#SBATCH --mail-type=ALL 
#SBATCH --mail-user=t.ducci@student.unisi.it

export MAMBA_EXE="$HOME/.local/bin/micromamba"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
eval "$("$MAMBA_EXE" shell hook --shell bash --root-prefix "$MAMBA_ROOT_PREFIX" 2>/dev/null)"
micromamba activate dl_benchmark


DS_ANALYZER=/leonardo/home/userexternal/tducci00/DL_BENCHMARK/utils/DS-Analyzer
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=29500

BATCH_SIZE=128
NUM_STEPS=1000
# ── training script + dataset da benchmarkare ──────────────────────
# editare queste due variabili prima di ogni sbatch per switchare JESICA <-> Savanna
OUT_DIR=/leonardo_scratch/large/userexternal/tducci00/Benchmark_out/NTv3_100M/jessica
OUT_DIR_DPIPE=/leonardo_scratch/large/userexternal/tducci00/Benchmark_out/NTv3_100M/jessica/logs
TRAIN_SCRIPT=/leonardo/home/userexternal/tducci00/DL_BENCHMARK/training_script.py
DATASET_PATH=/leonardo_scratch/large/userexternal/tducci00/baitorchs_for_benchmark
DATA_PIPELINE=jesica
ARCH=NTv3_100M

cd "${DS_ANALYZER}/tool"

srun python harness.py \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=4 \
    --master_addr="$MASTER_ADDR" \
    --master_port=$MASTER_PORT \
    --workers=4 \
    --batch-size=${BATCH_SIZE} \
    --num_minibatches=${NUM_STEPS} \
    --tensor_type=seq \
    --prefix=${OUT_DIR} \
    --arch="$ARCH" \
    "$TRAIN_SCRIPT" \
    --dataset "$DATASET_PATH" \
    --data_pipeline "$DATA_PIPELINE" \
    --outdir_logs "$OUT_DIR_DPIPE" \
    --profile
    # --logging  # riattivare per stampare loss/lr durante il benchmark
