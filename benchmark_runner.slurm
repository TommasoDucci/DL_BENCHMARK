#!/bin/bash
#SBATCH --job-name=benchmark_runner
#SBATCH --partition=boost_usr_prod     
#SBATCH --account=IscrC_KREIOS         
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1            
#SBATCH --cpus-per-task=20             
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --qos=boost_qos_lprod
#SBATCH --output=logs_v2/%j.out
#SBATCH --error=logs_v2/%j.err
#SBATCH --mail-type=ALL 
#SBATCH --mail-user=t.ducci@student.unisi.it

export MAMBA_EXE="$HOME/.local/bin/micromamba"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
eval "$("$MAMBA_EXE" shell hook --shell bash --root-prefix "$MAMBA_ROOT_PREFIX" 2>/dev/null)"
micromamba activate dl_benchmark


DS_ANALYZER=/leonardo/home/userexternal/tducci00/DS-Analyzer
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=29500

BATCH_SIZE=512
NUM_STEPS=1000
# ── training script + dataset da benchmarkare ──────────────────────
# editare queste due variabili prima di ogni sbatch per switchare JESICA <-> Savanna
OUT_DIR=foo
OUT_DIR_DPIPE=foo
TRAIN_SCRIPT=/leonardo/home/userexternal/tducci00/DL_BENCHMARK/training_script.py
DATASET_PATH=/leonardo_scratch/fast/IscrC_KREIOS/JESICA/training
DATA_PIPELINE=foo
ARCH=model_name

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
    --outdir_logs "$OUT_DIR_DPIPE"
