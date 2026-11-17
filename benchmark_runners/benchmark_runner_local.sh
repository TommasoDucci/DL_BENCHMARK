#!/bin/bash
export MAMBA_EXE=/usr/local/bin/micromamba
# root prefix dell'utente che lancia (anche sotto sudo: usa SUDO_USER, es. ctglab)
ENV_NAME=dl_benchmark_local
RUN_USER=${SUDO_USER:-$USER}
RUN_HOME=$(getent passwd "$RUN_USER" | cut -d: -f6)
for p in "$RUN_HOME/micromamba" "$RUN_HOME/.local/share/mamba" "$RUN_HOME/.micromamba"; do
    if [ -d "$p/envs/$ENV_NAME" ]; then export MAMBA_ROOT_PREFIX="$p"; break; fi
done
if [ -z "$MAMBA_ROOT_PREFIX" ]; then echo "env $ENV_NAME non trovato sotto $RUN_HOME" >&2; exit 1; fi
echo "using env $MAMBA_ROOT_PREFIX/envs/$ENV_NAME"
eval "$("$MAMBA_EXE" shell hook --shell bash --root-prefix "$MAMBA_ROOT_PREFIX" 2>/dev/null)"
micromamba activate "$ENV_NAME"

export PATH="/home/tommaso/Work/Repos/dstat:$PATH" #to make dstat available on compute node

DS_ANALYZER=/home/tommaso/Work/Repos/DS-Analyzer
MASTER_ADDR=127.0.0.1
MASTER_PORT=29500
TRAIN_SCRIPT=/home/tommaso/Work/Repos/DL_BENCHMARK/training_script_local.py
HARNESS=${DS_ANALYZER}/tool/harness.py

cd ${DS_ANALYZER}/tool

BATCH_SIZE=64
NUM_STEPS=1000
WORKERS_PER_GPU=(1 2 3)
ARCH=NTv3_40M
OUT_DIR_MAIN=/home/tommaso/Work/fetcher_benchmark_out
mkdir -p ${OUT_DIR_MAIN}

for w in ${WORKERS_PER_GPU[@]}; do 

    echo "running jesica with ${w} workers per gpu"
    
    DATA_PIPELINE=jesica
    OUT_DIR_LOGS=${OUT_DIR_MAIN}/${DATA_PIPELINE}/logs_${w}_workers
    DATASET_PATH=/home/tommaso/Work/data_for_fetcher_benchmark/jesica
    OUT_DIR=${OUT_DIR_MAIN}/${DATA_PIPELINE}
    mkdir -p ${OUT_DIR}
    mkdir -p ${OUT_DIR_LOGS}
    
    python "$HARNESS" \
        --nnodes=1 \
        --nproc_per_node=1 \
        --master_addr="$MASTER_ADDR" \
        --master_port=$MASTER_PORT \
        --workers=${w} \
        --batch-size=${BATCH_SIZE} \
        --num_minibatches=${NUM_STEPS} \
        --tensor_type=seq \
        --prefix=${OUT_DIR} \
        --arch="$ARCH" \
        "$TRAIN_SCRIPT" \
        --dataset "$DATASET_PATH" \
        --data_pipeline "$DATA_PIPELINE" \
        --outdir_logs "$OUT_DIR_LOGS" \
        --profile
        # --logging  # riattivare per stampare loss/lr durante il benchmark


    echo "running savanna with ${w} workers per gpu"
    
    DATA_PIPELINE=savanna
    OUT_DIR=${OUT_DIR_MAIN}/${DATA_PIPELINE}
    OUT_DIR_LOGS=${OUT_DIR_MAIN}/${DATA_PIPELINE}/logs_${w}_workers
    DATASET_PATH=/home/tommaso/Work/data_for_fetcher_benchmark/savanna/HG001_text_GenomicCharTokenizer_document
    mkdir -p ${OUT_DIR}
    mkdir -p ${OUT_DIR_LOGS}
    
    python "$HARNESS" \
        --nnodes=1 \
        --nproc_per_node=1 \
        --master_addr="$MASTER_ADDR" \
        --master_port=$MASTER_PORT \
        --workers=${w} \
        --batch-size=${BATCH_SIZE} \
        --num_minibatches=${NUM_STEPS} \
        --tensor_type=seq \
        --prefix=${OUT_DIR} \
        --arch="$ARCH" \
        "$TRAIN_SCRIPT" \
        --dataset "$DATASET_PATH" \
        --data_pipeline "$DATA_PIPELINE" \
        --outdir_logs "$OUT_DIR_LOGS" \
        --profile
        # --logging  # riattivare per stampare loss/lr durante il benchmark

done