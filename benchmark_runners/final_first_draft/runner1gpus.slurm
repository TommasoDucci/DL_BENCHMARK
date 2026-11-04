#!/bin/bash
#SBATCH --job-name=benchmark1
#SBATCH --partition=boost_usr_prod     
#SBATCH --account=IscrC_MIMIR         
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1            
#SBATCH --cpus-per-task=32             
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --time=10:00:00
#SBATCH --qos=boost_qos_lprod
#SBATCH --output=firstdraft1gpu_rerun.out
#SBATCH --error=firstdraft1gpu_rerun.err
#SBATCH --mail-type=ALL 
#SBATCH --mail-user=t.ducci@student.unisi.it
#SBATCH --exclusive

export MAMBA_EXE="$HOME/.local/bin/micromamba"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
eval "$("$MAMBA_EXE" shell hook --shell bash --root-prefix "$MAMBA_ROOT_PREFIX" 2>/dev/null)"
micromamba activate dl_benchmark

export PATH="/leonardo_work/IscrC_MIMIR/tools/Private_Repos_and_Forks/tommaso/dstat:$PATH" #to make dstat available on compute node

DS_ANALYZER=/leonardo/home/userexternal/tducci00/DL_BENCHMARK/utils/DS-Analyzer
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=29500
TRAIN_SCRIPT=/leonardo/home/userexternal/tducci00/DL_BENCHMARK/training_script.py
HARNESS=${DS_ANALYZER}/tool/harness.py

cd ${DS_ANALYZER}/tool

BATCH_SIZE=128
NUM_STEPS=1000
#WORKERS_PER_GPU=(1 2 3)
WORKERS_PER_GPU=(3)
ARCH=NTv3_100M
OUT_DIR_MAIN=/leonardo_scratch/large/userexternal/tducci00/Benchmark_out/final_first_draft/1gpus

#for w in ${WORKERS_PER_GPU[@]}; do 
#
#    echo "running jesica with ${w} workers per gpu"
#    
#    DATA_PIPELINE=jesica
#    OUT_DIR_LOGS=${OUT_DIR_MAIN}_${DATA_PIPELINE}/logs_${w}_workers
#    DATASET_PATH=/leonardo_scratch/large/userexternal/tducci00/baitorchs_for_benchmark_lightweigthRAM
#    OUT_DIR=${OUT_DIR_MAIN}_${DATA_PIPELINE}
#    mkdir -p ${OUT_DIR}
#    mkdir -p ${OUT_DIR_LOGS}
#    
#    srun python "$HARNESS" \
#        --nnodes=$SLURM_NNODES \
#        --nproc_per_node=1 \
#        --master_addr="$MASTER_ADDR" \
#        --master_port=$MASTER_PORT \
#        --workers=${w} \
#        --batch-size=${BATCH_SIZE} \
#        --num_minibatches=${NUM_STEPS} \
#        --tensor_type=seq \
#        --prefix=${OUT_DIR} \
#        --arch="$ARCH" \
#        "$TRAIN_SCRIPT" \
#        --dataset "$DATASET_PATH" \
#        --data_pipeline "$DATA_PIPELINE" \
#        --outdir_logs "$OUT_DIR_LOGS" \
#        --profile
#        # --logging  # riattivare per stampare loss/lr durante il benchmark
#
#done

for w in ${WORKERS_PER_GPU[@]}; do 

    echo "running savanna with ${w} workers per gpu"
    
    DATA_PIPELINE=savanna
    OUT_DIR_LOGS=${OUT_DIR_MAIN}_${DATA_PIPELINE}/logs_${w}_workers
    DATASET_PATH=/leonardo_scratch/large/userexternal/tducci00/Savanna_dataset/4096b/HG001_text_GenomicCharTokenizer_document
    OUT_DIR=${OUT_DIR_MAIN}_${DATA_PIPELINE}
    mkdir -p ${OUT_DIR}
    mkdir -p ${OUT_DIR_LOGS}
    
    srun python "$HARNESS" \
        --nnodes=$SLURM_NNODES \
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