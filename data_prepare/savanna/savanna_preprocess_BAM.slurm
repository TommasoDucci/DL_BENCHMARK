#!/bin/bash
#SBATCH --job-name=preprocess_savanna
#SBATCH --time=2-00:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=80GB
#SBATCH -p boost_usr_prod
#SBATCH -q boost_qos_lprod
#SBATCH --qos=boost_qos_lprod
#SBATCH --output=logs_/%j.out
#SBATCH --error=logs_/%j.err
#SBATCH --mail-type=ALL 
#SBATCH --mail-user=t.ducci@student.unisi.it


export MAMBA_EXE="$HOME/.local/bin/micromamba"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
eval "$("$MAMBA_EXE" shell hook --shell bash --root-prefix "$MAMBA_ROOT_PREFIX" 2>/dev/null)"
micromamba activate dl_benchmark

DL_BENCHMARK=/leonardo/home/userexternal/tducci00/DL_BENCHMARK

BAMS=(foo)
OUT_DIR=foo

for b in "${BAMS[@]}"; do

    SAMPLE=$(basename "${b%%.bam}")

    python ${DL_BENCHMARK}/data_prepare/savanna/bam_to_jsonl.py \
      --bam_path ${b} \
      --out_file ${OUT_DIR}/${SAMPLE}.jsonl \
      --contigs canon \
      --meth \
      --workers ${SLURM_CPUS_PER_TASK}

    # 2. JSONL → .bin/.idx
    python data_pipelines/savanna/savanna_repo/savanna/tools/preprocess_data.py \
      --input ${OUT_DIR}/${SAMPLE}.jsonl \
      --jsonl-keys text \
      --tokenizer-type CharLevelTokenizer \
      --output-prefix ${OUT_DIR} \
      --dataset-impl mmap \
      --workers ${SLURM_CPUS_PER_TASK}

    rm ${OUT_DIR}/${SAMPLE}.jsonl

done