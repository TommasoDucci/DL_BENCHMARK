#!/bin/bash
#SBATCH --job-name=preprocess_savanna
#SBATCH --time=24:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=80GB
#SBATCH -p boost_usr_prod
#SBATCH --qos=normal
#SBATCH --output=logs_/%j.out
#SBATCH --error=logs_/%j.err
#SBATCH --mail-type=ALL 
#SBATCH --mail-user=t.ducci@student.unisi.it
#SBATCH  --account=IscrC_MIMIR


export MAMBA_EXE="$HOME/.local/bin/micromamba"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
eval "$("$MAMBA_EXE" shell hook --shell bash --root-prefix "$MAMBA_ROOT_PREFIX" 2>/dev/null)"
micromamba activate dl_benchmark

DL_BENCHMARK=/leonardo/home/userexternal/tducci00/DL_BENCHMARK

BAMs_MAIN_DIR=/leonardo_work/IscrC_MIMIR/data/nanopore_ds/GIAB
BAMS=(${BAMs_MAIN_DIR}/*/SUP/*bam)
BAMS=("${BAMS[@]:0:3}") #just HG001,HG002,HG003

OUT_DIR_MAIN=/leonardo_scratch/large/userexternal/tducci00/Savanna_dataset/4096b
mkdir -p ${OUT_DIR_MAIN}

for b in "${BAMS[@]}"; do 

    SAMPLE=$(basename "${b%%_aligned_sorted.bam}")
    OUT_DIR="${OUT_DIR_MAIN}/${SAMPLE}"
    mkdir -p ${OUT_DIR}

    python ${DL_BENCHMARK}/data_prepare/savanna/bam_to_jsonl.py \
      --bam_path ${b} \
      --out_file ${OUT_DIR}/${SAMPLE}.jsonl \
      --contigs canon \
      --meth \
      --workers ${SLURM_CPUS_PER_TASK} \
      --bin_size 4096 \
      --pad_length 4096

    # 2. JSONL → .bin/.idx
    python ${DL_BENCHMARK}/data_pipelines/savanna/savanna_repo/savanna/tools/preprocess_data.py \
      --input ${OUT_DIR}/${SAMPLE}.jsonl \
      --jsonl-keys text \
      --tokenizer-type GenomicCharTokenizer \
      --output-prefix ${OUT_DIR} \
      --dataset-impl mmap \
      --workers ${SLURM_CPUS_PER_TASK}

    rm -r ${OUT_DIR}

done