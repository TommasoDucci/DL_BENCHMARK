#!/bin/bash
#SBATCH --job-name=preprocess_jesica
#SBATCH --time=2-00:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=80GB
#SBATCH -p boost_usr_prod
#SBATCH -q boost_qos_lprod
#SBATCH --qos=boost_qos_lprod
#SBATCH --output=preprocess_jesica.out
#SBATCH --error=preprocess_jesica.err
#SBATCH --mail-type=ALL
#SBATCH --account=IscrC_MIMIR 
#SBATCH --mail-user=t.ducci@student.unisi.it


export MAMBA_EXE="$HOME/.local/bin/micromamba"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
eval "$("$MAMBA_EXE" shell hook --shell bash --root-prefix "$MAMBA_ROOT_PREFIX" 2>/dev/null)"
micromamba activate dl_benchmark

DL_BENCHMARK=/leonardo/home/userexternal/tducci00/DL_BENCHMARK

MAIN_BAMS_GIAB=/leonardo_scratch/large/userexternal/tducci00/nanopore_ds/GIAB/basecalled
SAMPLES_GIAB=(${MAIN_BAMS_GIAB}/*)
SAMPLES_GIAB=("${SAMPLES_GIAB[@]##*/}")
BAMS_GIAB=(${MAIN_BAMS_GIAB}/*/unmerged/SUP/*bam)

MAIN_BAMS_TRANSCAN=/leonardo_work/IscrC_KREIOS/BAMS/Transcan
BAMS_TRANSCAN=(${MAIN_BAMS_TRANSCAN}/*_sorted.bam)
SAMPLES_TRANSCAN=("${BAMS_TRANSCAN[@]##*/}")
SAMPLES_TRANSCAN=("${SAMPLES_TRANSCAN[@]%_sorted.bam}")

SAMPLES=(${SAMPLES_GIAB[@]} ${SAMPLES_TRANSCAN[@]})
BAMS=(${BAMS_GIAB[@]} ${BAMS_TRANSCAN[@]})
OUT_DIR_MAIN=/leonardo_scratch/large/userexternal/tducci00/baitorchs_MLM_ONT
mkdir -p ${OUT_DIR_MAIN}
OUTDIRS=("${SAMPLES[@]/#/${OUT_DIR_MAIN}/}")


python ${DL_BENCHMARK}/data_pipelines/jesica/make_baitorch.py \
  --bam_paths "${BAMS[@]}" \
  --bin_sizes 2048 4096 8128 \
  --bin_proportions 0.10 0.70 0.20 \
  --num_workers ${SLURM_CPUS_PER_TASK} \
  --experiment_file ${DL_BENCHMARK}/data_pipelines/jesica/nanopore_methylation_experiment.py \
  --experiment_name curriculum_learning \
  --out_dirs "${OUTDIRS[@]}"
