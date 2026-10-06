#!/bin/bash
#SBATCH --job-name=preprocess_benchmark
#SBATCH --time=10:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=80GB
#SBATCH -p boost_usr_prod
#SBATCH --qos=normal
#SBATCH --output=preprocess_benchmark.out
#SBATCH --error=preprocess_benchmark.err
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

#MAIN_BAMS_TRANSCAN=/leonardo_work/IscrC_KREIOS/BAMS/Transcan
#BAMS_TRANSCAN=(${MAIN_BAMS_TRANSCAN}/*_sorted.bam)
#SAMPLES_TRANSCAN=("${BAMS_TRANSCAN[@]##*/}")
#SAMPLES_TRANSCAN=("${SAMPLES_TRANSCAN[@]%_sorted.bam}")
#
#BAMS=(${BAMS_GIAB[@]} ${BAMS_TRANSCAN[@]})
SAMPLES=(${SAMPLES_GIAB[@]:0:3})
BAMS=(${BAMS_GIAB[@]:0:3})
OUT_DIR_MAIN=/leonardo_scratch/large/userexternal/tducci00/baitorchs_for_benchmark_lightweigthRAM
mkdir -p ${OUT_DIR_MAIN}
OUTDIRS=("${SAMPLES[@]/#/${OUT_DIR_MAIN}/}")


python ${DL_BENCHMARK}/data_pipelines/Jessica_fetcher/make_baitorch.py \
  --bam_paths "${BAMS[@]}" \
  --bin_size 4096 \
  --num_workers ${SLURM_CPUS_PER_TASK} \
  --experiment_file ${DL_BENCHMARK}/data_pipelines/Jessica_fetcher/nanopore_methylation_experiment.py \
  --experiment_name 4096_benchmark \
  --out_dirs "${OUTDIRS[@]}"
