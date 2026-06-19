import sys
sys.path.append("/leonardo/home/userexternal/tducci00/DL_BENCHMARK/data_pipelines/jesica")
from ds_v2 import BamDataset
import pysam
import argparse
import numpy as np
import os

TOKEN_MAP = {'5mC': 'm', '+': '+', '-': '-', 'A': 'A', 'C': 'C', 'T': 'T', 'G': 'G'}

parser = argparse.ArgumentParser()
parser.add_argument("--bam_path", type=str, required=True)
parser.add_argument("--out_folder", type=str, required=True)
parser.add_argument("--contigs", type=str, required=False)
parser.add_argument("--meth", action='store_true')
parser.add_argument("--min_length_x_bin", type=int, default=800)
args = parser.parse_args()

bam = pysam.AlignmentFile(args.bam_path, 'rb')

if args.contigs == 'canon':
    contigs = ['chr' + str(i) for i in range(1, 23)]
elif args.contigs is None:
    contigs = list(bam.references)
else:
    contigs = args.contigs.split(',')

os.makedirs(args.out_folder, exist_ok=True)
intervals = BamDataset._make_intervals(args.bam_path, contigs, bin_size=4096)


def get_train_sequence(read, meth):
    if read.query_sequence is None:
        return None
    is_reverse = '-' if read.is_reverse else '+'
    sequence = list(read.query_sequence)
    if meth:
        mods = read.modified_bases
        meth_passed = [pos for k, v in mods.items()
                       if k[0] == 'C' and k[2] == 'm'
                       for (pos, qual) in v if qual > 217]
        for pos in meth_passed:
            sequence[pos] = '5mC'
    return [is_reverse] + sequence


def binparse_segment(read, interval, min_length_x_bin, meth):
    start = interval['start']
    end   = interval['end']

    read_start = read.reference_start
    read_end   = read.reference_end

    if read_end is None or read_end == read_start:
        return None

    overlap      = max(0, min(read_end, end) - max(read_start, start))
    overlap_read = overlap / (read_end - read_start)

    if overlap_read > 0.5:
        baitorch_tag = (0, len(read.query_sequence) - 1)
    else:
        ref_pos = read.get_reference_positions(full_length=True)
        ref_pos_arr = np.array(
            [p if p is not None else np.nan for p in ref_pos], dtype=float
        )
        valid = np.where((ref_pos_arr >= start) & (ref_pos_arr < end))[0]
        if (len(valid) == 0) or (int(valid[-1]) - int(valid[0]) < min_length_x_bin):
            return None
        baitorch_tag = (int(valid[0]), int(valid[-1]))

    sequence = get_train_sequence(read, meth)
    if sequence is None:
        return None

    # sequence = [strand] + query_sequence, baitorch_tag indices are in query_sequence coords
    # → offset by 1 to account for strand token at position 0
    sliced = [sequence[0]] + sequence[baitorch_tag[0] + 1: baitorch_tag[1] + 2]
    return sliced, read.query_name


for _, interval in intervals.iterrows():
    out_fasta = os.path.join(args.out_folder,
                             f"{interval['chr']}_{interval['start']}_{interval['end']}.fasta")
    with open(out_fasta, 'w') as f:
        for read in bam.fetch(interval['chr'], interval['start'], interval['end']):
            result = binparse_segment(read, interval, args.min_length_x_bin, args.meth)
            if result is None:
                continue
            seq, name = result
            text = "".join(TOKEN_MAP[t] for t in seq)
            f.write(f">{name}\n{text}\n")

bam.close()
