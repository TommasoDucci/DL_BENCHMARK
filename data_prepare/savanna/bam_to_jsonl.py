import sys
sys.path.append("/leonardo/home/userexternal/tducci00/DL_BENCHMARK/data_pipelines/jesica")
from ds_v2 import BamDataset
import pysam
import argparse
import json

TOKEN_MAP = {'5mC': 'm', '+': '+', '-': '-', 'A': 'A', 'C': 'C', 'T': 'T', 'G': 'G'} 
#char level tokenizer by savanna won't recognize 5mC as a single character

parser = argparse.ArgumentParser()
parser.add_argument("--bam_path", type=str, required=True)
parser.add_argument("--out_file", type=str, required=True)
parser.add_argument("--contigs", type=str, required=False)
parser.add_argument("--meth", action='store_true')
args = parser.parse_args()

bam = pysam.AlignmentFile(args.bam_path, 'rb')

if args.contigs == 'canon':
    contigs = ['chr' + str(i) for i in range(1, 23)]
elif args.contigs is None:
    contigs = list(bam.references)
else:
    contigs = args.contigs.split(',')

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


with open(args.out_file, 'w') as f:
    for _, interval in intervals.iterrows():
        for read in bam.fetch(interval['chr'], interval['start'], interval['end']):
            seq = get_train_sequence(read, args.meth)
            if seq is None:
                continue
            text = "".join(TOKEN_MAP[t] for t in seq)
            f.write(json.dumps({"text": text}) + "\n")

bam.close()
