import sys
sys.path.append("/leonardo/home/userexternal/tducci00/DL_BENCHMARK/data_pipelines/jesica")
from ds_v2 import BamDataset
import numpy as np
import pysam
import argparse
import json
import os
import random
from multiprocessing import Pool

def get_train_sequence(read, meth, pad_length, mask_rate, rng):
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
    seq = [is_reverse] + sequence
    # padding a lunghezza fissa: un sample = una read, niente concatenazione
    # cross-read lato SequenceDataset di Savanna (vedi PROBLEMS.md)
    if pad_length is not None:
        seq = seq[:pad_length] + ['[PAD]'] * max(0, pad_length - len(seq))
    # masking statico "congelato" a preprocessing-time, controparte del masking
    # dinamico fatto a runtime da JESICA nel collate_fn (vedi PROBLEMS.md);
    # il [PAD] non va mai mascherato, non rappresenta una posizione reale
    if mask_rate is not None:
        seq = [t if t == '[PAD]' or rng.random() >= mask_rate else '[MASK]' for t in seq]
    return seq


def _process_chunk(args):
    bam_path, meth, chunk_intervals, tmp_path, pad_length, mask_rate, seed = args
    bam = pysam.AlignmentFile(bam_path, 'rb')
    rng = random.Random(seed)
    with open(tmp_path, 'w') as f:
        for _, interval in chunk_intervals.iterrows():
            for read in bam.fetch(interval['chr'], interval['start'], interval['end']):
                # una read che spans il bin va assegnata solo al bin in cui inizia,
                # altrimenti bam.fetch la restituisce anche dal bin adiacente (duplicato)
                if not (interval['start'] <= read.reference_start < interval['end']):
                    continue
                seq = get_train_sequence(read, meth, pad_length, mask_rate, rng)
                if seq is None:
                    continue
                text = "".join(seq)
                f.write(json.dumps({"text": text}) + "\n")
    bam.close()
    return tmp_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--bam_path", type=str, required=True)
    parser.add_argument("--out_file", type=str, required=True)
    parser.add_argument("--contigs", type=str, required=False)
    parser.add_argument("--meth", action='store_true')
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--bin_size", type=int, default=4096)
    parser.add_argument("--pad_length", type=int, default=4096,
                         help="lunghezza fissa a cui paddare ogni read con [PAD]")
    parser.add_argument("--mask_rate", type=float, default=None,
                         help="frazione di token (esclusi i [PAD]) da rimpiazzare con [MASK]; default: nessun masking")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    bam = pysam.AlignmentFile(args.bam_path, 'rb')
    if args.contigs == 'canon':
        contigs = ['chr' + str(i) for i in range(1, 23)]
    elif args.contigs is None:
        contigs = list(bam.references)
    else:
        contigs = args.contigs.split(',')
    bam.close()

    intervals = BamDataset._make_intervals(args.bam_path, contigs, bin_size=args.bin_size)

    if args.workers <= 1:
        tmp_paths = [_process_chunk((args.bam_path, args.meth, intervals, args.out_file + '.tmp0',
                                      args.pad_length, args.mask_rate, args.seed))]
    else:
        # chunk contigui (non round-robin) cosi' l'ordine genomico si preserva
        # semplicemente concatenando i tmp file nell'ordine dei chunk
        chunk_bounds = np.array_split(np.arange(len(intervals)), args.workers)
        chunks = [intervals.iloc[idxs] for idxs in chunk_bounds if len(idxs) > 0]
        tmp_paths = [f"{args.out_file}.tmp{i}" for i in range(len(chunks))]
        # seed diverso per chunk, altrimenti worker diversi mascherano con lo stesso pattern
        tasks = [(args.bam_path, args.meth, chunk, tmp_path, args.pad_length, args.mask_rate, args.seed + i)
                 for i, (chunk, tmp_path) in enumerate(zip(chunks, tmp_paths))]
        with Pool(len(chunks)) as pool:
            tmp_paths = pool.map(_process_chunk, tasks)

    with open(args.out_file, 'w') as out_f:
        for tmp_path in tmp_paths:
            with open(tmp_path, 'r') as in_f:
                out_f.write(in_f.read())
            os.remove(tmp_path)
