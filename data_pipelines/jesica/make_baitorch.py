import os
import sys
import json
import pickle
import random
import warnings
import importlib.util
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pysam

from experiment_dataclass import Experiment, Experiment_args


def load_experiment_module(path):
    spec = importlib.util.spec_from_file_location("experiment_module", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["experiment_module"] = module
    spec.loader.exec_module(module)
    return module


def bin_read(read, interval, min_length_x_bin, overlap_thr):
    start, end = interval['start'], interval['end']
    read_start, read_end = read.reference_start, read.reference_end

    if read_end is None or read_end == read_start or read.query_sequence is None:
        return None

    overlap      = max(0, min(read_end, end) - max(read_start, start))
    overlap_read = overlap / (read_end - read_start)

    if overlap_read > overlap_thr:
        tag = (0, len(read.query_sequence) - 1)
    else:
        ref_pos = read.get_reference_positions(full_length=True)
        ref_pos_arr = np.array([p if p is not None else np.nan for p in ref_pos], dtype=float)
        valid = np.where((ref_pos_arr >= start) & (ref_pos_arr < end))[0]
        if (len(valid) == 0) or (int(valid[-1]) - int(valid[0]) < min_length_x_bin):
            return None
        tag = (int(valid[0]), int(valid[-1]))

    return (tag, read.is_reverse)


# ── baitorch preprocessing worker ─────────────────────────────────────────────
def process_bin(args):
    bam_path, bin_id, interval, min_length_x_bin, encode_fn, parse_tag_fn, overlap = args

    if min_length_x_bin is None:
        min_length_x_bin = (interval['end'] - interval['start']) / 4

    bam = pysam.AlignmentFile(bam_path, 'rb')
    encoded = []
    idxs = [0]
    contained_reads = 0
    try:
        for read in bam.fetch(interval['chr'], interval['start'], interval['end']):
            tag = bin_read(read, interval, min_length_x_bin, overlap)
            read_meta = parse_tag_fn(read, tag) if tag is not None else None
            enc = encode_fn(read_meta)
            encoded.append(enc)
            idxs.append(idxs[-1] + len(enc))
            if read_meta is not None:
                contained_reads += 1
    finally:
        bam.close()

    encoded = np.concatenate(encoded) if encoded else np.array([], dtype=np.int32)
    return bin_id, contained_reads, encoded, idxs


def make_intervals(bam_path, contigs, bin_sizes):
    bam = pysam.AlignmentFile(bam_path, 'rb')
    lengths = {c: l for c, l in zip(bam.references, bam.lengths) if c in contigs}
    bam.close()

    frames = []

    for c in [c for c in contigs if c in lengths]:

        if isinstance(bin_sizes, int):
            starts = list(range(0, lengths[c], bin_sizes))
            ends   = [s + bin_sizes for s in starts]
            frames.append(pd.DataFrame({'chr': c, 'start': starts, 'end': ends}))

        elif isinstance(bin_sizes, list):
            weights = [w for w, _ in bin_sizes]
            sizes   = [s for _, s in bin_sizes]

            starts, ends = [], []
            pos = 0
            while pos < lengths[c]:
                size = random.choices(sizes, weights=weights)[0]
                starts.append(pos)
                ends.append(pos + size)
                pos += size
            ends[-1] = min(ends[-1], lengths[c]) #clip of last bin if it exceeds contig length
            frames.append(pd.DataFrame({'chr': c, 'start': starts, 'end': ends}))

    return pd.concat(frames, ignore_index=True)


def make_baitorch(bam_path, contigs, bin_size, overlap, experiment,
                   min_length_x_bin=None, out_dir=None, num_workers=None, report=False):
    bam_stem = os.path.splitext(bam_path)[0]
    baitorch_dir = f"{bam_stem}_baitorch_{bin_size}" if out_dir is None else out_dir
    os.makedirs(baitorch_dir, exist_ok=True)

    intervals = make_intervals(bam_path, contigs, bin_size)
    ids = intervals['chr'] + '_' + intervals['start'].astype(str) + '_' + intervals['end'].astype(str)

    args = [(bam_path, ids[i], row, min_length_x_bin, experiment.encode_read_meta, experiment.parse_tag, overlap)
            for i, row in intervals.iterrows()]

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(executor.map(process_bin, args))

    bin_keys = [r[0] for r in results]

    encodes_dict = {r[0]: [r[2], r[3]] for r in results}

    if report:
        tot_reads = sum(r[1] for r in results)
        bam = pysam.AlignmentFile(bam_path, 'rb')
        total_in_bam = bam.count()
        bam.close()
        with open(os.path.join(baitorch_dir, 'ds_report.txt'), "w") as f:
            f.write("Kept reads:" + str(tot_reads) + "\n")
            f.write("Skipped reads:" + str(total_in_bam - tot_reads) + "\n")

    return baitorch_dir, bin_keys, encodes_dict, ids


def save_baitorch(outdir, encodes_dict, ids, experiment_name):
    current = 0
    baitorch_slices = {}
    baitorch = []
    for i in ids:
        encoded, idxs = encodes_dict[i]
        baitorch.append(encoded)
        bin_len = idxs[-1]
        baitorch_slices[i] = [[current, current + bin_len], idxs]

        current = current + bin_len

    baitorch = np.concatenate(baitorch)

    np.save(os.path.join(outdir, experiment_name + "_baitorch.npy"), baitorch)

    with open(os.path.join(outdir, experiment_name + "_baitorch_slices.pkl"), "wb") as f:
        pickle.dump(baitorch_slices, f)


def parse_func_args(s):
    d = json.loads(s)
    return Experiment_args(**{
        k: (SimpleNamespace(**v) if v is not None else None)
        for k, v in d.items()
    })


def parse_args():
    default_contigs = ['chr' + str(i) for i in range(1, 23)]

    parser = ArgumentParser()

    parser.add_argument("--bam_paths", type=str, nargs='+', required=True)
    parser.add_argument("--contigs", type=str, nargs='+', default=default_contigs)
    parser.add_argument("--bin_size", type=int, default=4096)
    parser.add_argument("--bin_sizes", type=int, nargs='+')
    parser.add_argument("--bin_proportions", type=float, nargs='+')
    parser.add_argument("--out_dirs", type=str, nargs='+')
    parser.add_argument("--num_workers", type=int)
    parser.add_argument("--min_length_x_bin", type=int, default=None)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--experiment_file", type=str, required=True)
    parser.add_argument("--experiment_name", type=str, required=True)
    parser.add_argument("--func_args", type=parse_func_args, default=None)

    return parser.parse_args()


def main():
    args = parse_args()

    if args.bin_sizes is not None and args.bin_proportions is not None:
        if len(args.bin_sizes) != len(args.bin_proportions):
            raise ValueError("--bin_sizes and --bin_proportions must have the same length")
        warnings.warn('Both bin_sizes/bin_proportions and bin_size are passed; bin_size will be ignored')
        bin_size = list(zip(args.bin_proportions, args.bin_sizes))
    else:
        bin_size = args.bin_size

    out_dirs = args.out_dirs
    if out_dirs is None:
        out_dirs = [None] * len(args.bam_paths)
    elif len(out_dirs) == 1:
        out_dirs = out_dirs * len(args.bam_paths)

    experiment_module = load_experiment_module(args.experiment_file)
    experiment = Experiment(
        parse_tag=experiment_module.parse_tag,
        encode_read_meta=experiment_module.encode_read_meta,
        decode_baitorch_read=experiment_module.decode_baitorch_read,
        prepare_seq=experiment_module.prepare_seq,
        bin_lengths=bin_size,
        experiment_name=args.experiment_name,
        order_func=getattr(experiment_module, "order_func", None),
        func_args=args.func_args,
    )

    for bam, out_dir in zip(args.bam_paths, out_dirs):
        baitorch_dir, bin_keys, encodes_dict, ids = make_baitorch(
            bam_path=bam,
            contigs=args.contigs,
            bin_size=bin_size,
            min_length_x_bin=args.min_length_x_bin,
            overlap=args.overlap,
            experiment=experiment,
            out_dir=out_dir,
            num_workers=args.num_workers,
            report=args.report,
        )
        save_baitorch(baitorch_dir, encodes_dict, ids, experiment.experiment_name)


if __name__ == "__main__":
    main()
