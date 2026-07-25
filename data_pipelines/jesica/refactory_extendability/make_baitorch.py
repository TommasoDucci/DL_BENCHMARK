import os
import pickle
from concurrent.futures import ProcessPoolExecutor
import random
import numpy as np
import pandas as pd
import pysam

from experiment import encode_read_meta, binparse_segment


# ── baitorch preprocessing worker ─────────────────────────────────────────────
def process_bin(args):
    bam_path, bin_id, interval, min_length_x_bin, encode_fn = args
    bam = pysam.AlignmentFile(bam_path, 'rb')
    encoded = []
    idxs = [0]
    contained_reads = 0
    try:
        for read in bam.fetch(interval['chr'], interval['start'], interval['end']):
            read_meta = binparse_segment(read, interval, min_length_x_bin)
            enc = encode_fn(read_meta)
            encoded.append(enc)
            idxs.append(idxs[-1] + len(enc))
            if read_meta is not None:
                contained_reads += 1
    finally:
        bam.close()

    return bin_id, contained_reads, np.concatenate(encoded), idxs


def make_intervals(bam_path, contigs, bin_sizes):
    bam = pysam.AlignmentFile(bam_path, 'rb')
    lengths = {c: l for c, l in zip(bam.references, bam.lengths) if c in contigs}
    bam.close()

    frames = []

    for c in [c for c in contigs if c in lengths]:

        if isinstance(bin_sizes,int):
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


def make_baitorch(bam_path, contigs, bin_size, out_dir=None, num_workers=None, min_length_x_bin = 800, report = False, encode_fn = encode_read_meta):
    bam_stem = os.path.splitext(bam_path)[0]
    baitorch_dir = f"{bam_stem}_baitorch_{bin_size}" if out_dir is None else out_dir
    os.makedirs(baitorch_dir, exist_ok=True)

    intervals = make_intervals(bam_path, contigs, bin_size)
    ids = intervals['chr'] + '_' + intervals['start'].astype(str) + '_' + intervals['end'].astype(str)

    args = [(bam_path, ids[i], row, min_length_x_bin, encode_fn) for i, row in intervals.iterrows()]

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(executor.map(process_bin, args))

    bin_keys = [r[0] for r in results]

    encodes_dict = {r[0]:[r[2],r[3]] for r in results}

    if report:
        tot_reads = sum(r[1] for r in results)
        bam = pysam.AlignmentFile(bam_path, 'rb')
        total_in_bam = bam.count()
        bam.close()
        with open(os.path.join(baitorch_dir, 'ds_report.txt'), "w") as f:
            f.write("Kept reads:" + str(tot_reads) + "\n")
            f.write("Skipped reads:" + str(total_in_bam - tot_reads) + "\n")

    return baitorch_dir, bin_keys, encodes_dict,ids


def save_baitorch(outdir, encodes_dict, ids):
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

    np.save(outdir + "/" + "baitorch.npy", baitorch)

    with open(outdir + "/" + "baitorch_slices.pkl", "wb") as f:
        pickle.dump(baitorch_slices, f)
