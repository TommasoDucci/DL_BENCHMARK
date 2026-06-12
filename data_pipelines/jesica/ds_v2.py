import os
import pickle
import random
from concurrent.futures import ProcessPoolExecutor
from transformers import PreTrainedTokenizer
import numpy as np
import pandas as pd
import pysam
from torch.utils.data import IterableDataset, get_worker_info


class BamDataset(IterableDataset):

    def __init__(self, bam_path, contigs=None, baitorch_dir=None):
        super().__init__()
        self.bam_path = bam_path

        if contigs is None:
            bam = pysam.AlignmentFile(self.bam_path, 'rb')
            self.contigs = bam.references
            bam.close()
        else:
            self.contigs = contigs

        if baitorch_dir is not None:
            # Load from an existing baitorch directory
            self.baitorch_dir = baitorch_dir
            self.bin_keys = [f[:-4] for f in sorted(os.listdir(baitorch_dir)) if f.endswith('.pkl')]
        else:
            self.baitorch_dir = None
            self.bin_keys = []

    def __iter__(self):
        bins = list(self.bin_keys)
        random.shuffle(bins)

        rank       = int(os.environ.get("RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        bins = bins[rank :: world_size]

        worker_info = get_worker_info()
        if worker_info is not None:
            bins = bins[worker_info.id :: worker_info.num_workers]

        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        log_path = os.path.join(self.baitorch_dir, f'iterated_bins_rank{rank}_worker{worker_id}.txt')

        bam = pysam.AlignmentFile(self.bam_path, 'rb')
        with open(log_path, 'a') as f:
            try:
                for key in bins:
                    f.write(key + "\n")
                    chr_, start, end = key.split('_')
                    metadata_list, _ = self._load_bin(key)
                    for read, metadata in zip(bam.fetch(chr_, int(start), int(end)), metadata_list):
                        seq = self.fetch_seq(read, metadata)
                        if seq is not None:
                            yield seq
            finally:
                bam.close()


    @staticmethod
    def fetch_seq(read, metadata, max_length=4096):
        if metadata is None or read.query_sequence is None:
            return None
        baitorch_tag, meth_passed, is_reverse = metadata
        seq = list(read.query_sequence[baitorch_tag[0]: baitorch_tag[1] + 1])
        # TODO: rimuovere truncation dopo aver aggiornato training.py a baitorch_v2
        if len(seq) > max_length:
            start = random.randint(0, len(seq) - max_length)
            seq = seq[start: start + max_length]
            meth_passed = [p - start for p in meth_passed if start <= p < start + max_length]
        for i in meth_passed:
            seq[i] = '5mC'
        strand = '-' if is_reverse else '+'
        return [strand] + seq

    def split(self, frac):
        bins = list(self.bin_keys)
        random.shuffle(bins)
        n = int(len(bins) * frac)

        a = BamDataset(self.bam_path, baitorch_dir=self.baitorch_dir)
        a.bin_keys = bins[:n]

        b = BamDataset(self.bam_path, baitorch_dir=self.baitorch_dir)
        b.bin_keys = bins[n:]

        return a, b

    def _load_bin(self, key):
        with open(os.path.join(self.baitorch_dir, f"{key}.pkl"), 'rb') as f:
            return pickle.load(f)

    @staticmethod
    def make_baitorch(bam_path, contigs, bin_size, out_dir=None, num_workers=None, max_length=4096):
        bam_stem = os.path.splitext(bam_path)[0]
        baitorch_dir = f"{bam_stem}_baitorch_{bin_size}" if out_dir is None else out_dir
        os.makedirs(baitorch_dir, exist_ok=True)

        intervals = BamDataset._make_intervals(bam_path, contigs, bin_size)
        ids = intervals['chr'] + '_' + intervals['start'].astype(str) + '_' + intervals['end'].astype(str)

        args = [(bam_path, baitorch_dir, ids[i], row, max_length) for i, row in intervals.iterrows()]

        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            results = list(executor.map(_process_bin, args))

        bin_keys = [r[0] for r in results]
        tot_reads = sum(r[1] for r in results)

        bam = pysam.AlignmentFile(bam_path, 'rb')
        total_in_bam = bam.count()
        bam.close()

        with open(os.path.join(baitorch_dir, 'ds_report.txt'), "w") as f:
            f.write("Kept reads:" + str(tot_reads) + "\n")
            f.write("Skipped reads:" + str(total_in_bam - tot_reads) + "\n")

        return baitorch_dir, bin_keys

    @staticmethod
    def _binparse_segment(read, interval, max_length=None):
        start = interval['start']
        end   = interval['end']

        read_start = read.reference_start
        read_end   = read.reference_end

        overlap      = max(0, min(read_end, end) - max(read_start, start))
        overlap_bin  = overlap / (end - start)
        overlap_read = overlap / (read_end - read_start)

        if overlap_bin <= 0.6:
            return None

        if overlap_read > 0.5:
            baitorch_tag = (0, read.infer_read_length() - 1)
        else:
            ref_pos = read.get_reference_positions(full_length=True)
            ref_pos_arr = np.array(
                [p if p is not None else np.nan for p in ref_pos], dtype=float
            )
            valid = np.where((ref_pos_arr >= start) & (ref_pos_arr < end))[0]
            if len(valid) == 0:
                return None
            baitorch_tag = (int(valid[0]), int(valid[-1]))

        # Cap to max_length at baitorch creation time
        if max_length is not None:
            start_tag, end_tag = baitorch_tag
            if end_tag - start_tag + 1 > max_length:
                baitorch_tag = (start_tag, start_tag + max_length - 1)

        is_reverse = read.is_reverse

        mods = read.modified_bases
        meth_passed = []
        for k, v in mods.items():
            if k[0] == 'C' and k[2] == 'm':
                for (pos, qual) in v:
                    if qual > 217 and baitorch_tag[0] <= pos <= baitorch_tag[1]:
                        meth_passed.append(pos - baitorch_tag[0])

        return (baitorch_tag, meth_passed, is_reverse)

    @staticmethod
    def _make_intervals(bam_path, contigs, bin_size):
        bam = pysam.AlignmentFile(bam_path, 'rb')
        lengths = {c: l for c, l in zip(bam.references, bam.lengths) if c in contigs}
        bam.close()

        frames = []
        for c in [c for c in contigs if c in lengths]:
            starts = list(range(0, lengths[c], bin_size))
            ends   = [s + bin_size for s in starts]
            frames.append(pd.DataFrame({'chr': c, 'start': starts, 'end': ends}))

        return pd.concat(frames, ignore_index=True)


class MultiBamDataset(IterableDataset):
    """
    Wraps multiple BamDataset instances. Streams reads with randomized
    bin order across all datasets; read order within each bin is preserved.
    """

    def __init__(self, datasets: list, out_dir, bins = None):
        super().__init__()
        self.datasets = datasets
        self.out_dir = out_dir
        if bins is None:
            self.bins = [
                (ds_idx, key)
                for ds_idx, ds in enumerate(self.datasets)
                for key in ds.bin_keys
            ]
        else:
            self.bins = bins

    def __iter__(self):

        all_bins = list(self.bins)
        random.shuffle(all_bins)

        rank       = int(os.environ.get("RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        all_bins = all_bins[rank :: world_size]

        worker_info = get_worker_info()
        if worker_info is not None:
            all_bins = all_bins[worker_info.id :: worker_info.num_workers]

        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        log_path = os.path.join(self.out_dir, f'iterated_bins_rank{rank}_worker{worker_id}.txt')

        open_bams = {}
        with open(log_path, 'a') as f:
            try:
                for ds_idx, key in all_bins:
                    ds = self.datasets[ds_idx]
                    f.write(ds.bam_path.split('/')[-1] + ' ' + key + "\n")
                    if ds_idx not in open_bams:
                        open_bams[ds_idx] = pysam.AlignmentFile(ds.bam_path, 'rb')
                    bam = open_bams[ds_idx]

                    chr_, start, end = key.split('_')
                    metadata_list, _ = ds._load_bin(key)

                    for read, metadata in zip(bam.fetch(chr_, int(start), int(end)), metadata_list):
                        seq = self.fetch_seq(read, metadata)
                        if seq is not None:
                            yield seq
            finally:
                for bam in open_bams.values():
                    bam.close()

    @staticmethod
    def fetch_seq(read, metadata, max_length=4096):
        if metadata is None or read.query_sequence is None:
            return None
        baitorch_tag, meth_passed, is_reverse = metadata
        seq = list(read.query_sequence[baitorch_tag[0]: baitorch_tag[1] + 1])
        # TODO: rimuovere truncation dopo aver aggiornato training.py a baitorch_v2
        if len(seq) > max_length:
            start = random.randint(0, len(seq) - max_length)
            seq = seq[start: start + max_length]
            meth_passed = [p - start for p in meth_passed if start <= p < start + max_length]
        for i in meth_passed:
            seq[i] = '5mC'
        strand = '-' if is_reverse else '+'
        return [strand] + seq


    def split(self, frac):
        bins = list(self.bins)
        random.shuffle(bins)
        n = int(len(bins) * frac)

        a = MultiBamDataset(self.datasets, self.out_dir, bins=bins[:n])
        b = MultiBamDataset(self.datasets, self.out_dir, bins=bins[n:])

        return a, b


class GenomicTokenizer(PreTrainedTokenizer):
    def __init__(self):
        self.vocab = {"[PAD]": 0, "[MASK]": 1, "[UNK]": 2, "+": 3, "-": 4,
                      "A": 5, "C": 6, "T": 7, "G": 8, "5mC": 9}
        super().__init__(
            pad_token="[PAD]",
            mask_token="[MASK]",
            unk_token="[UNK]",
            additional_special_tokens=["+", "-"]
        )

    def get_vocab(self):
        return self.vocab

    def _tokenize(self, text):
        return list(text.upper())

    def _convert_token_to_id(self, token):
        return self.vocab.get(token, self.vocab["[UNK]"])

    def _convert_id_to_token(self, index):
        return {v: k for k, v in self.vocab.items()}.get(index, "[UNK]")


# ── baitorch preprocessing worker ─────────────────────────────────────────────
def _process_bin(args):
    bam_path, baitorch_dir, bin_id, interval, max_length = args
    bam = pysam.AlignmentFile(bam_path, 'rb')
    try:
        reads_meta = [BamDataset._binparse_segment(read, interval, max_length)
                      for read in bam.fetch(interval['chr'], interval['start'], interval['end'])]
    finally:
        bam.close()
    contained_reads = sum(x is not None for x in reads_meta)
    with open(os.path.join(baitorch_dir, f"{bin_id}.pkl"), 'wb') as f:
        pickle.dump([reads_meta, contained_reads], f)
    return bin_id, contained_reads
