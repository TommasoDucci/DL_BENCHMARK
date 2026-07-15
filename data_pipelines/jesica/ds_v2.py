import os
import random
from concurrent.futures import ProcessPoolExecutor
from transformers import PreTrainedTokenizer
import numpy as np
import pandas as pd
import pysam
from torch.utils.data import IterableDataset, get_worker_info
import threading
import queue
import pickle


class BamDataset(IterableDataset):

    def __init__(self, bam_path, baitorch_dir, contigs=None, queue_size=30, max_read_length=None, debug=False):
        super().__init__()
        self.bam_path = bam_path
        self.queue_size = queue_size
        self.max_read_length = max_read_length
        self.debug = debug

        if contigs is None:
            bam = pysam.AlignmentFile(self.bam_path, 'rb')
            self.contigs = bam.references
            bam.close()
        else:
            self.contigs = contigs

        self.baitorch_dir = baitorch_dir
        self.get_baitorch_infos(baitorch_dir)
        self.bin_keys = self.baitorch_slices.keys()

    def get_baitorch_infos(self, baitorch_dir):
        self.baitorch_mmap = np.load(baitorch_dir + "/" +"baitorch.npy", mmap_mode="r")  
        with open(baitorch_dir + "/" +"baitorch_slices.pkl", "rb") as f:
            self.baitorch_slices = pickle.load(f)

    def __iter__(self):

        if self.baitorch_dir is not None:
            self.get_baitorch_infos(self.baitorch_dir)
            self.bin_keys = self.baitorch_slices.keys()
        else:
            raise RuntimeWarning("Does nothing know but will use to implement fetch without index")

        bins = list(self.bin_keys)
        random.shuffle(bins)

        rank       = int(os.environ.get("RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        bins = bins[rank :: world_size]

        worker_info = get_worker_info()
        worker_id   = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        bins = bins[worker_id :: num_workers]
        q    = queue.Queue(maxsize=max(1, self.queue_size // num_workers))

        def collect_baitorch(bins, q):  
            for key in bins:
                q.put((self._load_bin(key), key))
            q.put(None)

        bouncer_thr = threading.Thread(target=collect_baitorch, daemon=True, # bouncer because it handles the queue ahahah
                                       kwargs={'bins': bins, 'q': q})
        bouncer_thr.start()

        bam = pysam.AlignmentFile(self.bam_path, 'rb')
        if self.debug:
            log_path = os.path.join(self.baitorch_dir, f'iterated_bins_rank{rank}_worker{worker_id}.txt')
            log_f = open(log_path, 'a')
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                bin_metadata, key = item
                if self.debug:
                    log_f.write(key + "\n")
                chr_, start, end = key.split('_')
                for read, metadata in zip(bam.fetch(chr_, int(start), int(end)), bin_metadata):
                    seq = self.fetch_seq(read, metadata, self.max_read_length)
                    if seq is not None:
                        yield seq
        finally:
            bam.close()
            if self.debug:
                log_f.close()

    @staticmethod
    def fetch_seq(read, metadata, max_length):
        if max_length is None:
            max_length = 4096
        
        baitorch_tag, meth_passed, is_reverse =  BamDataset.decode_baitorch_read(metadata)
        if (baitorch_tag[0] < 0) or (read.query_sequence is None):
            return None
        
        seq = list(read.query_sequence[baitorch_tag[0]: baitorch_tag[1] + 1])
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
        (col_start, col_end), idxs = self.baitorch_slices[key]
        unraveled = self.baitorch_mmap[col_start:col_end]

        bin_meta = [unraveled[s:e] for s, e in zip(idxs, idxs[1:])]

        return bin_meta
    
    @staticmethod
    def decode_baitorch_read(read_meta):
        if read_meta[0] == -1:
            tag = [-1,-1]
            is_reverse = -1
            meth = -1
        else:
            tag        = [read_meta[0], read_meta[1]]
            is_reverse = bool(read_meta[2])
            meth       = read_meta[3:][read_meta[3:] >= 0].tolist()
        return tag, meth, is_reverse


    @staticmethod
    def make_baitorch(bam_path, contigs, bin_size, out_dir=None, num_workers=None, min_length_x_bin = 800, report = False):
        bam_stem = os.path.splitext(bam_path)[0]
        baitorch_dir = f"{bam_stem}_baitorch_{bin_size}" if out_dir is None else out_dir
        os.makedirs(baitorch_dir, exist_ok=True)

        intervals = BamDataset._make_intervals(bam_path, contigs, bin_size)
        ids = intervals['chr'] + '_' + intervals['start'].astype(str) + '_' + intervals['end'].astype(str)

        args = [(bam_path, ids[i], row, min_length_x_bin) for i, row in intervals.iterrows()]

        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            results = list(executor.map(_process_bin, args))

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
    
    @staticmethod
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


    @staticmethod
    def _binparse_segment(read, interval, min_length_x_bin):
        start = interval['start']
        end   = interval['end']

        read_start = read.reference_start
        read_end   = read.reference_end

        if read_end is None or read_end == read_start:
            return None

        overlap      = max(0, min(read_end, end) - max(read_start, start))
        overlap_read = overlap / (read_end - read_start)

        #slice read and check on slice length
        if overlap_read > 0.5:
            baitorch_tag = (0, len(read.query_sequence) - 1)
        else: 
            ref_pos = read.get_reference_positions(full_length=True)
            ref_pos_arr = np.array(
                [p if p is not None else np.nan for p in ref_pos], dtype=float
            )
            valid = np.where((ref_pos_arr >= start) & (ref_pos_arr < end))[0]
            if (len(valid) == 0) | (int(valid[-1]) - int(valid[0]) < min_length_x_bin):
                return None
            else:
                baitorch_tag = (int(valid[0]), int(valid[-1]))

        is_reverse = read.is_reverse
        
        ##see where bases are methylated and save in local coordinates their positions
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

    def __init__(self, datasets: list, out_dir, bins = None, que_size = 30, debug = False):
        super().__init__()
        self.datasets = datasets
        self.out_dir = out_dir
        self.que_size = que_size
        self.debug = debug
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
        worker_id   = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        all_bins = all_bins[worker_id :: num_workers]
        q        = queue.Queue(maxsize=max(1, self.que_size // num_workers))

        def collect_baitorch(bins, q):  # bouncer because it handles the queue ahahah
            for ds_idx, key in bins:
                ds = self.datasets[ds_idx]
                q.put((ds._load_bin(key), key, ds_idx))
            q.put(None)

        bouncer_thr = threading.Thread(target=collect_baitorch, daemon=True,
                                       kwargs={'bins': all_bins, 'q': q})
        bouncer_thr.start()

        open_bams = {}
        if self.debug:
            log_path = os.path.join(self.out_dir, f'iterated_bins_rank{rank}_worker{worker_id}.txt')
            log_f = open(log_path, 'a')
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                bin_meta, key, ds_idx = item
                ds = self.datasets[ds_idx]
                if self.debug:
                    log_f.write(ds.bam_path.split('/')[-1] + ' ' + key + "\n")
                if ds_idx not in open_bams:
                    open_bams[ds_idx] = pysam.AlignmentFile(ds.bam_path, 'rb')
                bam = open_bams[ds_idx]
                chr_, start, end = key.split('_')
                for read, metadata in zip(bam.fetch(chr_, int(start), int(end)), bin_meta):
                    seq = self.fetch_seq(read, metadata)
                    if seq is not None:
                        yield seq
        finally:
            for bam in open_bams.values():
                bam.close()
            if self.debug:
                log_f.close()

    @staticmethod
    def fetch_seq(read, metadata, max_length=4096):
        if read.query_sequence is None:
            return None

        baitorch_tag, meth_passed, is_reverse = BamDataset.decode_baitorch_read(metadata)
        if baitorch_tag[0] < 0:
            return None
        seq = list(read.query_sequence[baitorch_tag[0]: baitorch_tag[1] + 1])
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
    bam_path, bin_id, interval, min_length_x_bin = args
    bam = pysam.AlignmentFile(bam_path, 'rb')
    encoded = []
    idxs = [0]
    contained_reads = 0
    try:
        for read in bam.fetch(interval['chr'], interval['start'], interval['end']):
            read_meta = BamDataset._binparse_segment(read, interval, min_length_x_bin)
            enc = encode_read_meta(read_meta)
            encoded.append(enc)
            idxs.append(idxs[-1] + len(enc))
            if read_meta is not None:
                contained_reads += 1
    finally:
        bam.close()

    return bin_id, contained_reads, np.concatenate(encoded), idxs

def encode_read_meta(read_meta):
    if read_meta is None:
        return [-1]
    else:
        tag,meth_pos,is_reverse = read_meta
        encoded = np.full(3 + len(meth_pos), -1, dtype = np.int32)

        encoded[0] = tag[0]
        encoded[1] = tag[1]
        encoded[2] = int(is_reverse)
        encoded[3:3+len(meth_pos)] = meth_pos

    return encoded
