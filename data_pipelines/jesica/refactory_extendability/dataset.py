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

    def __init__(self, bam_path, baitorch_dir, contigs=None, queue_size=30, debug=False, order_func = None):
        super().__init__()
        self.bam_path = bam_path
        self.queue_size = queue_size
        self.debug = debug
        self.order_func = order_func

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

        self.get_baitorch_infos(self.baitorch_dir)
        self.bin_keys = self.baitorch_slices.keys()

        bins = list(self.bin_keys)

        if self.order_func is None:
            random.shuffle(bins)
        else:
            bins = self.order_func(bins)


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
                max_length = int(end) - int(start)
                for read, metadata in zip(bam.fetch(chr_, int(start), int(end)), bin_metadata):
                    seq = self.fetch_seq(read, metadata, max_length)
                    if seq is not None:
                        yield seq
        finally:
            bam.close()
            if self.debug:
                log_f.close()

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
        (start, end), idxs = self.baitorch_slices[key]
        unraveled = self.baitorch_mmap[start:end]

        bin_meta = [unraveled[s:e] for s, e in zip(idxs, idxs[1:])]

        return bin_meta
    
    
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




class MultiBamDataset(IterableDataset):
    """
    Wraps multiple BamDataset instances. Streams reads with randomized
    bin order across all datasets; read order within each bin is preserved.
    """

    def __init__(self, datasets: list, out_dir, bins = None, que_size = 30, debug = False, order_func = None):
        super().__init__()
        self.datasets = datasets
        self.out_dir = out_dir
        self.que_size = que_size
        self.debug = debug
        self.order_func = order_func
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

        if self.order_func is None:
            random.shuffle(all_bins)
        else:
            all_bins = self.order_func(all_bins)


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
                max_length = int(end) - int(start)
                for read, metadata in zip(bam.fetch(chr_, int(start), int(end)), bin_meta):
                    seq = self.fetch_seq(read, metadata, max_length)
                    if seq is not None:
                        yield seq
        finally:
            for bam in open_bams.values():
                bam.close()
            if self.debug:
                log_f.close()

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
