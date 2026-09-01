import os
import random
from transformers import PreTrainedTokenizer
import numpy as np
import pysam
from torch.utils.data import IterableDataset, get_worker_info
import threading
import queue
import pickle
from experiment_dataclass import Experiment

class BamDataset(IterableDataset):

    def __init__(self, bam_path, baitorch_dir, experiment : Experiment,contigs=None, queue_size=30, debug=False, out_dir_logs = None, bins = None):
        super().__init__()
        self.bam_path = bam_path
        self.queue_size = queue_size
        self.debug = debug
        self.experiment = experiment

        if contigs is None:
            bam = pysam.AlignmentFile(self.bam_path, 'rb')
            self.contigs = bam.references
            bam.close()
        else:
            self.contigs = contigs

        self.baitorch_dir = baitorch_dir
        self._get_baitorch_infos(baitorch_dir)
        self.bin_keys = list(self.baitorch_slices.keys()) if bins is None else bins

        if debug and out_dir_logs is None:
            self.out_dir_logs = baitorch_dir
        elif debug and out_dir_logs is not None:
            self.out_dir_logs = out_dir_logs

    def _get_baitorch_infos(self, baitorch_dir):
        prefix = os.path.join(baitorch_dir,self.experiment.experiment_name)
        self.baitorch_mmap = np.load(prefix + "_baitorch.npy", mmap_mode="r")  
        with open(prefix + "_baitorch_slices.pkl", "rb") as f:
            self.baitorch_slices = pickle.load(f)

    def __iter__(self):

        bins = list(self.bin_keys)

        if self.experiment.order_func is None:
            random.shuffle(bins)
        else:
            bins = self.experiment.order_func(bins, self.experiment.bin_lengths)


        rank       = int(os.environ.get("RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        bins = bins[rank :: world_size]

        worker_info = get_worker_info()
        worker_id   = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        # -1 core reserved for python-side work (bouncer + fetch-loop/prepare_seq, GIL-bound anyway);
        # pysam internally does hts_set_threads(threads - 1), so this doubles as margin for that offset
        cores_for_fetching = len(os.sched_getaffinity(0)) - 1

        bins = bins[worker_id :: num_workers]
        q    = queue.Queue(maxsize=max(1, self.queue_size // num_workers))

        def collect_baitorch(bins, q):  
            for key in bins:
                q.put((self._load_bin(key), key))
            q.put(None)

        bouncer_thr = threading.Thread(target=collect_baitorch, daemon=True, # bouncer because it handles the queue ahahah
                                       kwargs={'bins': bins, 'q': q})
        bouncer_thr.start()

        bam = pysam.AlignmentFile(self.bam_path, 'rb', threads = cores_for_fetching)
        if self.debug:
            prefix = os.path.join(self.out_dir_logs,self.experiment.experiment_name)
            log_path = prefix + '_' + f'iterated_bins_rank{rank}_worker{worker_id}.txt'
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
                    seq = self.experiment.prepare_seq(read, metadata, max_length)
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

        a = BamDataset(self.bam_path, baitorch_dir=self.baitorch_dir, experiment=self.experiment,
                        contigs=self.contigs, queue_size=self.queue_size, debug=self.debug,
                        out_dir_logs=getattr(self, 'out_dir_logs', None), bins=bins[:n])
        b = BamDataset(self.bam_path, baitorch_dir=self.baitorch_dir, experiment=self.experiment,
                        contigs=self.contigs, queue_size=self.queue_size, debug=self.debug,
                        out_dir_logs=getattr(self, 'out_dir_logs', None), bins=bins[n:])

        return a, b

    def _load_bin(self, key):
        (start, end), idxs = self.baitorch_slices[key]
        unraveled = self.baitorch_mmap[start:end]

        bin_meta = [unraveled[s:e] for s, e in zip(idxs, idxs[1:])]

        return bin_meta



class MultiBamDataset(IterableDataset):
    """
    Wraps multiple BamDataset instances. Streams reads with randomized
    bin order across all datasets; read order within each bin is preserved.
    """

    def __init__(self, datasets: list, experiment : Experiment, bins = None, que_size = 30, debug = False, out_dir_logs = None):
        super().__init__()
        self.datasets = datasets
        self.out_dir_logs = out_dir_logs
        self.que_size = que_size
        self.debug = debug
        self.experiment = experiment
        if bins is None:
            self.bins = [
                (ds_idx, key)
                for ds_idx, ds in enumerate(self.datasets)
                for key in ds.bin_keys
            ]
        else:
            self.bins = bins

    def reweight(self,covs, proportions):
        covs = [c/max(covs) for c in covs]
        prop_corrected = np.array(proportions) * np.array(covs)
        prop_corrected = prop_corrected / prop_corrected.sum()

        n_bins = np.array([len(ds.bin_keys) for ds in self.datasets])

        tot_bins = np.floor((n_bins / prop_corrected).min())
        selected_n_bins = np.floor(prop_corrected * tot_bins)

        used_bins_pct = round((tot_bins/np.sum(n_bins)) * 100,2)
        print("To satisfy proportions, used " + str(used_bins_pct) +"% of total bins")

        selected_bins = []
        for i,ds in enumerate(self.datasets):
            bin_ids = list(ds.bin_keys) if not isinstance(ds.bin_keys,list) else ds.bin_keys
            sel_bins = np.random.choice(bin_ids, size=int(selected_n_bins[i]), replace=False)
            selected_bins.extend((i, s_b) for s_b in sel_bins)

        self.bins = selected_bins


    def __iter__(self):

        all_bins = list(self.bins)

        if self.experiment.order_func is None:
            random.shuffle(all_bins)
        else:
            flat = [os.path.basename(self.datasets[i].bam_path) + '_' + key for i, key in all_bins]
            ordered = self.experiment.order_func(flat, self.experiment.bin_lengths)
            lookup = {}
            for f, tup in zip(flat, all_bins):
                lookup.setdefault(f, []).append(tup)
            all_bins = [lookup[f].pop(0) for f in ordered]


        rank       = int(os.environ.get("RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        all_bins = all_bins[rank :: world_size]

        worker_info = get_worker_info()
        worker_id   = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        # -1 core reserved for python-side work (bouncer + fetch-loop/prepare_seq, GIL-bound anyway);
        # pysam internally does hts_set_threads(threads - 1), so this doubles as margin for that offset
        cores_for_fetching = len(os.sched_getaffinity(0)) - 1
        threads_per_bam = max(1, cores_for_fetching // len(self.datasets))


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
            prefix = os.path.join(self.out_dir_logs,self.experiment.experiment_name)
            log_path = prefix + '_' + f'iterated_bins_rank{rank}_worker{worker_id}.txt'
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
                    open_bams[ds_idx] = pysam.AlignmentFile(ds.bam_path, 'rb', threads = threads_per_bam)
                bam = open_bams[ds_idx]
                chr_, start, end = key.split('_')
                max_length = int(end) - int(start)
                for read, metadata in zip(bam.fetch(chr_, int(start), int(end)), bin_meta):
                    seq = self.experiment.prepare_seq(read, metadata, max_length)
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

        a = MultiBamDataset(self.datasets, experiment=self.experiment, bins=bins[:n], out_dir_logs=self.out_dir_logs)
        b = MultiBamDataset(self.datasets, experiment=self.experiment, bins=bins[n:], out_dir_logs=self.out_dir_logs)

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
