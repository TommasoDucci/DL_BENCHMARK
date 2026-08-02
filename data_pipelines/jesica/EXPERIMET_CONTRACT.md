# Experiment contract

This describes the minimal contract that any custom experiment implementation
(`parse_tag`, `encode_read_meta`, `decode_baitorch_read`, `prepare_seq`) must
respect to stay compatible with the rest of the pipeline (`dataset.py`,
`make_baitorch.py`), and the other attributes

## 1. Encoded read metadata (what lives in `baitorch.npy`)

Each read metadata is encoded as a 1D array of integers (`int32`), variable length:

- **Discarded read**: a single value, `-1`.
- **Kept read**: `[start, end, is_reverse, *extra]`
  - `start`, `end` — the read's `query_sequence` slice indices (`baitorch_tag`)
  - `is_reverse` — `0` or `1`
  - `extra` — anything after index 2 is free for the experiment to define
    (today: local positions of methylated bases)

This is the non-negotiable part of the format: `decode_baitorch_read` and
`prepare_seq` both key off "first value `-1` → discard" and "indices 0/1/2 are
start/end/is_reverse". Only what comes after index 2 is experiment-defined.

The array must stay a flat 1D integer array — `process_bin`/`save_baitorch`
concatenate per-read arrays across a bin (and across bins) using `idxs`
offsets to re-slice later. A different dtype/shape breaks that mechanism. In the 
exemple file provided, the additional values in the array are the coordinates 
in the read corresponding to methylated cytosines.

## 2. `parse_tag(read, tag) -> (baitorch_tag, extra_signal, is_reverse)`

Experiment-defined. Receives `tag` as produced by `bin_read`
(`make_baitorch.py`, not part of the experiment surface): `tag =
(baitorch_tag, is_reverse)` where `baitorch_tag = (start, end)`. Must return a
3-tuple in this exact shape — `encode_read_meta` unpacks it as
`tag, extra_signal, is_reverse = read_meta`. `extra_signal` can be any
list-like of values (today: methylated base positions local to the tag); it
becomes the `extra` part of the encoded array.

## 3. `encode_read_meta(read_meta) -> np.ndarray[int32]`

Experiment-defined. Input is `parse_tag`'s output (or `None` for a discarded
read). Must produce the array shape described in §1.

## 4. `decode_baitorch_read(read_meta) -> (tag, extra_signal, is_reverse)`

Experiment-defined, must be the exact inverse of `encode_read_meta`. Input is
one read's slice of `baitorch.npy` (raw int array, still encoded).

## 5. `prepare_seq(read, metadata, max_length) -> Any | None`

Experiment-defined. `metadata` is one read's raw encoded slice (passed
through `decode_baitorch_read` internally, typically by calling it inside
`prepare_seq`). Must return `None` for a discarded/invalid read; otherwise
the output format is entirely up to the experiment — it just needs to match
whatever tokenizer/collate step consumes it downstream. Today's reference
implementation returns a list of single-character tokens prefixed with the
strand token (`[strand_token, *seq_tokens]`) to feed `GenomicTokenizer`, but
that shape is part of that specific experiment, not part of this contract. In 
the example files, the "C" character is modified as "5mC" if methylated.

## 6. `bin_lengths`

Either a number or a list of tuples. If a number, all bins have the same
length. If a list of tuples, each tuple is `(proportion, size)`, and bins are
generated in the given sizes according to the given proportions (proportions
must add up to 1).

## 7. `experiment_name`

A string identifying the experiment, used by the save functions
(`save_baitorch` and friends) to tag/namespace the baitorch files on disk —
so that baitorches produced by different experiments (different
`encode_read_meta`/`parse_tag`/`bin_lengths`, etc.) don't get mixed up or
silently overwritten by one another.

## 8. `order_func(bins: list[str], bin_lengths) -> list[str]` (default `None`)

Receives bin ids in the format `chr_start_end` (`BamDataset`) or
`BAM_name_chr_start_end` (`MultiBamDataset`), plus `bin_lengths` (the same
value described in §6, i.e. the list of `(proportion, size)` tuples the
experiment was generated with — the function extracts the sizes it needs from
it); it can be used to enforce an order in the shuffling, e.g. randomly
shuffling while keeping bins grouped by increasing length — useful if
`bin_lengths` is passed as a list of tuples. If not passed, bins are shuffled
completely randomly. It can be useful for tasks of curriculum learning, since
the strided sharding between workers used in the `__iter__` method of the
dataset maintains the global ordering. In the example file, the ascending and
descending ordering functions are already present and ready to use.

## 9. `func_args` (default `None`)

An optional `Experiment_args` instance (see `experiment_dataclass.py`) used to
bind extra keyword arguments to the hook functions above, without changing
their call sites in `dataset.py`/`make_baitorch.py`. It has one optional
`SimpleNamespace` field per hook (`parse_tag_args`, `encode_read_meta_args`,
`decode_baitorch_read_args`, `prepare_seq_args`, `order_func_args`); whichever
ones are set get merged into their corresponding hook via
`functools.partial` in `Experiment.__post_init__`, so e.g.
`Experiment_args(parse_tag_args=SimpleNamespace(qual_threshold=200))` turns
`self.parse_tag` into a version of `parse_tag` with `qual_threshold=200`
already bound — callers keep invoking it with the plain `parse_tag(read,
tag)` signature. Hooks left with `None` in `func_args` are used as-is, with
no extra arguments bound.
