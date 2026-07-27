from dataclasses import dataclass

@dataclass
class Experiment:
    parse_tag : callable
    encode_read_meta : callable
    decode_reads_meta : callable
    prepare_seq : callable
    order_func : callable | None
    bin_lengths : str | list
    experiment_name : str