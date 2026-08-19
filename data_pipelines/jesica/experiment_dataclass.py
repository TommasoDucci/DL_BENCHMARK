from dataclasses import dataclass
from types import SimpleNamespace
from functools import partial
from typing import Callable


@dataclass
class Experiment_args:
    parse_tag_args : SimpleNamespace | None = None
    encode_read_meta_args : SimpleNamespace | None = None
    decode_baitorch_read_args : SimpleNamespace | None = None
    prepare_seq_args : SimpleNamespace | None = None
    order_func_args : SimpleNamespace | None = None

@dataclass
class Experiment:
    parse_tag : Callable
    encode_read_meta : Callable
    decode_baitorch_read : Callable
    prepare_seq : Callable
    bin_lengths : str | list
    experiment_name : str
    order_func : Callable | None = None
    func_args : Experiment_args | None = None

    def __post_init__(self):

        if self.func_args is not None:
            if self.func_args.parse_tag_args is not None:
                self.parse_tag = partial(self.parse_tag,**vars(self.func_args.parse_tag_args))

            if self.func_args.encode_read_meta_args is not None:
                self.encode_read_meta = partial(self.encode_read_meta,**vars(self.func_args.encode_read_meta_args))

            if self.func_args.decode_baitorch_read_args is not None:
                self.decode_baitorch_read = partial(self.decode_baitorch_read, **vars(self.func_args.decode_baitorch_read_args))

            if self.func_args.prepare_seq_args is not None:
                self.prepare_seq = partial(self.prepare_seq, **vars(self.func_args.prepare_seq_args))

            if self.func_args.order_func_args is not None:
                self.order_func = partial(self.order_func, **vars(self.func_args.order_func_args))