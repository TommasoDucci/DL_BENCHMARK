import random
import numpy as np
from itertools import chain

def parse_tag(read, tag):
    baitorch_tag, is_reverse = tag
    meth_passed = []
    for k, v in read.modified_bases.items():
        if k[0] == 'C' and k[2] == 'm':
            for (pos, qual) in v:
                # punto 2: soglia di qualità — scelta sperimentale
                if qual > 217 and baitorch_tag[0] <= pos <= baitorch_tag[1]:
                    meth_passed.append(pos - baitorch_tag[0])
    return (baitorch_tag, meth_passed, is_reverse)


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


def prepare_seq(read, metadata, max_length):

    baitorch_tag, meth_passed, is_reverse =  decode_baitorch_read(metadata)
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

def order_func_ascending(bins,bin_lengths): 
    lengths = np.zeros(len(bins))
    ref_lengths = [bin_length[-1] for bin_length in bin_lengths]

    for i in range(len(lengths)):
        lengths[i] = int(bins[i].split('_')[-1]) - int(bins[i].split('_')[-2])

    order = np.argsort(lengths)

    ordered_bins = [bins[o] for o in order]
    lengths = lengths[order]

    shuffled_bins = []
    ref_lengths = [0] + ref_lengths
    for i,l in enumerate(ref_lengths):
        if l == 0:
            continue
        else:
            selected_bins = [b for b, length in zip(ordered_bins, lengths) if (length <= l) and (length > ref_lengths[i-1])]

        random.shuffle(selected_bins)
        shuffled_bins.append(selected_bins)

    shuffled_bins = list(chain.from_iterable(shuffled_bins))

    return shuffled_bins

def order_func_descending(bins,bin_lengths): 
    lengths = np.zeros(len(bins))
    ref_lengths = [bin_length[-1] for bin_length in bin_lengths]

    for i in range(len(lengths)):
        lengths[i] = int(bins[i].split('_')[-1]) - int(bins[i].split('_')[-2])

    order = np.argsort(lengths, descending = True)

    ordered_bins = [bins[o] for o in order]
    lengths = lengths[order]

    shuffled_bins = []
    ref_lengths = [0] + ref_lengths
    for i,l in enumerate(ref_lengths):
        if l == 0:
            continue
        else:
            selected_bins = [b for b, length in zip(ordered_bins, lengths) if (length <= l) and (length > ref_lengths[i-1])]

        random.shuffle(selected_bins)
        shuffled_bins.append(selected_bins)

    shuffled_bins = list(chain.from_iterable(shuffled_bins))

    return shuffled_bins

