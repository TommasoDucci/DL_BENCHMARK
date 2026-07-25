import random
import numpy as np

@staticmethod
def binparse_segment(read, interval, min_length_x_bin):
    start = interval['start']
    end   = interval['end']

    read_start = read.reference_start
    read_end   = read.reference_end

    if read_end is None or read_end == read_start:
        return None

    overlap      = max(0, min(read_end, end) - max(read_start, start))
    overlap_read = overlap / (read_end - read_start)

    #slice read and check on slice length
    # punto 1: soglia di overlap che decide se tenere l'intera read invece di
    # tagliarla sull'intervallo — scelta sperimentale, non un vincolo del formato dati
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
                # punto 2: soglia di qualità sopra la quale una base metilata è
                # considerata "passata" — scelta sperimentale, dipende da cosa
                # encode_read_meta si aspetta di trovare in meth_passed
                if qual > 217 and baitorch_tag[0] <= pos <= baitorch_tag[1]:
                    meth_passed.append(pos - baitorch_tag[0])

    return (baitorch_tag, meth_passed, is_reverse)

@staticmethod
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


#anche order func e bin lengths se messe qui davvero consentono la completa personalizzazione dell'esperimento
