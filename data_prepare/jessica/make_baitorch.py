import sys
sys.path.append("/leonardo/home/userexternal/tducci00/DL_BENCHMARK/data_pipelines/jesica")
from ds_v2 import BamDataset
import pysam
import argparse


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--bam_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=False, default=None)
    parser.add_argument("--contigs", type=str, required=False)
    parser.add_argument("--bin_size", type=int, default=4096)
    parser.add_argument("--min_length_x_bin", type=int, default=800)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--report", action='store_true')
    args = parser.parse_args()

    bam = pysam.AlignmentFile(args.bam_path, 'rb')
    if args.contigs == 'canon':
        contigs = ['chr' + str(i) for i in range(1, 23)]
    elif args.contigs is None:
        contigs = list(bam.references)
    else:
        contigs = args.contigs.split(',')
    bam.close()

    baitorch_dir, bin_keys, encodes_dict, ids = BamDataset.make_baitorch(
        args.bam_path, contigs, args.bin_size,
        out_dir=args.out_dir, num_workers=args.workers,
        min_length_x_bin=args.min_length_x_bin, report=args.report
    )

    BamDataset.save_baitorch(baitorch_dir, encodes_dict, ids)

    print(f"baitorch salvato in {baitorch_dir} ({len(bin_keys)} bins)")
