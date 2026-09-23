import os
import sys

sys.path.append('/leonardo/home/userexternal/tducci00/DL_BENCHMARK')

from utils.trainer import Trainer, SchedulerWithWarmUp, train_savanna
from utils.ntv3_blocks import NucleotideTransformer3
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.distributed as dist
from argparse import ArgumentParser
from types import SimpleNamespace
sys.path.append('/leonardo/home/userexternal/tducci00/DL_BENCHMARK/utils/DS-Analyzer/tool')
sys.path.append('/leonardo/home/userexternal/tducci00/DL_BENCHMARK/data_pipelines/Jessica_fetcher')
sys.path.append('/leonardo/home/userexternal/tducci00/DL_BENCHMARK/data_pipelines/savanna/savanna_repo')
from savanna import mpu
from dataset import BamDataset, MultiBamDataset, GenomicTokenizer
from experiment_dataclass import Experiment
from nanopore_methylation_experiment import parse_tag, encode_read_meta, decode_baitorch_read, prepare_seq, order_func_ascending
from profiler_utils import DataStallProfiler
from savanna.data.data_utils import build_the_dataset
from savanna.tokenizer.tokenizer import GenomicCharTokenizer
import glob

if __name__ == '__main__':

    def parse_args():
        parser = ArgumentParser()
    
        parser.add_argument("--local_rank", type=int, default=0, help='indice del processo lanciato (0..nproc_per_node-1)')
        parser.add_argument("--nnodes", type=int, default=1)
        parser.add_argument("--node_rank", type=int, default=0)
        parser.add_argument("--batch-size", dest="batch_size", type=int, required=True)
        parser.add_argument("--workers", type=int, default=4)
        parser.add_argument("--classes", type=int, default=1000, help='non ti serve ma va accettato')
        parser.add_argument("--num_minibatches", type=int, required=True, 
                            help='Run1 (synthetic): valore = args.num_minibatches. Run2/Run3: valore = args.num_minibatches*2') #perché include il warmup di 5 scartato dal profiler
        parser.add_argument("--arch", type=str, default="ntv3")                                                                 #quindi raddoppiano per avere margine
        parser.add_argument("--epochs", type=int, default=1)
        parser.add_argument("--synthetic", action="store_true")
        parser.add_argument("--suffix", type=str, default=None)   # richiesto da DataStallProfiler, non passato da harness.py
        parser.add_argument("--profile", action="store_true")
        parser.add_argument("--logging", action="store_true")
        parser.add_argument("--dataset",type=str,default=None)
        parser.add_argument("--data_pipeline",type=str,default=None)
        parser.add_argument("--outdir_logs", type=str, default=None)
        args = parser.parse_args()
        args.world_size = int(os.environ.get("WORLD_SIZE", 1))

        return args
    

    def get_bam_dataset(dataset_path, outdir):
        contigs = ['chr' + str(x) for x in range(1, 23)]
        experiment = Experiment(parse_tag=parse_tag,
                                encode_read_meta=encode_read_meta,
                                decode_baitorch_read=decode_baitorch_read,
                                prepare_seq=prepare_seq,
                                bin_lengths=4096,
                                experiment_name='4096_benchmark',
                                order_func=order_func_ascending)

        if os.path.isdir(dataset_path):
            # dataset_path = cartella dei baitorch (una sottocartella per sample, es.
            # baitorchs_for_benchmark/<SAMPLE>/), i BAM grezzi vivono altrove sotto GIAB/basecalled
            baitorch_dirs = sorted(glob.glob(dataset_path + '/*'))
            samples = [os.path.basename(d) for d in baitorch_dirs]
            bams_main_dir = '/leonardo_scratch/large/userexternal/tducci00/nanopore_ds/GIAB/basecalled'
            bams = [glob.glob(f'{bams_main_dir}/{s}/unmerged/SUP/*bam')[0] for s in samples]
        elif type(dataset_path)==list:
            bams = [b for b in dataset_path]
            baitorch_dirs = [os.path.dirname(b) for b in dataset_path]
        bam_ds_list = [BamDataset(bam_path=b, baitorch_dir=baitorch_dirs[i],
                                   contigs=contigs, experiment=experiment) for i,b in enumerate(bams)]
        ds = MultiBamDataset(datasets=bam_ds_list, out_dir_logs=outdir, experiment=experiment)

        return ds
    
    def get_savanna_dataset(data_prefix,batch_size,num_mini_batches):
        ds = build_the_dataset(
                data_prefix=data_prefix,
                name="bench",
                data_impl="mmap",
                num_samples=num_mini_batches * batch_size,
                seq_length=4096,
                seed=42,
                skip_warmup=True,
                # ogni read è già paddata a 4096 in bam_to_jsonl.py: senza questo,
                # SequenceDataset concatena documenti/read adiacenti per riempire seq_length
                enforce_sample_length=4096,
                )

        return ds
    
    def init_savanna_and_trainer(args,trainer_args):

        if int(os.environ.get("RANK", -1)) != -1:

            trainer = Trainer(config=trainer_args.config, model=trainer_args.model, dataset=None,
                              tokenizer=trainer_args.tokenizer,
                              optimizer=trainer_args.optimizer,
                              scheduler=trainer_args.scheduler,
                              profiler=trainer_args.profiler)
            mpu.initialize_model_parallel(model_parallel_size=1,pipe_parallel_size=1,
                                          context_parallel_size=1, data_parallel_size=trainer.world_size)
            ds_train = get_savanna_dataset(args.dataset,args.batch_size,args.num_minibatches)
            trainer.dataset = ds_train

        else:
            os.environ.setdefault("MASTER_ADDR", "localhost")
            os.environ.setdefault("MASTER_PORT", "29500")

            dist.init_process_group(backend="nccl", rank=0, world_size=1)
            mpu.initialize_model_parallel(
                model_parallel_size=1,
                pipe_parallel_size=1,
                context_parallel_size=1,
                data_parallel_size=1,
            )
            ds_train = get_savanna_dataset(args.dataset,args.batch_size,args.num_minibatches)
            trainer = Trainer(config=trainer_args.config, model=trainer_args.model, dataset=ds_train,
                              tokenizer=trainer_args.tokenizer,
                              optimizer=trainer_args.optimizer,
                              scheduler=trainer_args.scheduler,
                              profiler=trainer_args.profiler)

        return trainer
    
    args = parse_args()

    tokenizer = GenomicTokenizer()
    Jesica = NucleotideTransformer3(token_space_dim = 10, embed_dim = 768, n_downsamples = 7, 
                                    n_stacks = 6, n_heads = 12, key_size = 64, 
                                    ffn_embed_dim = 3072, pad_token = tokenizer.pad_token_id)
    model = Jesica
    profile = args.profile
    logging = args.logging
    
    #instance DataStallProfiler
    if profile:
        profiler_args = SimpleNamespace(**{'suffix' : args.suffix, 'local_rank' : args.local_rank, 'synthetic' : args.synthetic,
                                           'num_minibatches' : args.num_minibatches, 'world_size' : args.world_size,
                                           'batch_size' : args.batch_size})
        profiler = DataStallProfiler(profiler_args)
    else:
        profiler = None
    
    if args.synthetic:
        optim = AdamW(
        model.parameters(),
        lr=1e-4,
        betas=(0.9, 0.98),
        weight_decay=0.03
        )
        scheduler = SchedulerWithWarmUp(warmup_steps=20000, lr_target=4e-4, scheduler=CosineAnnealingLR(eta_min=2e-4, optimizer=optim, T_max=50000))
        tokenizer = GenomicCharTokenizer()
        mlm_args = {'return_tensors' : 'pt'}


        trainer_configs = {'device' : 'cuda', 'num_workers' : 4, 'seed' : 42, 'compile' : False, 'grad_clip' : 1, 'mlm_args' : mlm_args}
        trainer = Trainer(config=trainer_configs, model=model, dataset=None, tokenizer=tokenizer, 
                      optimizer=optim, scheduler=scheduler, profiler=profiler)
        trainer.synthetic_run(args.batch_size, num_steps=args.num_minibatches)
    else: 
        optim = AdamW(
        model.parameters(),
        lr=1e-4,
        betas=(0.9, 0.98),
        weight_decay=0.03
        )
        scheduler = SchedulerWithWarmUp(warmup_steps=20000, lr_target=4e-4, scheduler=CosineAnnealingLR(eta_min=2e-4, optimizer=optim, T_max=50000))
        mlm_args = {'return_tensors' : 'pt'}


        trainer_configs = {'device' : 'cuda', 'num_workers' : args.workers, 'seed' : 42, 'compile' : False, 'grad_clip' : 1, 'mlm_args' : mlm_args}

        if args.data_pipeline == 'jesica':
            logs_jesica_dir = args.outdir_logs + "/logs_jesica"
            os.makedirs(logs_jesica_dir, exist_ok = True)
            out_dir = logs_jesica_dir
            ds = get_bam_dataset(args.dataset, args.outdir_logs)
            ds_train, ds_test = ds.split(0.9)
            tokenizer = GenomicTokenizer()

            trainer = Trainer(config=trainer_configs, model=model, dataset=ds_train, tokenizer=tokenizer, 
                      optimizer=optim, scheduler=scheduler, profiler=profiler)
            trainer.train(batch_size=args.batch_size, num_steps=args.num_minibatches, save_interval=None, out_dir=out_dir,
                    eval_interval=None, logging=logging)
        
        elif args.data_pipeline == 'savanna':
            logs_savanna_dir = args.outdir_logs + "/logs_savanna"
            os.makedirs(logs_savanna_dir, exist_ok = True)
            out_dir = logs_savanna_dir
            tokenizer = GenomicCharTokenizer()

            trainer_args = SimpleNamespace(config=trainer_configs, model=model, tokenizer=tokenizer, 
                      optimizer=optim, scheduler=scheduler, profiler=profiler)
            
            trainer = init_savanna_and_trainer(args, trainer_args)

            train_savanna(trainer, profile, batch_size=args.batch_size,
                  num_steps = args.num_minibatches, grad_accum_steps=1, save_interval=None,
                  out_dir=out_dir, use_wandb=False, project_name=None,logging = logging)
        
        