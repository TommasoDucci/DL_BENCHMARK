# Known issues — env `dl_benchmark`

Problemi noti nell'env `dl_benchmark` (Leonardo, Python 3.11.15, torch 2.6.0+cu124).
Non bloccano la data pipeline (`bam_to_jsonl.py` → `preprocess_data.py`, vedi
`data_pipelines/savanna/PIPELINE.md`), che non importa nessuno dei due moduli.
Da risolvere solo se serve training reale con Savanna.

## transformer_engine: crash all'import (`libnvrtc` non trovata)

`import transformer_engine` fallisce con:

```
subprocess.CalledProcessError: Command 'ldconfig -p | grep 'libnvrtc'' returned non-zero exit status 1.
```

**Causa**: `transformer_engine/common/__init__.py` (v1.13.0) localizza `libnvrtc` tramite
`ldconfig -p | grep libnvrtc`, cioè cercando nella cache di sistema di `ldconfig`. La libreria
installata da conda-forge/pip in un env isolato non è registrata in quella cache (serve `ldconfig`
con permessi di root per aggiornarla), quindi il grep fallisce e solleva `CalledProcessError`.

`savanna/lazy_imports.py` ha un context manager (`transformer_engine_on_import`) pensato per
patchare questo, ma si applica solo se `transformer_engine.__version__.startswith("1.10.0")` —
con la 1.13.0 installata (pin di `requirements-torch.txt`) il workaround non scatta mai.

## causal_conv1d: `GLIBC_2.32' not found`

`import causal_conv1d` fallisce con:

```
ImportError: /lib64/libc.so.6: version `GLIBC_2.32' not found (required by .../causal_conv1d_cuda.cpython-311-x86_64-linux-gnu.so)
```

**Causa**: la wheel precompilata scaricata da pip (`causal_conv1d-1.6.2.post1-cp311-cp311-linux_x86_64.whl`,
tag generico `linux_x86_64` invece di un tag `manylinux`) è stata compilata su un sistema con
GLIBC >= 2.32. Il nodo Leonardo ha GLIBC 2.28 (`ldd --version`), quindi il binario non è caricabile.

**Fix quando servirà**: ricompilare da sorgente come fatto per flash-attn, forzando pip a ignorare
la wheel in cache:

```bash
micromamba activate dl_benchmark
MAX_JOBS=1 NVCC_THREADS=1 pip install --no-build-isolation --no-binary causal-conv1d causal-conv1d
```
