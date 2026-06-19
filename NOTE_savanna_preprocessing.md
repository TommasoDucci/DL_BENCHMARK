# Savanna preprocessing — stato e modifiche da fare

## Pipeline completa

```
BAM  →  bam_to_jsonl.py  →  reads.jsonl  →  preprocess_data.py  →  .bin + .idx  →  MMapIndexedDataset
```

---

## 1. `data_prepare/bam_to_jsonl.py` — stato attuale

Fa già:
- parsing argomenti (bam_path, contigs, meth)
- costruzione intervalli genomici via `BamDataset._make_intervals`
- `get_train_sequence`: estrae sequenza + strand prefix + sostituisce 5mC (rappresentazione query_sequence, vedi nota in JESICA/TODO.md)

**Bug e cose mancanti da fixare:**

### a) `contigs is 'canon'` → usare `==`
```python
# riga 24 — 'is' confronta identità, non valore
if contigs == 'canon':
```

### b) `bam` non è aperto quando si itera
Il file BAM viene aperto solo nel branch `elif contigs is None` (riga 27), ma poi si usa `bam.fetch(...)` nel loop a riga 60. Aprirlo esplicitamente prima del loop:
```python
bam = pysam.AlignmentFile(bam_path, 'rb')
```

### c) `intervals` è un DataFrame — iterare con `.iterrows()`
`BamDataset._make_intervals` restituisce un `pd.DataFrame`. Il loop a riga 58 deve essere:
```python
for _, interval in intervals.iterrows():
    for read in bam.fetch(interval['chr'], interval['start'], interval['end']):
        ...
```

### d) `--meth` con `type=bool` non funziona come ci si aspetta
Con argparse, `--meth True` viene passato come stringa `"True"`, non come bool. Usare `action='store_true'`:
```python
parser.add_argument("--meth", action='store_true')
```

### e) output JSONL non scritto — le righe 63-65 sono pseudocodice da integrare
Il TOKEN_MAP e la scrittura su file vanno messi dentro il loop. Aprire il file di output e scrivere:
```python
TOKEN_MAP = {'5mC': 'm', '+': '+', '-': '-', 'A': 'A', 'C': 'C', 'T': 'T', 'G': 'G'}

parser.add_argument("--out", type=str, required=True)
# ...
with open(args.out, 'w') as f:
    for _, interval in intervals.iterrows():
        for read in bam.fetch(interval['chr'], interval['start'], interval['end']):
            seq = get_train_sequence(read, meth)
            if seq is None:
                continue
            text = "".join(TOKEN_MAP[t] for t in seq)
            f.write(json.dumps({"text": text}) + "\n")
```

### f) `get_train_sequence` non filtra le reads invalide
Aggiungere controllo su `query_sequence is None` (reads unmapped):
```python
if read.query_sequence is None:
    return None
```
e gestire il `None` nel loop.

---

## 2. `savanna/tools/preprocess_data.py` — problema lm_dataformat

`preprocess_data.py` usa `lm_dataformat` per leggere il JSONL. Se la libreria non è installabile, sostituire la funzione `yield_from_files` (righe 144-160) con:

```python
def yield_from_files(fnames: list, semaphore):
    for fname in fnames:
        with open(fname) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                text = json.loads(line).get("text", "")
                if text:
                    semaphore.acquire()
                    yield text
```

Aggiungere `import json` in cima al file (già presente nella stdlib, non serve installare nulla).

---

## 3. Tokenizer da usare con preprocess_data.py

Usare `CharLevelTokenizer` (nessun vocab file richiesto). Ogni carattere della stringa = 1 token via `np.fromstring(text, dtype=np.uint8)`.

Il TOKEN_MAP in `bam_to_jsonl.py` mappa `5mC → m` (1 char) per compatibilità.

Comando:
```bash
python savanna/tools/preprocess_data.py \
    --input data_prepare/reads.jsonl \
    --output-prefix data_prepare/nanopore \
    --tokenizer-type CharLevelTokenizer \
    --dataset-impl mmap \
    --workers 8
```
