# Estendibilità di BamDataset via hook — strategia proposta

## Problema

`BamDataset` (`ds_v2.py`) ha un'ossatura stabile e generale (indicizzazione dei bin
genomici, thread di prefetch dei metadati baitorch, sharding rank/worker, fetch dal
BAM via pysam, yield delle sequenze) e un piccolo numero di funzioni che invece
codificano scelte *sperimentali* specifiche:

- `_binparse_segment` — come si taglia/filtra una read rispetto a un bin (criteri di
  overlap, soglie di lunghezza minima).
- `encode_read_meta` / `decode_baitorch_read` — il formato di codifica compatta dei
  metadati per read nel baitorch (oggi: tag di taglio, strand, posizioni metilate).
- `fetch_seq` — come si costruisce la sequenza finale a partire da read + metadati
  (oggi: crop, marcatura 5mC, prefisso di strand).

Cambiare uno di questi pezzi permette di definire un esperimento diverso (altro
segnale epigenetico, altra codifica dei metadati, altra logica di crop/filtro) senza
toccare il resto: threading del prefetch, sharding DDP/worker, apertura e fetch del
BAM restano identici. Sono, di fatto, gli unici gradi di libertà "sperimentali" della
pipeline.

## Perché è un buon punto da isolare

Sono già `@staticmethod`, quindi non dipendono da stato d'istanza — sono a tutti gli
effetti funzioni pure con un contratto di I/O ben definito (tipi in ingresso e in
uscita fissi, indipendenti dall'implementazione). Questo è precisamente la condizione
che rende sicuro renderle sostituibili: chi fornisce un'implementazione alternativa
deve solo rispettare la stessa firma, non capire i dettagli interni di `__iter__`.

## Opzioni scartate

**File da copiare e modificare, import scelto a runtime.** Ogni esperimento
diventerebbe un file quasi identico a `ds_v2.py` con 3-4 righe diverse. Nessuna
garanzia statica che la copia rispetti il contratto (lo scopri solo a runtime, magari
dopo ore di training). Con N esperimenti si hanno N copie dell'ossatura: un fix o
miglioramento a `__iter__` va riportato a mano su tutte, terreno fertile per drift
silenzioso.

**Classe che wrappa le funzioni come metodi.** Meglio della copia di file, ma se le
"strategie" diventano metodi con `self` su una classe unica si rischia di accoppiarle
tra loro (stato condiviso implicito) senza che serva — non riflette il fatto che sono
scelte indipendenti l'una dall'altra.

## Soluzione proposta: oggetto di hook iniettato nel dataset

Un piccolo contenitore (dataclass) che raccoglie i punti di estensione, con default
pari all'implementazione attuale:

```python
from dataclasses import dataclass, field
from typing import Callable

@dataclass
class ExperimentHooks:
    binparse_segment: Callable = BamDataset._binparse_segment
    encode_read_meta: Callable = staticmethod(encode_read_meta)
    decode_baitorch_read: Callable = BamDataset.decode_baitorch_read
    fetch_seq: Callable = BamDataset.fetch_seq
```

`BamDataset.__init__` accetta `hooks: ExperimentHooks = ExperimentHooks()` e le
chiamate interne passano da `self.hooks.fetch_seq(...)` invece che dalla funzione
statica fissa. Un esperimento diventa un modulo minimale che definisce solo le
funzioni che vuole cambiare, con la stessa firma di quelle di default:

```python
# experiments/meth_masking_v2.py
def fetch_seq(read, metadata, max_length):
    ...  # stessa firma, logica diversa
```

e si attiva con un one-liner nello script di training:

```python
from experiments.meth_masking_v2 import fetch_seq as custom_fetch_seq
ds = BamDataset(..., hooks=ExperimentHooks(fetch_seq=custom_fetch_seq))
```

## Perché questa forma specifica

- **Nessuna duplicazione dell'ossatura.** Threading, queue, sharding restano in un
  solo posto; ogni miglioramento o bugfix lì si propaga automaticamente a tutti gli
  esperimenti, passati e futuri, senza retrofit manuale.
- **Contratto dichiarato in un punto solo.** `ExperimentHooks` è auto-documentante:
  elenca esattamente i gradi di libertà sperimentali della pipeline, senza dover
  leggere `__iter__` per scoprirli. Per un progetto open source è particolarmente
  prezioso — è la superficie che un contributore esterno deve guardare per capire
  "cosa posso cambiare senza rompere nulla".
- **Mix & match.** Si può sostituire solo `fetch_seq` tenendo il resto di default,
  senza dover duplicare ciò che non si tocca — a differenza della copia di file
  intero, dove si duplica sempre tutto anche quando si cambia una sola funzione.
- **Esplicito e tracciabile.** La scelta delle strategie per un run finisce
  naturalmente nello script/config di training (`hooks=ExperimentHooks(...)`), utile
  per riproducibilità e logging degli esperimenti — non è un side-effect nascosto di
  quale file è stato importato.
- **Costo di adozione quasi nullo.** Le funzioni candidate sono già `@staticmethod`:
  il refactoring necessario è nel punto di chiamata (`self.hooks.X(...)` invece di
  `BamDataset.X(...)`), non nella logica interna delle funzioni stesse.

## Punti da decidere in fase di implementazione

- Se `ExperimentHooks` deve validare le firme delle funzioni passate (fail-fast a
  costruzione) o fidarsi e fallire solo a runtime alla prima chiamata.
- Come propagare gli hook attraverso `split()` e `MultiBamDataset` (oggi costruiscono
  nuove istanze di `BamDataset` — vanno passati esplicitamente anche lì).
- Se il formato dei metadati (`encode_read_meta`/`decode_baitorch_read`) cambia tra
  esperimenti, il baitorch pre-calcolato su disco non è più intercambiabile tra
  esperimenti diversi: va deciso se versionare/taggare i baitorch con l'hook usato per
  generarli, per evitare di leggere metadati con il decoder sbagliato.
