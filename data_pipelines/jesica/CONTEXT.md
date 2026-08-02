# Contesto refactor `refactory_extendability/` (per Claude, non per git)

Stato: **lavoro in corso di Tommaso**, split manuale di `ds_v2.py` in due file, verso
la strategia hook descritta in `../extendability_strategy.md` (oggetto `ExperimentHooks`
iniettato in `BamDataset`).

## Split attuale

- **`dataset.py`** — ossatura stabile: `BamDataset.__init__`, `__iter__` (bouncer
  thread, sharding rank/worker, queue, fetch pysam), `split()`, `_load_bin`,
  `save_baitorch`, `_make_intervals`. Più `MultiBamDataset` e `GenomicTokenizer`
  interi (non ancora toccati dallo split).
- **`experiment.py`** — i pezzi sperimentali: `fetch_seq`, `decode_baitorch_read`,
  `make_baitorch`, `_binparse_segment`, `_process_bin`, `encode_read_meta`.

Corrisponde ai 3 "gradi di libertà" identificati nella strategy doc:
`_binparse_segment` (taglio/filtro read↔bin), `encode_read_meta`/`decode_baitorch_read`
(formato compatto metadati), `fetch_seq` (costruzione sequenza finale).

## Cose NON ancora risolte (visto quando ho letto, 2026-07-25)

- `dataset.py::__iter__` chiama `self.fetch_seq(...)` ma `fetch_seq` non è più
  definito in quel file → al momento non eseguibile standalone. Da ricollegare
  (hook object, mixin, o import).
- `experiment.py` ha `@staticmethod` fuori da classe (no-op/non valido a runtime) e
  riferimenti pendenti a `BamDataset.decode_baitorch_read` / `BamDataset._binparse_segment`
  — da risolvere quando si decide il meccanismo di collegamento.
- `MultiBamDataset` in `dataset.py` non è ancora stato toccato dallo split (usa ancora
  `self.fetch_seq` locale non presente).
- Aperti anche i punti già elencati in `extendability_strategy.md`: validazione firme
  hook, propagazione attraverso `split()`/`MultiBamDataset`, versionamento baitorch su
  disco se cambia l'encoding.

## Come uso questo file

Quando Tommaso mi richiama su questa cartella, rileggo prima questo file per
ricordarmi lo stato dello split invece di ripartire da zero confrontando i diff a
mano. Da aggiornare quando lo split avanza o cambia forma.
