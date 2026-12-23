# TODO prima dell'upload pubblico: togliere la patch sulla lunghezza in NTv3

> Da sistemare **dopo** aver finito il paper, prima di rendere pubblica la repo.
> Non toccare ora: i benchmark della data pipeline sono stati fatti con questo codice.

## Cosa c'è

`utils/ntv3_blocks.py`, `NucleotideTransformer3.forward`, righe ~219-223:

```python
# temporaly fpatches sequence length bug
i = random.choice([1, -1])
x = torch.cat([x[:, :i], x[:, i+1:]], dim=1) if i != -1 else x[:, :-1]
if attn_mask is not None:
    attn_mask = torch.cat([attn_mask[:, :i], attn_mask[:, i+1:]], dim=1) if i != -1 else attn_mask[:, :-1]
```

## Perché c'è

Errore nella creazione di alcuni file di dati: le sequenze uscivano **più lunghe di un
token** e il forward pass non tornava (mismatch encoder/decoder sulle skip connection).
La patch toglie un token per far passare il forward. In quel momento il loop serviva
solo a benchmarkare la data pipeline, quindi la correttezza del training non contava.

## Perché è sbagliata (per un training vero)

- Gira a **ogni** forward (train, eval, inferenza), senza condizioni: ~50% `i = 1`, ~50% `i = -1`.
- Con `i = 1` toglie il token in posizione 1 e fa slittare tutto a sinistra di uno, ma
  le `labels` del collator non vengono toccate. `trainer.py` (`L = min(...)`) taglia solo
  in coda, quindi da pos 1 in poi **logit e label sono sfasati di una posizione**.
  Il modello impara "predici il token mascherato nella posizione *dopo* il `[MASK]`".
- Conseguenze: metà del segnale MLM sprecata, loss non confrontabili, output in
  `eval()` **non deterministici** (shift di 1 con prob 1/2). In DDP ogni rank tira il suo `i`.

**Impatto sul paper: nessuno.** Si misura throughput e data stall della pipeline, non la
qualità del modello.

## Fix

1. Togliere le righe sopra (e `import random` se resta inutilizzato).
2. Lasciare solo il blocco successivo, che fa pad/crop **in coda** a un multiplo di
   `2**n_downsamples`: gestisce già qualsiasi lunghezza e con `L = min(...)` nel trainer
   le label restano allineate.
3. (Meglio ancora) sistemare a monte la creazione dei file, così le sequenze escono
   della lunghezza giusta.
4. Riferimento: in `Deep_learning_utils/architectures/ntv3_blocks.py` la patch è già
   stata tolta (2026-11-05).

## Già che ci sei

- **NaN da maschera vuota:** la `attn_mask` viene ridotta con 7 `avg_pool1d` e soglia
  `>= 1.0`. Una sequenza con < 128 token veri ha la maschera tutta a 0, quindi la
  softmax di SDPA è tutta `-inf` e la loss diventa NaN. Con i bin da 4096 del benchmark
  non dovrebbe capitare, ma va gestito (es. tenere almeno una key valida o scartare
  quelle sequenze).
