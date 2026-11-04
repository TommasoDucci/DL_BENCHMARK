# Asimmetrie tra JESICA e Savanna nei tick del profiler

Entrambe le pipeline usano la stessa struttura di tick in `fwd_bwd`/`savanna_mlm_fwdbwd`:
`start/stop_data_tick` → `start/stop_memcpy_tick` → `start/stop_compute_tick`, con
`torch.cuda.synchronize()` prima di ogni stop per misure accurate.

## [RISOLTO 2026-09-14] Masking MLM di Savanna non era coperto da nessun tick

Stato originale (job Savanna del 13-14/09): in `savanna_overrides_utils.py:savanna_mlm_fwdbwd`,
`get_mlm_masks_override(...)` veniva chiamato **dopo** `stop_memcpy_tick()` e **prima** di
`start_compute_tick()` — su GPU, in modo sincrono, nel training loop. In quella finestra
nessuno dei tre timer (data/memcpy/compute) era attivo: il tempo di costruzione delle
maschere MLM (masking dinamico, position_ids, attention_mask) non veniva mai misurato e
spariva dalla somma `total_data_time + total_memcpy_time + total_compute_time`.

**Fix applicato**: `get_mlm_masks_override` è stato spostato dentro `collate_savanna`
(worker del `DataLoader`, sui tensori CPU prima di `.to(device)`), passando `pad_id`/
`mask_id`/`vocab_size` via `functools.partial` nella costruzione del `DataLoader`
(`train_savanna`, `utils/trainer.py`). `collate_savanna` ora restituisce un dict
(`tokens`, `masked_tokens`, `loss_mask`, `position_ids`, `attention_mask`);
`savanna_mlm_fwdbwd` sposta su device le chiavi che servono al forward dentro il memcpy
tick (non `position_ids`, mai consumato dal modello — vedi sezione dedicata sotto), niente
più chiamata a `get_mlm_masks_override` nel training loop. Il masking ora gira nei worker,
asincrono, esattamente come il collator HF di JESICA — vedi sezioni sotto per il resto
dell'analisi (resta valida come motivazione del fix, non più come bug aperto).

JESICA (`trainer.py:fwd_bwd`) non ha questo problema: usa `batch["attention_mask"]` già
pronto dal collator HF (`DataCollatorForLanguageModeling`), quindi non c'è un passo di
masking separato tra memcpy e compute.

Con n workers >= 1 il batch è preparato in maniera asincrona, con anche il masking mlm, e
lo sto misurando in parte nel data tick, nel senso che se i worker sono abbastanza veloci
il batch è subito pronto con anche il masking, sennò c'ho uno stall che potrebbe includere
anche la parte di masking.

**Perché non è solo un dettaglio contabile**: il lavoro equivalente di masking avviene in
punti diversi nelle due pipeline.
- JESICA: il masking avviene nel collator, eseguito nei **worker del DataLoader** — quindi
  in parallelo/sovrapposto al training del batch precedente (nascosto dietro il tempo di
  compute della GPU sul batch corrente).
- Savanna: il masking avviene **nel processo principale, in modo sincrono**, dentro il
  training loop stesso — è tempo reale speso che allunga la durata dell'iterazione, ma non
  compare in nessuno dei tre bucket salvati.

**Conseguenza per il confronto JESICA vs Savanna**: sommare i tre bucket e confrontarli tra
le due pipeline non è una comparazione equa — per Savanna manca un pezzo di tempo reale
(masking sincrono) che non finisce da nessuna parte, mentre per JESICA il lavoro
equivalente è già scomparso "gratis" nel parallelismo del DataLoader. Il rischio è che
Savanna sembri avere meno overhead di quanto ne abbia davvero, o che il confronto
data/compute non sia comparabile 1:1 tra le due pipeline senza tenerne conto.

## Nota residua: le due funzioni di masking non sono identiche (bias verosimilmente trascurabile)

Dopo il fix sopra, resta una differenza tra `DataCollatorForLanguageModeling` di HF (JESICA)
e `get_mlm_masks_override` (Savanna): non sono la stessa funzione a costo identico.
In particolare, `torch_mask_tokens` di HF fa, quando non si passa esplicitamente
`special_tokens_mask` (e oggi non lo passiamo):

```python
special_tokens_mask = [
    self.tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True)
    for val in labels.tolist()
]
```

un loop Python esplicito, non vettorizzato, su ogni sample del batch. `get_mlm_masks_override`
invece usa un confronto vettoriale su tutto il tensore in un colpo
(`masking_indices[data == pad_token] = 0`), senza loop Python. Le altre operazioni
(`torch.bernoulli`, indicizzazione booleana, sostituzione random) sono comparabili in
entrambe le implementazioni — la differenza di costo è concentrata in quel loop.

Stima qualitativa (non misurata empiricamente — un micro-benchmark isolato è stato tentato
ma non completato): quel loop opera solo su `batch_size` elementi (128) con un lookup
leggero per elemento, quindi è verosimilmente dell'ordine di decine di microsecondi —
trascurabile rispetto a un forward/backward pass su GPU (centinaia di ms/batch), e ora che
entrambe girano nei worker (nascoste dal parallelismo quando questo basta) questo residuo
non è più il problema principale del confronto — il bias strutturale era quello risolto
sopra.

Quindi: oggi il bias è "GPU sincrono (Savanna, non misurato) vs nascosto nel parallelismo
(JESICA)"; spostando il masking Savanna nel collate, il bias diventerebbe "due
implementazioni di masking diverse, con costo per-batch diverso, entrambe nei worker" — non
sparisce, cambia natura. Il confronto non è mai a parità di funzione indipendentemente da
dove viene eseguita, a meno di riscrivere una delle due per eliminare quel loop (es.
passare `special_tokens_mask` esplicito ad HF).
