# Perché Savanna satura al ~101% e JESICA al ~99%

Dati osservati (run `final_first_draft`, 1 e 4 GPU, workers=2/3 dove la pipeline
satura davvero):

| Pipeline | % di SPEED_INGESTION a saturazione |
|---|---|
| JESICA | 98.8 – 99.3% |
| Savanna | 101.3 – 101.6% |

Entrambi gli scostamenti dal 100% sono reali e spiegati, non rumore statistico
(pattern consistente su tutte le run dove la pipeline satura).

## Causa 1 — Savanna usa un calcolo della loss diverso da quello misurato nel tetto teorico

Il tetto teorico (`SPEED_INGESTION`) è sempre misurato con lo stesso percorso di
codice usato da JESICA (`Trainer.fwd_bwd`, condiviso fra lo step sintetico e il
reale). Savanna nel reale usa invece un percorso proprio e separato
(`savanna_mlm_fwdbwd`), che calcola la loss in modo diverso:

- **fwd_bwd (JESICA + sintetico)**: `cross_entropy` con `ignore_index=-100`,
  più uno slicing esplicito `logits[:, :L]` per gestire lunghezze di sequenza
  variabili.
- **savanna_mlm_fwdbwd**: `cross_entropy` con `reduction='none'`, poi media
  mascherata manuale (moltiplicazione per la maschera + due somme + clamp),
  nessuno slicing (le sequenze Savanna hanno sempre lunghezza fissa).

Verificato con un micro-benchmark isolato (stesso modello, stesso batch,
stessa GPU, 30 ripetizioni): lo stile Savanna è **~2.4% più rapido per step**
dello stile JESICA/sintetico. Dato che il tetto teorico è sempre calcolato con
lo stile JESICA (più lento), il reale Savanna lo supera.

Questo non è un errore di misura del throughput — i numeri assoluti
(samples/s) restano corretti. È il confronto percentuale contro il tetto
teorico a non essere perfettamente "mele con mele" per Savanna, perché il
tetto non usa il suo stesso calcolo di loss.

## Causa 2 — il tetto teorico e il reale non misurano la stessa finestra di tempo

Ogni step di training (identico per entrambe le pipeline, a parte il calcolo
della loss appena descritto) fa, in ordine:

1. prendere il batch dal data loader
2. spostare i tensori sulla GPU (con una sincronizzazione CPU/GPU per misurarlo)
3. **forward pass sul modello**
4. **calcolo della loss**
5. **backward pass**
6. clipping del gradiente
7. passo dell'optimizer
8. passo dello scheduler del learning rate
9. lettura della loss scalare (forza un'altra sincronizzazione CPU/GPU)

Il passo 2 avviene anche nella run sintetica: i tensori fake sono generati su
CPU e tenuti in un dizionario per non rigenerarli ad ogni step (si risparmia
solo il costo CPU di crearli, non il trasferimento), quindi il vero
spostamento su GPU avviene comunque a ogni step, sintetico o reale.

Il tetto teorico (`SPEED_INGESTION`) viene dal tempo che racchiude *solo* i
passi 3–5 (forward + loss + backward) — il passo 2 è cronometrato
separatamente ma non entra in questo calcolo. Il throughput reale
(`SPEED_CACHED`/`SPEED_DISK`) viene invece dal tempo totale dell'intero step,
cioè anche i passi 1, 2 e 6–9.

I passi 1-2 e 6–9 hanno un costo fisso piccolo ma non nullo, e sono
**identici** sia nella run sintetica sia in quella reale — ma solo la run
reale lo paga nel proprio tempo totale, perché il tetto teorico lo esclude
per costruzione. Per JESICA, che non ha il vantaggio della Causa 1, questo è
l'unico scostamento residuo dal 100%, ed è sempre verso il basso (mai sopra),
perché si tratta di puro overhead aggiunto, non di un risparmio.

## In sintesi

- JESICA usa lo stesso calcolo di loss sia nel sintetico sia nel reale → lo
  scostamento dal 100% è solo quello della Causa 2 (overhead di fetch batch,
  clip/optimizer/scheduler/sync, tutto escluso dal tetto teorico) → resta
  leggermente **sotto** al 100%.
- Savanna usa un calcolo di loss diverso e più leggero nel reale → somma la
  stessa Causa 2 (che la spingerebbe sotto al 100%) con il vantaggio della
  Causa 1 (~2.4% più rapida) → il vantaggio vince e il risultato finisce
  leggermente **sopra** al 100%.
