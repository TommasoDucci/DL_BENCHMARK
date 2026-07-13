# NTv3 — Forward Pass (sequence length S, batch size B)

Constraint: **S must be divisible by 2^7 = 128**.

---

**1. `embed_layer`**
```
(B, S) → (B, S, 16)
```

**2. `stem`**
```
(B, S, 16) → (B, S, 768)
```

---

**3. Encoder — 7 × `ConvTowerBlock`**

| Stage | Skip salvato | Output dopo conv+res+pool |
|-------|-------------|--------------------------|
| 0 | skip[0] = (B, S, 768) | (B, S/2, 768) |
| 1 | skip[1] = (B, S/2, 768) | (B, S/4, 768) |
| 2 | skip[2] = (B, S/4, 768) | (B, S/8, 768) |
| 3 | skip[3] = (B, S/8, 768) | (B, S/16, 768) |
| 4 | skip[4] = (B, S/16, 768) | (B, S/32, 768) |
| 5 | skip[5] = (B, S/32, 768) | (B, S/64, 768) |
| 6 | skip[6] = (B, S/64, 768) | (B, S/128, 768) |

---

**4. Transformer — 6 × `SelfAttentionBlock`**
```
(B, S/128, 768) → (B, S/128, 768)   [invariato]
```

---

**5. Decoder — 7 × `DeconvTowerBlock` + skip**

| Stage | Input | Dopo upsample | Skip aggiunto | Output |
|-------|-------|---------------|---------------|--------|
| 0 | (B, S/128, 768) | (B, S/64, 768) | + skip[6] (B, S/64, 768) | (B, S/64, 768) |
| 1 | (B, S/64, 768) | (B, S/32, 768) | + skip[5] (B, S/32, 768) | (B, S/32, 768) |
| 2 | (B, S/32, 768) | (B, S/16, 768) | + skip[4] (B, S/16, 768) | (B, S/16, 768) |
| 3 | (B, S/16, 768) | (B, S/8, 768) | + skip[3] (B, S/8, 768) | (B, S/8, 768) |
| 4 | (B, S/8, 768) | (B, S/4, 768) | + skip[2] (B, S/4, 768) | (B, S/4, 768) |
| 5 | (B, S/4, 768) | (B, S/2, 768) | + skip[1] (B, S/2, 768) | (B, S/2, 768) |
| 6 | (B, S/2, 768) | (B, S, 768) | + skip[0] (B, S, 768) | (B, S, 768) |

---

**6. `lm_head`**
```
(B, S, 768) → GELU → Linear(768→11) → (B, S, 11)
```
