# The seven submissions, 10–15 November 2026

They all show the same face of the same sheet, around XYZ (2600, 4100, 9900) of volume `20250821151737` (9.362 µm, 113 keV).
The surface was corrected and extended from one to the next.

| | Date | Mesh | Ink model |
|---|---|---|---|
| [01](01_2026-11-10_W2/README.md) | 10 Nov. | W2 | Reader V3 |
| [02](02_2026-11-11_W6/README.md) | 11 Nov. | W6 | Reader V3 |
| [03](03_2026-11-11_X5/README.md) | 11 Nov. | X5 | Reader V3 |
| [**04**](04_2026-11-13_X5c/README.md) | 13 Nov. | X5c | Reader V3 |
| [**05**](05_2026-11-14_X5c_inkfond/README.md) | 14 Nov. | X5c | `inkfond_held0841_A`, our fine-tuned Reader V3 |
| [06](06_2026-11-14_X5b_composite/README.md) | 14 Nov. | X5b, extended | mean of Rectina m2, Rectina m4 and `inkfond_held0841_A` |
| [**07**](07_2026-11-15_X5b_priyank/README.md) | 15 Nov. | X5b, extended | Priyank Aranke's Studio model |

Each folder holds the files as we sent them (`sha256sum -c SHA256SUMS`) and an `extra/` folder with scripts, inputs and logs.
The scripts are kept as they were run, with the paths of our machine. Some file names and captions are in French.

## Ink models

None of them was trained on PHerc0358.

| Model | Licence and source | SHA-256 of the weights |
|---|---|---|
| Reader V3 | MIT, https://huggingface.co/domenicor046/reader-v3 | `ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a` |
| `inkfond_held0841_A` | ours, see [`models/inkfond_held0841_A/`](models/inkfond_held0841_A/README.md) | `0d595490692be9b3d0f3a512e5d96f3784e8ce43e5b0ed91ba1020315f07dc6f` |
| Rectina m2 | CC BY-NC 4.0, https://huggingface.co/evilaliv3/rectina | `dc39d5fa8fefe86455f92a415e03fb27d022b95299eea60fe175334774670386` |
| Rectina m4 | same repository | `15e3814db216149d27dcbf0316999d9773c0a51d0dc24a3b561b07a4ad6f4e72` |
| Studio `studio-softloss-20261023` | https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt | `96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90` |
