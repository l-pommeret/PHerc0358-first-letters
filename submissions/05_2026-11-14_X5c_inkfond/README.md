# 05 — 14 November 2026 — mesh X5c, our fine-tuned model

- `inkfond_held0841_A_encre_sur_papyrus.png`: the ink laid over the CT just under the surface, in papyrus colours.
- `inkfond_held0841_A_encre_ton_commun.png`: the same ink map alone, in grey levels.
- `controls/`: same model and window, CT layers in reverse order.
- `PHerc0358_siteB_X5c.tifxyz/` and `PHerc0358_siteB_X5b.tifxyz/`: the same meshes as in 04.

The model is `inkfond_held0841_A`: Reader V3 fine-tuned on two PHerc1447 segments, with no PHerc0358 data. Weights, training code
and data: [`models/inkfond_held0841_A/`](../models/inkfond_held0841_A/README.md). Same window as 04.

[`extra/`](extra/README.md) has the ink map, its control, the inference log and a script that rebuilds the grey-level image. The
script that laid out the two images was not kept.
