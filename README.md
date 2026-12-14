# PHerc0358: first letters

![Four lines of Greek on a sheet inside PHerc0358](images/pherc0358.jpg)

*Four lines of Greek inside PHerc0358, a carbonised scroll from Herculaneum. In black, the ink detected by Reader V3, over the CT
scan. The papyrus colour is added.*

This is the work of The Greek Library Team (Jules Deret, Thibault Wagret and Luc Pommeret) for the First Letters Prize of the
[Vesuvius Challenge](https://scrollprize.org): images, meshes, ink model and code.

## About

Jules, Thibault and Luc are three friends who created [The Greek Library](https://thegreeklibrary.pages.lisn.upsaclay.fr/), a free
site hosted by Université Paris-Saclay where they are trying to put all of surviving ancient Greek in one place, for scholars and
amateurs. They are passionate about ancient philosophy. The library is at 153 million words, and they have started to run out of
texts. So they went looking for the Greek scrolls carbonised at Herculaneum.

**The ink.** The team read the same piece of papyrus with three ink models. Two are public, Reader V3 and Priyank Aranke's Studio
model. For the third, Luc fine-tuned Reader V3 on two PHerc1447 segments (w058 and w060) and tested it on PHerc0841. None of them
was trained on PHerc0358. All three show the same four lines, and the lines disappear when the CT layers are fed in reverse order,
which is how the team checks for false positives. That part of the scroll is badly crumpled, and the left side of the text runs
into a fold. Their scripts follow one face of the sheet through the fold in the 9.36 µm CT, then flatten it along the papyrus
fibres.

![The same sheet read by the three models, with the CT layers in order and in reverse order](images/three_models.jpg)

**The reading.** Thibault and Jules worked from the ink images and wrote down, letter by letter, what they could actually see.
Where a letter was unclear, they kept two or three candidates that fit the visible strokes. Then they asked The Greek Library.
They had prepared a version of the corpus with no accents, no breathings and no spaces, so that a search looks like the papyrus.
Since the scroll was buried in 79 CE, they only counted texts written before that date. On one line they could read ΓΟΝ, then a
damaged letter, then Υ. In pre-79 texts, the letter between Ν and Υ is an Ο about half the time, so ΓΟΝΟΥ was the first reading to
test. The letter before ΓΟΝΟΥ is again an Ο in 52% of cases. Before ΟΓΟΝΟΥ, it is a Λ in 63% of cases, and in 86% if one only
looks at Epicurean authors and texts already known from Herculaneum. A handful of letters led them to λόγον οὐ, and they went back
to the image to see whether the traces agreed. The corpus told them where to look and which of their candidates were plausible
Greek, and they checked every doubtful letter with all three models. This text is probably unknown.

**About the team.** Thibault Wagret and Jules Deret did the papyrology and Luc Pommeret did the technical work.

Jules holds a master's degree from the Sorbonne and teaches Latin online. He also made [Gradibus](https://gradibus.com), to help
people read Latin and Greek in the original. He does independent research in pedagogy with NLP tools for Latin, and is looking for
funding for his PhD ([julesderet.fr](https://julesderet.fr)).

Thibault has a master's in ancient philosophy from the ENS de Lyon, where he is now writing a PhD thesis on how ancient Greek is
taught. He teaches ancient Greek and Latin online as a living language ([thibaultwagret.fr](https://thibaultwagret.fr)).

Luc comes from philosophy, maths and NLP. His PhD, at SCIAM and LISN (CNRS/Université Paris-Saclay), is about small language
models, and he spends time applying it to NLP for ancient languages ([lucpommeret.com](https://lucpommeret.com)).

## What is here

| | |
|---|---|
| [`submissions/`](submissions/README.md) | the images, meshes and controls we sent. The three above are [04](submissions/04_2026-11-13_X5c/README.md) (Reader V3), [05](submissions/05_2026-11-14_X5c_inkfond/README.md) (our model) and [07](submissions/07_2026-11-15_X5b_priyank/README.md) (Studio) |
| [`submissions/models/`](submissions/models/inkfond_held0841_A/README.md) | our fine-tuned model: training code, data and inference |
| [`method/`](method/METHOD.md) | how the sheet was followed and flattened, with the scripts |
| [`reproduce/`](reproduce/README.md) | rebuilds the image of submission 03 from the public CT, byte for byte |
| [`validation/`](validation/README.md) | control figures, blind readings by AI models, and the team's working edition |

The model weights, the training data and a 4½-minute video of the method are in the
[release](https://github.com/l-pommeret/PHerc0358-first-letters/releases/tag/review-assets-v1).

## Licence

The code is under the [MIT licence](LICENSE). The images, meshes and data made from the CT scans are under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), like the
[Vesuvius Challenge open data](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/) they come from. The PHerc1447
training surfaces come from
[YoussefMoNader/ink-8um-pherc1447-surfaces](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces) (CC BY-NC 4.0).
