# Where the method fits

[Jiang & Müller, ISMIR 2013](https://www.audiolabs-erlangen.de/content/05_fau/professor/00_mueller/03_publications/2013_JiangMueller_StructureSonataBeethoven_ISMIR.pdf) exploit transposition-invariant recurrence and path families to analyse exposition and recapitulation in Beethoven recordings.

[Bigo et al., ISMIR 2017](https://archives.ismir.net/ismir2017/paper/000228.pdf) and [Allegraud et al., TISMIR 2019](https://doi.org/10.5334/tismir.27) are the closest task and model precedents. They compute thematic pattern features with variants of Mongeau–Sankoff matching and use them with other observations in a sonata HMM. The 2019 study includes a three-state model, feature restrictions and boundary evaluation. Our two-stage comparator isolates when recurrence is computed. It does not reproduce their model.

[Shibata et al., ISMIR 2019](https://archives.ismir.net/ismir2019/paper/000031.pdf) model section durations and recurring chord order in a hierarchical HSMM. [Thalmann et al., ISMIR 2020](https://program.ismir2020.net/static/final_papers/44.pdf) use Smith–Waterman and profile-HMM techniques in a study of shared structures across recordings. [Bodily & Ventura, CogSci 2021](https://escholarship.org/uc/item/1651j63b) apply multiple Smith–Waterman self-alignment to musical repetition and verse–chorus organisation. [Zhao et al., Sonalyzer-Moz](https://arxiv.org/abs/2605.18175) study Mozart sonata structure in a multi-performance audio corpus.

FormHMM evaluates each proposed E and R pair directly with a first-pair-constrained, free-end alignment, in the same objective that scores candidate section lengths. We test anchoring, gaps, local evidence and whether the E endpoint can change the alignment score. The comparison concerns these choices within one implementation. No published system is claimed to have been outperformed.

[Smith & Waterman, 1981](https://doi.org/10.1016/0022-2836(81)90087-5) provide the classical local alignment background. Our constrained prefix comparison differs from the unrestricted start and end convention.
