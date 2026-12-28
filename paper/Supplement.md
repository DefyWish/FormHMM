# Does a song become predictable once we have heard its opening phrases?

![Phrase prediction, repetition, harmony and melody in two song samples](figures/FormHMM-FigS1.png)

**Figure S1.** Each dot is one song. Diamonds give equally weighted song means. Red denotes short-video hits and blue denotes familiar classics, selected by title from [POP909](https://github.com/music-x-lab/POP909-Dataset). These convenience groups describe listening contexts. The experiment uses no ratings of musical quality and is independent of the sonata model.

**A. Phrase structure.** For ten songs per group, the task is to predict whether the next phrase repeats the last label, brings back a previous label or introduces a new one. A majority rule and first- and second-order Markov models were trained on 100 separate songs. The two [manual annotations](https://github.com/Dsqvival/hierarchical-structure-analysis/tree/3a8d0d096e8dd2f62e38e48500bf0b230eeca585/POP909) were evaluated separately and averaged. From order zero to two, mean accuracy was 43.1%, 35.2% and 45.2% for the hits and 41.9%, 51.7% and 56.3% for the classics.

**B. Repetition.** The [POPVIS](https://github.com/billyblu2000/popvis/tree/7517f9f442b54f5f4f6812dfb30eed7f12d6a456) phrase summaries cover 18 of these songs. IDs 379 and 171 are absent, leaving nine songs in each group. Of the five-note scale-degree patterns, 66.96% and 67.04% respectively had occurred in an earlier completed phrase of the same mode. Counts include repeated occurrences. Register and rhythm are unavailable.

**C and D. Next-event prediction.** For harmony (C), predict the next Roman-numeral chord from up to three preceding chords within a phrase (1,956 trials). For melody (D), predict the fifth scale degree from the previous four, weighting each pattern by its frequency (5,375 trials). Cross uses 839 other songs, with mode-specific counts and backoff to shorter contexts. Other also uses earlier phrases of the test song with different section labels. It uses the current annotation for diagnosis. All admits all earlier phrases. Local counts take priority at a matching context length. The current phrase is added only after its predictions are complete.

| Group | Target | Cross | Other | All |
|---|---|---:|---:|---:|
| Hits | Chords | 43.5% | 49.1% | 61.2% |
| Classics | Chords | 38.7% | 50.5% | 64.8% |
| Hits | Melody | 33.2% | 39.1% | 70.5% |
| Classics | Melody | 36.5% | 42.4% | 69.2% |

In both groups, hearing earlier phrases helped much more than the difference between groups. The direction of the group difference changed with the prediction task.

[Panel A values](S1-phrases.csv) and [panels B–D values](S1-patterns.csv) are per-song statistics. IDs refer to POP909. For B, use the melody rows and the repeat column. For C and D, use cross, other_only and adaptive. The release includes summary values only for this exploratory analysis.
