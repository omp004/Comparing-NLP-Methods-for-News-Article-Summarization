# Factual consistency (manual annotation)

30 summaries per method, judged against the source article. Values are the % of summaries with at least one error of that type.

| Method | Wrong name | Wrong number | Wrong event | Unsupported claim | Any error |
|---|---|---|---|---|---|
| lead3 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| text_rank | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| bart | 3.3% | 3.3% | 0.0% | 3.3% | 10.0% |

## Annotator notes

**lead3** (1 notes)
- Sample 2 (`d460322395`): No factual error; opens with 'He was...' before the subject is named.

**text_rank** (6 notes)
- Sample 3 (`be687f2713`): No factual error, but includes long merged image captions ('Scroll down for video ... (pictured)').
- Sample 6 (`b4fcc59012`): No factual error; picks caption text glued to sentences.
- Sample 12 (`189df7bd5e`): No factual error; includes 'Scroll down for video' caption block.
- Sample 13 (`402961f7a9`): No factual error; repeats the same sentence twice (sentence + its caption copy).
- Sample 16 (`92932eec73`): No factual error; starts with a caption fragment ': A little girl...'.
- Sample 29 (`5a3954a7a6`): No factual error; mostly player-rating fragments ('6.5 Joey Barton...'), hard to read.

**bart** (4 notes)
- Sample 6 (`b4fcc59012`): States the gang used three tractors as fact; article only says 'it is believed'.
- Sample 15 (`6721edf88c`): Misspells the teacher's name as 'Guffleick' (article: Guffick).
- Sample 24 (`08979d7875`): Says funeral was Thursday; article text says Wednesday but a caption says Thursday, so not counted.
- Sample 29 (`5a3954a7a6`): Gives the score as 1-0, which the article never states (inferred; happens to be correct).

