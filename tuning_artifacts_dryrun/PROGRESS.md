# Goblet Gobblers 18.5h Weight & Lookup-Table Tuning Progress

- **Elapsed:** `00h:03m:19s`
- **Remaining Budget:** `18.44 hours`

## Stage 1: Gen-0 Self-Play

- Positions: 1,848
- Early canonical states: 70

## Stage 2: Oracle Gen-0

- Labeled positions: 60
- Mean search depth: 3.20

## Stage 3A: Fit Gen-1

- Val BCE: 0.788968 -> 0.686931

## Stage 3B: Bootstrapped Gen-2

- Total dataset: 89
- Val BCE: 0.696307

## Stage 3C: SPSA Fine-Tuning

- Completed SPSA fine-tuning cleanly.

## Stage 4: Opening Book

- Canonical entries: 13
- Compressed size: 0.1 KB

## Stage 5: Final Champion

- Best candidate: `gen2_book` (100.0%)
- Exported: `agents/student_agent_julia11.py` (38.1 KB)
- Validator exit code: `0`
