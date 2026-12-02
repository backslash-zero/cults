# Plan: finish the thesis by Sun 29 Nov 2026 (revised 7 Nov: interviews at the centre, smaller scope, work resumes Wed 11)

## Context
Celestin wants to go back through the research step by step, make the interviews the centre, and reduce scope so it is easier to understand rather than adding new parts. The aspect matrix and the encoding of entities into it go on hold, and move to the Conclusion as ideas for further work.

Most of the data already exists, so "re-run" mostly means re-analysing, not re-extracting. Checked on 6 Nov:

| Step | State |
|---|---|
| Interview segments | Done: 669 embedded, bge-m3 1024-d (478 participant, 191 interviewer) |
| MIVILUDES | Done: 108 expressions, 17 criteria, FR and EN |
| Scholars | Done: 5,741 expressions, 59 HDBSCAN clusters |
| Dictionary | Done: WordNet 3,000, structural 1,500, ConceptNet 195 |
| Comparability | Same model and dimensions everywhere, but text forms differ |
| Interview entities | **Needs rework**, see below |
| Proximity experiment | **Not done** |

Standing constraints are unchanged: Celestin types all the prose, the 20 pages are a minimum, and the deadline is Sun 15 Nov.

## The one rework: interview entities
The main problem is the quality of the list, and the fix is small.
- 251 of 272 terms appear once, and many aren't entities ("hobby", "roots", "pub").
- Variants are split (scientology/scientologie, Jehovah's Witnesses/témoins de jéhovah).
- Only 100 are embedded, as bare names.
- Terms are stored per interview (28 chunks, one per interview) and `entity_anchors` is empty, so the link from entity to segment isn't stored. It can be recovered by text match, apart from sentences that use "they" or "that group". Nearest-expression lookups don't need it, but three things do: checking those lookups against what was actually said, the masked test, and asking whether entities divide along clusters.

**Fix (no LLM extraction, no new pipeline):**
1. I propose a list from the terms and `interviews/metadata/initial_exemplars.csv`. Celestin reviews it by hand: keep real entities, merge variants.
2. A plain text match links each entity to participant segments.
3. Expect about 10 to 15 entities with enough material: Scientology has 7 segments in 5 interviews, Manson 7 in 4, Raël 8 in 4, Jehovah's Witnesses 7 in 4. Entity results are therefore descriptive, and each is read alongside its quotes.

## Revised order of work

### 0. Proximity experiment (new, small, comes first)
`calibrate_proximity.py`, run on the Windows machine with Ollama. Controlled pairs: paraphrase, same topic with opposite stance, negation, FR/EN translation, name vs conduct description, unrelated. I draft the pairs, Celestin curates them.

**Added test, with the entity name masked:** take segments that mention an entity, remove the name, re-embed, and check whether the entity still retrieves them. This shows whether proximity carries meaning beyond the name itself. It is the direct follow-up to the step 10 failure, where matches came from topic words.

Output: a sensitivity profile (decided 18 Nov): distributions per contrast type, anchored by near-identical and unrelated pairs, read as an ordering. Not a noise band or a threshold; group-level corpus comparisons get their own checks (e.g. permutation tests). Set: `thesis_v2/notes/calibration_set.csv`, built by `build_calibration_set.py`, listed in the appendix.

### 1. Data collection
Three corpora, with the dictionary as the extra dataset. The secular and coercive-control groups appear only as part of the short account of earlier tests (see Results).

### 2. Extraction
Keep the existing runs. Only the entity rework above is new. Prepare segments before analysis:
- Use participant segments only. Interviewer questions are excluded.
- Filter out fillers. The `cult_relevant` label keeps 94%, so it barely filters ("Yeah, I don't have any names" passes). I propose a rule, and Celestin checks the removed list.

### 3. Embeddings
Reuse existing vectors. New embeddings are only: calibration pairs, masked segments, curated entities that have no vector yet, and the English translations of French segments if they aren't embedded (to verify).

### 4. Analysis, one layer at a time
**The interview layer sets the map. Later layers are placed on it and never re-clustered with it.** Otherwise 5,741 literature expressions would swamp the 459 or so interview segments, which is what shaped V1.

One script, `analyze_layers.py`, reusing `geometric_analysis_common` (`cosine_similarities`, `nearest_points`, `ranked_points`, `fit_and_save_umap`) and `analyze_entity_topology.compute_clusters`. Each layer gives the same table, so the chapter reads as one repeated question.

1. **Interviews.** Cluster the segments. Celestin reads the examples and names the clusters. Prevalence counts interviews, not segments. For each entity, list the closest expressions and compare them with what was actually said about that entity.
2. **Sectarian drifts.** Nearest interview cluster for each of the 17 criteria and 108 expressions, read against the sensitivity profile. Report both directions: drifts no interview reaches, and interview clusters no drift reaches.
3. **Scholars.** Same table, using the 59 existing literature clusters as scholar concepts, so step 06 is reused.
4. **Dictionary.** Used as a baseline, not as another voice: how close does ordinary vocabulary get to each cluster? If general concepts get as close as the drifts do, that proximity means little.
5. **Shape.** Which clusters are central, whether they are stable, and whether the entities divide along them.

**Controls:**
- Check clusters across a few HDBSCAN settings. Report only those that persist.
- 146 of the 478 participant segments contain the word cult or sect. Check that no cluster exists because of that word.
- Report ranks and differences, not absolute cosines. Text forms differ across corpora, and criterion length has already caused one retraction.
- **No style or authorship corrections (decided 18 Nov).** No register pairs, no subtracting corpus averages, no leave-one-interview-out. A custom patch would bring its own biases, and since the thesis is also a study of language differences, style differences count as meaningful: they may express similar details, but the analysis doesn't go that deep. Explained in the Introduction (Language as mediation tool, next to proxy presumption) and in Methodology (What proximity measures). The controls above stay: they cover topic, names and length, not style.
- Write a short `PREREG.md` before running, stating settings, controls and what counts as a result. Results have been seen before, so this limits but doesn't remove bias, and that goes in the bias log.

### The segmenting question
This segments the objects and categories being discussed under the word "cult", not cults themselves. It is offered as a suggestion, not a finding that needs a test. Celestin reads the groupings that persist across clustering settings, with their quotes, and proposes in the Discussion how the objects discussed might be separated.

### Research question
Stays "what emergent definition of cult arises from collective interviews?", and the answer becomes descriptive: which aspects are most shared across interviews, how they relate to drifts and scholars, and whether one word covers them. The prevalence count is what keeps this answerable without the matrix.

## On hold (Conclusion, further work)
Criteria matrix, encoding existing entities with an LLM, memes, LLM "cult of one", extra test entities.

## What happens to V1 findings
Steps 02 to 11 aren't results of this version. Keep one short section on what earlier tests ruled out, because it justifies the method and keeps the nulls and retractions on the record: the +0.061 name-form shift, the length artifact (ρ = −0.613), the retracted prototype claim, step 10, and the coercive-control null. Celestin decides how much.

## Length
Budgets are targets. The floor is about 5,700 words with 8 figures, measured at the Thu 12 checkpoint. Dropping the matrix and test entities removes Results material, so Results needs its five layers plus the earlier-tests section to reach about 1,700 words. If the floor is at risk, Background and Discussion can grow.

| Chapter | Words |
|---|---|
| Introduction | 500 |
| Conceptual background | 1,700 (incl. about 400 on proximity, moved from Methodology on 20 Nov) |
| Methodology | 1,500 |
| Results | 1,700 + figures |
| Discussion, limitations and biases | 700 |
| Conclusion, with further work | 200 |

## Schedule (revised 17 Nov: work paused, 15 Nov missed, new deadline Sun 29 Nov)
About 4 h on full days, 2 h on Sundays and Mondays: about 42 h of capacity for 30 h of open work. Ollama run on Thu 19. Done on Wed 18: `calibrate_proximity.py` (tested, pushed) and the `PREREG.md` draft; `analyze_layers.py` still to write before Sat 21. Rescheduled on 18 Nov: Wednesday's curation, entity review and Data Collection moved to Thu 19 (they must precede the run); Extraction moved to Sun 22, Limitations to Mon 23. Methodology now completes on Sun 22.

| Day | Tasks | Hours |
|---|---|---|
| Wed 18 | Triage (done); style decision; calibration set redesigned (249 pairs); Ollama script and PREREG draft written | done |
| Thu 19 | Curate calibration set (done, all 249 kept); review entities and filler rule (done); approve PREREG.md (done); **Ollama run** (done); Data collection: chapter opening and MIVILUDES typed, table of the three corpora (tab:epistemologies) added; Interviews, Literature and the survey appendix review moved to Fri 20 | done |
| Fri 20 | Data collection: Interviews and Literature typed (done), with tables of the three corpora, participants, transcripts and the literature corpus, the query pipeline diagram (fig:literature_pipeline), and the Interview Corpus and OpenAlex appendices; headings and labels created for every chapter (done). Still open: review the survey methodology appendix (0.25); What proximity measures, now in the Conceptual Background (1.5); **Checkpoint 1** (0.5). Analysis section moved to Sun 22 | 3.75 |
| Sat 21 | Results inventory; read and name clusters; Results 1 | 4 |
| Sun 22 | Methodology: extraction and embedding (1.5); Analysis section (1, moved from Fri 20); bridges in the text to the relevant biases from the log (0.5, t37) → **Methodology done** | 3 |
| Mon 23 | Check drift and scholar tables; citation for scholars leaving "cult"; Limitations and biases (moved from Thu 19) | 1.75 |
| Tue 24 | Results 2 and 3 → **Results done** | 4 |
| Wed 25 | **Checkpoint 2**; final figures; **methodology pipeline diagram** (t36); Background 1 and 2 | 4.25 |
| Thu 26 | Background 3; Introduction; Discussion | 3.25 |
| Fri 27 | Conclusion and abstract; full read-through | 2.5 |
| Sat 28 | Bibliography, figures, final compile | 1 |
| Sun 29 | Submit | 0.5 |

If a day slips, use the Sunday 22, Monday 23 and Fri 27 to Sat 28 slack before cutting. First cut is still the dictionary layer.

## State on Fri 20 (end of day)
- **Structure.** Every chapter has its section and subsection headings with labels. The Introduction (Motivation with four subsections, Research aim with Scope, Outline of work) and the Conceptual Background (Defining cult with its subsections, Family resemblance and prototype theory, Relevant epistemologies, MIVILUDES with four subsections, Semantic/conceptual/latent spaces and embeddings, What proximity measures) follow v1. Methodology adds Extraction and embedding and Analysis; Results has its six layers; Discussion adds Discussion of the results. All references resolve.
- **What proximity measures** moved from the Methodology to the end of the Conceptual Background (Celestin's decision, 20 Nov). Budgets: Background 1,700, Methodology 1,500.
- **Words typed (prose only):** Introduction 545, Background 133, Methodology about 2,300 (Positionality 522, Data collection about 1,775, of which Literature about 1,280), Discussion 309. The Methodology is already over its 1,500 target with Extraction and embedding and Analysis still to write; budgets are targets, not caps, so this is input for Checkpoint 1, not a cut.
- **Pages:** the main matter (chapters 1 to 6) runs to 30 pages in the current build, bullets, tables and figures included.
- **Biases logged today:** reflective rather than spontaneous interview questions; the scholarly search narrowed to the religious/sectarian sense while the interviews kept the wide sense (the fame sense: stardom, cult following); ancient-civilization title markers. All biases go into the text together (t37 on Sun 22, Limitations on Mon 23).
- **Build.** Claude builds into a separate output folder, because the editor rebuilds on every save and the two builds corrupted each other's files.

## Two items Celestin asked to keep in view (19 Nov)
- **Methodology pipeline diagram.** Redrawn for raw embeddings (the old TikZ figure ran through the shared space). Drawn last, as a summary of the finished Methodology (triage item 1). Scheduled Wed 25 with the final figures, task t36.
- **Calibration in the Conceptual Background (moved from the Methodology on 20 Nov, at Celestin's request).** The calibration experiment and its analysis go in "What proximity measures", now the last section of the Conceptual Background: framing, contrast table (tab:contrasts), results, masked-entity test and the profile figure (fig:calibration_profile). Bullets inserted 19 Nov, marked [TO REVIEW: calibration results]; Celestin reviews and types them on Fri 20 (task t10). Facts in `thesis_v2/notes/calibration_results.md`.

## Per-section loop and rules
Unchanged, see `thesis_v2/CLAUDE.md`. Bullets of what exists, Celestin speaks, I reorganise into plain bullets, he types, I check, close in the tracker. Backlog rule, re-planning and planlog also unchanged. Cuts are for time only and must leave at least 20 pages. Candidates, in order: dictionary layer, entity comparison.

## After approval
- Tracker: replace matrix and entity-scoring tasks (t07, t09, t12, t16 to t19) with the tasks above, and add a planlog entry with the reason.
- Update `thesis_v2/CLAUDE.md` and `notes/methodology.md`, and add a project memory note on the scope change.
- Reduce the triage list. This plan settles items 13 to 24: first-generation extraction and shared spaces get a brief mention or nothing, the dictionary stays as a baseline, entities are redone, HDBSCAN and nearest neighbours stay, Voronoi and publication dates go, interviewer segments are excluded. Items 1 to 12 remain for Celestin.
- Code stays in `thesis/corpus/thesis_corpus/`.

## Verification
- `calibrate_proximity.py` and `analyze_layers.py` have unit tests following `thesis_corpus/tests`, and run on real data.
- Real output is shown before any stage is called done: calibration distributions, entity list, removed fillers, cluster examples.
- Each layer table reports results read against the sensitivity profile, and clusters are checked across settings.
- `thesis_v2` compiles, and the page count is checked at both checkpoints.
