# Decision on the Relation Extraction evaluation corpus

The uploaded MACCROBAT material was inspected before fixing the final RE
protocol.

The final NER split contains 140 training, 30 validation and 30 held-out test
documents. These document partitions remain appropriate for the NER experiment.
They are not used as the main RE reference corpus.

Two reasons motivated this decision.

1. **Domain alignment.** The 60 validation/test MACCROBAT reports cover broad
   clinical case-report topics (for example neurological, infectious,
   obstetric, pulmonary, dermatological and cardiovascular cases) rather than
   a cardio-oncology cohort. Using them as the only RE benchmark would test
   generic clinical relation extraction more strongly than the target domain.

2. **Relation-schema coverage.** MACCROBAT's native binary relation taxonomy is
   not the system taxonomy. A simple text-cue audit also showed very uneven
   support for the eight target relations: examination-result language was
   common, while explicit contraindication language was absent from both the
   validation and held-out test partitions and explicit risk-increase wording
   was extremely rare. These cue counts are diagnostic only; they are not gold
   relation counts.

The final protocol therefore uses:
- a development-only controlled challenge set for threshold selection;
- an independent controlled final challenge set covering all eight implemented
  relations and hard negatives;
- a separate target-domain test constructed from the 20 controlled
  cardio-oncology reports already used elsewhere in the project, with
  sentence-level relation reference annotations.

No MACCROBAT native relations are mapped onto the cardio-oncology relation
taxonomy.
