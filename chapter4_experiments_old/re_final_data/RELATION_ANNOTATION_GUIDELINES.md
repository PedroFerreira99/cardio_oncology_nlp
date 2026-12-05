# Relation Extraction annotation protocol

The RE experiment uses the eight relations implemented by the system:

- `causes`
- `treats`
- `indicates`
- `contraindicated for`
- `associated with`
- `reveals`
- `reduces`
- `increases risk of`

`NONE` is used when a directed entity pair does not express one of the eight
relations.

## Operational definitions

**causes** — the head is explicitly described as producing, inducing,
triggering, precipitating, or leading to the tail outcome.

**treats** — the head treatment/medication is explicitly used for, given for,
or presented as the active treatment of the tail condition. In the
cardio-oncology report set, a coordinated statement such as “the patient has X
and is receiving Y” is considered sufficient when Y is clearly the active
oncological therapy in the same sentence.

**indicates** — the head finding provides evidence supporting the tail
diagnosis/state. This is inferential and differs from a test directly displaying
a measured result.

**contraindicated for** — the head treatment is explicitly described as
contraindicated or unsuitable because of the tail condition.

**associated with** — an explicit non-causal association between head and tail.
Mere co-occurrence or temporal proximity is not sufficient.

**reveals** — the head examination/test directly shows, demonstrates, detects,
or reveals the tail finding/state.

**reduces** — the head treatment/intervention explicitly lowers or decreases
the tail measure, severity, occurrence, or finding.

**increases risk of** — the head explicitly raises the probability/risk of the
tail outcome; the outcome need not have occurred.

## Negative rules

- Negated relations are `NONE`.
- “After”, “during”, or other temporal proximity alone is not `causes`.
- A planned/requested examination does not `reveal` a suspected condition.
- Co-occurrence alone is not `associated with`.
- Medical world knowledge is not used to add a relation not supported by the
  sentence.
- The reverse direction of a directional relation is `NONE` unless the text
  independently supports it.

## Evaluation design

The controlled development challenge set is used only to select the GLiREL
confidence threshold.

The final controlled challenge set is independent and has support for all
eight target relations plus hard negatives.

The target-domain report set contains sentence-level examples taken from 20
controlled cardio-oncology reports already present in the project. Nineteen of
the 20 reports contain at least one sentence meeting the relation-evaluation
criteria. The report set is not used for threshold selection.

Both final sets are evaluated twice:

1. reference entities -> GLiREL;
2. final NER ensemble -> GLiREL.

No lexical relation rules or medication-specific relation rules are used.
