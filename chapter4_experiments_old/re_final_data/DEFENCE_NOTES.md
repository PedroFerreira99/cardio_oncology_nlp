# RE defence notes

**Why was MACCROBAT not used as the final RE benchmark?**  
MACCROBAT was retained for NER, where its entity annotations can be mapped to
the system schema. Its native relation labels describe a different annotation
task and the corpus is broad clinical rather than cardio-oncology. Forcing a
mapping would change relation semantics.

**Why use a controlled challenge set?**  
Several clinically relevant relation classes are naturally rare. The
controlled set gives every implemented relation enough support for a
component-level diagnostic test. It is not used to estimate natural prevalence.

**Why also evaluate complete cardio-oncology reports?**  
The report set tests the component in target-domain context and avoids relying
only on short balanced challenge sentences.

**Why two entity conditions?**  
Reference entities isolate GLiREL. Predicted entities quantify propagation of
NER errors into RE.

**Why `NONE`?**  
It measures whether the model refrains from inventing unsupported relations and
prevents a benchmark containing only obvious positive examples.

**Why not accuracy as the main metric?**  
`NONE` is common. Precision, recall, micro-F1, macro-F1 and per-relation F1 are
therefore primary; accuracy including `NONE` is secondary.

**How was the threshold selected?**  
Only on the independent development challenge set, maximising macro-F1 over
positive relations, with micro-F1 as tie-break. The selected threshold is then
frozen.

**Why sentence-level extraction?**  
It is the declared operational scope of the final adapter. It limits candidate
explosion and unsupported distant links. Cross-sentence RE is future work.

**Why no deterministic RE rules?**  
The final experiment is intended to measure zero-shot GLiREL generalisation
without medication lists, diagnosis lists, lexical cue rules, or relation
fallbacks.

**What does a class-balanced challenge result mean?**  
It measures discrimination across the predefined relation schema under
controlled conditions. It does not estimate the frequency of those relations
in clinical practice.

**What are the main validity threats?**  
The target-domain report set is small and controlled; some relation types are
absent from it; annotations require researcher verification; all texts are
English; and cross-sentence relations are out of scope.
