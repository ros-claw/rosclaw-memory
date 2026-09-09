# Authority Plane

`MemoryAuthorityDecision` has exactly three values:

- `BYPASS`: run the frozen base policy without specialist conditioning.
- `AUGMENT`: allow a qualified specialist to produce policy conditioning.
- `ABSTAIN`: stop safely because runtime safety failed.

The frozen v1 registry defaults to `BYPASS`. It contains one qualified entry:
`structured_trajectory_patternlock_v12` for `PatternLock`, algorithm SHA-256
`05d8e40ac8d5a27025f7538059e0800084ac2beb4b4f408ec52fd94c8f72d423`.

`AUGMENT` requires all of the following before policy execution:

- exact task, specialist and algorithm identity;
- relevance and applicability gates;
- the generated-holdout V12 utility evidence id;
- evidence selected without public-test outcomes;
- a valid frozen registry and runtime-safety pass.

Failure of qualification returns `BYPASS`; unsafe runtime returns `ABSTAIN`.
An unqualified specialist cannot inherit authority merely because retrieval is
confident. VideoUnmask remains a mechanism/system demonstration in v1 and is
not retrospectively added to the registry. Its later prospective competitive
gate tied MemER at 66/90, with 18 rescues and 18 harms, and therefore failed the
frozen admission rule; this result does not authorize a post-outcome retry.
