# Pre-audit change fragments

Each work item writes ONE fragment here; the coordinator assembles them into
`reports/CHANGES_PRE_AUDIT.md`. Fragments avoid merge conflicts between
parallel agents.

Required format for every number that changed:

| report | quantity | old | new | reason |
|---|---|---|---|---|
| validation.md | butanol N to beat GAFF2 | 20 | ... | ... |

Also record, per fragment:
* the exact command(s) to reproduce, including the seed
* the env used
* anything that got WORSE or did not survive (mandatory, not optional)
