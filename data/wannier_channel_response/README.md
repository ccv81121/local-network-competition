# Margin responses to Wannier-channel scaling

The margin responses of Fig. 4a and Supplementary Note 6: χ = ∂Λ/∂ln λ of the oriented valence and conduction margins when one hopping channel of a Wannier Hamiltonian is scaled by λ = 0.75 and 1.25 (±25%), with the reference k points a and b of each margin held fixed. Run `python recompute_hamiltonian_responses.py` in this folder to recompute the responses from the endpoint margins.

Counts, as the paper words them:

| Quantity | Directions | Hamiltonians | Opposite signs on the two edges |
|---|---|---|---|
| Candidate channel directions | 168 | | |
| Retained, keeping the reference extrema at both λ (all channels) | 45 | 13 | 17 |
| X–X hopping and X on-site channels, the points of Fig. 4a | 17 (9 and 8) | 10 | 8 (7 of 9 and 1 of 8) |
| Hamiltonians with both a same-sign and an opposite-sign channel | | 8 | |
| Hamiltonians validated against DFT (`validation/`) | | 24 | |

The 13 Hamiltonians of the retained directions (spinels, single and double perovskites) are among the 24 validated ones.

- `hamiltonian_45_channel_responses.csv`: per direction the endpoint margins, χ_V and χ_C, their common and differential parts and sign relation, and the channel's group.
- `hamiltonian_operational_groups.csv`: directions, opposite-sign directions and median |χ| per channel group; `hamiltonian_direction_selection.json`: selection of the 45 directions from 168 candidates (70 without finite endpoint splitting, 53 with a change of edge identity removed).
- `hamiltonian_same_task_witnesses.csv`: Hamiltonians with one same-sign and one opposite-sign channel.
- `recompute_hamiltonian_responses.py` recomputes χ from the endpoint margins → `hamiltonian_response_recomputed.json` (45 directions, 17 opposite-sign, 8 Hamiltonians with both relations).
