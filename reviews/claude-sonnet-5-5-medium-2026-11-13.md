# Independent review of the corrected Nottingham manuscripts

Date: 2026-11-13
Reviewer: Claude Sonnet 5.5, Medium, in a fresh Claude Desktop Code session.
Scope: read-only review of commit d332d46, the ten-participant corrected result, the NeuroAI manuscript, and the local arXiv package.

## Verdict

The reviewer recomputed the headline participant contrasts and found no numerical error. The local arXiv PDF and source archive contained the corrected values. The review identified wording and package-state issues that were repaired in the follow-up revision.

## Findings and disposition

1. The raw classical decoding bootstrap interval is [50.43, 56.81]%, but the exact two-sided sign-flip test against 50% gives p=0.0625. Soft-HFC gives 54.61% [51.04, 57.89] and p=0.0410. The earlier abstract could invite an overstated inference from the raw interval. The abstracts and main text now give the exact p-values and describe the tests as exploratory and unadjusted.
2. The 0.2501 to 0.3819 single-axis result and the SQUID diagnostic were not part of the corrected Nottingham rerun. The FACE-DEC Soft-HFC result retains the historical thin-QR implementation. The abstracts and supplements now state this boundary explicitly.
3. The run manifest was produced from a dirty working tree. It records hashes for the runner, event parser, lockfile, checkpoint, caches and results, but does not preserve the exact dirty-tree diff. The arXiv availability and README wording now names the recorded assets precisely.
4. An ignored ZIP alongside the validated tarball contained the earlier paper. It was preserved under the name OLD_uncorrected_arxiv_source.zip so it is distinguishable from the corrected upload package.
5. The workshop audit log describes an earlier arXiv submission, while the local README had said no submission had been made. The README and draft metadata now describe the corrected package as a replacement draft with public upload status unverified. The public arXiv record still needs author confirmation.
6. The interaction count macro 0/10 counts positive interactions; all ten observed interactions are negative. Its current use is correct. No change was needed.

## Independent checks reported by the reviewer

- Raw monolithic GRAD minus MAG: +0.0005, exact p=0.914.
- Axis minus size-matched random, ten-seed mean: +0.1113 MAG and +0.0681 GRAD raw; +0.1063 MAG and +0.0750 GRAD with Soft-HFC. Every participant-level contrast was positive.
- Interaction: -0.0431 raw and -0.0312 with Soft-HFC, negative in every participant.
- The corrected macros match the workshop source, and the arXiv tarball matched its eight packaged files byte for byte.
- The reviewer did not rerun model inference or the public raw-data replay, or audit the historical FACE-DEC and SQUID results.

## Follow-up verification

After the wording changes, the NeuroAI verification script passed its numerical, citation, anonymity and page-budget checks. The workshop content fits four pages, with references continuing to a fifth PDF page. The arXiv build passed with 14 pages, 14 references, eight supplementary tables, and an independently compiling extracted source archive. The tracked main.pdf matches the validated output PDF.

No participant estimate, figure value, table value, or statistical procedure changed in this follow-up.
