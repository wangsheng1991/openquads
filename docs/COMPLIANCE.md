# Compliance and data provenance

This file exists because the project's credibility rests on it. A benchmark that
quietly trains on the thing it benchmarks is worthless.

## 1. Vendor outputs are comparison material only

Tripo's Acceptable Use Policy (last updated 2026-11-13) states, in the section on
prohibited conduct:

> use Outputs to develop, train or improve any artificial intelligence model or
> service that competes with Tripo

The same policy restricts automated access to the service except through the
official API/CLI. Both constraints are adopted here as project rules, not merely
as vendor terms:

| allowed | forbidden |
| --- | --- |
| generating baseline assets through the official API for a comparison run | using those assets in any training set, distillation or data-augmentation pipeline |
| storing baseline meshes outside this repository, keyed by corpus and date | committing vendor outputs to the repository, or shipping them in a release |
| publishing the scorecard rows those baselines produce | publishing a model trained on them, or a dataset derived from them |

Practical consequence: `bench/assets/` (both ours and the baselines) is
git-ignored. The corpus manifest records what was generated, with which tool,
version and date — the files themselves stay with whoever ran it, under whatever
licence governs them.

## 2. Training data

| source | status | action before use |
| --- | --- | --- |
| SQuadGen released quad-layout dataset (~230k layouts) | MIT code; dataset distributed via a public link | confirm the dataset's own terms per file, record the confirmation in the corpus manifest |
| QuadLink's 400k quad-dominant models | **not available** — licensed internal assets of the authors | not usable; the equivalent must be manufactured by us |
| Objaverse / ObjaverseXL | per-asset licences, mixed | filter to CC0 / CC-BY, record the licence per asset, keep attribution |
| own procedural and commissioned assets | ours | none |
| vendor API outputs | restricted as above | never |

## 3. Upstream projects

We call them; we do not vendor or redistribute them.

| project | licence | note |
| --- | --- | --- |
| TRELLIS.2 | MIT | geometry + PBR |
| SQuadGen | MIT (repo) | README describes the release as "for research and experimental use"; treat the caveat as binding for anything shipped commercially |
| QuadTools4SquadGen | MIT | required by SQuadGen for data prep and loop metrics |
| SUPRA-Tex | MIT + third-party terms | check the third-party list before commercial use |

## 4. What this repository ships

- our source code, tests, documentation and synthetic fixtures;
- no model weights, no datasets, no vendor assets, no third-party binaries.

Model weights produced by this project will be released under a licence chosen at
release time, with the training-data provenance recorded alongside them.

## 5. Claim hygiene

- Every published number names the corpus, the budget, the baseline version and
  the date.
- The per-asset table ships whole, including losses.
- A composite score is never published without its four pillars.
- A production claim requires the human edit probe, run blind, with the artist
  named.
