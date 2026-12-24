# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]


### Fixed

- fix: drop Python 3.9 from test matrix ([#53](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/53)) by @purvanshjoshi on 2026-07-23


- ci: add auto-labeler workflow for PR size, type, and area ([#63](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/63)) by @purvanshjoshi on 2026-07-23

- chore: add CODEOWNERS file ([#57](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/57)) by @purvanshjoshi on 2026-07-23


- ci(deps): bump actions/github-script from 7 to 9 ([#65](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/65)) by @dependabot[bot] on 2026-07-30

- docs: update CHANGELOG.md (PR #57) ([#58](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/58)) by @github-actions[bot] on 2026-07-23


- docs: registry rows for runs 31-33 and HF push status ([#137](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/137)) by @purvanshjoshi on 2026-12-05
- Notebook 31: label-stratified cluster control for W3.3 (verdict H0, narrow) ([#135](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/135)) by @purvanshjoshi on 2026-12-05

- docs: replace PDFs with Markdown as source of truth ([#82](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/82)) by @purvanshjoshi on 2026-11-18

- Notebook 15: longer and spaced k-mer XGBoost vs the GM12878 CNN edge ([#108](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/108)) by @purvanshjoshi on 2026-11-21


- docs: registry rows for runs 17-29 ([#129](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/129)) by @purvanshjoshi on 2026-12-03
- W4.3: CpG gradient biological follow-up (notebook 28) ([#125](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/125)) by @purvanshjoshi on 2026-12-03
- Notebook 29: learning curves, CNN vs k-mer XGBoost (W4.4) ([#124](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/124)) by @purvanshjoshi on 2026-12-03
- W3.1 K562 functional labels (notebook 24) ([#122](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/122)) by @purvanshjoshi on 2026-12-03
- Phase 2 visualizations and CNN filter motifs ([#3](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/3))
- Tomtom Motif Matching Results ([#7](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/7))
- PDF format of Tomtom results ([#8](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/8))
- Benchmark AttentionCNN and add Tomtom TSV/XML ([#9](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/9))
- Update Tomtom PDF with Manual Visualizations ([#10](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/10))
- Solidify Phase 1 baselines with dinucleotide/motif features and negative sampling strategies ([#14](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/14))
- Feature ablation notebook and diagnostic plots ([#15](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/15))
- Phase 2 deep learning baselines with multi-class and cross-cell-type generalization ([#17](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/17))
- Tests CI workflow, negative sampling reproducibility seed, and experiment logger ([#21](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/21))
- Standalone feature modules and single-sample SHAP plots ([#22](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/22))
- 100% Phase 1 Completion (Logs, Analysis, Docs) ([#23](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/23))
- Auto changelog workflow on PR merge ([#24](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/24))
- Professional CI/CD workflows (Dependabot, mypy, coverage, pre-commit, matrix tests, Docker, notebooks, license check) ([#25](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/25))
- Contributing tip to README ([#40](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/40))


- Notebook 16: publish repeat-coverage and JASPAR datasets to HF from Kaggle ([#110](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/110)) by @purvanshjoshi on 2026-11-24
- Bump `actions/upload-artifact` from 4 to 7 ([#31](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/31))
- Bump `docker/build-push-action` from 5 to 7 ([#30](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/30))
- Bump `docker/metadata-action` from 5 to 6 ([#29](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/29))
- Bump `docker/login-action` from 3 to 4 ([#28](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/28))
- Update `logomaker` requirement from >=0.8 to >=0.8.7 ([#35](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/35))
- Update `jupyter` requirement from >=1.0.0 to >=1.1.1 ([#34](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/34))
- Add requirements.txt ([#6](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/6))
- Restructure visualization folders ([#2](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/2))


- docs(manuscript): introduction update, abstract and discussion drafts, audit corrections ([#149](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/149)) by @purvanshjoshi on 2026-12-05
- Fix typo in CONTRIBUTING.md ([#43](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/43))
- Changelog section insertion + remove PR creation ([#42](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/42))
- Changelog workflow creates PR (branch protection) ([#39](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/39))
- License-check format flag + mypy non-blocking ([#38](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/38))
- Replace semantic-release with tag-based release (branch protection) ([#37](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/37))
- Dependabot config and semantic-release version ([#26](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/26))



- docs: describe actual run tracking and publishing practice (docs/08-experiment-tracking-mlops.md) ([#169](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/169)) by @purvanshjoshi on 2026-12-09
- docs: align pull request template with repo checks and conventions (.github/pull_request_template.md) ([#159](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/159)) by @purvanshjoshi on 2026-12-09
- docs: rewrite contributing guide to match repo workflow (CONTRIBUTING.md) ([#156](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/156)) by @purvanshjoshi on 2026-12-09

- docs(manuscript): first draft of the results section ([#142](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/142)) by @purvanshjoshi on 2026-12-05
- docs: record ENCODE uniform pipelines preprint citation ([#139](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/139)) by @purvanshjoshi on 2026-12-05
- docs(manuscript): resolve registry-version note and GC-confound placeholder ([#141](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/141)) by @purvanshjoshi on 2026-12-05



- docs(manuscript): related work with verified references and the RepeatMasker citation ([#151](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/151)) by @purvanshjoshi on 2026-12-06

- docs: registry rows 31-33 record the HF run-record upload ([#147](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/147)) by @purvanshjoshi on 2026-12-05
- feat: publish run records of notebooks 31-33 to Hugging Face (kernel 34) ([#145](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/145)) by @purvanshjoshi on 2026-12-05



- docs: plan and precommitted stage 1 rules for the DNA model mixture work ([#197](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/197)) by @purvanshjoshi on 2026-12-12

- docs: correct JASPAR version and list all tools subfolders ([#175](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/175)) by @purvanshjoshi on 2026-12-09
- docs: restructure data card as datasheet and correct JASPAR version (docs/data/DATA_CARD.md) ([#174](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/174)) by @purvanshjoshi on 2026-12-09
- docs: align contributor onboarding with current repo workflow (docs/12-contributor-onboarding.md) ([#173](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/173)) by @purvanshjoshi on 2026-12-09
- docs: add evaluation terms and flag changed decisions in glossary (docs/11-glossary-project-memory.md) ([#172](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/172)) by @purvanshjoshi on 2026-12-09
- docs: add verified milestone status and document control (docs/10-roadmap-milestones.md) ([#171](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/171)) by @purvanshjoshi on 2026-12-09
- docs: add status review and materialised risks to risk register (docs/09-risk-register.md) ([#170](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/170)) by @purvanshjoshi on 2026-12-09
- docs: restructure compute memo and add actual compute use (docs/07-compute-feasibility-memo.md) ([#168](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/168)) by @purvanshjoshi on 2026-12-09
- docs: add control block, contents and implementation status (docs/06-modeling-roadmap.md) ([#167](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/167)) by @purvanshjoshi on 2026-12-09
- docs: add control block, contents and superseded-by notes (docs/05-dataset-strategy.md) ([#166](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/166)) by @purvanshjoshi on 2026-12-09
- docs: add document control, contents and status pointers (docs/04-research-design-document.md) ([#165](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/165)) by @purvanshjoshi on 2026-12-09
- docs: add document control, contents and implementation-status notes (docs/03-technical-design-document.md) ([#164](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/164)) by @purvanshjoshi on 2026-12-09
- docs: add document control and implementation status to PRD (docs/02-product-requirements-document.md) ([#163](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/163)) by @purvanshjoshi on 2026-12-09
- docs: add document control and goal status to charter (docs/01-project-charter.md) ([#162](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/162)) by @purvanshjoshi on 2026-12-09
- docs: refresh beginner guide with current scope and links (docs/00-explain-like-im-new.md) ([#161](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/161)) by @purvanshjoshi on 2026-12-09
- docs: add document control, current-source pointers and full index (docs/README.md) ([#160](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/160)) by @purvanshjoshi on 2026-12-09

- docs: manuscript draft section on the language-model work (3.12) ([#198](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/198)) by @purvanshjoshi on 2026-12-12

- docs: tidy security policy and note credential handling (SECURITY.md) ([#158](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/158)) by @purvanshjoshi on 2026-12-09

- fix(exp45): ladder coordinate bug - wrong windows scored ([#231](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/231)) by @purvanshjoshi on 2026-12-24

- docs: add purpose line, attribution and consistent lists (CODE_OF_CONDUCT.md) ([#157](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/157)) by @purvanshjoshi on 2026-12-09



- docs: correct and sharpen manuscript section 3.12.6 (prior work) ([#206](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/206)) by @purvanshjoshi on 2026-12-12

- docs: add RQ10/RQ11 and language-model scope to the manuscript introduction ([#204](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/204)) by @purvanshjoshi on 2026-12-12

- feat: stage 0 smoke for DNA language-model probes (notebook 35) ([#196](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/196)) by @purvanshjoshi on 2026-12-12


- docs: experiments 64-67 complete: MIT-style probes, contamination, pretrained baselines (Sei), context bias - run records, write-ups, registry rows ([#215](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/215)) by @purvanshjoshi on 2026-12-24

- docs: experiments 53, 54, 56, 59 complete: adversarial negative mining, conservation-conditional evaluation, functional overlay, planted-motif calibration ([#217](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/217)) by @purvanshjoshi on 2026-12-24

- docs: experiment 40 AlphaGenome baseline - R1 H1 3/3, R2 PASS 3/3 (first score to clear the invariance bar), R4 composition-decodability probe ([#219](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/219)) by @purvanshjoshi on 2026-12-24

- docs: experiment 48 cross-cell AlphaGenome conditioning - R1 H1 3/3, conditioning survives composition control ([#221](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/221)) by @purvanshjoshi on 2026-12-24

- docs: experiment 52 10-seed variance decomposition - no stable headline gap, ensembles recover a small edge ([#223](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/223)) by @purvanshjoshi on 2026-12-24

- docs: experiment results - 49, 51, 55, 57, 58, 62 ([#213](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/213)) by @purvanshjoshi on 2026-12-23

- docs: restore the 48-hour acknowledgement commitment in SECURITY.md ([#202](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/202)) by @purvanshjoshi on 2026-12-12


- docs: tracker refresh - fleet completions and job IDs ([#229](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/229)) by @purvanshjoshi on 2026-12-24
- docs: experiment 50 adversarial GC recovery ([#227](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/227)) by @purvanshjoshi on 2026-12-24

- docs: update CHANGELOG.md with PRs 215-223 ([#225](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/225)) by @purvanshjoshi on 2026-12-23


- docs: experiments 44 cluster redraws and 46 CIM-2 shuffle-null ([#247](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/247)) by @purvanshjoshi on 2026-12-24

- docs: experiment 41 mini multi-track (mini-AlphaGenome) - R1 H0 3/3, R2 FAIL 3/3 ([#233](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/233)) by @purvanshjoshi on 2026-12-24

- docs: experiments 61 long-context and 63 hybrid CIM->XGBoost ([#237](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/237)) by @purvanshjoshi on 2026-12-24
- docs: experiment 47 fine-tuned vs frozen Caduceus ([#235](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/235)) by @purvanshjoshi on 2026-12-24



- docs: experiment 60 small-scale SSL test ([#245](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/245)) by @purvanshjoshi on 2026-12-24
- docs: experiment 42 full learning-curve grid ([#243](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/243)) by @purvanshjoshi on 2026-12-24

- docs: update CHANGELOG.md with PR #233 ([#239](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/239)) by @purvanshjoshi on 2026-12-24
- docs: experiment 43 Caduceus+CNN stack and residual ([#241](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/241)) by @purvanshjoshi on 2026-12-24



- docs: experiment 45 shuffle-ladder multi-seed (rerun) ([#253](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/253)) by @purvanshjoshi on 2026-12-24

- docs: programme synthesis (experiments 39-67) + tracker completion for 55/57/58/62 ([#251](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/251)) by @purvanshjoshi on 2026-12-24

- docs: correction to cluster_control_w33.md per experiment 44 ([#249](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/249)) by @purvanshjoshi on 2026-12-24


- docs: precommitted plan for experiment 69 (AlphaGenome invariance under 2/4 kb context scaling) ([#259](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/259)) by @purvanshjoshi on 2026-12-24

- feat: experiment 68 seed ensembles under the matched protocol (plan + script) ([#260](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/260)) by @purvanshjoshi on 2026-12-24

- feat: experiment 69 AlphaGenome context-scaling scoring script (2kb/4kb windows) ([#263](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/263)) by @purvanshjoshi on 2026-12-24

- docs: precommitted hybrid scaling-curve plan for experiment 70 ([#264](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/264)) by @purvanshjoshi on 2026-12-24

- feat: experiment 70 hybrid scaling-curve job script ([#265](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/265)) by @purvanshjoshi on 2026-12-24

- fix(exp69): verify genome sha256 per download attempt with retry before asserting ([#268](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/268)) by @purvanshjoshi on 2026-12-24

- fix(exp69): correct the pinned genome sha256 ([#271](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/271)) by @purvanshjoshi on 2026-12-24

- docs: remove duplicate changelog entry for PR #253 ([#257](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/257)) by @purvanshjoshi on 2026-12-24
- fix(exp69): correct pinned genome sha256 constant ([#271](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/271)) by @purvanshjoshi on 2026-12-24


### Added



### Documentation

- docs: update CHANGELOG.md with PRs 259-271 ([#273](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/273)) by @purvanshjoshi on 2026-12-24
- docs: experiments 69 AG context scaling and 70 hybrid scaling curve ([#275](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/275)) by @purvanshjoshi on 2026-12-24


### Documentation

- docs: experiment 68 seed ensembles under the matched protocol ([#277](https://github.com/PxA-Labs/interpretable-regulatory-genomics/pull/277)) by @purvanshjoshi on 2026-12-24