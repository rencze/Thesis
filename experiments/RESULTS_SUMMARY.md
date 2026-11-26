# Milestone 4 — Full Results and Discussion

Experiment run: 2026-11-26 15:18 UTC

## Scope, data integrity, and leakage controls

The active input is the 600-record curated clean release joined one-to-one to its saved CV group map by Record. The sole model input is Original text as stored; Final matrix label is the target. No restricted master file was read. Preprocessing lowercases and collapses whitespace, preserves language-specific particles, removes no English stopwords, and performs no stemming. TF-IDF is fitted within each applicable training split, uses min_df=2 and L2 normalization, and has no stopword list.

Both required SHA-256 digests, row and class counts, Record alignment, 478 canonical groups, saved folds 1–5, and zero cross-fold group overlap were asserted before fitting. Fold 5 is separately reserved for the offline replay simulation and was not used to select its anchor or feedback batches.

| Integrity item | Verified value |
| --- | ---: |
| Release rows / class counts | 600 / Valid 200, Suspicious 200, Spam 200 |
| Canonical group count | 478 |
| Record join | 600 one-to-one matches |
| Fold sizes | {1: 120, 2: 119, 3: 121, 4: 120, 5: 120} |
| Reddit / non-Reddit | 349 / 251 |
| Release SHA-256 | 94B0E9FF220FCD563B4BCE08DE9CA4822898DCCD8FCBF365E44B9B1CFFFC77D4 |
| Group-map SHA-256 | 14B35FB0170C0F2AEE25F817251EDEC6FF81B6D88D5CFEEA51B5917E4132447C |

## Five-fold model comparison

The saved proposed_validation_fold values define the common outer test folds. Tuning used four inner StratifiedGroupKFold splits (shuffle=True, random_state=42), grouped by group_id, with the complete normalization, TF-IDF, and estimator pipeline refitted inside each inner training split. Macro-F1 selected parameters; exact ties favored stronger regularization (lower C or higher alpha). Default rows use C=1.0 for LinearSVC and LogisticRegression, and alpha=1.0 for MultinomialNB. LogisticRegression used max_iter=10000 to allow convergence.

### Accuracy and Macro-F1

| Model | Accuracy (mean ± SD) | Macro-F1 (mean ± SD) | C / alpha by outer fold |
| --- | --- | --- | --- |
| LinearSVC default | 0.5701 ± 0.0375 | 0.5653 ± 0.0405 | 1, 1, 1, 1, 1 |
| LinearSVC tuned | 0.5751 ± 0.0502 | 0.5705 ± 0.0536 | 0.5, 0.5, 0.5, 0.5, 0.1 |
| MultinomialNB default | 0.5818 ± 0.0435 | 0.5768 ± 0.0460 | 1, 1, 1, 1, 1 |
| MultinomialNB tuned | 0.5984 ± 0.0507 | 0.5950 ± 0.0543 | 1, 0.1, 0.1, 0.1, 0.5 |
| LogisticRegression default | 0.5702 ± 0.0509 | 0.5680 ± 0.0514 | 1, 1, 1, 1, 1 |
| LogisticRegression tuned | 0.5568 ± 0.0501 | 0.5532 ± 0.0517 | 0.5, 1, 0.5, 2, 0.5 |

### Per-class metrics (mean ± sample SD across five folds)

| Model | Class | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| LinearSVC default | Valid | 0.5686 ± 0.0422 | 0.5001 ± 0.0778 | 0.5299 ± 0.0574 |
| LinearSVC default | Suspicious | 0.4819 ± 0.0351 | 0.4750 ± 0.0791 | 0.4775 ± 0.0582 |
| LinearSVC default | Spam | 0.6503 ± 0.0762 | 0.7350 ± 0.0627 | 0.6884 ± 0.0631 |
| LinearSVC tuned | Valid | 0.5968 ± 0.0566 | 0.5201 ± 0.0981 | 0.5530 ± 0.0774 |
| LinearSVC tuned | Suspicious | 0.4823 ± 0.0523 | 0.4750 ± 0.0829 | 0.4779 ± 0.0678 |
| LinearSVC tuned | Spam | 0.6396 ± 0.0723 | 0.7300 ± 0.0481 | 0.6807 ± 0.0584 |
| MultinomialNB default | Valid | 0.6583 ± 0.0664 | 0.4705 ± 0.0670 | 0.5457 ± 0.0556 |
| MultinomialNB default | Suspicious | 0.4820 ± 0.0597 | 0.5150 ± 0.0945 | 0.4972 ± 0.0738 |
| MultinomialNB default | Spam | 0.6295 ± 0.0534 | 0.7600 ± 0.0137 | 0.6875 ± 0.0317 |
| MultinomialNB tuned | Valid | 0.6548 ± 0.0506 | 0.5252 ± 0.1068 | 0.5794 ± 0.0825 |
| MultinomialNB tuned | Suspicious | 0.5105 ± 0.0574 | 0.5400 ± 0.0945 | 0.5237 ± 0.0724 |
| MultinomialNB tuned | Spam | 0.6436 ± 0.0647 | 0.7300 ± 0.0326 | 0.6820 ± 0.0351 |
| LogisticRegression default | Valid | 0.6064 ± 0.0494 | 0.5259 ± 0.1022 | 0.5586 ± 0.0671 |
| LogisticRegression default | Suspicious | 0.4675 ± 0.0642 | 0.4900 ± 0.0978 | 0.4760 ± 0.0756 |
| LogisticRegression default | Spam | 0.6477 ± 0.0713 | 0.6950 ± 0.0512 | 0.6694 ± 0.0566 |
| LogisticRegression tuned | Valid | 0.5843 ± 0.0639 | 0.5108 ± 0.0996 | 0.5403 ± 0.0706 |
| LogisticRegression tuned | Suspicious | 0.4536 ± 0.0602 | 0.4600 ± 0.1009 | 0.4546 ± 0.0789 |
| LogisticRegression tuned | Spam | 0.6345 ± 0.0667 | 0.7000 ± 0.0500 | 0.6646 ± 0.0543 |

### Pooled out-of-fold confusion matrices

Rows are actual labels; columns are predicted labels. Class order is Valid, Suspicious, Spam.

#### LinearSVC default

| Actual \ Predicted | Valid | Suspicious | Spam |
| --- | --- | --- | --- |
| Valid | 100 | 67 | 33 |
| Suspicious | 57 | 95 | 48 |
| Spam | 19 | 34 | 147 |

#### LinearSVC tuned

| Actual \ Predicted | Valid | Suspicious | Spam |
| --- | --- | --- | --- |
| Valid | 104 | 64 | 32 |
| Suspicious | 53 | 95 | 52 |
| Spam | 17 | 37 | 146 |

#### MultinomialNB default

| Actual \ Predicted | Valid | Suspicious | Spam |
| --- | --- | --- | --- |
| Valid | 94 | 73 | 33 |
| Suspicious | 39 | 103 | 58 |
| Spam | 11 | 37 | 152 |

#### MultinomialNB tuned

| Actual \ Predicted | Valid | Suspicious | Spam |
| --- | --- | --- | --- |
| Valid | 105 | 63 | 32 |
| Suspicious | 41 | 108 | 51 |
| Spam | 14 | 40 | 146 |

#### LogisticRegression default

| Actual \ Predicted | Valid | Suspicious | Spam |
| --- | --- | --- | --- |
| Valid | 105 | 67 | 28 |
| Suspicious | 53 | 98 | 49 |
| Spam | 16 | 45 | 139 |

#### LogisticRegression tuned

| Actual \ Predicted | Valid | Suspicious | Spam |
| --- | --- | --- | --- |
| Valid | 102 | 68 | 30 |
| Suspicious | 56 | 92 | 52 |
| Spam | 18 | 42 | 140 |

### Platform slice diagnostics (tuned LinearSVC, pooled OOF predictions)

| Slice | n | Macro-F1 |
| --- | --- | --- |
| Within-Reddit | 349 | 0.5278 |
| Non-Reddit | 251 | 0.4308 |

## Statistical model comparisons

McNemar tests use paired out-of-fold correctness for tuned LinearSVC versus each tuned baseline. b counts cases LinearSVC gets correct and the comparator gets wrong; c counts the reverse. The exact two-sided binomial test uses n=b+c and p=0.5. Paired t-tests compare the five corresponding outer-fold Macro-F1 values; shared outer-training data means the five pairs are dependent, so the test is descriptive and should be interpreted cautiously.

| Comparison | b: SVC correct / comparator wrong | c: reverse | McNemar exact p | Fold Macro-F1 differences | Paired t | t-test p |
| --- | --- | --- | --- | --- | --- | --- |
| LinearSVC tuned vs MultinomialNB tuned | 38 | 52 | 0.170242 | -0.0014, -0.0143, -0.0299, -0.0357, -0.0410 | -3.3587 | 0.0283395 |
| LinearSVC tuned vs LogisticRegression tuned | 25 | 14 | 0.108129 | +0.0355, +0.0080, +0.0558, -0.0204, +0.0078 | 1.3291 | 0.254555 |

## Feature ablation

All ablations use the same five saved outer folds and LinearSVC C=1.0. Each vectorizer is fit only on its fold's training text. The combined word/character system is a FeatureUnion of word (1,2) and char_wb (3,5), both min_df=2 and sublinear TF with L2 normalization.

| Representation | Macro-F1 (mean ± SD) | Fold Macro-F1 values | Mean difference vs full |
| --- | --- | --- | --- |
| Full: word (1,2), sublinear TF | 0.5653 ± 0.0405 | 0.5570, 0.6188, 0.5783, 0.5066, 0.5656 | +0.0000 |
| Unigrams only: word (1,1) | 0.5718 ± 0.0543 | 0.5464, 0.6115, 0.6262, 0.4913, 0.5838 | +0.0066 |
| Linear term frequency: sublinear_tf=False | 0.5568 ± 0.0422 | 0.5637, 0.5680, 0.5795, 0.4835, 0.5893 | -0.0084 |
| Word (1,2) + char_wb (3,5) | 0.5662 ± 0.0435 | 0.5538, 0.5951, 0.5765, 0.4974, 0.6080 | +0.0009 |

## OOF margin routing threshold sweep

The score margin is the difference between the largest and second-largest LinearSVC one-vs-rest decision scores; it is not a probability. An item routes to human review when its predicted class is Suspicious or its margin is below tau. The counterfactual false-quarantine count is the number of reference-Valid records predicted Spam with margin at least tau. This is a triage diagnostic only: the model does not discard a complaint or make an official decision. Tau was selected on OOF predictions by the stated zero-Valid-to-Spam constraint and minimum review rate where possible; it is an empirical operating threshold, not probability calibration.

| tau | Human review n | Human review % | Valid predicted Spam outside review |
| --- | --- | --- | --- |
| 0.1 | 262 | 43.67% | 23 |
| 0.2 | 330 | 55.00% | 15 |
| 0.3 | 380 | 63.33% | 11 |
| 0.4 | 419 | 69.83% | 8 |
| 0.5 | 455 | 75.83% | 4 |
| 0.6 | 484 | 80.67% | 2 |
| 0.7 | 507 | 84.50% | 2 |
| 0.8 | 529 | 88.17% | 2 |
| 0.9 | 538 | 89.67% | 2 |
| 1.0 | 553 | 92.17% | 0 |

Selected provisional OOF tau: 1.0; review routing 553/600 (92.17%); Valid-to-Spam counterfactual quarantines 0. Rule: lowest OOF review rate among grid thresholds with zero Valid-to-Spam quarantines.

## Controlled Offline Batch Replay Simulation using Curated Reference Labels

No independent external barangay review-label file exists for this run. The replay therefore uses Final matrix label solely as a simulated reviewer-confirmed reference label, and is not evidence of actual human verification, field annotation, deployed HITL learning, or a causal workload reduction. Selection uses model outputs/text and group constraints; the curated labels are revealed only when a selected simulated record is added to training. Fold 5 (120 records, 100 groups) remains untouched for the replay test. Folds 1–4 are partitioned with six-way StratifiedGroupKFold, grouped by group_id, into an anchor and held-out simulated review pool; the split nearest the requested 400/80 sizes is selected. The anchor-only model's C is chosen by four-fold grouped tuning and then held fixed for all rounds to isolate the addition of records.

Two selection strategies are simulated from the same review pool. Uncertainty selects the 20 lowest current-model margins, one record per group, and recomputes margins after each retraining. Stratified random intake samples 20 unique groups in proportion to the current model's predicted classes using a fixed seed; it does not stratify by the hidden curated target. Round 1 adds 20 records, and Round 2 adds a further 20 (40 cumulative). All selected labels are curated reference labels, not human-verified labels.

Replay partition: anchor n=400 (316 groups); simulated review pool n=80 (62 groups); Fold 5 evaluation n=120 (100 groups). The selected anchor/pool split was split 1 of six. Anchor-selected LinearSVC C=0.1.

| Selection strategy | Round | Cumulative added | Training n | Accuracy | Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| Shared Round 0 baseline | 0 | 0 | 400 | 0.5833 | 0.5811 |
| Uncertainty (lowest margin) | 1 | 20 | 420 | 0.6083 | 0.6061 |
| Uncertainty (lowest margin) | 2 | 40 | 440 | 0.6250 | 0.6224 |
| Stratified random intake (by current predicted class) | 1 | 20 | 420 | 0.6000 | 0.5973 |
| Stratified random intake (by current predicted class) | 2 | 40 | 440 | 0.6167 | 0.6147 |

### Simulated batch composition by curated reference label

| Strategy | Batch | n | Valid reference | Suspicious reference | Spam reference |
| --- | --- | --- | --- | --- | --- |
| Uncertainty (lowest margin) | 1 | 20 | 5 | 8 | 7 |
| Uncertainty (lowest margin) | 2 | 20 | 2 | 8 | 10 |
| Stratified random intake (by current predicted class) | 1 | 20 | 6 | 4 | 10 |
| Stratified random intake (by current predicted class) | 2 | 20 | 5 | 9 | 6 |

### Round 0 versus Round 2 exact McNemar tests on Fold 5

| Round 2 strategy | b: Round 0 correct / Round 2 wrong | c: Round 2 correct / Round 0 wrong | Exact two-sided p |
| --- | --- | --- | --- |
| Uncertainty (lowest margin) | 2 | 7 | 0.179688 |
| Stratified random intake (by current predicted class) | 2 | 6 | 0.289062 |

This experiment is a controlled simulation under curated reference labels. It must not be described as externally human-verified feedback or as evidence that real officials' feedback improves the model. The held-out Fold 5 metrics are used only here for the prespecified replay comparison; the five-fold OOF summaries above are the general model comparison.

## Full-release model and weighted features

For the artifact, a five-fold group-aware search on the full 600-record release selected LinearSVC C=1 by mean inner Macro-F1; this value is used for the full-release fit. The performance estimates above remain based on held-out outer predictions. The saved bundle contains the fitted normalization + TF-IDF + LinearSVC pipeline, corpus hashes, selected C, the provisional OOF tau, label order, feature settings, and an explicit human-authority / no-auto-discard policy.

The following coefficients are from the full-release LinearSVC and are descriptive model weights, not causal explanations. Top 15 positive and top 10 negative features are listed for each one-vs-rest class.

| Class | Direction | Rank | Feature | LinearSVC weight |
| --- | --- | --- | --- | --- |
| Spam | Positive | 1 | davao | 1.798829 |
| Spam | Positive | 2 | hello | 1.550379 |
| Spam | Positive | 3 | cebu | 1.426088 |
| Spam | Positive | 4 | iloilo | 1.252660 |
| Spam | Positive | 5 | city | 1.165446 |
| Spam | Positive | 6 | my | 1.057920 |
| Spam | Positive | 7 | here | 0.997040 |
| Spam | Positive | 8 | san | 0.931554 |
| Spam | Positive | 9 | ask | 0.930449 |
| Spam | Positive | 10 | internet | 0.882633 |
| Spam | Positive | 11 | gikan | 0.859007 |
| Spam | Positive | 12 | dc | 0.854125 |
| Spam | Positive | 13 | pero | 0.812048 |
| Spam | Positive | 14 | pldt | 0.799294 |
| Spam | Positive | 15 | daw | 0.791966 |
| Spam | Negative | 1 | water | -1.088288 |
| Spam | Negative | 2 | was | -0.794287 |
| Spam | Negative | 3 | dalan | -0.785031 |
| Spam | Negative | 4 | are | -0.769836 |
| Spam | Negative | 5 | now and | -0.685704 |
| Spam | Negative | 6 | kaayo ang | -0.682562 |
| Spam | Negative | 7 | have to | -0.662415 |
| Spam | Negative | 8 | the | -0.660154 |
| Spam | Negative | 9 | aning | -0.576744 |
| Spam | Negative | 10 | og | -0.575094 |
| Suspicious | Positive | 1 | neighborhood | 1.130087 |
| Suspicious | Positive | 2 | are | 1.103556 |
| Suspicious | Positive | 3 | halos | 1.083779 |
| Suspicious | Positive | 4 | already | 1.024392 |
| Suspicious | Positive | 5 | dalan | 1.020507 |
| Suspicious | Positive | 6 | noticed | 0.970613 |
| Suspicious | Positive | 7 | man | 0.913858 |
| Suspicious | Positive | 8 | noise | 0.876975 |
| Suspicious | Positive | 9 | past | 0.871670 |
| Suspicious | Positive | 10 | it | 0.868408 |
| Suspicious | Positive | 11 | now and | 0.863288 |
| Suspicious | Positive | 12 | maintenance | 0.857806 |
| Suspicious | Positive | 13 | lighting | 0.850442 |
| Suspicious | Positive | 14 | sigeg | 0.848614 |
| Suspicious | Positive | 15 | kay grabe | 0.847082 |
| Suspicious | Negative | 1 | so | -1.468436 |
| Suspicious | Negative | 2 | time | -0.960949 |
| Suspicious | Negative | 3 | days | -0.894862 |
| Suspicious | Negative | 4 | small | -0.891535 |
| Suspicious | Negative | 5 | trash | -0.851452 |
| Suspicious | Negative | 6 | here | -0.848139 |
| Suspicious | Negative | 7 | davao city | -0.840962 |
| Suspicious | Negative | 8 | cebu | -0.829379 |
| Suspicious | Negative | 9 | barangay | -0.796380 |
| Suspicious | Negative | 10 | about | -0.747441 |
| Valid | Positive | 1 | so | 1.191174 |
| Valid | Positive | 2 | small | 1.165231 |
| Valid | Positive | 3 | the water | 0.939868 |
| Valid | Positive | 4 | our | 0.902302 |
| Valid | Positive | 5 | waste | 0.867281 |
| Valid | Positive | 6 | isa ka | 0.866753 |
| Valid | Positive | 7 | man na | 0.843311 |
| Valid | Positive | 8 | rain | 0.841591 |
| Valid | Positive | 9 | maa | 0.832171 |
| Valid | Positive | 10 | luoy | 0.826129 |
| Valid | Positive | 11 | the lights | 0.803529 |
| Valid | Positive | 12 | diria | 0.797667 |
| Valid | Positive | 13 | in very | 0.796554 |
| Valid | Positive | 14 | drivers | 0.791612 |
| Valid | Positive | 15 | diri | 0.789958 |
| Valid | Negative | 1 | davao | -1.623115 |
| Valid | Negative | 2 | hello | -1.257672 |
| Valid | Negative | 3 | city | -0.902431 |
| Valid | Negative | 4 | house | -0.784365 |
| Valid | Negative | 5 | already | -0.778702 |
| Valid | Negative | 6 | in davao | -0.777454 |
| Valid | Negative | 7 | mo | -0.772338 |
| Valid | Negative | 8 | to | -0.761154 |
| Valid | Negative | 9 | your | -0.758650 |
| Valid | Negative | 10 | we | -0.751165 |

## Reproducibility and interpretation notes

Python 3.13.5; scikit-learn 1.8.0; pandas 3.0.2; numpy 2.4.4; scipy 1.17.1; joblib 1.5.3. random_state=42. SHA-256 values are recorded in the integrity table.

The curated corpus is balanced by purposive quota sampling and is not a prevalence sample. Platform composition is skewed (including a high Reddit share in Spam), and short news excerpts can omit context needed to interpret a quoted complaint. Report platform-slice metrics as diagnostics rather than estimates of deployment performance. No resampling, SMOTE, stemming, or English stopword stripping was used. The classifier supplies preliminary triage only; Suspicious is displayed to staff as Needs Human Review, and officials retain final authority.
