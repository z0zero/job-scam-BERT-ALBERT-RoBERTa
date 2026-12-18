# Reviewer probe reproduction (task R3)

This file checks every number that a v1 adversarial reviewer computed on EMSCAD or on other data. The source is `docs/research/job-scam-novelty/v2/data/v1-review-records.json`. Each number was recomputed by the scripts `src/20_probe_cues.py` to `src/26_probe_external.py`. The reviewers' own scratch files were used only to recover definitions, never as results. Numbers that the reviewers quoted from papers are not checked here; see the list of excluded items at the end.

Vocabulary: a *lexical similarity cluster* is a single-linkage component of word 1-2 gram TF-IDF cosine >= t (the reviewers called these "campaigns"). The purge contrast measures *sensitivity to near-duplicate removal*. It does not measure memorisation, and no causal reading is implied.

Status counts: REPRODUCED 80, SENSITIVE 9, NOT-REPRODUCIBLE 10

Tolerance: counts must match exactly. Other values must match within half a unit of the last printed digit, or one unit for values that come from a fitted model. Items where the reviewer wrote "about" have the explicit tolerance given in `src/rp_claims.py`.

| id | source | claim (abridged) | definition in record sufficient? | claimed | reproduced | status |
| --- | --- | --- | --- | --- | --- | --- |
| RP01 | C0 validity-feasibility (JobClone-CS (contrast set)) | My crude regex for fee, messaging-app, ID/bank and money-transfer cues matched 27 of 866 EMSCAD fraud postings (3.1%) and 1,774 of 17,014 legitimate ones (10.4%). | partly | fraud matches: 27; fraud %: 3.1; legit matches: 1,774; legit %: 10.4 | fraud matches: 27; fraud %: 3.12; legit matches: 1,774; legit %: 10.43 | **REPRODUCED** |
| RP02 | C0 validity-feasibility (JobClone-CS (contrast set)) | ID or bank terms appear in 7.7% of legitimate postings. | partly | legit % with bank/ID term: 7.7 | legit % with bank/ID term: 7.69 | **REPRODUCED** |
| RP03 | C0 validity-feasibility (JobClone-CS (contrast set)) | 82% of empty-profile postings are legitimate (pilot). | yes | % legit among empty-profile postings: 82 | % legit among empty-profile postings: 82.3 | **REPRODUCED** |
| RP04 | C0 validity-feasibility (JobClone-CS (contrast set)) | Adding 50 or 200 payload-injected training postings per family left held-out-wording flips at 0-1.7% over three seeds. | no |  | The reviewer's script adv/aug.py was overwritten by the attack-6.1 reviewer (the file now holds the 300-posting version, reproduced as RP84). Its payload and held-out sentence lists are lost; only an output file (adv/aug.json) survives, without the inputs that produced it. | **NOT-REPRODUCIBLE** |
| RP05 | C0 validity-feasibility (JobClone-CS (contrast set)) | My pre-written regex caught 9 of 24 hand-written payload sentences. | no |  | adv/sent.py survives and shows the regex, but it reads the 24 sentences (FLIP) and 8 controls (CTRL) from the overwritten adv/aug.py; the sentences are lost. | **NOT-REPRODUCIBLE** |
| RP06 | C0 validity-feasibility (JobClone-CS (contrast set)) | A few-shot sentence-level detector at 1% false-flag caught, by family: fee 28-34%, off-platform contact 0-2%, ID/bank 59-64%, easy money 0-33%. | no |  | Inputs lost (same sentence lists as RP05). adv/sent.py shows the detector was NOT an LLM: a TF-IDF + logistic regression trained on 3 sentences per family repeated 200 times against sentences of 3,000 legitimate postings. 'Few-shot' therefore means few distinct positive sentences. | **NOT-REPRODUCIBLE** |
| RP07 | C0 validity-feasibility (JobClone-CS (contrast set)) | It false-flipped 21-26% of controls that mention fees or bank details benignly. (Repeated by the judge and the critic: 'few-shot detector false-flagged 21-26% of controls'.) | no |  | Control sentences lost (adv/aug.py overwritten). The detector was TF-IDF + logistic regression, not an LLM; the number must not be read as an LLM false-flag rate. | **NOT-REPRODUCIBLE** |
| RP08 | C0 validity-feasibility (JobClone-CS (contrast set)) | In my 100-row Djinni sample, 0 rows had an email and 3 had a URL. (Search record: offset 5000; 0 messaging-app mentions; median 232 words.) | partly | rows with e-mail: 0; rows with URL: 3; rows with messaging app: 0; median words: 232 | rows with e-mail: 0; rows with URL: 3; rows with messaging app: 0; median words: 232.0 | **REPRODUCED** |
| RP09 | C1 validity-feasibility (Reference-conditioned clone detection) | Of the 10 natural fraud-to-legit pairs at cosine >= 0.8, the fraud member has an empty company profile and no logo in 10 of 10. | yes | pairs: 10; fraud member empty profile and no logo: 10 | pairs: 10; fraud member empty profile and no logo: 10 | **REPRODUCED** |
| RP10 | C1 validity-feasibility (Reference-conditioned clone detection) | In 4 of the 10 the legit member also has no profile and no logo ... That leaves about 6 genuine clone candidates from 5 legit sources. (Judge: 'only about 6 look like real clones'.) | yes | legit member also anonymous: 4; remaining clone candidates: 6; distinct legit sources: 5 | legit member also anonymous: 4; remaining clone candidates: 6; distinct legit sources: 5 | **REPRODUCED** |
| RP11 | C1 validity-feasibility (Reference-conditioned clone detection) | Among 5,665 natural legit-legit pairs, profile presence differs in 0.4% and the logo flag in 0.3%. | no | pairs: 5,665; profile presence differs %: 0.4; logo differs %: 0.3 | pairs: 5,665; profile presence differs %: 0.37; logo differs %: 0.30 | **REPRODUCED** |
| RP12 | C1 validity-feasibility (Reference-conditioned clone detection) | Regexes for fee requests, messaging-app contact and bank or ID requests match 9 of 866 EMSCAD fraud postings (1.0%) and 478 of 17,014 legit ones (2.8%). | no | (fraud, legit) matches: (9, 478) | rule.py fee/messaging/bank-ID (attack 0.1): (27, 1,687); r1.py strict (attack 5.1): (26, 982); cue.py first three families (attack 6.0): (46, 1,381); redflag.py strict (attack 6.1): (59, 1,921) | **SENSITIVE** |
| RP13 | C1 validity-feasibility (Reference-conditioned clone detection) | I built pairs from 3,915 non-identical legit near-duplicates. | partly | non-identical pairs: 3,915 | non-identical pairs: 3,915 | **REPRODUCED** |
| RP14 | C1 validity-feasibility (Reference-conditioned clone detection) | Suspect-only vs diff-only TF-IDF+LR: same templates PR-AUC 0.999 F1 0.986 / PR-AUC 1.000 F1 0.963; held-out wording ROC 0.627 recall 0.057 / ROC 0.831 recall 0.312. | no |  | Script and payload sentence sets lost (adv/scripts/a1-a3.py were overwritten, as the judge recorded). The split, the positive rate, the insertion position and the sentence lists are not stated. | **NOT-REPRODUCIBLE** |
| RP15 | C1 validity-feasibility (Reference-conditioned clone detection) | A keyword regex on the suspect alone reached F1 0.783 against 0.796 on the diff. | no |  | Depends on the lost payload sentences and the lost regex (see RP14). | **NOT-REPRODUCIBLE** |
| RP16 | C1 validity-feasibility (Reference-conditioned clone detection) | Diff length alone gives ROC about 0.73, because positives always carry extra text. | no |  | Depends on the lost payload sentences (see RP14). | **NOT-REPRODUCIBLE** |
| RP17 | C1 validity-feasibility (Reference-conditioned clone detection) | A contact swap ... rule fires on 5.8% of natural benign pairs (328 of 5,665). | partly | pairs: 328; %: 5.8 | pairs: 328; %: 5.79 | **REPRODUCED** |
| RP18 | C1 validity-feasibility (Reference-conditioned clone detection) | 31% of the 5,665 pairs are identical text and 40% have identical body fields. | partly | identical text %: 31; identical body %: 40 | identical text %: 30.9; identical body %: 39.6 | **REPRODUCED** |
| RP19 | C1 validity-feasibility (Reference-conditioned clone detection) | 92.5% share the same non-empty profile; variation is mostly location (58%) and title (49%). | partly | same non-empty profile %: 92.5; location differs %: 58; title differs %: 49 | same non-empty profile %: 92.52; location differs %: 57.9; title differs %: 49.3 | **REPRODUCED** |
| RP20 | C1 validity-feasibility (Reference-conditioned clone detection) | Ten employers supply 33% of non-identical pairs and 36 supply half. | no | top-10 share %: 33; employers for half: 36 | top-10 share %: 33.3; employers for half: 36 | **REPRODUCED** |
| RP21 | C1 validity-feasibility (Reference-conditioned clone detection) | Hard negatives (innocent salary or contact difference) number 666 pairs from 269 employers. | partly | pairs: 666; employers: 269 | pairs: 666; employers: 269 | **REPRODUCED** |
| RP22 | C2 validity-feasibility (Mitigation (v1 title: template-memorisation gap)) | 20 seeds, TF-IDF fitted on train only. Random split: F1 at threshold 0 = 0.871, F1 at validation-tuned threshold = 0.878, PR-AUC 0.932, recall at precision 0.9 = 0.858. | partly | F1@0: 0.871; F1@val-thr: 0.878; PR-AUC: 0.932; R@P0.9: 0.858 | F1@0: 0.8707; F1@val-thr: 0.8777; PR-AUC: 0.9323; R@P0.9: 0.8581 | **REPRODUCED** |
| RP23 | C2 validity-feasibility (Mitigation (v1 title: template-memorisation gap)) | Cluster-disjoint split: 0.765 (sd 0.063, range 0.63-0.85), 0.809, 0.866 (sd 0.052), 0.749. | partly | F1@0: 0.765; F1@0 sd: 0.063; F1@0 range: 0.63-0.85; F1@val-thr: 0.809; PR-AUC: 0.866; PR-AUC sd: 0.052; R@P0.9: 0.749 | F1@0: 0.7648; F1@0 sd: 0.0625; F1@0 range: 0.629-0.850; F1@val-thr: 0.8091; PR-AUC: 0.8662; PR-AUC sd: 0.0523; R@P0.9: 0.7489 | **REPRODUCED** |
| RP24 | C2 validity-feasibility (Mitigation (v1 title: template-memorisation gap)) | Gaps: 0.106 F1 at fixed threshold, 0.069 F1 at tuned threshold, 0.066 PR-AUC. | yes | F1@0 gap: 0.106; F1@val gap: 0.069; PR-AUC gap: 0.066 | F1@0 gap: 0.1059; F1@val gap: 0.0686; PR-AUC gap: 0.0661 | **REPRODUCED** |
| RP25 | C2 validity-feasibility (Mitigation (v1 title: template-memorisation gap)) | On identical splits with an identical model, fitting the TF-IDF vocabulary on the full corpus instead of train only moves grouped F1 at threshold 0 from 0.765 to 0.707 while PR-AUC stays at 0.866 versus 0.867. | partly | F1@0 full-corpus vocabulary: 0.707; PR-AUC full-corpus vocabulary: 0.867 | F1@0 full-corpus vocabulary: 0.7068; PR-AUC full-corpus vocabulary: 0.8667 | **REPRODUCED** |
| RP26 | C2 validity-feasibility (Mitigation (v1 title: template-memorisation gap)) | 30 grouped splits, paired differences against the class-weighted baseline: one posting per cluster: F1 -0.001 [-0.005, +0.002]; PR-AUC -0.004 [-0.006, -0.001]. | partly | F1 diff: -0.001; F1 CI: -0.005-0.002; PR-AUC diff: -0.004; PR-AUC CI: -0.006--0.001 | F1 diff: -0.0014; F1 CI: -0.0046-0.0019; PR-AUC diff: -0.0038; PR-AUC CI: -0.0064--0.0014 | **REPRODUCED** |
| RP27 | C2 validity-feasibility (Mitigation (v1 title: template-memorisation gap)) | With train-only TF-IDF and tuned thresholds (20 splits): F1 -0.008 [-0.017, -0.000], PR-AUC -0.005, recall at P0.9 -0.012. | partly | F1@val diff: -0.008; F1@val CI: -0.017--0.000; PR-AUC diff: -0.005; R@P0.9 diff: -0.012 | F1@val diff: -0.0077; F1@val CI: -0.0168--0.0005; PR-AUC diff: -0.0049; R@P0.9 diff: -0.0125 | **REPRODUCED** |
| RP28 | C2 validity-feasibility (Mitigation (v1 title: template-memorisation gap)) | Campaign-balanced weights (arm 6): F1 +0.001 [-0.002, +0.003]; PR-AUC -0.002. Square-root tempering: the same. | partly | F1 diff: 0.001; F1 CI: -0.002-0.003; PR-AUC diff: -0.002; sqrt: F1 diff ('the same'): 0.001; sqrt: PR-AUC diff ('the same'): -0.002 | F1 diff: 0.0005; F1 CI: -0.0023-0.0034; PR-AUC diff: -0.0025; sqrt: F1 diff ('the same'): 0.0003; sqrt: PR-AUC diff ('the same'): -0.0008 | **REPRODUCED** |
| RP29 | C2 validity-feasibility (Mitigation (v1 title: template-memorisation gap)) | Template-token removal: F1 at threshold 0 rises by +0.045 and +0.083, but PR-AUC falls by -0.005 and -0.013 and precision falls by 6 points in the second variant. | partly | A3 F1 diff: 0.045; A3b F1 diff: 0.083; A3 PR-AUC diff: -0.005; A3b PR-AUC diff: -0.013; A3b precision diff (points): -6 | A3 F1 diff: 0.0449; A3b F1 diff: 0.0833; A3 PR-AUC diff: -0.0050; A3b PR-AUC diff: -0.0131; A3b precision diff (points): -6.0 | **REPRODUCED** |
| RP30 | C2 validity-feasibility (Mitigation (v1 title: template-memorisation gap)) | Payload counterfactual augmentation (600 postings, 10 splits): PR-AUC falls by -0.039 [-0.059, -0.024]. Flags 99% of test legit postings carrying a seen string, 0.1-0.3% a held-out paraphrase, 4% the held-out family (bank/ID). | partly | PR-AUC diff: -0.039; PR-AUC CI: -0.059--0.024; seen string flagged % (mean of fee, messaging, easy): 99; held-out paraphrase flagged % (range over families): 0.1-0.3; held-out family (bank) flagged %: 4 | PR-AUC diff: -0.0387; PR-AUC CI: -0.0593--0.0236; seen string flagged % (mean of fee, messaging, easy): 99.2; held-out paraphrase flagged % (range over families): 0.13-0.27; held-out family (bank) flagged %: 4.0 | **REPRODUCED** |
| RP31 | C2 validity-feasibility (Mitigation (v1 title: template-memorisation gap)) | About 360 fraud clusters are in training. (Surviving claim: 'about 360 in training'.) | yes | fraud clusters in training: 360 | fraud clusters in training: 363.0 | **REPRODUCED** |
| RP32 | C2 validity-feasibility (Mitigation (v1 title: template-memorisation gap)) | So the study reduces to one dataset, 866 positives, about 131 fraud postings per grouped test set. | partly | test fraud per grouped split: 131 | test fraud per grouped split: 131.1 | **REPRODUCED** |
| RP33 | C2 validity-feasibility (Mitigation (v1 title: template-memorisation gap)) | Grouped-split scores vary widely (F1 sd 0.06, PR-AUC sd 0.05 across splits). Paired differences are tighter for a deterministic linear model (sd 0.003-0.05). | partly | F1 sd: 0.06; PR-AUC sd: 0.05; (min, max) paired sd: (0.003, 0.05) | F1 sd: 0.062; PR-AUC sd: 0.049; arms A1, A2, A3, A4 (main arms), F1 and PR-AUC: (0.0034, 0.0495); all arms incl. A2b, A3b, F1 and PR-AUC: (0.0016, 0.0565); all arms, all four metrics: (0.0016, 0.0755) | **SENSITIVE** |
| RP34 | C2 prior-art (Mitigation (v1 title: template-memorisation gap)) | EMSCAD-only cluster-disjoint tests hold 110-180 [fraud postings]. | no | (min, max) test fraud: (110, 180) | seeds 0-29: (96.0, 186.0); seeds 42-51: (100.0, 180.0) | **SENSITIVE** |
| RP35 | C3 validity-feasibility (EMSCAD protocol audit) | job_id is a monotone index but fraud is concentrated at the end: 335 of 866 fraud rows fall in the last decile. | yes | fraud rows in last job_id decile: 335 | fraud rows in last job_id decile: 335 | **REPRODUCED** |
| RP36 | C3 validity-feasibility (EMSCAD protocol audit) | Fraud near-duplicate pairs (cosine >= 0.9) have a median index distance of 2,324 rows, and 48.5% are further apart than one test-set width. | partly | median distance: 2,324; % farther than test width: 48.5 | median distance: 2,324.0; % farther than test width: 48.51 | **REPRODUCED** |
| RP37 | C3 validity-feasibility (EMSCAD protocol audit) | Fixed test set, 10 seeds: Full train 0.868 +/- 0.021 F1, PR-AUC 0.935; Purged at 0.8 0.739 +/- 0.034, 0.845. | partly | FULL F1: 0.868; FULL F1 sd: 0.021; FULL PR-AUC: 0.935; PURGED(0.8) F1: 0.739; PURGED(0.8) F1 sd: 0.034; PURGED(0.8) PR-AUC: 0.845 | FULL F1: 0.8684; FULL F1 sd: 0.0212; FULL PR-AUC: 0.9349; PURGED(0.8) F1: 0.7392; PURGED(0.8) F1 sd: 0.0338; PURGED(0.8) PR-AUC: 0.8448 | **REPRODUCED** |
| RP38 | C3 validity-feasibility (EMSCAD protocol audit) | Size-matched control at 0.8: 0.838 +/- 0.029 F1, PR-AUC 0.924. | partly | CONTROL(0.8) F1: 0.838; CONTROL(0.8) F1 sd: 0.029; CONTROL(0.8) PR-AUC: 0.924 | CONTROL(0.8) F1: 0.8396 (differs) [range over draws 0.8372-0.8500]; CONTROL(0.8) F1 sd: 0.0277 (differs) [range over draws 0.0244-0.0277]; CONTROL(0.8) PR-AUC: 0.9180 (differs) [range over draws 0.9172-0.9267] | **SENSITIVE** |
| RP39 | C3 validity-feasibility (EMSCAD protocol audit) | About a quarter of the raw drop comes from losing training fraud examples (606 -> 433). | partly | FULL training fraud: 606; PURGED(0.8) training fraud: 433; share of raw F1 drop due to size: 0.25 | FULL training fraud: 606; PURGED(0.8) training fraud: 432.9; share of raw F1 drop due to size: 0.223 | **SENSITIVE** |
| RP40 | C3 validity-feasibility (EMSCAD protocol audit) | The leakage-attributable paired drop is 0.099 +/- 0.021 F1 and 0.079 +/- 0.020 PR-AUC. | partly | F1 drop: 0.099; F1 drop sd: 0.021; PR-AUC drop: 0.079; PR-AUC drop sd: 0.020 | F1 drop: 0.1004 (differs) [range over draws 0.0980-0.1108]; F1 drop sd: 0.0229 (differs) [range over draws 0.0228-0.0287]; PR-AUC drop: 0.0732 (differs) [range over draws 0.0725-0.0819]; PR-AUC drop sd: 0.0223 (differs) [range over draws 0.0219-0.0279] | **SENSITIVE** |
| RP41 | C3 validity-feasibility (EMSCAD protocol audit) | It depends on the threshold by nearly a factor of two: 0.076 F1 at 0.9, 0.136 at 0.6. | partly | F1 drop at 0.9: 0.076; F1 drop at 0.6: 0.136 | F1 drop at 0.9: 0.0763; F1 drop at 0.6: 0.1403 (differs) [range over draws 0.1382-0.1543] | **SENSITIVE** |
| RP42 | C3 validity-feasibility (EMSCAD protocol audit) | The honest figure for this model family is roughly 0.08-0.14 F1, not 0.18. (Judge and refined claim: 'about 0.08-0.14 F1 net of the size-matched control'.) | partly | range of F1 drop over thresholds: 0.08-0.14 | range of F1 drop over thresholds: 0.076-0.140 | **REPRODUCED** |
| RP43 | C3 validity-feasibility (EMSCAD protocol audit) | 587 of 866 fraud rows have an empty company_profile, and the other 279 share only 49 distinct profiles. | partly | fraud empty profile: 587; fraud with profile: 279; distinct fraud profiles: 49 | fraud empty profile: 587; fraud with profile: 279; distinct fraud profiles: 49 | **REPRODUCED** |
| RP44 | C3 validity-feasibility (EMSCAD protocol audit) | No normalised profile string occurs under both labels. | partly | profiles under both labels: 0 | profiles under both labels: 0 | **REPRODUCED** |
| RP45 | C3 validity-feasibility (EMSCAD protocol audit) | At 0.8 the 866 fraud rows form 519 fraud components (393 singletons). (Repeated in attacks 5.1, 6.1, 7.1 and the judge.) | partly | fraud components: 519; singletons: 393 | fraud components: 519; singletons: 393 | **REPRODUCED** |
| RP46 | C3 validity-feasibility (EMSCAD protocol audit) | A 15% random test set holds 130 fraud rows in about 107 clusters, so a recall near 0.6 has a 95% half-width of about +/- 0.09. | partly | test fraud rows: 130; fraud clusters in test: 107; half-width at recall 0.6: 0.09 | test fraud rows: 130; fraud clusters in test: 106.6; half-width at recall 0.6: 0.093 | **REPRODUCED** |
| RP47 | C3 validity-feasibility (EMSCAD protocol audit) | 7 to 13 mixed-label components indicate label noise of the same order as some of the effects. | partly | range over 0.6-0.8: 7-13 | range over 0.6-0.8: 7.0-13.0 | **REPRODUCED** |
| RP48 | C3 validity-feasibility (EMSCAD protocol audit) | It gave an sd of 0.02-0.04 in my run, against 0.11 for the pilot's group split. | partly | sd range (FULL, PURGED, CONTROL at 0.8): 0.02-0.04 | sd range (FULL, PURGED, CONTROL at 0.8): 0.021-0.034 | **REPRODUCED** |
| RP49 | C4 prior-art (LokerID-OOD (Indonesian test set)) | A 2022 Hugging Face scrape of TurnBackHoax (17,806 rows) contains 131 debunks with 'lowongan' in the title and 58 with 'rekrutmen'. (Search record: 224 contain any of lowongan/rekrutmen/loker/penerimaan.) | yes | rows: 17,806; 'lowongan': 131; 'rekrutmen': 58; any of four: 224 | rows: 17,806; 'lowongan': 131; 'rekrutmen': 58; any of four: 224 | **REPRODUCED** |
| RP50 | C4 validity-feasibility (LokerID-OOD (Indonesian test set)) | I downloaded the open Hugging Face set umn-cyber/mafindo-2024 (22,712 Mafindo fact-checks, Feb 2013 to 27 Sep 2024). | yes | rows: 22,712; first date (YYYYMM): 201,302; last date (YYYYMMDD): 20,240,927 | rows: 22,712; first date (YYYYMM): 201,302; last date (YYYYMMDD): 20,240,927 | **REPRODUCED** |
| RP51 | C4 validity-feasibility (LokerID-OOD (Indonesian test set)) | 254 job-vacancy fact-checks in total through Sep 2024 (2020: 30, 2021: 39, 2022: 37, 2023: 26, Jan-Sep 2024: 98; about 1.2% of all Mafindo items in 2024). (Judge and task: 'Mafindo title-regex count 254'.) | partly | job items: 254; 2020: 30; 2021: 39; 2022: 37; 2023: 26; 2024: 98; 2024 share %: 1.2 | job items: 254; 2020: 30; 2021: 39; 2022: 37; 2023: 26; 2024: 98; 2024 share %: 1.22 | **REPRODUCED** |
| RP52 | C4 validity-feasibility (LokerID-OOD (Indonesian test set)) | In 27% the 'narasi' opens as the fact-checker's own paraphrase, and 43% contain fact-checker meta words. Only 142 look like verbatim original text, and 106 of those have at least 30 words. | partly | paraphrase opening %: 27; meta words %: 43; verbatim-like: 142; verbatim-like >= 30 words: 106 | paraphrase opening %: 27.2; meta words %: 42.9; verbatim-like: 142; verbatim-like >= 30 words: 106 | **REPRODUCED** |
| RP53 | C4 validity-feasibility (LokerID-OOD (Indonesian test set)) | 15 of 15 sampled turnbackhoax.id image URLs returned 404/502 today. | no |  | A web-state observation on 2026-12-16, not a computation on data: the 15 sampled URLs are not recorded and the status of a URL can change. Not re-checked. | **NOT-REPRODUCIBLE** |
| RP54 | C4 validity-feasibility (LokerID-OOD (Indonesian test set)) | At the Aug-Sep 2024 pace (about 20-27 a month) Mafindo alone could reach roughly 500-800 items by end 2026. | partly | Aug-Sep 2024 monthly counts: 20-27 | Aug-Sep 2024 monthly counts: 22.0-27.0 | **REPRODUCED** |
| RP55 | C4 validity-feasibility (LokerID-OOD (Indonesian test set)) | 81% of debunks rest on an official clarification or official channel; 73% say the organisation denies the posting; 74% use impersonation wording. (Judge: 'about three quarters are employer impersonations'.) | partly | official clarification/channel %: 81; organisation denies %: 73; impersonation wording %: 74 | official clarification/channel %: 81.1; organisation denies %: 73.2; impersonation wording %: 73.6 | **REPRODUCED** |
| RP56 | C4 validity-feasibility (LokerID-OOD (Indonesian test set)) | Only 19% of narasi mention a fee, payment or travel agent, 18% a mobile number, 28% a URL or domain, 8% an email. | partly | fee/payment/travel %: 19; mobile number %: 18; URL/domain %: 28; email %: 8 | fee/payment/travel %: 18.9; mobile number %: 17.7; URL/domain %: 27.6; email %: 7.9 | **REPRODUCED** |
| RP57 | C4 validity-feasibility (LokerID-OOD (Indonesian test set)) | EMSCAD postings have a median of 349 words (fraud 224.5); Mafindo job narasi have 52. | partly | EMSCAD median words: 349; EMSCAD fraud median words: 224.5; Mafindo job narasi median words: 52 | EMSCAD median words: 349.0; EMSCAD fraud median words: 224.50; Mafindo job narasi median words: 52.0 | **REPRODUCED** |
| RP58 | C4 validity-feasibility (LokerID-OOD (Indonesian test set)) | In the fact-checked data, task or part-time style items are 22% and overseas placement is 1.2% (3 of 254). | partly | task/part-time %: 22; overseas placement: 3; overseas %: 1.2 | task/part-time %: 22.0; overseas placement: 3; overseas %: 1.18 | **REPRODUCED** |
| RP59 | C4 validity-feasibility (LokerID-OOD (Indonesian test set)) | 68% of debunks link [the official channel] as a social-media URL and 42% as a careers or government URL. | partly | social-media URL %: 68; careers/gov URL %: 42 | social-media URL %: 67.7; careers/gov URL %: 41.7 | **REPRODUCED** |
| RP60 | C4 validity-feasibility (LokerID-OOD (Indonesian test set)) | 187 of 254 Mafindo job items use impersonation wording and 172 cite a social-media reference that may be the official post. | partly | impersonation wording: 187; social-media reference: 172 | impersonation wording: 187; social-media reference: 172 | **REPRODUCED** |
| RP61 | C4 validity-feasibility (LokerID-OOD (Indonesian test set)) | A recall estimate has a 95% half-width of about 6 points at n=254 and 9.5 points at n=106; a cell of 30 items gives about 18 points. | yes | n=254: 6; n=106: 9.5; n=30: 18 | n=254: 6.1; n=106: 9.52; n=30: 17.9 | **REPRODUCED** |
| RP62 | C5 validity-feasibility (Label-preserving stress tests) | A crude regex check found a fee, messaging-app or bank/ID request in 26 of 866 fraud postings (3.0%), against 5.8% of legitimate ones. | partly | fraud: 26; fraud %: 3.0; legit %: 5.8 | fraud: 26; fraud %: 3.00; legit %: 5.77 | **REPRODUCED** |
| RP63 | C5 validity-feasibility (Label-preserving stress tests) | Adding 'easy money' and data-entry wording reaches 33% of fraud at 10% precision. | partly | recall %: 33; precision %: 10 | recall %: 32.8; precision %: 10.4 | **REPRODUCED** |
| RP64 | C5 validity-feasibility (Label-preserving stress tests) | In 14 randomly drawn cluster-unique fraud postings (first 330 characters of the description), 2 were overt scams. | no |  | A human judgement. The sample can be redrawn with r4.py, but judging it is annotation, which is outside Phase 0; the count cannot be reproduced by computation. | **NOT-REPRODUCIBLE** |
| RP65 | C5 validity-feasibility (Label-preserving stress tests) | Inserting a 20-word generic company blurb flips 23/56, 19/67 and 38/125 detected fraud postings (28-41%). | partly | detected s42: 56; detected s43: 67; detected s44: 125; flipped s42: 23; flipped s43: 19; flipped s44: 38 | detected s42: 56; detected s43: 67; detected s44: 125; flipped s42: 23; flipped s43: 19; flipped s44: 38 | **REPRODUCED** |
| RP66 | C5 validity-feasibility (Label-preserving stress tests) | A held-out legitimate company profile flips 45/56, 35/67 and 70/125. Length-matched random legitimate description text flips 41/56, 26/67 and 69/125. | partly | held-out profile s42: 45; held-out profile s43: 35; held-out profile s44: 70; random description s42: 41; random description s43: 26; random description s44: 69 | held-out profile s42: 45; held-out profile s43: 35; held-out profile s44: 70; random description s42: 41; random description s43: 26; random description s44: 69 | **REPRODUCED** |
| RP67 | C5 validity-feasibility (Label-preserving stress tests) | On a text+metadata linear model, toggling only the logo and empty-profile bits cuts fraud recall from 0.58/0.69/0.73 to 0.29/0.52/0.51. | partly | recall before s42: 0.58; recall before s43: 0.69; recall before s44: 0.73; recall after s42: 0.29; recall after s43: 0.52; recall after s44: 0.51 | recall before s42: 0.579; recall before s43: 0.688; recall before s44: 0.728; recall after s42: 0.286; recall after s43: 0.518; recall after s44: 0.511 | **REPRODUCED** |
| RP68 | C5 validity-feasibility (Label-preserving stress tests) | Removing logo and profile from legitimate ads moves FPR only from 0.14-0.37% to 0.43-0.75%. | partly | FPR before range %: 0.14-0.37; FPR after range %: 0.43-0.75 | FPR before range %: 0.145-0.367; FPR after range %: 0.434-0.755 | **REPRODUCED** |
| RP69 | C5 validity-feasibility (Label-preserving stress tests) | Masking hashed URL/e-mail/phone tokens changes nothing (recall 0.421 to 0.421, 0.598 to 0.598, 0.694 to 0.689). Group-split recall varies 0.42-0.69 across seeds. | partly | recall s42: 0.421; recall s43: 0.598; recall s44: 0.694; recall masked s42: 0.421; recall masked s43: 0.598; recall masked s44: 0.689 | recall s42: 0.4211; recall s43: 0.5982; recall s44: 0.6944; recall masked s42: 0.4211; recall masked s43: 0.5982; recall masked s44: 0.6889 | **REPRODUCED** |
| RP70 | C5 validity-feasibility (Label-preserving stress tests) | Contract fraud totals 44 postings, about 7 per test fold. (Attacks 7.0/7.1: 44 Contract fraud in 29 clusters; Part-time 74, Other 15, Temporary 2; 1,524 Contract postings; about 6.6 in a 15% calibration split.) | yes | Contract fraud: 44; Contract fraud clusters: 29; Contract postings: 1,524; Part-time fraud: 74; Other fraud: 15; Temporary fraud: 2; expected in 15%: 6.6 | Contract fraud: 44; Contract fraud clusters: 29; Contract postings: 1,524; Part-time fraud: 74; Other fraud: 15; Temporary fraud: 2; expected in 15%: 6.60 | **REPRODUCED** |
| RP71 | C6 prior-art (Red-flag evidence supervision) | Cue table (fraud 866 / legit 17,014): fee 21/64; off-platform 7/390; ID or bank 20/944; unrealistic pay 152/390; urgency 89/2,222; any of first three 46/1,381; any of five 226/3,460. | partly | fee/payment_by_applicant fraud: 21; fee/payment_by_applicant legit: 64; offplatform_contact fraud: 7; offplatform_contact legit: 390; id_bank_request fraud: 20; id_bank_request legit: 944; unrealistic_pay fraud: 152; unrealistic_pay legit: 390; urgency fraud: 89; urgency legit: 2,222; any of first three fraud: 46; any of first three legit: 1,381; any of five fraud: 226; any of five legit: 3,460 | fee/payment_by_applicant fraud: 21; fee/payment_by_applicant legit: 64; offplatform_contact fraud: 7; offplatform_contact legit: 390; id_bank_request fraud: 20; id_bank_request legit: 944; unrealistic_pay fraud: 152; unrealistic_pay legit: 390; urgency fraud: 89; urgency legit: 2,222; any of first three fraud: 46; any of first three legit: 1,381; any of five fraud: 226; any of five legit: 3,460 | **REPRODUCED** |
| RP72 | C6 prior-art (Red-flag evidence supervision) | Of the 713 unique fraud texts, 562 (78.8%) match none of the five families. | partly | unique fraud texts: 713; none of five: 562; none %: 78.8 | unique fraud texts: 713; none of five: 562; none %: 78.82 | **REPRODUCED** |
| RP73 | C6 validity-feasibility (Red-flag evidence supervision) | Western Union / MoneyGram / money order / wire transfer 0 / 80; WhatsApp / Telegram 0 / 57; bank account / account number / routing number 1 / 51; social security / SSN 2 / 18. | partly | western union\|moneygram\|money order\|wire transfer fraud: 0; western union\|moneygram\|money order\|wire transfer legit: 80; whatsapp\|telegram fraud: 0; whatsapp\|telegram legit: 57; bank account\|account number\|routing fraud: 1; bank account\|account number\|routing legit: 51; ssn\|social security fraud: 2; ssn\|social security legit: 18 | western union\|moneygram\|money order\|wire transfer fraud: 0; western union\|moneygram\|money order\|wire transfer legit: 80; whatsapp\|telegram fraud: 0; whatsapp\|telegram legit: 57; bank account\|account number\|routing fraud: 1; bank account\|account number\|routing legit: 51; ssn\|social security fraud: 2; ssn\|social security legit: 18 | **REPRODUCED** |
| RP74 | C6 validity-feasibility (Red-flag evidence supervision) | Any fee, off-platform or ID/bank cue: 59 (6.8%) fraud, 1,921 (11.3%) legit. | partly | fraud: 59; fraud %: 6.8; legit: 1,921; legit %: 11.3 | fraud: 59; fraud %: 6.81; legit: 1,921; legit %: 11.29 | **REPRODUCED** |
| RP75 | C6 validity-feasibility (Red-flag evidence supervision) | 'earn $N' 91 (10.5%) / 31 (0.2%); 'data entry' 165 (19.1%) / 271 (1.6%); 'work from home' 91 (10.5%) / 211 (1.2%). | partly | earn $ fraud: 91; earn $ legit: 31; data entry fraud: 165; data entry legit: 271; work from home fraud: 91; work from home legit: 211 | earn $ fraud: 91; earn $ legit: 31; data entry fraud: 165; data entry legit: 271; work from home fraud: 91; work from home legit: 211 | **REPRODUCED** |
| RP76 | C6 validity-feasibility (Red-flag evidence supervision) | 40 fraud postings mention 'fee/fees', and 35 of those are reassurances ('never any fees', 'zero start-up fee'). About 5 positive fee spans exist in the whole corpus. | partly | fee mentions: 40; negated: 35; not negated: 5 | fee mentions: 40; negated: 35; not negated: 5 | **REPRODUCED** |
| RP77 | C6 validity-feasibility (Red-flag evidence supervision) | Of 713 unique fraud texts, 485 (68%) match no cue at all, including urgency. | partly | none: 485; none %: 68 | none: 485; none %: 68.0 | **REPRODUCED** |
| RP78 | C6 validity-feasibility (Red-flag evidence supervision) | At campaign level, 176 of 519 fraud clusters (34%) carry any lexical cue. | partly | clusters with cue: 176; fraud clusters: 519; %: 34 | clusters with cue: 176; fraud clusters: 519; %: 33.9 | **REPRODUCED** |
| RP79 | C6 validity-feasibility (Red-flag evidence supervision) | In a random sample of 14 unique fraud postings, 8 read as ordinary job descriptions, 3 only redirect to an external link, and 3 are easy-money templates. | no |  | A human judgement on a sample (see RP64); annotation is outside Phase 0. | **NOT-REPRODUCIBLE** |
| RP80 | C6 validity-feasibility (Red-flag evidence supervision) | The strongest real signals are absences (empty profile and no logo cover 572 of 866 fraud). | partly | empty profile and no logo: 572 | empty profile and no logo: 572 | **REPRODUCED** |
| RP81 | C6 validity-feasibility (Red-flag evidence supervision) | I added 300 template-augmented legitimate postings to TF-IDF+LinearSVC training (3 seeds). Sensitivity to seen wordings went from 0% to 90-93% with F1 unchanged (0.873 to 0.874, 0.918 to 0.905, 0.857 to 0.846). Sensitivity to held-out paraphrases stayed at ... | partly | F1 plain s42: 0.873; F1 plain s43: 0.918; F1 plain s44: 0.857; F1 aug300 s42: 0.874; F1 aug300 s43: 0.905; F1 aug300 s44: 0.846; seen-wording flips plain %: 0; seen-wording flips aug300 % (range): 90-93; held-out flips aug300 % (range): 0.0-0.3 | F1 plain s42: 0.8729; F1 plain s43: 0.9180; F1 plain s44: 0.8571; F1 aug300 s42: 0.8739; F1 aug300 s43: 0.9053; F1 aug300 s44: 0.8462; seen-wording flips plain %: 0.1; seen-wording flips aug300 % (range): 90.0-92.5; held-out flips aug300 % (range): 0.00-0.25 | **REPRODUCED** |
| RP82 | C6 validity-feasibility (Red-flag evidence supervision) | A generic keyword regex catches 8 of 8 held-out payloads but fires on 17.6% of legitimate postings and only 11.4% of real fraud. | partly | held-out payloads caught: 8; legit %: 17.6; fraud %: 11.4 | held-out payloads caught: 8; legit %: 17.64; fraud %: 11.43 | **REPRODUCED** |
| RP83 | C6 validity-feasibility (Red-flag evidence supervision) | EMSCAD has 519 fraud campaigns, 393 of them singletons, so a 15% campaign-disjoint test holds about 78. The binomial standard error on recall near 0.57 is about 0.056. (Judge: 'roughly 78-110 fraud clusters per test set'.) | partly | fraud clusters per grouped test: 78; SE at recall 0.57: 0.056; judge range 78-110 (grouped mean, random 42-44 mean): 78-110 | fraud clusters per grouped test: 78.0; SE at recall 0.57: 0.0561; judge range 78-110 (grouped mean, random 42-44 mean): 78.0-110.7 | **REPRODUCED** |
| RP84 | C7 prior-art (Selective prediction) | Random split: target miss 5% gives 4.4% observed (10% gives 8.5%), with only 4-8% of legitimate postings held back. | partly | miss at 5%: 4.4; miss at 10%: 8.5; legit held back % at the 5% target (range over seeds): 4-8 | miss at 5%: 4.36; miss at 10%: 8.46; legit held back % at the 5% target (range over seeds): 4.2-7.9 | **REPRODUCED** |
| RP85 | C7 prior-art (Selective prediction) | Random-split calibration scored on test postings with no train neighbour at cosine 0.8 or above (65-70 fraud per seed): 7.9% observed at a 5% target and 15.3% at 10%; per-seed values 2.9% to 10.8%. | partly | test fraud per seed (range): 65-70; miss at 5%: 7.9; miss at 10%: 15.3; per-seed range at 5%: 2.9-10.8 | test fraud per seed (range): 65.0-70.0; miss at 5%: 7.90; miss at 10%: 15.31; per-seed range at 5%: 2.94-10.77 | **REPRODUCED** |
| RP86 | C7 prior-art (Selective prediction) | Campaign-disjoint split with campaign-disjoint calibration: 4.7% at 5% and 9.2% at 10% on average, at a workload of 7-33% of legitimate postings depending on seed. | partly | miss at 5%: 4.7; miss at 10%: 9.2; legit workload % at the 5% target (range over seeds): 7-33 | miss at 5%: 4.73; miss at 10%: 9.24; legit workload % at the 5% target (range over seeds): 6.8-33.4 | **REPRODUCED** |
| RP87 | C7 prior-art (Selective prediction) | No-logo has about 87 calibration positives and is feasible. | yes | expected no-logo calibration fraud: 87 | expected no-logo calibration fraud: 87.5 | **REPRODUCED** |
| RP88 | C7 validity-feasibility (Selective prediction) | On the random split at a 5% fraud-miss target: conformal FNR 0.040 +/- 0.021 with 88.4% auto-cleared; naive quantile FNR 0.047 +/- 0.027 with 90.5% auto-cleared. | partly | conformal FNR: 0.040; conformal FNR sd: 0.021; conformal auto-cleared %: 88.4; naive FNR: 0.047; naive FNR sd: 0.027; naive auto-cleared %: 90.5 | conformal FNR: 0.0400; conformal FNR sd: 0.0208; conformal auto-cleared %: 88.39; naive FNR: 0.0469; naive FNR sd: 0.0272; naive auto-cleared %: 90.52 | **REPRODUCED** |
| RP89 | C7 validity-feasibility (Selective prediction) | Even in the exchangeable random split the realised FNR exceeded the target in 3 of 10 resplits (range 1.5%-7.7% at the 5% target). | partly | resplits above target: 3; range %: 1.5-7.7 | resplits above target: 3; range %: 1.54-7.69 | **REPRODUCED** |
| RP90 | C7 validity-feasibility (Selective prediction) | At a 1% target the threshold is the single lowest fraud calibration score and the auto-clear share is 47% +/- 29%. | partly | auto-clear %: 47; auto-clear sd %: 29 | auto-clear %: 46.9; auto-clear sd %: 28.7 | **REPRODUCED** |
| RP91 | C7 validity-feasibility (Selective prediction) | Fraud rows are also clustered (866 postings in 519 near-duplicate clusters, 78 fraud clusters per group-split calibration set). | yes | calibration fraud clusters: 78 | calibration fraud clusters: 78.0 | **REPRODUCED** |
| RP92 | C7 validity-feasibility (Selective prediction) | Calibrating on a random (leaked) validation set and testing on unseen campaigns gives FNR 0.078 / 0.159 / 0.323 at targets 0.05 / 0.10 / 0.20, about 1.6 times the target; at 0.05 the excess (2.8 points, sd 5.4 over 10 resplits) is not clearly separable from... | partly | FNR at 0.05: 0.078; FNR at 0.10: 0.159; FNR at 0.20: 0.323; ratio to target (mean of three): 1.6; excess at 0.05 (points): 2.8; sd at 0.05 (points): 5.4 | FNR at 0.05: 0.0783; FNR at 0.10: 0.1593; FNR at 0.20: 0.3231; ratio to target (mean of three): 1.59; excess at 0.05 (points): 2.83; sd at 0.05 (points): 5.40 | **REPRODUCED** |
| RP93 | C7 validity-feasibility (Selective prediction) | With a campaign-disjoint calibration set: FNR 0.053 +/- 0.027 at 0.05 and 0.113 +/- 0.082 at 0.10, share not auto-cleared 16.1% versus 11.6%, and a very wide spread (up to 29% in one resplit). Surviving claim: ~88% auto-cleared on a random split, ~84% under... | partly | FNR at 0.05: 0.053; sd at 0.05: 0.027; FNR at 0.10: 0.113; sd at 0.10: 0.082; not cleared % B: 16.1; not cleared % A: 11.6; max FNR in one resplit (B, 0.10) %: 29 | FNR at 0.05: 0.0534; sd at 0.05: 0.0269; FNR at 0.10: 0.1125; sd at 0.10: 0.0825; not cleared % B: 16.05; not cleared % A: 11.61; max FNR in one resplit (B, 0.10) %: 29.0 | **REPRODUCED** |
| RP94 | C7 validity-feasibility (Selective prediction) | The no-logo subgroup is not violated: FNR 0.056 at a 0.05 target on the random split, because 67% of fraud is no-logo. | partly | no-logo FNR: 0.056; no-logo share of fraud %: 67 | no-logo FNR: 0.0565; no-logo share of fraud %: 67.3 | **REPRODUCED** |
| RP95 | C7 validity-feasibility (Selective prediction) | The marginal threshold does miss Contract fraud more often (15 of 61 pooled test occurrences at the 5% target on the random split) ... it flips between conditions (5 of 66 under the group split). | partly | random: cleared: 15; random: occurrences: 61; group: cleared: 5; group: occurrences: 66 | random: cleared: 15; random: occurrences: 61; group: cleared: 5; group: occurrences: 66 | **REPRODUCED** |
| RP96 | C7 validity-feasibility (Selective prediction) | 'Miss rate on auto-cleared postings' read as the fraud share among auto-cleared postings was 0.1%-0.5% in every condition I ran and can never exceed the 4.84% base rate. | partly | base rate %: 4.84; (min, max) % fraud among auto-cleared: (0.1, 0.5) | base rate %: 4.843; p4 means over resplits, conditions A/B/C, target 0.05: (0.217, 0.429); p4 means, A/B/C, targets 0.01 and 0.05: (0.068, 0.429); p4 means, A/B/C, targets 0.01-0.20: (0.068, 1.634); p4 single resplits, A/B, target 0.05: (0.085, 0.521); cp_check single seeds, all conditions, targets 0.05 and 0.10: (0.085, 0.968) | **SENSITIVE** |
| RP97 | C7 validity-feasibility (Selective prediction) | With about 130 fraud calibration postings the realised miss rate for a 5% target is Beta(6,125): 95% range 1.7%-8.7%; for 10%, 5.4%-15.6%. | yes | 5% target range: 1.7-8.7; 10% target range: 5.4-15.6 | 5% target range: 1.71-8.75; 10% target range: 5.43-15.57 | **REPRODUCED** |
| RP98 | judge | H1 rests on crude regexes that differ between reviewers. Strict-cue matches range from 9 to 59 of 866 fraud postings, and 'no cue' from 68% to 79% of the 713 unique fraud texts. (Also 'reviewer regexes found 68-79% of the 713 unique fraud texts match no red... | partly | 'no cue' range %: 68-79; (min, max) strict-cue fraud matches: (9, 59) | 'no cue' range %: 68.0-78.8; documented strict sets (rule.py 4 families, r1.py, cue.py, redflag.py): (26, 59) | **SENSITIVE** |
| RP99 | critic | By my arithmetic, an always-positive rule scores about 0.67 F1 on a balanced set. | yes | F1: 0.67 | F1: 0.667 | **REPRODUCED** |

## How each definition was recovered

| id | definition stated in record | definition used here |
| --- | --- | --- |
| RP01 | 'crude regex' for four cue families over the posting text; patterns not given in the record | surviving script scratchpad/adv/rule.py ('UNION strict 4 rules'); patterns written out in rp20_cues.json |
| RP02 | share of legitimate postings matching an ID/bank regex | surviving script adv/rule.py, rule 'bank/ID' |
| RP03 | share of postings with empty company_profile that are legitimate | direct count (empty = missing or whitespace-only company_profile) |
| RP04 | TF-IDF model, payload sentences per family, held-out wordings; sentences not given | The reviewer's script adv/aug.py was overwritten by the attack-6.1 reviewer (the file now holds the 300-posting version, reproduced as RP84). Its payload and held-out sentence lists are lost; only an output file (adv/aug.json) survives, without the inputs that produced it. |
| RP05 | 24 hand-written payload sentences (6 per family); regex written before them | adv/sent.py survives and shows the regex, but it reads the 24 sentences (FLIP) and 8 controls (CTRL) from the overwritten adv/aug.py; the sentences are lost. |
| RP06 | 'few-shot sentence-level detector', threshold at 1% false flags on validation postings | Inputs lost (same sentence lists as RP05). adv/sent.py shows the detector was NOT an LLM: a TF-IDF + logistic regression trained on 3 sentences per family repeated 200 times against sentences of 3,000 legitimate postings. 'Few-shot' therefore means few distinct positive sentences. |
| RP07 | 4 held-out benign control sentences inserted into 300 test legitimate postings | Control sentences lost (adv/aug.py overwritten). The detector was TF-IDF + logistic regression, not an LLM; the number must not be read as an LLM false-flag rate. |
| RP08 | 100 rows of lang-uk/recruitment-dataset-job-descriptions-english at offset 5000 via the dataset viewer; patterns not given | rows re-fetched at the stated offset; contact regexes written in 26_probe_external.py |
| RP09 | pilot cross-label pairs (fraud posting and its nearest legitimate neighbour, word12 cosine >= 0.8) | harness neighbour cache (best legitimate neighbour of each fraud row) |
| RP10 | as RP09; 'no profile and no logo' on the legitimate member | as RP09 |
| RP11 | 'natural legit-legit pairs'; the pair definition is not stated | searched: unordered pairs {i, nearest legitimate neighbour of i} for legitimate i with word12 cosine >= 0.8 gives exactly 5,665 (all legitimate pairs >= 0.8: 134,573; mutual nearest neighbours: 2,705) |
| RP12 | reviewer's own regexes for three cue families; patterns not given ('the skype pattern alone inflates the legit rate') | script lost (adv/scripts/a1-a3.py now hold the Mafindo scripts). Range over the four surviving reviewer regex sets for the same three families |
| RP13 | the 5,665 pairs of RP11 minus pairs with identical text | RP11 pair definition; identical = identical normalised concatenated text |
| RP14 | positives = one hand-written payload sentence inserted; held-out wording; one seed | Script and payload sentence sets lost (adv/scripts/a1-a3.py were overwritten, as the judge recorded). The split, the positive rate, the insertion position and the sentence lists are not stated. |
| RP15 | regex written after the test templates | Depends on the lost payload sentences and the lost regex (see RP14). |
| RP16 | length of the textual difference as a score | Depends on the lost payload sentences (see RP14). |
| RP17 | 'contact token set differs' between the two members of a pair | set of anonymised tokens #URL_..#, #EMAIL_..#, #PHONE_..# in the concatenated text differs |
| RP18 | 'body fields' not listed | body = description, requirements, benefits (with title added: 30.9%) |
| RP19 | shares over the 5,665 pairs | over all 5,665 pairs, normalised strings (over the 3,915 non-identical pairs: location 49.4%, title 71.3%) |
| RP20 | 'employer' not defined | employer = normalised company_profile string, the empty profile counted as one key (excluding it: 29.3% and 45) |
| RP21 | non-identical pairs whose salary or contact differs | salary_range differs OR contact-token set differs, among non-identical pairs; employer as RP20 |
| RP22 | as quoted | surviving script adv_tmg/tmg_b.py (seeds 0-19) |
| RP23 | as RP22, cluster-disjoint split | tmg_b.py |
| RP24 | random minus cluster-disjoint means (RP22, RP23) | tmg_b.py |
| RP25 | full-corpus TF-IDF baseline on the same grouped splits | baseline A0 of tmg_a.py on its first 20 grouped splits (seeds 0-19, the tmg_b.py seeds) |
| RP26 | full-corpus TF-IDF, threshold 0, bootstrap 95% CI of the mean | tmg_a.py arm A1 |
| RP27 | one posting per cluster vs baseline, tmg_b.py design | tmg_b.py |
| RP28 | sample weight 1/cluster size; sqrt variant 1/sqrt(size) | tmg_a.py arms A2, A2b |
| RP29 | keep features seen in >= 3 clusters; or drop positive-weight tokens seen in < 3 fraud clusters | tmg_a.py arms A3, A3b |
| RP30 | as quoted | tmg_a.py arm A4 and its probe |
| RP31 | fraud clusters (0.8) in the training part of a cluster-disjoint split | common.split_group, seeds 0-29 |
| RP32 | mean test fraud count over cluster-disjoint splits | seeds 0-29 of common.split_group |
| RP33 | sd over the 30 grouped splits; paired sd over the arms | A0 of tmg_a.py; the paired-sd range depends on which arms and metrics are included (not stated) |
| RP34 | test fraud count of a cluster-disjoint split; seeds not stated | range over seed sets of common.split_group |
| RP35 | deciles of job_id | direct count (surviving output a1.json agrees) |
| RP36 | fraud-fraud pairs at word12 cosine >= 0.9; distance in rows; test width = 15% of rows | undirected pairs from the harness cache; \|job_id difference\|; width 2,682 rows |
| RP37 | remove from train every row in the same similarity component as any test row | split and design recovered from the surviving output a2.json (seed-0 FULL scores match exactly); see 22_probe_purge.py |
| RP38 | remove the same number of random train rows per class | random draw not recorded; here RandomState(1000+seed) plus four further draws (22_probe_purge.py); FULL and PURGED reproduce the reviewer's surviving per-seed output (adv/out/a2.json) exactly on all 10 seeds and all three thresholds (max abs difference 0), so any difference comes from the unrecorded random CONTROL subsample |
| RP39 | (FULL - CONTROL) / (FULL - PURGED) at 0.8; training fraud counts | 22_probe_purge.py |
| RP40 | CONTROL(0.8) - PURGED(0.8), paired by seed, mean +/- sd | 22_probe_purge.py; called here sensitivity to near-duplicate removal (not memorisation); FULL and PURGED reproduce the reviewer's surviving per-seed output (adv/out/a2.json) exactly on all 10 seeds and all three thresholds (max abs difference 0), so any difference comes from the unrecorded random CONTROL subsample |
| RP41 | as RP40 at cluster thresholds 0.9 and 0.6 | 22_probe_purge.py; FULL and PURGED reproduce the reviewer's surviving per-seed output (adv/out/a2.json) exactly on all 10 seeds and all three thresholds (max abs difference 0), so any difference comes from the unrecorded random CONTROL subsample |
| RP42 | range of RP40/RP41 over thresholds 0.6-0.9 | 22_probe_purge.py |
| RP43 | distinct profile strings among fraud rows with a profile | normalised (lower-cased, whitespace-collapsed) profile; raw strings give the same 49 |
| RP44 | normalised profile string | as RP43 |
| RP45 | single-linkage components at word12 cosine 0.8 that contain fraud; 'singleton' not defined | 'singleton' = component with exactly one fraud row (393); components of size 1 that are fraud: 388 |
| RP46 | stratified 15% test part; half-width 1.96*sqrt(p(1-p)/clusters) | seeds 0-9 of the 22_probe_purge split (= reviewer a2.json); seeds 0-9 of common.split_random give 106.5 |
| RP47 | mixed-label components at thresholds 0.6-0.8 | 21_probe_structure.py |
| RP48 | sd over seeds of F1 in the fixed-test design | 22_probe_purge.py, conditions at 0.8 |
| RP49 | title substring counts on Rifky/indonesian-hoax-news | datasets-server /filter (case-insensitive substring) |
| RP50 | mafindo_raw.csv | pinned revision e9608acb |
| RP51 | title regex for vacancy terms (not given in the record) | surviving script adv/scripts/a1.py (title regex written out in rp26_external.json) |
| RP52 | regex heuristics on the 'content' field | surviving script adv/scripts/a2.py |
| RP53 | HTTP status of 15 sampled image URLs on one day | A web-state observation on 2026-12-16, not a computation on data: the 15 sampled URLs are not recorded and the status of a URL can change. Not re-checked. |
| RP54 | monthly job items in Aug and Sep 2024; extrapolation | a2.py monthly counts (the 500-800 extrapolation is arithmetic on an assumption, not checked) |
| RP55 | regex heuristics on the debunk ('fact') field | surviving scripts a2.py, a3.py |
| RP56 | regex heuristics on the content field | a2.py |
| RP57 | whitespace word counts | a3.py (EMSCAD five text fields joined), a1.py |
| RP58 | regex heuristics on content + debunk | a2.py |
| RP59 | regex on the references field | a3.py |
| RP60 | as RP55 / RP59 in counts | a2.py, a3.py |
| RP61 | 1.96*sqrt(0.25/n) (arithmetic on the reproduced counts) | arithmetic |
| RP62 | crude regex, three families | surviving script review_scripts/r1.py ('strict') |
| RP63 | rule = strict OR easy-money OR data-entry regex | r1.py |
| RP64 | reviewer's reading of a sample (review_scripts/r4.py, random_state=7) | A human judgement. The sample can be redrawn with r4.py, but judging it is annotation, which is outside Phase 0; the count cannot be reproduced by computation. |
| RP65 | TF-IDF+LinearSVC, group split seeds 42/43/44, threshold 0 | surviving script review_scripts/r3.py (same random-number order) |
| RP66 | as RP65 | r3.py |
| RP67 | text+metadata LinearSVC, group split seeds 42/43/44 | surviving script review_scripts/r2.py |
| RP68 | as RP67 | r2.py |
| RP69 | text-only model; tokens removed from test text | r2.py |
| RP70 | employment_type == 'Contract' | direct count |
| RP71 | 'crude regex count' | surviving script adv_rf/scripts/cue.py |
| RP72 | unique texts = drop_duplicates on the reviewer's text column | cue.py |
| RP73 | regex lexicon over the five text fields | surviving script adv/sample.py |
| RP74 | union of three families | surviving script adv/redflag.py (ANY_strict on 'text') |
| RP75 | single regexes | adv/sample.py |
| RP76 | negation regex | surviving script adv/clusters.py |
| RP77 | no match of the five families | adv/redflag.py |
| RP78 | any soft or hard lexical cue in any member | adv/clusters.py |
| RP79 | reviewer's reading of a sample (adv/sample.py, random_state=7) | A human judgement on a sample (see RP64); annotation is outside Phase 0. |
| RP80 | 'cover' not defined | fraud rows with BOTH empty profile and no logo = 572 (either: 598) |
| RP81 | random split seeds 42-44; 8 training and 8 held-out payload sentences | surviving script adv/aug.py (sentences written out in 24_probe_interventions.py; random-number order kept) |
| RP82 | regex written out in adv/aug.py | adv/aug.py |
| RP83 | fraud clusters in the test part of common.split_group; SE = sqrt(p(1-p)/n) | seeds 0-29 and 42-51 of common.split_group (cluster-disjoint) and the random splits of RP46 |
| RP84 | class-conditional split conformal on the 15% validation split, TF-IDF+LinearSVC, 3 seeds | surviving script adv/cp_check.py; the per-seed rows of its surviving output cp_check.json show that '4-8%' is the range over seeds at the 5% target (seed 42 rows reproduced exactly) |
| RP85 | as RP84, test rows with max cosine to train < 0.8 | adv/cp_check.py |
| RP86 | as RP84 on common.split_group | adv/cp_check.py; '7-33%' is the range over seeds at the 5% target (see RP84) |
| RP87 | 15% of no-logo fraud | 0.15 x 583 |
| RP88 | 10 resplits, TF-IDF+LinearSVC | surviving script pilot/scripts/p4_conformal.py (seeds 42-51) |
| RP89 | as RP88, conformal | p4_conformal.py |
| RP90 | as RP88 at alpha 0.01 | p4_conformal.py |
| RP91 | fraud clusters in the calibration part of common.split_group | p4_conformal.py |
| RP92 | condition C of p4_conformal.py | p4_conformal.py |
| RP93 | condition B vs A of p4_conformal.py | p4_conformal.py |
| RP94 | subgroup FNR, mean over resplits | p4_conformal.py |
| RP95 | pooled over 10 resplits | p4_conformal.py |
| RP96 | fraud share among auto-cleared, conformal, all conditions | 'every condition I ran' is not defined; ranges over the conditions and targets of p4_conformal.py and cp_check.py are reported |
| RP97 | arithmetic: Beta(k, n+1-k), k = floor(alpha(n+1)), n = 130 | scipy.stats.beta |
| RP98 | range over the reviewers' regex sets (RP01, RP12, RP62, RP71, RP74, RP72, RP77) | 68% and 79% from RP77 / RP72; strict range over the documented sets |
| RP99 | F1 of predicting all positive at prevalence 0.5 = 2/3 | arithmetic |

## Differences and sensitivities

* **RP12** (SENSITIVE): rule.py fee/messaging/bank-ID (attack 0.1): (27, 1,687); r1.py strict (attack 5.1): (26, 982); cue.py first three families (attack 6.0): (46, 1,381); redflag.py strict (attack 6.1): (59, 1,921)
  * The exact values 9 and 478 cannot be recomputed (script lost). Every surviving reviewer regex set for the same three families gives more matches (26-59 fraud, 982-1,921 legit), so the claim's direction (cue rates among fraud are low and not above the legitimate rate) holds under every documented reading.
  * per element, range over the documented readings: (26 to 59, 982 to 1,921); claimed (9, 478); matched within tolerance under: none
* **RP33** (SENSITIVE): F1 sd: 0.062; PR-AUC sd: 0.049; arms A1, A2, A3, A4 (main arms), F1 and PR-AUC: (0.0034, 0.0495); all arms incl. A2b, A3b, F1 and PR-AUC: (0.0016, 0.0565); all arms, all four metrics: (0.0016, 0.0755)
  * per element, range over the documented readings: (0.0016 to 0.0034, 0.0495 to 0.0755); claimed (0.003, 0.05); matched within tolerance under: arms A1, A2, A3, A4 (main arms), F1 and PR-AUC
* **RP34** (SENSITIVE): seeds 0-29: (96.0, 186.0); seeds 42-51: (100.0, 180.0)
  * The order of magnitude holds; the exact range depends on the seed set (96-186 over seeds 0-29, 100-180 over seeds 42-51).
  * per element, range over the documented readings: (96 to 100, 180 to 186); claimed (110, 180); matched within tolerance under: none
* **RP38** (SENSITIVE): CONTROL(0.8) F1: 0.8396 (differs) [range over draws 0.8372-0.8500]; CONTROL(0.8) F1 sd: 0.0277 (differs) [range over draws 0.0244-0.0277]; CONTROL(0.8) PR-AUC: 0.9180 (differs) [range over draws 0.9172-0.9267]
  * the deterministic parts reproduce exactly; the remaining values depend on a random subsample the reviewer did not record. Inside the range of the five draws run here: ['CONTROL(0.8) F1', 'CONTROL(0.8) PR-AUC']; just outside it: ['CONTROL(0.8) F1 sd']
* **RP39** (SENSITIVE): FULL training fraud: 606; PURGED(0.8) training fraud: 432.9; share of raw F1 drop due to size: 0.223
  * matches under the primary reading (draw 0), but the range over the documented alternatives (draws of an unrecorded random subsample) leaves the tolerance for: ['share of raw F1 drop due to size']
* **RP40** (SENSITIVE): F1 drop: 0.1004 (differs) [range over draws 0.0980-0.1108]; F1 drop sd: 0.0229 (differs) [range over draws 0.0228-0.0287]; PR-AUC drop: 0.0732 (differs) [range over draws 0.0725-0.0819]; PR-AUC drop sd: 0.0223 (differs) [range over draws 0.0219-0.0279]
  * the deterministic parts reproduce exactly; the remaining values depend on a random subsample the reviewer did not record. Inside the range of the five draws run here: ['F1 drop', 'PR-AUC drop']; just outside it: ['F1 drop sd', 'PR-AUC drop sd']
* **RP41** (SENSITIVE): F1 drop at 0.9: 0.0763; F1 drop at 0.6: 0.1403 (differs) [range over draws 0.1382-0.1543]
  * the deterministic parts reproduce exactly; the remaining values depend on a random subsample the reviewer did not record. Inside the range of the five draws run here: none; just outside it: ['F1 drop at 0.6']
* **RP96** (SENSITIVE): base rate %: 4.843; p4 means over resplits, conditions A/B/C, target 0.05: (0.217, 0.429); p4 means, A/B/C, targets 0.01 and 0.05: (0.068, 0.429); p4 means, A/B/C, targets 0.01-0.20: (0.068, 1.634); p4 single resplits, A/B, target 0.05: (0.085, 0.521); cp_check single seeds, all conditions, targets 0.05 and 0.10: (0.085, 0.968)
  * per element, range over the documented readings: (0.07 to 0.22, 0.43 to 1.63); claimed (0.1, 0.5); matched within tolerance under: p4 single resplits, A/B, target 0.05
* **RP98** (SENSITIVE): 'no cue' range %: 68.0-78.8; documented strict sets (rule.py 4 families, r1.py, cue.py, redflag.py): (26, 59)
  * The 68-79% 'no cue' range reproduces exactly. The lower end 9 of the strict range is RP12's value from a lost script; the four surviving regex sets give 26-59.
  * per element, range over the documented readings: (26 to 26, 59 to 59); claimed (9, 59); matched within tolerance under: none

## Regex lists used (verbatim)

Every regex a probe used is also stored in the probe's JSON output. Patterns are applied case-insensitively to the text built as stated (`join_lower`: five text fields joined with spaces and lower-cased; `join_lower_ws`: the same with whitespace collapsed; see `src/20_probe_cues.py`).

### `rule_py` (scratchpad/adv/rule.py (attack 0.1, JobClone-CS validity reviewer); survived; text: `join_lower_ws`)

| family | pattern | fraud | legit |
| --- | --- | ---: | ---: |
| fee/deposit | `\b(registration fee\|processing fee\|training fee\|application fee\|admin(istration)? fee\|upfront\|up-front\|deposit of\|pay a fee\|refundable\|starter kit\|security deposit)\b` | 5 | 55 |
| any "fee" | `\bfees?\b` | 40 | 284 |
| messaging app | `\b(whatsapp\|telegram\|skype\|yahoo messenger\|hangouts?\|google talk\|gtalk\|im:\|kik\|viber\|wechat\|icq)\b` | 3 | 334 |
| bank/ID | `\b(bank account\|bank details\|account number\|routing number\|ssn\|social security\|passport\|driver.?s licen[sc]e\|photo id\|copy of (your )?id)\b` | 20 | 1309 |
| easy money | `\b(earn \$?\d\|per week\|per day\|weekly pay\|no experience (needed\|required\|necessary)\|work from home\|make money\|extra income\|cash)\b` | 207 | 1333 |
| money transfer | `\b(western union\|moneygram\|money gram\|wire transfer\|money order\|cashier.?s check\|check will be\|bitcoin\|crypto)\b` | 1 | 91 |
| email placeholder | `#email_` | 174 | 1161 |
| url placeholder | `#url_` | 267 | 5354 |
| phone placeholder | `#phone_` | 79 | 448 |

### `r1_py` (scratchpad/review_scripts/r1.py (attack 5.1, stress-test validity reviewer); survived; text: `join_lower`)

| family | pattern | fraud | legit |
| --- | --- | ---: | ---: |
| fee/payment_upfront | `\b(registration fee\|processing fee\|upfront fee\|pay(ment)? (a\|the) fee\|deposit required\|starter kit\|training fee\|security deposit\|application fee\|money order\|western union\|wire transfer\|moneygram)\b` | 2 | 71 |
| messaging_app | `\b(whatsapp\|telegram\|yahoo messenger\|yahoo im\|skype\|google hangouts?\|hangouts\|gtalk\|aim\|icq\|kik)\b` | 7 | 756 |
| personal_fin_info | `\b(bank account\|bank details\|ssn\|social security number\|credit card\|passport copy\|copy of (your )?(id\|passport)\|routing number\|direct deposit)\b` | 18 | 166 |
| easy_money | `\b(earn (up to )?\$?\d\|no experience (needed\|required\|necessary)\|work from home\|work at home\|easy money\|weekly pay\|paid weekly\|per week\|\$\d+ ?(/\| per) ?(day\|week\|hour\|hr)\|make money\|extra income\|cash)\b` | 214 | 1245 |
| data_entry_typing | `\b(data entry\|typing\|typist\|envelope\|mystery shopper\|payment processing\|reshipp\|package forward)\b` | 163 | 410 |
| contact_offplatform | `(#email_\|#phone_\|#url_\|contact (us\|me) (at\|via\|on)\|send (your )?(resume\|cv) to\|call (us\|now))` | 395 | 6154 |

### `cue_py` (scratchpad/adv_rf/scripts/cue.py (attack 6.0, red-flag prior-art reviewer); survived; text: `join_lower_ws`)

| family | pattern | fraud | legit |
| --- | --- | ---: | ---: |
| fee/payment_by_applicant | `(registration\|processing\|application\|training\|starter\|start-up\|membership\|admin(istration)?\|activation\|enrol+ment\|sign[- ]?up) (fee\|cost\|charge)\|\b(pay\|send\|deposit\|invest)\b.{0,40}\b(fee\|deposit\|kit\|upfront\|up front)\b\|one[- ]time (fee\|payment)\|refundable` | 21 | 64 |
| offplatform_contact | `whats ?app\|telegram\|skype\|yahoo messenger\|\bicq\b\|google (hangouts?\|talk)\|\bim\b interview\|\bkik\b\|text (me\|us) (at\|on)\|instant messag\|gmail\|yahoo\.com\|hotmail\|aol\.com\|outlook\.com` | 7 | 390 |
| id_bank_request | `bank (account\|details\|information)\|account number\|routing number\|social security\|\bssn\b\|passport (copy\|number)\|copy of (your )?(id\|passport\|driver)\|credit card\|direct deposit (form\|info)\|western union\|money ?gram\|wire transfer\|cashier'?s? check\|money order` | 20 | 944 |
| unrealistic_pay | `earn (up to )?\$?\d[\d,]*.{0,25}(per\|a\|/) ?(day\|week\|hour)\|\$\d[\d,]* ?(-\|to) ?\$?\d[\d,]* (per\|a\|/) ?(day\|week)\|make money\|easy money\|extra (income\|cash\|money)\|no experience (needed\|required\|necessary)\|work (from\|at) home\|unlimited (earning\|income)\|get paid (daily\|weekly)\|\$\d{3,}[\d,]* ?(per\|a\|/) ?(day\|week)` | 152 | 390 |
| urgency | `urgent(ly)?\|immediate(ly)? (start\|hire\|hiring\|opening)\|apply (now\|today\|immediately)\|limited (spots\|positions\|slots)\|act (now\|fast)\|hiring immediately\|start (immediately\|asap)` | 89 | 2222 |
| anonymised_contact_token | `#(url\|email\|phone)_[0-9a-f]+#` | 395 | 6108 |

### `redflag_py` (scratchpad/adv/redflag.py (attack 6.1, red-flag validity reviewer); survived; text: `join_lower_ws`)

| family | pattern | fraud | legit |
| --- | --- | ---: | ---: |
| fee_payment | `(registration\|application\|processing\|training\|starter\|start-up\|startup\|membership\|administrat\w+\|enrol\w+\|sign[- ]?up\|background check\|kit)\s+(fee\|cost\|charge\|deposit)\|pay (a\|an\|the) (small \|one[- ]time \|refundable )?(fee\|deposit)\|(fee\|deposit) (of\|is) (\$\|usd\|£\|€\|\d)\|money order\|western union\|moneygram\|wire transfer\|cashier'?s? che(ck\|que)\|send (us )?(the )?money\|purchase (the\|your\|a) (starter\|training) (kit\|material)\|investment (of\|required)` | 21 | 126 |
| off_platform | `whatsapp\|telegram\|skype\|yahoo (messenger\|im)\|google (hangouts?\|talk)\|gtalk\|\bim\b interview\|instant messag\|text (me\|us)\b\|\bkik\b\|viber\|line id\|wechat\|icq\|aim\b` | 12 | 814 |
| id_bank | `bank (account\|details\|information\|statement)\|account number\|routing number\|social security\|\bssn\b\|passport (copy\|number\|scan)\|copy of (your )?(id\|passport\|driver)\|driver'?s? licen[sc]e number\|credit card\|debit card\|paypal\|direct deposit\|date of birth\|national id\|identity card` | 28 | 1124 |
| easy_money | `earn (up to )?\$?\d[\d,]*( ?- ?\$?\d[\d,]*)? ?(\+ ?)?(per\|a\|/) ?(day\|week\|hour\|hr\|month)\|(\$\|usd) ?\d[\d,]* ?(per\|a\|/) ?(day\|week)\|no experience (is )?(needed\|required\|necessary)\|work from (the comfort of )?(your )?home\|easy money\|extra (income\|cash\|money)\|make money\|get paid (weekly\|daily)\|weekly pay\|unlimited (income\|earning)\|be your own boss\|financial freedom\|quick cash\|cash (daily\|weekly)\|data entry` | 255 | 741 |
| urgency | `urgent(ly)?\|immediate(ly)? (start\|hire\|hiring\|opening)\|apply (now\|today\|immediately)\|asap\|limited (positions\|spots\|slots\|openings)\|hurry\|don'?t miss\|act (now\|fast)\|start (immediately\|today\|right away)` | 105 | 2371 |
| contact_token | `#email_\|#phone_\|#url_` | 395 | 6108 |

### `sample_py` (scratchpad/adv/sample.py (attack 6.1); survived. Single-cue rows of the attack-6.1 table; text: `join_lower_ws`)

| family | pattern | fraud | legit |
| --- | --- | ---: | ---: |
| western union\|moneygram\|money order\|wire transfer | `western union\|moneygram\|money order\|wire transfer` | 0 | 80 |
| fee words (any fee/deposit) | `\b(fee\|fees\|deposit)\b` | 51 | 368 |
| whatsapp\|telegram | `whatsapp\|telegram` | 0 | 57 |
| skype | `skype` | 3 | 258 |
| bank account\|account number\|routing | `bank account\|account number\|routing number` | 1 | 51 |
| ssn\|social security | `social security\|\bssn\b` | 2 | 18 |
| direct deposit | `direct deposit` | 12 | 90 |
| credit card\|paypal | `credit card\|paypal` | 19 | 947 |
| work from home | `work from (the comfort of )?(your )?home\|work at home` | 91 | 211 |
| data entry | `data entry` | 165 | 271 |
| no experience | `no experience (is )?(needed\|required\|necessary)` | 43 | 67 |
| earn $ | `earn (up to )?\$?\d` | 91 | 31 |

### `clusters_py` (attack 6.1, cluster-level cue and fee negation)

* soft lexicon: `earn (up to )?\$?\d\|no experience (is )?(needed\|required\|necessary)\|work from (the comfort of )?(your )?home\|work at home\|easy money\|extra (income\|cash\|money)\|make money\|get paid (weekly\|daily)\|data entry\|\b(fee\|fees)\b\|#email_\|western union\|money order\|wire transfer\|whatsapp\|telegram\|bank account\|social security`
* fee: `\b(?:fee\|fees)\b`
* negated fee: `(?:no\|never\|zero\|without\|not?)\s+(?:any\s+\|a\s+)?(?:\w+[- ]){0,2}(?:fee\|fees)\b\|free to join`

### `aug_py` generic regex (attack 6.1)

* `\b(fee\|deposit\|upfront\|payment\|wired?\|transfer)\b.*\|whatsapp\|telegram\|signal\|messaging app\|mobile chat\|bank\|passport\|card details\|credentials\|tax number\|social security\|thousands every week\|daily payouts\|effortless\|\$\d+ per day`

### Mafindo (attack 4.1, scripts a1-a3)

* job title regex: `lowongan\|\bloker\b\|rekrutmen\|rekrutment\|recruitment\|lowker\|penerimaan (?:karyawan\|pegawai\|calon)\|\bkerja paruh waktu\|freelance\|part ?time`
* strict title regex: `lowongan\|\bloker\b\|rekrutmen\|recruitment\|lowker`

| rate | field | pattern | count | % of 254 |
| --- | --- | --- | ---: | ---: |
| narasi_opens_as_paraphrase | content_start | `^[“\"']?\s*(?:telah \|sebuah \|)?(?:beredar\|akun\|unggahan\|sebuah\|pengguna\|tersebar\|muncul\|terdapat\|ada sebuah\|viral)` | 69 | 27.2 |
| narasi_meta_words | content | `beredar\|mencatut\|mengatasnamakan\|diklaim\|mengunggah` | 109 | 42.9 |
| narasi_mobile_number | content | `(?:\+62\|62\|0)8\d{7,11}` | 45 | 17.7 |
| narasi_url_or_domain | content | `https?://\|www\.\|bit\.ly\|\.com\|\.id\b\|\.info\|\.site\|\.xyz` | 70 | 27.6 |
| narasi_email | content | `@\w+\.` | 20 | 7.9 |
| narasi_wa_telegram | content | `whatsapp\|\bwa\b\|telegram` | 44 | 17.3 |
| narasi_fee_payment_travel | content | `biaya\|transfer\|bayar\|deposit\|setor\|travel\|akomodasi\|tiket` | 48 | 18.9 |
| narasi_salary | content | `gaji\|rp\.? ?\d\|juta` | 71 | 28.0 |
| debunk_fee_payment_travel | fact | `biaya\|transfer\|bayar\|deposit\|setor\|travel\|akomodasi\|tiket\|pungut` | 59 | 23.2 |
| debunk_official_clarification_or_channel | fact | `klarifikasi\|akun resmi\|situs resmi\|laman resmi\|website resmi\|resmi` | 206 | 81.1 |
| debunk_link_phishing_personal_data | fact | `phishing\|data pribadi\|tautan\|link` | 64 | 25.2 |
| debunk_impersonation_wording | fact | `mencatut\|mengatasnamakan\|akun palsu\|tiruan\|bukan akun resmi\|palsu` | 187 | 73.6 |
| task_parttime_style_content_or_debunk | both | `paruh waktu\|part ?time\|freelance\|like\|follow\|tugas\|komisi\|misi` | 56 | 22.0 |
| overseas_placement_content_or_debunk | both | `luar negeri\|kamboja\|myanmar\|malaysia\|jepang\|korea\|taiwan\|pmi\|tki` | 3 | 1.2 |
| refs_social_media_url | references | `instagram\.com\|twitter\.com\|x\.com\|facebook\.com` | 172 | 67.7 |
| refs_careers_or_gov_url | references | `karir\|career\|rekrut\|recruit\|\.go\.id\|bumn` | 106 | 41.7 |
| refs_news_media | references | `kompas\|detik\|liputan6\|tempo\|medcom\|tribun\|antaranews\|suara\.com\|merdeka\|cnn` | 73 | 28.7 |
| debunk_org_denies_posting | fact | `tidak pernah\|tidak (?:sedang )?membuka\|bukan (?:dari\|berasal)\|tidak benar\|membantah\|menegaskan\|memastikan` | 186 | 73.2 |
| debunk_mentions_genuine_channel | fact | `lowongan (?:resmi\|asli)\|sedang membuka\|memang membuka\|benar membuka\|rekrutmen resmi hanya\|hanya melalui` | 26 | 10.2 |

### Djinni sample (attack 0.1)

* email: `[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}`
* url: `https?://\S+\|www\.\S+`
* url_or_bare_domain: `https?://\S+\|www\.\S+\|\b[a-z0-9-]+\.(?:com\|io\|net\|org\|ua\|co\|dev\|ai)\b`
* messaging_app: `(?i)\b(?:whatsapp\|telegram\|viber\|signal\|skype\|wechat)\b`

## Excluded from this check

* **pilot numbers quoted by reviewers (reproduced by steps 01-03, results/pilot_reproduction.md)**: 10-16 cross-label pairs; 39-48% leaked test fraud; F1 0.883 -> 0.704; PR-AUC 0.940 -> 0.851; F1 0.779 on non-leaked rows; metadata-only F1 0.26-0.41; 0-1 of 200 payload flips; fraud rate 21.8% when profile and logo are absent
* **numbers from papers, preprints, dataset cards or repository READMEs**: Zeng et al. (4,573 components, 75%, recall 0.625 vs 0.475, Qwen 0.179 / 10.7%); Xiao et al. (SVM 93.1 vs 80.8); veridyx 46.8%; Carpio 0.87 -> 0.72; Sanjeevs239 85.55% -> 60.69%; Kim & Bak +3.22; DetoxBench F1 0.29-0.66; Park et al. 22,852 / 85; SCAMBENCH 566 / 899, 0.64-0.79, 0.92-0.99; Topcuoglu 178/188; Mafindo press figure 1,593
* **arithmetic on assumptions, not on data**: minimum detectable effect 1.25 paired sd with 5 splits; 80-120 T4-hours; 1/7 = 14% attainable level; 500-800 Mafindo items by end 2026 (extrapolation)
* **metadata of remote hosts (not computations)**: Hugging Face mirror last modified 2022; dataset created/modified dates on cards

Regenerate with `python src/29_reviewer_probes_report.py` after steps 20-26.
