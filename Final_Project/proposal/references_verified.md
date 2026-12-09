# Verified references (checked 2026-11-17 against Crossref / arXiv APIs)

Every entry below was resolved programmatically; title, first authors, venue and year matched.

| # | Reference | Identifier |
|---|-----------|-----------|
| 1 | Sayigh, L., Daher, M. A., Allen, J., Gordon, H., Joyce, K., Stuhlmann, C., Tyack, P. (2016). The Watkins Marine Mammal Sound Database: An online, freely accessible resource. *Proc. Meetings on Acoustics* 27, 040013. | doi:10.1121/2.0000358 |
| 2 | Hagiwara, M., Hoffman, B., Liu, J.-Y., Cusimano, M., et al. (2023). BEANS: The Benchmark of Animal Sounds. *ICASSP 2023*. | doi:10.1109/ICASSP49357.2023.10096686, arXiv:2210.12300 |
| 3 | Gong, Y., Chung, Y.-A., Glass, J. (2021). AST: Audio Spectrogram Transformer. *Interspeech 2021*. | doi:10.21437/Interspeech.2021-698, arXiv:2104.01778 |
| 4 | Wu, Y., Chen, K., Zhang, T., Hui, Y., et al. (2023). Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation. *ICASSP 2023*. | doi:10.1109/ICASSP49357.2023.10095969, arXiv:2211.06687 |
| 5 | Gemmeke, J. F., Ellis, D. P. W., Freedman, D., et al. (2017). Audio Set: An ontology and human-labeled dataset for audio events. *ICASSP 2017*. | doi:10.1109/ICASSP.2017.7952261 |
| 6 | Kong, Q., Cao, Y., Iqbal, T., Wang, Y., et al. (2020). PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition. *IEEE/ACM TASLP*. | doi:10.1109/TASLP.2020.3030497, arXiv:1912.10211 |
| 7 | Stowell, D. (2022). Computational bioacoustics with deep learning: a review and roadmap. *PeerJ*. | doi:10.7717/peerj.13152, arXiv:2112.06725 |
| 8 | Ghani, B., Denton, T., Kahl, S., Klinck, H. (2023). Global birdsong embeddings enable superior transfer learning for bioacoustic classification. *Scientific Reports*. | doi:10.1038/s41598-023-49989-z, arXiv:2307.06292 |
| 9 | Rauch, L., Schwinger, R., Wirth, M., Heinrich, R., et al. (2024). BirdSet: A Large-Scale Dataset for Audio Classification in Avian Bioacoustics. arXiv preprint. | arXiv:2403.10380 |
| 10 | Robinson, D., Miron, M., Hagiwara, M., Weck, B., et al. (2024). NatureLM-audio: an Audio-Language Foundation Model for Bioacoustics. arXiv preprint. | arXiv:2411.07186 |
| 11 | Bergler, C., Schröter, H., Cheng, R. X., et al. (2019). ORCA-SPOT: An Automatic Killer Whale Sound Detection Toolkit Using Deep Learning. *Scientific Reports*. | doi:10.1038/s41598-019-47335-w |
| 12 | Allen, A. N., Harvey, M., Harrell, L., et al. (2021). A Convolutional Neural Network for Automated Detection of Humpback Whale Song in a Diverse, Long-Term Passive Acoustic Dataset. *Frontiers in Marine Science*. | doi:10.3389/fmars.2021.607321 |
| 13 | Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*. | doi:10.1038/s42256-020-00257-z, arXiv:2004.07780 |
| 14 | Kapoor, S., Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*. | doi:10.1016/j.patter.2023.100804, arXiv:2207.07048 |

Models / data on the Hugging Face Hub (checked to exist via the Hub API):
- Dataset `DBD-research-group/beans_watkins`
- Model `MIT/ast-finetuned-audioset-10-10-0.4593`
- Model `laion/clap-htsat-unfused`

## Note (2026-11-24)
The proposal now uses author-year citations in the style of the 9.9 example. Volume/issue/pages come from Crossref; the findings quoted in Section 2.1 come from the Crossref or arXiv abstracts only (cached in the session scratchpad as refmeta.json). The Sayigh et al. volume/issue (27(1)) is taken from the reference list of the BEANS paper (arXiv:2210.12300), since Crossref does not list one. Checked against the BEANS PDF: Watkins is one of its five classification datasets (1017/339/339, 31 species); the paper states all Watkins recordings were resampled to 44.1 kHz, which does not match the Hugging Face files (30 native rates; spectral bandwidth scales with the header rate). arXiv DOIs (10.48550/arXiv.<id>) resolve (HTTP 200). AST's Hugging Face config lists "Whale vocalization" among its 527 labels.

## Added 2025–2026 references (checked 2026-11-24 via arXiv API; abstracts read; arXiv DOIs resolve, HTTP 200)
Preprints, not peer-reviewed unless noted. Only claims present in the abstracts are used in the proposal.
- Schwinger et al. 2025, Foundation Models for Bioacoustics – a Comparative Review, arXiv:2508.01277
- van Merriënboer et al. 2025, Perch 2.0: The Bittern Lesson for Bioacoustics, arXiv:2508.04665
- Burns et al. 2025, Perch 2.0 transfers 'whale' to underwater tasks, arXiv:2512.03219 (NeurIPS 2025 workshop)
- Rincón Yepes 2026, Phylogenetic signal in marine mammal and bird vocalizations captured by audio foundation models, arXiv:2607.22458 (uses Watkins, AST, CLAP, MFCC)
- Jean-Labadye et al. 2026, Do bioacoustic foundation models hear through the noise? SNR and generalization in underwater detection, arXiv:2610.33068
- Gong et al. 2026 (Yucheng Gong), Mosquito acoustic identification at unseen recording sites, arXiv:2610.09737 (v2, major revision)
- Gui et al. 2025, A Foundation Model for DAS Signal Recognition and Visual Prompt Tuning, arXiv:2508.04316
Removed from the proposal to save space: Kong et al. 2020 (PANNs), Rauch et al. 2024 (BirdSet).

## Final list used in the proposal (2026-11-24): 10 references
Allen 2021, Geirhos 2020, Gong 2021 (AST), Hagiwara 2023 (BEANS), Kapoor 2023, Rincón Yepes 2026 (preprint), Sayigh 2016, Schwinger 2025 (preprint), Stowell 2022, Wu 2023 (CLAP).
Removed to match the length of the 9.9 example (7 references): Bergler, Gemmeke, Ghani, Robinson, Kong, Rauch, Burns, van Merriënboer, Jean-Labadye, Gong 2026, Gui. They were verified earlier and can be re-added.

## Final report references (checked 2026-12-08 via Crossref / arXiv APIs)
Crossref (title, authors, venue, volume/pages): Stowell 2022, Allen 2021, Bergler 2019, Gong 2021, Wu 2023, Sayigh 2016, Hagiwara 2023, Gemmeke 2017 (pp. 776-780), Ghani 2023 (Sci Rep 13, 22876), Geirhos 2020, Kapoor 2023, Park 2019 SpecAugment (Interspeech 2019, pp. 2613-2617, doi:10.21437/Interspeech.2019-2680), Wolf 2020 Transformers (EMNLP demos, pp. 38-45, doi:10.18653/v1/2020.emnlp-demos.6).
arXiv API (title + authors + abstract read): 2508.01277 Schwinger, 2508.04665 van Merriënboer, 2512.03219 Burns, 2607.22458 Rincón Yepes, 2610.09737 Gong (mosquito, unseen sites: 0.881 -> 0.175 balanced acc; frozen features + small classifier 0.305; backbone fine-tuning reduced accuracy), 2610.33068 Jean-Labadye (evaluation SNR explains more AP variation than model choice).
