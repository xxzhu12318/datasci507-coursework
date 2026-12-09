---
title: "Hand-Crafted versus Learned Features for Marine Mammal Sound Classification: A Cross-Recording Generalization Study"
author:
  - "Xiaoxuan Zhu^1^"
  - "^1^realzxx@umich.edu, Department of Earth and Environmental Sciences, University of Michigan"
date: "November 18, 2026"
---

## 1 Overview

Automatic species identification is a central task in passive acoustic monitoring (PAM). The amount of recorded sound is far larger than experts can annotate (Stowell, 2022; Allen et al., 2021). Two broad approaches are in use. The classical approach computes hand-crafted features, such as Mel-frequency cepstral coefficients (MFCCs), and trains a classifier, such as a support vector machine (SVM). The modern approach uses neural networks. Convolutional neural networks (CNNs) learn features from spectrograms. Pretrained transformers are also available on the Hugging Face Hub. Examples are the Audio Spectrogram Transformer (AST) (Gong et al., 2021) and CLAP (Wu et al., 2023).

This project asks whether learned features beat hand-crafted features on new recordings. The literature does not give a clear answer. The BEANS benchmark reported an accuracy of 0.870 for an SVM on MFCC statistics on the Watkins data. This was higher than the ResNets and the pretrained VGGish (Hagiwara et al., 2023). The question also matters for my own research. I use a fiber-optic cable in Prince William Sound, Alaska, as an underwater sensor (distributed acoustic sensing, DAS). A classifier for this data will meet recordings that differ from its training data. Preliminary results exist for MFCC baselines and a frozen AST. The final goal is to compare them with a CNN trained from scratch and a fine-tuned AST. The evaluation will keep recording sources apart.

I use the Watkins Marine Mammal Sound Database (Sayigh et al., 2016) in the version from the BEANS benchmark (Hagiwara et al., 2023). It is available on Hugging Face as `DBD-research-group/beans_watkins`. The input is the waveform of one sound clip. The output is one of 31 species labels. I use two pretrained Hugging Face models: `MIT/ast-finetuned-audioset-10-10-0.4593` (AST) and `laion/clap-htsat-unfused` (CLAP). Both models were trained on general audio, not on this dataset. AST was pretrained on AudioSet (Gong et al., 2021). The label set of the checkpoint has a "Whale vocalization" class. The model may therefore have heard some marine mammal sounds during pretraining.

The key insights expected from this project are:

- A benchmark of hand-crafted features with an SVM, a CNN trained from scratch, and pretrained transformers on the same data.
- The accuracy each model loses on unseen tapes.
- A check of whether the ranking of the models changes on unseen tapes.
- A test of whether clip length and sampling rate explain part of the accuracy.
- A test of whether fine-tuning AST beats a frozen AST, given only about 1,000 training clips.

## 2 Prior Work

### 2.1 Literature Review

**Bioacoustic Deep Learning:** Stowell (2022) reviews deep learning for computational bioacoustics. The review identifies knowledge gaps and proposes a roadmap. Allen et al. (2021) trained a CNN to detect humpback whale song. The data covered more than 187,000 hours from 13 sites over 14 years. The average precision was 0.97. The training set was small. The model still worked across diverse recording and noise conditions.

**Benchmarks:** Hagiwara et al. (2023) introduced BEANS. It contains 12 public datasets of birds, land and marine mammals, anurans and insects. The tasks are classification and detection. The authors report baselines from standard machine learning methods. Watkins is one of the classification tasks. An SVM on MFCC statistics reached an accuracy of 0.870 there. The pretrained VGGish reached 0.847. The ResNets reached 0.720 to 0.799.

**Pretrained Audio Models:** Gong et al. (2021) introduced AST. It is the first convolution-free, purely attention-based audio classifier. It reached 0.485 mAP on AudioSet and 95.6% accuracy on ESC-50. Wu et al. (2023) trained CLAP on LAION-Audio-630K. This dataset has 633,526 audio-text pairs. CLAP reaches state-of-the-art zero-shot audio classification. Recent work tests these models on bioacoustic data. Schwinger et al. (2025) reviewed bioacoustic foundation models. They tested the models on BEANS and BirdSet. Perch 2.0 gave the best linear-probing result on BEANS. General-purpose audio models with self-supervised pretraining on AudioSet beat many specialized bird models under attentive probing. This supports general-purpose models as a baseline. Rincón Yepes (2026) then studied the Watkins data directly. The study found that AST and CLAP embeddings encode phylogenetic distance among cetaceans (Mantel r = 0.74 and 0.82). MFCC features did not (r = 0.04). Learned embeddings may therefore capture biological structure that MFCCs miss.

**Evaluation and Shortcut Learning:** Geirhos et al. (2020) define shortcuts as decision rules. These rules perform well on standard benchmarks. They fail under harder testing conditions, such as real-world scenarios. Kapoor and Narayanan (2023) surveyed data leakage in machine-learning-based science. They found errors in 17 fields. The errors affected 329 papers. Some papers had wildly overoptimistic conclusions. Clips from one tape may appear in both the training and the test set (Section 3.1). This is a possible case of leakage in the Watkins benchmark.

### 2.2 Potential Methods for Project Goals

- **Hand-crafted features with an SVM:** MFCC statistics at 44.1 kHz, as in BEANS, with an RBF-kernel SVM. We covered the SVM in the scikit-learn part of this course.
- **CNN from scratch:** a small PyTorch CNN on log-mel spectrograms. Dropout, early stopping and augmentation limit overfitting.
- **Pretrained transformers:** frozen AST and CLAP embeddings with a simple classifier (linear probing, Schwinger et al., 2025). CLAP zero-shot classification with text prompts (Wu et al., 2023). Fine-tuning of AST, with all layers or only the last layers. SpecAugment-style masking and band limiting serve as augmentation.
- **Tape-grouped evaluation:** all clips from one tape stay in the same fold. This avoids the leakage described by Kapoor and Narayanan (2023). Controls for side information use clips of equal length and a subset with similar sampling rates.

## 3 Preliminary Results

### 3.1 Data Understanding

The dataset has 1,695 labeled clips of 31 species. It has official training, validation and test splits (Table I). I derive a tape identifier from the first five characters of each file name. Figure 1 shows the class distribution, the clip lengths and the sampling rates.

| Split | Clips | Species | Tapes | Total audio | Median length | Sampling rates |
|---|---|---|---|---|---|---|
| Train | 1,017 | 31 | 134 | 166.7 min | 1.72 s | 600 Hz – 166.6 kHz |
| Valid | 339 | 31 | 104 | 60.0 min | 1.68 s | 600 Hz – 166.6 kHz |
| Test | 339 | 31 | 101 | 67.6 min | 1.69 s | 600 Hz – 166.6 kHz |
| All | 1,695 | 31 | 149 | 4.9 h | 1.70 s | 30 different rates |

: **Table I.** Summary statistics of the BEANS Watkins dataset.

The native sampling rates differ strongly between species. The median is 600 Hz for fin whale clips, 1.28 kHz for minke whale clips and 14.9 kHz for humpback whale clips. Most dolphin clips have about 80 kHz. The Hugging Face files keep these native rates. Hagiwara et al. (2023) state that BEANS resampled the recordings to 44.1 kHz. The stored rates appear to match the true bandwidth of the recordings. In the test split, I measured the frequency below which 99% of each clip's energy lies. The median is about 190 Hz for clips recorded at 600 Hz. It is about 24 kHz for clips recorded at 81.92 kHz.

I assume that the recording equipment matched the frequency range of each species. Baleen whale calls have low frequencies. Dolphin signals reach high frequencies. Clip length also depends on the species. The median fin whale clip lasts 44 s. Most dolphin clips last less than 2 s. Both values carry species information. Part of it may be biological. Part of it may come from recording practice. The second part is a risk of shortcut learning (Geirhos et al., 2020). I will test this assumption by comparing call spectra with sampling rates.

![**Figure 1.** (a) Training clips per species, (b) clip length, (c) native sampling rate.](../figures/fig1_dataset.png){width=70%}

**Potential Challenges:**

1. The classes are imbalanced. The range is 69 training clips (spinner dolphin) to 6 (leopard seal).
2. Clip length ranges from 0.05 s to 21 minutes. There are 30 sampling rates. Clips must be cropped and resampled. No clipped or silent clips were found.
3. 25 file names occur twice. Each pair holds identical audio with two different species labels. 13 pairs lie in two different splits. These recordings may contain more than one species.
4. BEANS assigned clips to the splits at random, stratified by species (Hagiwara et al., 2023). 91 of the 101 tapes in the test set also appear in the training set. Test accuracy may therefore be too high for new recordings.
5. The tape identifier is only an approximation of the recording session. 36 of the 149 tapes contain more than one sampling rate.
6. Many species occur on few tapes. After removing the duplicated files, 15 of the 31 species occur on three tapes or fewer. Tape-grouped folds may leave some species with little training data.

### 3.2 Basic Model Evaluation

Table II shows the first baselines on the official test split. The audio models use at most the first 10 s of each clip. I selected the regularization strength C on the validation split.

| Model | Accuracy | Macro-F1 | Runtime |
|---|---|---|---|
| Majority class | 0.065 | 0.004 | – |
| Decision tree (sampling rate and length) | 0.540 | 0.546 | <1 s |
| MFCC (16 kHz) + SVM | 0.764 | 0.769 | 5 s (CPU) |
| MFCC (44.1 kHz, BEANS recipe) + SVM | 0.867 | 0.870 | 25 s (CPU) |
| CLAP zero-shot ("the sound of a ⟨species⟩") | 0.047 | 0.035 | 85 s (GPU, both CLAP rows) |
| CLAP embedding + logistic regression | 0.841 | 0.842 | – |
| AST embedding + logistic regression | 0.867 | 0.877 | 127 s (GPU) |
| AST embedding + SVM | 0.888 | 0.897 | <1 s after embeddings |

: **Table II.** Evaluation of baseline models on the official test split (MacBook Pro, Apple M1 Max, 64 GB).

The MFCC baseline from BEANS (44.1 kHz) reaches 0.867. This agrees with the 0.870 in Hagiwara et al. (2023). The frozen AST with logistic regression also reaches 0.867. AST with an SVM reaches 0.888. MFCCs computed after downsampling to 16 kHz reach only 0.764. AST needs the 16 kHz input, and the downsampling removes all content above 8 kHz. This baseline is weaker and would overstate the benefit of the pretrained model. I therefore report both rows. The 16 kHz row uses the same input as AST. The 44.1 kHz row is the best MFCC pipeline. CLAP with text prompts is at chance level (0.047). Species names alone are not informative prompts for these sounds. A decision tree with only sampling rate and clip length reaches 54.0% accuracy. It does not use the sound at all.

I made an initial check of the overlap between tapes. I compared ordinary 5-fold cross-validation (five repeats) with a tape-grouped version (Figure 2). In the grouped version, all clips of a tape stay in the same fold. All methods lose about half of their accuracy. The MFCC baseline drops from 0.93 to 0.43. AST drops from 0.91 to 0.47. With random folds, the MFCC baseline is slightly better than AST (0.93 against 0.91). With tape-grouped folds, AST is ahead by only 0.04 ± 0.07 (19 of 25 folds). The 25 folds are not independent, so this is not a formal test. The MFCCs at 44.1 kHz also encode the bandwidth of the original recording. This may help on shared tapes. The experiment cannot tell whether the drop comes from the tape itself or from call types missing in the training tapes. It motivates a tape-grouped protocol for the final comparison (Kapoor and Narayanan, 2023).

![**Figure 2.** Accuracy with random folds and with tape-grouped folds (mean ± standard deviation over 5 × 5 folds). All methods use an RBF-SVM except the decision tree on metadata.](../figures/fig_cv_svm.png){width=54%}

**Resource Requirements and Bottlenecks:** All code is written in Python 3.11. All experiments ran on a MacBook Pro with an Apple M1 Max (10-core CPU, 32-core GPU, 64 GB unified memory). I use PyTorch 2.15 on the MPS backend. Embedding extraction took 127 s for AST and 85 s for CLAP. A benchmark of full AST fine-tuning gave about 3 minutes and 16 GB per epoch at batch size 8. Ten to fifteen epochs should take 30 to 45 minutes. There are two main bottlenecks. AST pads every clip to 1,024 frames, so short clips are not cheaper to process. Grouped results also have high variance, because many species occur on only a few tapes. I will repeat the splits.

### 3.3 Tools Used and Next Steps

**Tools from Class Used So Far:** NumPy and pandas for data exploration, for example grouping clips by tape. Matplotlib for plots. scikit-learn for the SVM, logistic regression, data splitting, cross-validation and metrics.

**Tools to Explore Next:** PyTorch for the CNN (`Dataset`, `DataLoader`, `nn.Module`, dropout, early stopping), as in the deep learning part of the course. The Hugging Face `datasets` and `transformers` libraries for data loading and fine-tuning AST. librosa and torchaudio for audio processing and augmentation. Occlusion-based attribution to see which parts of the spectrogram a model uses.

**GenAI/LLM Use:** I use an LLM assistant (Claude) to help me understand code. All numbers come from scripts in the project repository, and all references were checked by DOI or arXiv identifier. In the final project, I will continue to use the assistant to help me understand code. I will also test LLM-written descriptions of calls as CLAP prompts.

## 4 Project Deliverables

A successful project gives a documented and reproducible comparison of hand-crafted features, a CNN and pretrained transformers on recordings from unseen tapes. The final deliverables are:

- A GitHub repository with the Python code, fixed random seeds and a requirements file.
- Cleaned labels and tape-grouped splits as CSV files.
- A trained CNN and a fine-tuned AST. Both are evaluated against the MFCC + SVM and frozen-embedding baselines.
- A table of accuracy and macro-F1 (mean ± s.d.) for every model on tape-grouped folds.
- Figures (CNN training and validation loss, confusion matrices, accuracy under random and grouped folds) and a 2–5 page report.

Sub-goals include:

- Clean the data and build tape-grouped splits.
- Implement the baselines (MFCC + SVM, frozen AST and CLAP) and the CNN.
- Fine-tune AST. Test whether clip length and sampling rate explain part of the accuracy.
- If time allows, make occlusion maps and apply the best model to DAS data from my own research.

## 5 Timeline

- **Week 1–2:**
    - Remove the 25 duplicated files with conflicting labels. Report how many clips and which classes this affects. Build tape-grouped training, validation and test splits.
    - Re-run MFCC + SVM and the frozen AST and CLAP on the new splits. Select hyperparameters on validation tapes only.
    - Write a PyTorch `Dataset` for log-mel spectrograms. Train a small CNN and monitor training and validation loss.
    - Compare the spectra of selected species with their sampling rates.
- **Week 3–4:**
    - Fine-tune AST with dropout, early stopping and augmentation.
    - Repeat the comparison with fixed-length clips and with a subset recorded at similar sampling rates.
    - Evaluate all models with accuracy, macro-F1 and confusion matrices. Analyze errors by species and tape.
- **Week 5:**
    - Make occlusion maps. Test on DAS data if time allows.
    - Write the report. Clean up the repository and README. Check reproducibility in a fresh environment.

## References

Allen, Ann N. et al. (2021). "A Convolutional Neural Network for Automated Detection of Humpback Whale Song in a Diverse, Long-Term Passive Acoustic Dataset", *Frontiers in Marine Science*, Vol. 8, Article 607321. doi: https://doi.org/10.3389/fmars.2021.607321.

Geirhos, Robert et al. (2020). "Shortcut learning in deep neural networks", *Nature Machine Intelligence*, Vol. 2, No. 11, pp. 665–673. doi: https://doi.org/10.1038/s42256-020-00257-z.

Gong, Yuan, Chung, Yu-An, and Glass, James (2021). "AST: Audio Spectrogram Transformer", *Proc. Interspeech 2021*, pp. 571–575. doi: https://doi.org/10.21437/Interspeech.2021-698.

Hagiwara, Masato et al. (2023). "BEANS: The Benchmark of Animal Sounds", *Proc. IEEE ICASSP 2023*, pp. 1–5. doi: https://doi.org/10.1109/ICASSP49357.2023.10096686.

Kapoor, Sayash and Narayanan, Arvind (2023). "Leakage and the reproducibility crisis in machine-learning-based science", *Patterns*, Vol. 4, No. 9, Article 100804. doi: https://doi.org/10.1016/j.patter.2023.100804.

Rincón Yepes, Víctor (2026). "Phylogenetic signal in marine mammal and bird vocalizations captured by audio foundation models: the limited benefit of domain-specific pretraining", arXiv preprint arXiv:2607.22458. doi: https://doi.org/10.48550/arXiv.2607.22458.

Sayigh, Laela et al. (2016). "The Watkins Marine Mammal Sound Database: An online, freely accessible resource", *Proceedings of Meetings on Acoustics*, Vol. 27, No. 1, Article 040013. doi: https://doi.org/10.1121/2.0000358.

Schwinger, Raphael et al. (2025). "Foundation Models for Bioacoustics – a Comparative Review", arXiv preprint arXiv:2508.01277. doi: https://doi.org/10.48550/arXiv.2508.01277.

Stowell, Dan (2022). "Computational bioacoustics with deep learning: a review and roadmap", *PeerJ*, Vol. 10, Article e13152. doi: https://doi.org/10.7717/peerj.13152.

Wu, Yusong et al. (2023). "Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation", *Proc. IEEE ICASSP 2023*, pp. 1–5. doi: https://doi.org/10.1109/ICASSP49357.2023.10095969.
