# Do Audio Foundation Models Really Hear Whales?

DATASCI 507 final project. It runs Hugging Face audio models on the Watkins marine-mammal sound dataset and checks how well they can tell 31 species apart. It also measures how much of the reported accuracy comes from **shortcuts**, such as the recording's sample rate and clip length, or clips from the same tape appearing in both train and test, rather than from the animal's voice.

## Data and models
| | Hugging Face ID |
|---|---|
| Dataset | [`DBD-research-group/beans_watkins`](https://huggingface.co/datasets/DBD-research-group/beans_watkins), the Watkins split used by the BEANS benchmark (1017 train / 339 valid / 339 test clips, 31 species) |
| Model 1 | [`MIT/ast-finetuned-audioset-10-10-0.4593`](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593), the Audio Spectrogram Transformer (AST) |
| Model 2 | [`laion/clap-htsat-unfused`](https://huggingface.co/laion/clap-htsat-unfused), LAION-CLAP for zero-shot classification and as a feature extractor |

## Setup
```bash
conda create -n ds507fp python=3.11 -y && conda activate ds507fp
pip install -r requirements.txt
hf download DBD-research-group/beans_watkins --repo-type dataset --local-dir data/beans_watkins   # ~1.3 GB
```

## Reproduce
```bash
python src/eda.py           # dataset statistics, quality checks -> results/eda_*.{csv,json}, figures/fig1-2
python src/baselines.py     # majority, metadata shortcut, MFCC, AST probe, CLAP zero-shot/probe -> results/baselines.json
python src/grouped_eval.py  # random vs recording-grouped CV -> results/grouped_eval.json, figures/fig3
python src/controlled.py    # fixed 1-s windows + band-matching, leak diagnostics -> results/controlled.json, figures/fig4
python src/gap_eval.py lr     # paired, repeated grouped CV: AST vs MFCC -> results/gap_eval.json
python src/gap_eval.py svm    # same with an SVM -> results/gap_eval_svm.json
python src/svm_baseline.py    # SVM on MFCC and AST, official test + CV -> results/svm_baseline.json
python src/mfcc_beans.py       # MFCC at 44.1 kHz (BEANS recipe) + SVM; paired CV vs AST -> results/mfcc_beans.json
python src/cv_svm_all.py      # random vs tape-grouped CV, all with SVM -> results/cv_svm_all.json, figures/fig_cv_svm.png
# final comparison on shared tape-grouped folds (report Table III, Figs. 5-7)
python src/folds.py           # cleaned labels + 5 tape-grouped folds -> results/clips_clean.csv
python src/frozen_eval.py     # metadata tree, MFCC+SVM, frozen AST/CLAP+SVM -> results/oof_frozen.csv
python src/cache_fbank.py     # 128-bin log-mel input shared by CNN and AST -> results/fbank16k.npy (~400 MB)
python src/train_nn.py --model cnn   # CNN from scratch, 5 folds -> results/nn/cnn_fold*.{json,csv}
python src/train_nn.py --model ast   # fine-tuned AST, 5 folds  -> results/nn/ast_fold*.{json,csv}
python src/clap_prompts.py    # CLAP zero-shot: species names vs LLM-written call descriptions -> results/clap_prompts.json
python src/summarize.py       # table, error analysis, figures -> results/final_table.csv, error_analysis.json, figures/fig5-8
python proposal/render_pdf.py # proposal.md -> proposal.pdf (pandoc + Chrome)
python src/make_workflow.py # one-slide workflow diagram -> figures/workflow.svg
```
All random seeds are fixed to 0. The embeddings are cached in `results/emb_*.npz`, so you can rerun the classifiers without recomputing them. On an Apple M1 Max (MPS), the full pipeline takes about 15–20 minutes.

## Layout
```
src/data.py          parquet -> waveform loader
src/eda.py           EDA + data-quality checks
src/baselines.py     preliminary baselines
src/grouped_eval.py  leakage-aware evaluation
src/controlled.py    duration/bandwidth-controlled re-run
results/             metrics (json/csv)
figures/             figures used in the proposal/report
proposal/            proposal + verified reference list
report/              IEEE-format final report (main.tex)
src/folds.py         cleaned labels + shared tape-grouped folds
src/train_nn.py      CNN from scratch and AST fine-tuning
```
