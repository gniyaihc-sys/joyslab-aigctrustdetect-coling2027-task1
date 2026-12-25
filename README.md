# Joy's Lab, COLING 2027 AIGCTrustDetect Task 1: G12Mix50

**Phase 2 reproducibility source release, 25 December 2026.** This repository accompanies the frozen G12Mix50 competition submission; it does not contain the submission answers. No official train/test text, test predictions, intermediate prediction journals, credentials, cloud controller or weight binaries are included. The official inputs should be downloaded directly.

The frozen 50/50 G03plus + G12 R2 system achieved official Phase 1 Macro-F1 0.9015 (#1158358), a development result, not the final score. Phase 2 is only independent single-document inference. See technical_report.pdf.

## Requirements and exact assets

Linux, Python 3.12, C++17 compiler, Python packages:
- torch 2.7.1+cpu, transformers 4.49.0, huggingface-hub 0.29.3, tokenizers 0.21.1, safetensors 0.5.3, sentencepiece 0.2.3, protobuf 7.37.1
- numpy 2.3.5, scipy 1.17.0, lightgbm 4.6.0, scikit-learn 1.8.0, joblib 1.5.3, threadpoolctl 3.6.0, Levenshtein 0.28.0, rapidfuzz (required by G12)
- Install packages from their official registries before inference.

Obtain official train.json and testp2.json only from https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases .
Verify the official published hashes (train 621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b, Phase 2 755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139).
The exact training split CSV is retained privately to avoid releasing official group metadata. Restore identical copies at g03/frozen/G03plus/split.csv and g12/G12/split.csv from the organizer-accessible artifact package when approved; verify SHA 3d70088c32c8e749c763317c9e7ddc59aaec73f3a6ff51e348f7add246f7d681.

The exact frozen CPU parameters, neural checkpoint/tokenizer, anchor, stacking head and Qwen adapter are listed in FROZEN_ARTIFACTS.sha256. The archived originals have been restored and verified in the private inference environment. These binaries and training split metadata are retained privately. The organizers can contact the registered team to request the exact archived artifacts, subject to access authorization. They have not been publicly distributed. Obtain the approved originals at the listed paths before attempting replay. Verify with sha256sum -c FROZEN_ARTIFACTS.sha256. The G03 tokenizer and checkpoint manifest loader also verifies files. For the Qwen base, obtain the four files in g12/G12/base.sha256 from https://huggingface.co/Qwen/Qwen2.5-1.5B/resolve/8faed761d45a263340a0528343f099c05c9a4323/ and place in g12/G12/base. Verify from g12/G12 using sha256sum -c base.sha256. Do not run the original remote controllers.

Compile the anchor:
```bash
g++ -O3 -std=c++17 -fPIC -shared g03/frozen/G03deploy/anchors/export.cpp -o g03/frozen/G03deploy/anchors/libanchored.so
```
The CPU runtime compiles additional native helpers as needed.

## Actual Phase 2 replay (from this directory)

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
SHA=755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139
TEST=/absolute/path/testp2.json
python -u phase2.py smoke-g03
python -u phase2.py smoke-qwen
python -u phase2.py g03 --input "$TEST" --sha256 "$SHA" --count 1000 --workers 6
# Actual final Qwen inference: RTX 4090 with CUDA; not the partial CPU attempt.
mkdir -p gpu_phase2/mix gpu_phase2/recovery/G12/results
cp "phase2-$SHA/g03.jsonl" gpu_phase2/mix/g03.jsonl
cp g12/recovery/G12/results/step12799.pt gpu_phase2/recovery/G12/results/
# This must checksum-match the exact G03 journal; if not, investigate
# reproducibility using training-only diagnostics, never adapt to the test.
cd gpu_phase2
# Actual runtime: Runpod image runpod/pytorch:3.1.1-cu1320-torch280-ubuntu2404,
# torch 2.8.0+cu129, RTX 4090, transformers 4.52.4, rapidfuzz 3.13.0.
# start.sh verifies payload hashes, downloads pinned base and official input,
# then runs fixed local inference without retrieval or network access.
bash start.sh
cd ..
python validate_phase2.py "$TEST" gpu_phase2/JoyLab-Phase2-G12Mix50.zip "$SHA" 1000
```
The actual 1,000-document GPU run finished on 25 December 2026 at 10:40 Taipei. Qwen processing took 173.65 s; the separately run G03plus stage was already complete. Both independent validators passed. The intermediate ZIP (SHA-256 ac11026e0a7a4ca80c78d6e194c38f093332fcfe1df944eec58cb8357beadbb8) contains only prediction.json for independent prediction validation. It is not the final competition ZIP. The new submission rule requires prediction.json, technical_report.pdf and github_url.txt at the root. The final competition archive is kept private and is not included in this source release. CPU/GPU numerical parity is not guaranteed; no changes to weights, windows, thresholds or blending are made.

## Training and artifact provenance

The selected sources include G03plus training/model/view scripts, G03run's offline reproduction helper and actual source patches; G03deploy CPU source/feature definitions, and G03blend fitting/inference code. The mDeBERTa conversion revision in G03pilot/get.py is pinned. With an approved GPU, the original training run can be reconstructed with g03/frozen/G03pilot/get.py and G03run/reproduce.py (1 actual epoch, original two-epoch LR schedule). Qwen R1/R2 source uses g12/G12/train.py then g12/G12/train2.py in that directory with the official training file and pinned base. The archived weight checkpoint replays, rather than fresh stochastic training, are the intended reproduction route. Complete CPU retraining and training-only fitted-feature/audit dependencies may require earlier private research archives. The public source release alone is not a verified full fresh-training bundle; the retained frozen artifacts and split metadata are necessary for exact replay. The official dataset must not be redistributed. Do not use any Phase 1 or Phase 2 data to refit the system.

Source custody: CODE_SHA256SUMS verifies the released files. The private original archives retain full provenance and training diagnostics. No model parameter or decision logic was changed. The GPU scripts are exact copies of the actual run. The unused partial CPU Qwen journal was not mixed with the GPU output. An independent clean-environment end-to-end replay has not yet been performed. Checkpoint access is not public.

## Additional train-only verification and revised packaging

The audit supplement is separate from the frozen predictor. It reuses the 376 existing handcrafted style, extra and universal measurements, reports aggregate document prevalence and means by class/fold/language on the official checksum-pinned training data, and makes no model changes. It does not consume test files.
```bash
python audit_fixed_features.py --smoke
python audit_fixed_features.py --train /absolute/path/train.json --split g03/frozen/G03plus/split.csv --out train_feature_stats.json
```

After separate verification of the real public repository and exact report bytes, the revised three-file ZIP can be assembled with `package_phase2.py`. See its `--help`; supply the actual verified repository URL, complete frozen prediction-only ZIP, and final technical report. The packager performs no publication/upload and does not itself verify the public repository's visibility or completeness. Both supplements passed synthetic smoke checks; the train-only audit also ran successfully on 57,600 documents and 376 measurements; they are not evidence of an official evaluation or full independent retraining.
