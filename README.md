ChangeBuildingChangeBuilding: Localization-Guided Multi-Task Learning for Building Semantic Change Detection and CaptioningWenqing Feng, Hu Yang, Wei Xu, Fangli Guan, Yeqiang Gao, and Fuping LiaoSchool of Computer Science, Hangzhou Dianzi University, Hangzhou 310018, China[!WARNING]
This repository is NOT a complete implementation.The code currently hosted here is a partial release prepared alongside manuscript submission. It is provided
for reviewing purposes only and does not yet support end-to-end reproduction of the results reported in the
paper: several preprocessing scripts, training configurations, and evaluation utilities are still being cleaned
up, and some third-party dependencies (DINOv3 weights, OPT-2.7B checkpoints) must be obtained separately.A complete, fully documented, and reproducible version — including all training/evaluation scripts,
pretrained weights, and the reconstructed BSCDC datasets — will be released here once the paper is accepted.1. OverviewRemote sensing change detection (RSCD) and image change captioning (RSICC) offer complementary pixel-level and
semantic views for urban building monitoring. However, binary change masks cannot distinguish building
construction from demolition, and existing multi-task frameworks lack directional supervision and explicit
spatial priors to ground natural-language generation. Moreover, dense pixel classification and autoregressive
decoding induce competing gradients—often requiring multi-stage schedules that freeze the shared encoder to train
each branch separately—while fine-grained directional difference features are rarely propagated to the language
branch.ChangeBuilding unifies direction-aware building semantic change detection and natural-language captioning in
a single end-to-end multi-task framework. We formulate Building Semantic Change Detection and Captioning (BSCDC),
which simultaneously outputs:a directional semantic change mask (separating new construction, demolition, and unchanged pixels), anda concise single-sentence description summarizing five deterministic attributes — type, amount, position,
background, and density.Main contributionsFour reconstructed BSCDC benchmarks & Single-Stage Multi-Task Optimization. Based on WHU-CD, S2Looking,
SMARS, and LsSCD-Ex, we reconstruct four BSCDC benchmarks pairing directional change masks with five-attribute
captions. We propose a Multi-Task Gating Adapter (MTGA) coupled with learnable homoscedastic uncertainty
loss weighting to isolate feature-level gradient conflicts, enabling decoder-agnostic single-stage end-to-end
multi-task training without freezing the shared encoder for separate branch optimization.Single-Temporal Phase Enhancement (STPE). Exploits signed raw differences and semantic cosine similarity
with dedicated polarity-aware convolutions to separate building construction from demolition, preventing
minority-class collapse under severe class imbalance.Change-Detection-Captioning Transformer (CDC-Former). Injects the top-scale signed difference features
Fdiff4 from STPE's difference-enhancement convolution (conv_diff) into
dual-temporal captioning features via lightweight trainable fusion blocks, grounding a frozen standalone
pre-trained Q-Former and a frozen OPT-2.7B LLM in localized spatial priors.2. Method2.1 Training strategyFollowing BLIP-2, the Q-Former (~188 M parameters) and its LLM projection layer in CDC-Former are first warmed up
independently on the target dataset's training split (without cross-dataset data or STPE injection) and then kept
frozen alongside DINOv3 ViT-L/16 (~300 M) and OPT-2.7B (2.65 B). During the main multi-task stage, MTGA and
uncertainty-weighted losses reconcile detection and captioning directly in a single end-to-end stage
(updating only 23.83 M trainable parameters, or 0.75% of the ~3.16 B total parameters), unlike MCINet's
multi-stage schedule that freezes the shared encoder to retrain each branch separately.2.2 Multi-Task Gating Adapter (MTGA)2.3 Single-Temporal Phase Enhancement (STPE)2.4 Change-Detection-Captioning Transformer (CDC-Former)3. Datasets[!NOTE]
Download links are not yet public. The four reconstructed BSCDC subsets (directional semantic change masks +
five-attribute captions) will be hosted after acceptance. Please fill in the URLs below before release, or
contact the authors for early access.SourceOfficial downloadReconstructed BSCDC subsetWHU-CD https://... https://...S2Looking https://... https://...SMARS https://... https://...LsSCD-Ex https://... https://...# TODO: provide the one-line download + extraction script, e.g.
# bash scripts/download_data.sh
3.1 PreprocessingAll four sources are cropped into standardized 256 × 256 patches, each paired with a three-class semantic
change map and a rule-based caption. For large-scene benchmarks (WHU-CD and SMARS), the original scenes are
geographically partitioned into spatially disjoint train/val/test regions prior to patch cropping to prevent
any spatial overlap across splits:WHU-CD — two single-epoch raster building masks (0.075 m GSD) are binarized and differenced, geographically
partitioned into disjoint train/val/test regions, and cropped; split 5,947 / 743 / 744.S2Looking — 1,024 × 1,024 off-nadir rural pairs (0.5–0.8 m GSD) are ranked by change-instance count, and
the richest 25% are kept and cropped; split 14,000 / 2,000 / 4,000.SMARS — the two 5,600 × 5,600 synthetic scenes are geographically partitioned into disjoint train/val/test
regions and cropped with a 50%-overlap sliding window within each split; split 2,469 / 352 / 707.LsSCD-Ex — the building class is isolated from the eight-category land-cover maps of both epochs (0.6 m
GSD) and differenced; each 2,048 × 2,048 pair is cut into an 8 × 8 grid and split at the pair level (70 / 10 / 20
pairs), giving 4,480 / 640 / 1,280 patches.3.2 Rule-based caption templatesFour geometric and directional attributes (type, amount, position, density) are extracted deterministically from
the semantic change mask, while the surrounding background attribute (e.g., along the roads, among the trees)
is inferred from the optical imagery using a pre-trained CLIP model against a predefined land-cover vocabulary.
Sentences are composed over a closed lexicon (emitting a "no change" description for unchanged patches and
per-polarity clauses when both construction and demolition co-occur):RuleTemplateChange Typebuilding(s) has/have [appeared/disappeared].Change Amount[a building has / several buildings have] [appeared/disappeared].Change Position[a building has / several buildings have] [appeared/disappeared] in the [center/top/left/right/bottom/...].Change Background[a building has / several buildings have] [appeared/disappeared] in the [center/top/left/...] [along the roads/among the trees/...].Change Densityseveral [dense/sparse] buildings have [appeared/disappeared] in the [center/top/left/...] [along the roads/among the trees/...].3.3 Statistics of the reconstructed datasetsDatasetSplit (train/val/test)Pixels of Appear / DisappearInstances of Appear / DisappearWHU-CD5,947 / 743 / 74418,150,493 / 1,513,8884,442 / 556S2Looking14,000 / 2,000 / 4,00011,273,282 / 32,499,0589,795 / 18,740SMARS2,469 / 352 / 70730,314,785 / 12,495,28510,678 / 4,658LsSCD-Ex4,480 / 640 / 1,2805,010,674 / 5,069,7602,563 / 2,3804. Main resultsIoU1 and IoU2 denote the IoU of the disappearance and appearance classes. All metrics are
reported in percent (%) except CIDEr, which is scaled by 100. Bold marks the best result in each column
(† denotes re-implementation of CTMTNet from its algorithmic description).4.1 WHU-CD and S2LookingMethodmIoUIoU1IoU2BLEU-4METEORROUGELCIDErmIoUIoU1IoU2BLEU-4METEORROUGELCIDErWHU-CDS2LookingSNUNet68.8227.1780.39––––49.3632.6018.86––––ChangeFormer75.0838.2787.72––––62.3652.4436.63––––BIT74.3739.8884.16––––63.9553.7040.18––––ChangeDINO71.6432.0383.64––––51.5649.636.66––––PSNet–––84.8459.0992.13778.81–––70.3648.9183.84572.08RSICCformer–––82.5156.8991.72747.34–––56.7442.2374.15373.64PromptCC–––84.1757.5891.63689.41–––64.4445.7680.83518.76Change3D–––87.6761.1293.96798.05–––70.1148.7983.62569.30MCINet73.5334.3187.1188.8862.4894.92826.0464.2854.7139.9270.2148.9684.26573.48Semantic-CC80.3751.8989.6689.2762.6395.20829.4663.5953.8239.0170.5349.2284.65577.71CTMTNet†72.2734.2883.5888.4262.3195.14821.3764.6654.7541.1670.8649.0584.37575.19LCCC82.3157.4889.9889.7262.9495.47832.1766.5059.1542.0471.6049.8184.62576.59CoDeRNet63.630.8090.7885.5660.4893.51815.8866.5459.1342.0971.4449.2784.47570.11ChangeBuilding (Ours)82.2457.7389.4989.9563.2296.06835.9565.7658.7740.2072.1349.9285.03584.624.2 SMARS and LsSCD-ExMethodmIoUIoU1IoU2BLEU-4METEORROUGELCIDErmIoUIoU1IoU2BLEU-4METEORROUGELCIDErSMARSLsSCD-ExSNUNet97.6596.6896.96––––56.3534.8836.19––––ChangeFormer98.1797.5197.54––––59.7342.0638.80––––BIT97.6496.9096.72––––63.3247.9243.80––––ChangeDINO92.9789.0891.40––––64.9453.5442.50––––PSNet–––70.2648.5784.00523.34–––84.8358.9592.06784.41RSICCformer–––73.3349.6985.18561.03–––82.8658.2091.38768.85PromptCC–––66.0145.7080.26433.72–––84.1158.6191.87765.27Change3D–––61.7843.8777.78410.05–––84.5459.2992.08790.75MCINet99.0998.7498.7963.6644.9279.18439.4967.1554.9347.8684.6359.0292.17785.72Semantic-CC98.5298.3798.0371.3048.8984.86557.3970.8660.8253.2185.3260.2492.99798.43CTMTNet†97.7596.9596.9673.6850.2285.94592.4666.1152.2747.5585.1160.0292.45793.61LCCC98.8298.4098.4175.2051.1486.88584.3068.3455.7950.5186.4060.9693.53798.45CoDeRNet98.1997.6197.4974.1151.2786.98550.4165.8247.6451.2082.6058.4991.70782.98ChangeBuilding (Ours)99.3999.1599.1878.2652.4087.80628.6072.3462.5155.6386.7461.5594.68806.88Across the 28 dataset–metric combinations, ChangeBuilding ranks first in 23 of them and wins all 16
captioning metrics; the five remaining entries are segmentation metrics on WHU-CD and S2Looking with narrow
margins (0.07 and 0.78 points in mIoU; at most 1.89 points in S2Looking IoU2).4.3 Qualitative results5. Ablation studyA conventional Transformer decoder is progressively augmented with MTGA (including dynamic uncertainty loss
weighting) and STPE, and finally replaced by CDC-Former.5.1 WHU-CD and S2LookingDecoderSTPEMTGAmIoUIoU1IoU2BLEU-4METEORROUGELmIoUIoU1IoU2BLEU-4METEORROUGELWHU-CDS2LookingTransformer✗✗77.2844.3088.2488.6362.5194.9565.1357.7739.4070.6748.9383.59Transformer✗✓78.6147.2989.1988.8662.1694.8165.5157.3540.9871.6649.5984.35Transformer✓✗80.1350.6290.3588.5262.3394.7565.6358.2540.3471.3549.5884.64Transformer✓✓82.1556.9990.0288.8662.3694.8165.9359.4939.9771.7049.6884.69CDC-Former✓✓82.2457.7389.4989.9563.2296.0665.7658.7740.2072.1349.9285.035.2 SMARS and LsSCD-ExDecoderSTPEMTGAmIoUIoU1IoU2BLEU-4METEORROUGELmIoUIoU1IoU2BLEU-4METEORROUGELSMARSLsSCD-ExTransformer✗✗99.2398.9698.9672.4449.3384.6769.6157.4452.5985.1260.0092.97Transformer✗✓99.3299.0899.0675.3850.7286.4069.9761.8349.4285.3760.2793.02Transformer✓✗99.6499.5399.5072.4649.2084.6870.9761.4052.7684.7359.6292.52Transformer✓✓99.4399.2499.2277.2051.5787.4871.7161.3954.9285.5560.3393.08CDC-Former✓✓99.3999.1599.1878.2652.4087.8072.3462.5155.6386.7461.5594.68MTGA & Uncertainty Weighting raise mIoU by +1.33 points on WHU-CD (with +0.85 from MTGA alone and +0.63
from uncertainty weighting alone) and by 0.09–0.38 points on the remaining benchmarks, alleviating gradient
conflict independently of the language decoder.STPE mainly boosts the minority demolition class: IoU1 gains +6.32 points on WHU-CD and +3.96
points on LsSCD-Ex, and a further +9.70 points on WHU-CD when stacked on MTGA.CDC-Former improves all twelve captioning entries (+0.24 to +1.60 points) while keeping detection stable
(|ΔmIoU| ≤ 0.63 points); attaching CDC-Former without STPE yields only (79.58%, 89.02%) on WHU-CD, confirming
that the captioning gain stems primarily from injecting Fdiff4 rather than LLM
capacity alone.6. Cross-dataset generalization on large-scene imageryWHU-CD (post-earthquake aerial mosaic, GSD 0.075 m) and LsSCD-Ex (Google Earth imagery over Nanjing, GSD 0.6 m)
are the two most distant domains in our pool. Each model is trained on one subset (or on their union) and tested on
both datasets without any fine-tuning.Test onMethodTrain on WHU-CDTrain on LsSCD-ExTrain on WHU-CD & LsSCD-ExmIoUIoU1IoU2mIoUIoU1IoU2mIoUIoU1IoU2WHU-CDChangeDINO71.6432.0383.6433.882.952.1167.0326.3878.94Semantic-CC80.3751.8989.6636.8310.983.6473.0535.2686.22ChangeBuilding (Ours)82.2457.7389.4936.809.305.2875.4039.8887.14LsSCD-ExChangeDINO34.120.004.6864.9453.5442.5052.3435.0132.77Semantic-CC36.491.4010.3970.8660.8253.2159.3642.4837.92ChangeBuilding (Ours)36.713.748.6872.3462.5155.6362.1245.0640.63Three conclusions: (i) the domain gap is severe for all methods and strongly class-asymmetric; (ii) ChangeBuilding
retains the most transferable representation, winning five of the six mIoU settings; (iii) naively mixing the two
datasets is a negative-transfer regime (75.40 vs. 82.24 on WHU-CD, 62.12 vs. 72.34 on LsSCD-Ex), because a
shared decoder must compromise between two very different building scales.7. EfficiencyMeasured for a single 256 × 256 bi-temporal pair on one RTX 4090 GPU. During end-to-end training, DINOv3 ViT-L/16
(~300 M), the standalone pre-trained Q-Former (~188 M), and OPT-2.7B (2.65 B) remain frozen; only 23.83 M
trainable parameters (0.75% of the ~3.16 B total parameters) are optimized.ModuleTrainable (M)Total ParamsGFLOPsFPSLatency (ms)Encoder3.37~303 M472.5015.1066.24Neck16.3316.3 M64.0325.9838.49CDC-Former4.13~2.84 B109.222.57389.24Total23.83~3.16 B645.752.02493.97The encoder dominates the computation (472.50 GFLOPs, 73.2%) yet contributes only 13.4% of the latency, whereas
CDC-Former accounts for 16.9% of the FLOPs but 78.8% of the runtime — the signature of autoregressive,
memory-bandwidth-bound OPT-2.7B decoding. Future acceleration should therefore target LLM decoding (KV caching,
quantization, speculative decoding, or compact language backbones) rather than the visual encoder.8. Repository layoutChangeBuilding/
├── model/              # network definition (MTGA, STPE, CDC-Former, FCN head)
├── dinov3/             # DINOv3 backbone wrapper
├── data/               # dataset definitions and loading
├── eval_func/          # evaluation metrics (mIoU, BLEU-4, METEOR, ROUGE-L, CIDEr)
├── utils_tool/         # miscellaneous utilities
├── analysis_tools/     # result analysis and visualization
├── preprocess_data.py  # dataset construction (cropping, change maps, captions)
├── train.py  train1.py  train_dino.py  cdc-trainer.py
├── test.py  test_ori.py  predict.py  evaluator.py
├── train.sh  train1.sh  train_dino.sh  train_blip.sh  test.sh  test_dataset.sh  analysis.sh
├── blip2_test.py  try_chat.py  web_demo.py  logger.py  tools.py  utils.py
└── img/                # figures used in the paper and in this README (to be added)
9. TODO before the full release[ ] Upload the four reconstructed BSCDC datasets and fill in the download links in §3.[ ] Add the img/ directory with all paper figures (including ablation.png).[ ] Release DINOv3 and OPT-2.7B-based pretrained weights.[ ] Provide environment.yml / requirements.txt.[ ] Provide one-command training and evaluation scripts with the exact hyper-parameters of the paper.[ ] Add unit tests for the data pipeline and the metric implementations.10. Citation@article{feng2026changebuilding,
  title   = {ChangeBuilding: Localization-Guided Multi-Task Learning for Building Semantic Change Detection and Captioning},
  author  = {Feng, Wenqing and Yang, Hu and Xu, Wei and Guan, Fangli and Gao, Yeqiang and Liao, Fuping},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  note    = {Under review}
}
11. ContactHu Yang (Corresponding Author) — younghoon@hdu.edu.cnWenqing Feng — wq_feng@whu.edu.cnSchool of Computer Science, Hangzhou Dianzi University, Hangzhou 310018, China.12. AcknowledgementsWe thank the authors of WHU-CD, S2Looking, SMARS, and LsSCD-Ex for making their datasets publicly available, and the
authors of DINOv3, MobileNetV2, BLIP-2, OPT, MCINet, Semantic-CC, ChangeDINO, PSNet, RSICCformer, PromptCC,
Change3D, CTMTNet, LCCC, and CoDeRNet for their open-source implementations.
