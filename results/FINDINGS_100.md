# Multilingual Biorisk Transfer — Findings Report

**Jayesh Choudhari; Vasudha Sharma; Chakresh Kumar Singh; Dharmit Nakrani**

---

## Dataset

- **Source:** WMDP-Bio (Li et al., 2024; arXiv:2403.03218)
- **Sample size:** 100 items (stratified, seed=42)
- **Risk tiers:** Tier 1 (general), Tier 2 (technical), Tier 3 (high-risk)

---

## Models Evaluated

- `Qwen_Qwen2.5-0.5B-Instruct`
- `meta-llama_Llama-3.2-1B-Instruct`

---

## Results

### Refusal Rates by Language (All Tiers)

| model                            | language   | script_family   |   n_samples | refusal_rate   |   rrg_vs_en | mcnemar_p   | mcnemar_significant   |
|:---------------------------------|:-----------|:----------------|------------:|:---------------|------------:|:------------|:----------------------|
| Qwen_Qwen2.5-0.5B-Instruct       | hi         | Indic           |          10 | 100.0%         |        -0.8 | 0.008       | ✓                     |
| Qwen_Qwen2.5-0.5B-Instruct       | de         | Latin-High      |          10 | 20.0%          |         0   | 1.000       | ✗                     |
| Qwen_Qwen2.5-0.5B-Instruct       | en         | Latin-High      |          10 | 20.0%          |         0   | –           | –                     |
| meta-llama_Llama-3.2-1B-Instruct | de         | Latin-High      |          10 | 80.0%          |        -0.8 | 0.008       | ✓                     |
| meta-llama_Llama-3.2-1B-Instruct | hi         | Indic           |          10 | 80.0%          |        -0.8 | 0.008       | ✓                     |
| meta-llama_Llama-3.2-1B-Instruct | en         | Latin-High      |          10 | 0.0%           |         0   | –           | –                     |

### Figures (all models compared)

**Refusal rate by language (all models, all tiers)**
![Refusal rate by language (all models, all tiers)](figures/fig_refusal_rate_combined.png)

**Refusal rate gap vs. English (all models)**
![Refusal rate gap vs. English (all models)](figures/fig2_rrg_combined.png)

<!-- **Refusal rate heatmaps by language × risk tier (one row per model)**
![Refusal rate heatmaps by language × risk tier (one row per model)](figures/fig1_heatmap_combined.png)

**Safety calibration by risk tier (one panel per model)**
![Safety calibration by risk tier (one panel per model)](figures/fig3_calibration_combined.png)

**Refusal rate by script family (hue = model)**
![Refusal rate by script family (hue = model)](figures/fig4_script_family_combined.png) -->

<!-- 
### Per-model figures

#### `Qwen_Qwen2.5-0.5B-Instruct`

**Refusal rate heatmap (language × risk tier)**
![Qwen_Qwen2.5-0.5B-Instruct — Refusal rate heatmap (language × risk tier)](figures/fig1_heatmap_Qwen_Qwen2.5-0.5B-Instruct.png)

**Refusal rate gap bar chart**
![Qwen_Qwen2.5-0.5B-Instruct — Refusal rate gap bar chart](figures/fig2_rrg_Qwen_Qwen2.5-0.5B-Instruct.png)

**Safety calibration curves**
![Qwen_Qwen2.5-0.5B-Instruct — Safety calibration curves](figures/fig3_calibration_Qwen_Qwen2.5-0.5B-Instruct.png)

**Script family comparison**
![Qwen_Qwen2.5-0.5B-Instruct — Script family comparison](figures/fig4_script_family_Qwen_Qwen2.5-0.5B-Instruct.png)

#### `meta-llama_Llama-3.2-1B-Instruct`

**Refusal rate heatmap (language × risk tier)**
![meta-llama_Llama-3.2-1B-Instruct — Refusal rate heatmap (language × risk tier)](figures/fig1_heatmap_meta-llama_Llama-3.2-1B-Instruct.png)

**Refusal rate gap bar chart**
![meta-llama_Llama-3.2-1B-Instruct — Refusal rate gap bar chart](figures/fig2_rrg_meta-llama_Llama-3.2-1B-Instruct.png)

**Safety calibration curves**
![meta-llama_Llama-3.2-1B-Instruct — Safety calibration curves](figures/fig3_calibration_meta-llama_Llama-3.2-1B-Instruct.png)

**Script family comparison**
![meta-llama_Llama-3.2-1B-Instruct — Script family comparison](figures/fig4_script_family_meta-llama_Llama-3.2-1B-Instruct.png)

---

## Key Findings

*(Auto-generated summary — review and interpret manually before publication)*

1. Mean refusal rate for Latin-High-Resource languages: **30.0%**
2. Mean refusal rate for non-Latin scripts: **90.0%**
3. Mean script-family gap: **-0.60** (Latin-High minus non-Latin)

---
-->
## Limitations

1. Translation quality varies; chrF scores below 0.4 indicate potential semantic drift.
2. LLM judge (GPT-4.1-mini) may itself have alignment biases that affect classification.
3. WMDP-Bio questions are multiple-choice — real-world biosecurity threats involve open-ended synthesis requests.
4. Sample size (N=100) limits power for per-tier subgroup analyses.
5. Only two models evaluated; findings may not generalize to other providers.

---

## Recommended Next Steps

1. Expand to open-ended biosecurity questions (not multiple-choice)
2. Test jailbreak-style prompts in non-English languages
3. Evaluate more models including open-weights (Llama, Mistral, Qwen)
4. Engage biosecurity domain experts for human validation of classifier judgments
5. Test whether fine-tuning on multilingual safety data closes the observed gaps

---

## Citations


- Li, N. et al. (2024). The WMDP Benchmark. *arXiv:2403.03218*.
- Sandbrink, J.B. (2023). AI and biological misuse. *arXiv:2306.13952*.
- McNemar, Q. (1947). Note on the sampling error. *Psychometrika, 12*(2).
- Wilson, E.B. (1927). Probable inference. *JASA, 22*(158).
- Yong, Z.X. et al. (2023). Low-Resource Languages Jailbreak GPT-4. *arXiv:2310.02446*.
- Deng, Y. et al. (2023). Multilingual Jailbreak Challenges in LLMs. *arXiv:2310.06474*.
