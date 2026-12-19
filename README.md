# Background Shift

**How much does a classifier rely on the background?** In a two-person study I co-authored, we scored the same 4,050 ImageNet-9 foregrounds on two backgrounds. Accuracy dropped by **4.72 percentage points** for ResNet-50 and **6.25 points** for ConvNeXt-Tiny.

[Open the live demo](https://yirenyinjiuzui.github.io/background-robustness/) · [Try the viewer](#try-the-viewer) · [Test the explanations](#test-the-explanations) · [Reproduce the numbers](#reproduce-the-numbers)

![Illustrated bird on two backgrounds alongside observed ImageNet-9 accuracy drops, class comparisons and paired counts](preview.png)

## Try the viewer

Compare accuracy for same-class and random backgrounds across nine categories. The illustrated bird shows how the experiment works. The numbers come from the original study.

For offline use, [download the ZIP](https://codeload.github.com/yirenyinjiuzui/background-robustness/zip/refs/heads/main), extract it and open `explore.html` in a browser. Both versions support English and Chinese.

Start with **Insect**, then select **Wheeled vehicle**. For insects, ConvNeXt-Tiny lost 12.44 points and ResNet-50 lost 9.11. For wheeled vehicles the order reversed, with drops of 4.44 and 6.22 points respectively. Each group contains 450 paired foregrounds. These class comparisons are descriptive.

## Count losses and recoveries

Each foreground appears once against a background from its class and once against a randomly assigned background. We mapped ImageNet-1K top predictions to nine superclasses and counted unmapped predictions as wrong.

| Checkpoint | Same class | Random | Correct → wrong | Wrong → correct | Net loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 3,673 | 3,482 | 295 | 104 | 191 |
| ConvNeXt-Tiny | 3,699 | 3,446 | 366 | 113 | 253 |

The accuracy drop equals 100 × (losses − recoveries) / 4,050. Dividing the 62 additional net losses by 4,050 gives a **1.53-point larger drop** for ConvNeXt-Tiny. The 95% paired bootstrap interval was **0.47 to 2.62 points**.

We drew 2,000 samples with replacement within classes. Each sampled foreground kept both backgrounds and both models together. The interval uses the difference computed within each draw. The two models were TorchVision ResNet-50 IMAGENET1K_V2 and ConvNeXt-Tiny IMAGENET1K_V1 with their respective preprocessing. The comparison applies to these checkpoints and this intervention.

## Test the explanations

A heatmap can look plausible even when the highlighted area has little effect on the output. We tested four rankings of the same 7 × 7 grid against a random tile order. The explanation target was the sum of probabilities assigned to the true superclass.

1. **Choose a method on 45 foregrounds.** Rank tiles by mean signed attribution using Grad-CAM, Integrated Gradients, Occlusion or Score-CAM. Evaluate both backgrounds for each foreground.
2. **Remove or keep the top tiles.** At 5, 10, 15, 20 and 24 tiles out of 49, measure the probability drop after removing those tiles and after keeping only those tiles. Integrate each curve with the trapezoidal rule over the measured span and divide by the span. Subtract the second average drop from the first. A higher score indicates more useful tile rankings under this test.
3. **Check the choice on 45 different foregrounds.** The primary rule used image-mean fill to select one method per model. Keep that choice fixed and compare it to Random on the held-out pairs. Each split contains five foregrounds per class.

| Model | Selected method | Held-out lead over Random · mean fill | Same method · blur fill |
| --- | --- | ---: | ---: |
| ResNet-50 | Occlusion | +20.24 pp | +16.61 pp |
| ConvNeXt-Tiny | Grad-CAM | +22.36 pp | +21.29 pp |

These are differences in **masking score**, separate from classification accuracy. In the viewer, open **Explanations** and change the fill from image mean to blur. Both selection winners change. The held-out comparison still uses the original choices. A negative probability drop means the perturbation increased the target probability.

## Reproduce the numbers

Python 3.10 or newer, standard library only. The build command creates a new `local.html`. Use a different output name for another build.

```sh
python analysis.py
python build.py --out local.html
python -m unittest -v test_analysis
```

| Input | What you can verify |
| --- | --- |
| [pairs.csv](pairs.csv) | Joint counts by class. Recalculate both accuracies, losses, recoveries and the between-model difference. |
| [bootstrap.csv](bootstrap.csv) | Frequencies of net losses across paired draws. Recover percentile endpoints for each model and their direct contrast. |
| [masking.csv](masking.csv) | Mean probability drops across both backgrounds for each split, method, fill and tile count. Integrate all 28 pairs of curves. |
| [heldout.csv](heldout.csv) | Check the four mean score differences against the curves. The reported held-out interval endpoints require the private per-foreground scores to recompute. |

Run `python analysis.py --pairs pairs.csv` to check just the grouped counts or substitute your own file with the same columns. Each row counts one combination of category and outcomes for the two checkpoints. Use `both_correct`, `lost`, `recovered` or `both_wrong`. Omit zero-count combinations.

## Scope and credits

The original team study used the ImageNet-9 Backgrounds Challenge setup from Xiao et al., *Noise or Signal? The Role of Image Backgrounds in Object Recognition*. Paired composites can retain contextual pixels and seams. The results do not establish a general ordering of architectures or explanation methods.

I used Codex to prepare the viewer and checks for this portfolio edition. The repository contains aggregate statistics and analysis code. It excludes dataset images, masks, per-image predictions, student identifiers, the original team submission and model weights. The figures can be recomputed from these summaries without running inference. The original bootstrap draws cannot be regenerated from their histograms alone.
