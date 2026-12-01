# Does depth-guided initialization help GaussianFormer on nuScenes?

We evaluate whether putting Gaussian centers near estimated surfaces improves 3D semantic occupancy prediction at smaller Gaussian counts. The study uses the original GaussianFormer architecture, six nuScenes cameras, and SurroundOcc annotations. Both main runs use 12,800 centers, one epoch over the same 28,130 training keyframes in the same order, and seed 42. We score both final checkpoints on the same 6,019 validation keyframes across 150 scenes.

The depth-guided arm uses frozen outdoor metric Depth Anything V2 Small. It back-projects each camera's depth map into the keyframe LiDAR frame, filters the points to the occupancy bounds, and deterministically samples the initial XYZ positions. Training reads the selected centers from a packed cache. The refinement and voxel splatting are shared with the learned arm.

## Main results

| Initialization | Semantic mIoU | Occupancy IoU | Refined occupied-voxel hit rate | Refined nearest-occupied-center L¹ | Median inference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Learned | 12.83% | 22.44% | 13.65% | 4.65 m | 0.690 s |
| Depth-guided | 6.02% | 16.67% | 36.68% | 1.59 m | 3.343 s |

Depth guidance increased the fraction of refined centers in occupied voxels. Semantic mIoU fell by **6.803 percentage points** (95% interval −7.095 to −6.460) and occupancy IoU fell by **5.771 points** (−6.202 to −5.371). The intervals come from 2,000 paired draws over validation scenes for one training seed. Batch-one inference was measured on one A40 over the same 100 frames after 20 warm-up frames, with fresh depth estimation in the depth-guided arm.

![Paired changes in semantic mIoU and occupancy IoU](figures/paired_accuracy.png)

![Occupied-voxel hit rates and nearest-occupied-voxel distances before and after refinement](figures/center_refinement.png)

The 12,800- and 38,400-center pilots each used 120 training steps and 128 validation frames, as labeled in the figures. The full comparison covers one count and one seed on nuScenes. A second matched seed or a full 38,400-center experiment would test whether the result extends to those settings.

[Aggregate results and provenance](results.json) · [Reproduction instructions](REPRODUCE.md) · [Upstream GaussianFormer](https://github.com/huang-yh/GaussianFormer) · [GaussianFormer supplement](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03958-supp.pdf) · [Depth Anything V2 metric depth](https://github.com/DepthAnything/Depth-Anything-V2/tree/82782f58a65958dc33461d11444019576ce27237/metric_depth)
