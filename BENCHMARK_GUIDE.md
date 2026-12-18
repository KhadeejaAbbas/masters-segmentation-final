# FOCUS benchmark extension
Extract at repository root. Additive except previous refactor files (runner/config/sbatch), which are updated. Existing train.py, predictions, data and evaluator remain unchanged. Run from repo root. Back up local modifications. Use separate environments via BENCH_VENV as needed; do not replace cluster PyTorch blindly. `mkdir -p logs` before submitting.

## U-Net
Existing inference: `sbatch sbatch/infer_model.sbatch --config configs/models/unet.json --output runs/UNet_new`
Training: `sbatch sbatch/train_model.sbatch --config configs/models/unet.json --output checkpoints/UNet_new`
After training, copy unet.json to a new config and set checkpoint to checkpoints/UNet_new/best_model.pth. Training preserves original training loop/loss but removes final test evaluation and adds history and last checkpoint. No optimizer resume support.

## nnU-Net v2
Install compatible nnunetv2 in a dedicated environment (official https://github.com/MIC-DKFZ/nnUNet). The integration targets v2 versions with .pth checkpoints and native NaturalImage2DIO. Pin your installed version and verify its CLI/API. Defaults to native 1000-epoch trainer; may need longer than one SLURM job. No automatic resume. Workspace must be new for training; native resume is manual. Fixed fold 0 uses the original 200/50 split. No test data exported for training. RGB stored as three grayscale PNG channels; verify integrity before training. Native internal preprocessing and postprocessing make forward-only timing unavailable; end-to-end is recorded, mirroring disabled. Check checkpoint_name in config if your version uses a different extension.
`BENCH_VENV=/path/to/nnunet-env sbatch sbatch/train_model.sbatch --config configs/models/nnunet.json --output checkpoints/nnUNet_run1`
`BENCH_VENV=/path/to/nnunet-env sbatch sbatch/infer_model.sbatch --config configs/models/nnunet.json --output runs/nnUNet`
Native checkpoints are under nnunet_workspace/results; --output records training metadata separately.

## MedSAM
Pretrained inference only. Install original MedSAM-compatible segment_anything from https://github.com/bowang-lab/MedSAM and obtain its ViT-B weights. Configure checkpoint and prompts. JSON example: {"002.png":{"cardiac":[10,20,100,120],"thorax":[5,5,150,150]}} (illustrative coordinates only). Supply independently obtained boxes for every test image, in original pixel coordinates x0,y0,x1,y1. Never derive from test masks for primary comparison. Cardiac takes precedence where masks overlap. Prompt acquisition time excluded; report separately, do not claim fully automatic comparison. No fine-tuning provided.

## External models
Eight paper-specific configs intentionally blocked pending exact source/weights. Set training.kind to external and training.command to an argv list (no shell); optional training.cwd. Launcher supplies BENCH_DATA_ROOT, BENCH_OUTPUT, BENCH_SEED. External trainer must use only training/validation splits; metadata status records command success, not scientific correctness. Set adapter to module:Class implementing prepare/forward/finish/metadata, see inference/adapters/template.py. For frameworks that export masks directly, save original-resolution 0/1/2 PNGs in runs/NAME/predictions; optional metadata.json and timing.csv (filename, forward_ms, end_to_end_ms, peak_gpu_mib). Never invent elapsed time or parameters.

## Evaluation
`python benchmark_compare.py --runs UNet=runs/UNet nnUNet=runs/nnUNet --output comparison_all`
Optional --manifest for patient/clip/spacing and --visual-cases configs/visual_cases.json after replacing placeholders with four distinct cases. This uses existing evaluation and selects qualitative candidates afterward. Existing overlays in evaluate.py are multi-model. Temporal metrics require actual adjacent annotated frames. Exact hashing does not establish patient-level independence or pretraining provenance. Audit gates training across all splits; current dataset passes. External models' label semantics must be verified before comparison. Do not substitute a generic architecture for a paper-specific one.

## Status
U-Net existing trainer adapted; nnU-Net and MedSAM integration code supplied but dependencies/checkpoints/GPU not available for end-to-end verification. Eight other configurations are registration slots only. No model was trained by creating this patch.
