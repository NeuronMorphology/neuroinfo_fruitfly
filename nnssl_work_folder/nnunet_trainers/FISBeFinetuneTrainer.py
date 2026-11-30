"""nnU-Net (master @ ced6fd7, env/nnssl.ext3) fine-tuning trainers for the FISBe MAE experiment.

Used through nnUNet_extTrainer=nnssl_work_folder/nnunet_trainers. Keep this folder SEPARATE from
nnunet_work_folder/trainers: the baseline chain (nnU-Net 2.8.1) imports every module in its ext folder, and
this file imports nnunetv2.training.nnUNetTrainer.pretraining, which 2.8.1 does not have.

Base = DynamicPretrainedTrainer_adam_150ep (nnU-Net's short-schedule finetune recipe):
  AdamW, lr 1e-4 with MAE weights / 3e-4 with --from_scratch, linear warmup then poly decay, batch 2,
  no deep supervision. Plans = ptPlans_dynamic__FISBeMAE = our Dataset501 nnUNetResEncUNetLPlans (ResEnc-L,
  patch 128x224x256, region labels neuron/contact/overlap) + pretrain_info. The 1-channel MAE stem is
  repeated to the 3 MCFO channels at load time; the decoder/seg head start random.
The same class trains both arms, so pretrained vs. --from_scratch differ only in the encoder init (and lr).
Subclasses only set the epoch count (warmup = 10 %) so that one run fits a single <= 5 h L40S job.
"""
from os.path import isfile, join

import torch

from nnunetv2.training.nnUNetTrainer.pretraining.dynamicPretrainedTrainer import (
    DynamicPretrainedTrainer,
    DynamicPretrainedTrainer_adam_150ep,
)
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


def _guard_weight_loading(trainer):
    # nnUNetv2_train_pretrained turns weight loading off for --c even when nothing can be resumed, which silently
    # trained the 'pretrained' arm from random init once (job 23982742). The plan names a checkpoint only for the
    # pretrained arm (--from_scratch clears it), so refuse a fresh start that would skip it.
    resuming = any(isfile(join(trainer.output_folder, f"checkpoint_{n}.{ext}"))
                   for n in ("latest", "final") for ext in ("safetensors", "pth"))
    if trainer.adaptation_info.get("checkpoint_path") is not None and not trainer.use_pretrained_weights \
            and not resuming:
        raise RuntimeError(
            "Plan points at MAE weights but they would not be loaded (fresh start with --c?). "
            f"checkpoint_path={trainer.adaptation_info['checkpoint_path']}; drop --c or pass --from_scratch.")


class FISBeFT(DynamicPretrainedTrainer_adam_150ep):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.save_every = 10

    def initialize(self):
        _guard_weight_loading(self)
        super().initialize()


class FISBeFT_smoke(FISBeFT):
    """3 epochs + the final --npz validation: checks weight loading and measures epoch / validation time."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 3
        self.warmup_duration_whole_net = 1
        self.save_every = 1


class FISBeFT_100ep(FISBeFT):
    """5 h budget. Smoke (L40S, 23977245): 138.5 s/epoch steady (+130 s compile in epoch 1), final --npz
    validation of the 5 val volumes 12.7 min, ~5 min startup. 100 epochs ~= 4.2 h (4.3 h at 143.6 s/epoch)."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 100
        self.warmup_duration_whole_net = 10


class FISBeFT_sgdds(DynamicPretrainedTrainer):
    """Fix A recipe (2026-11-28): nnU-Net's SGD finetune trainer + deep supervision.
    SGD Nesterov momentum 0.99, wd 3e-5; lr 1e-3 with MAE weights / 1e-2 with --from_scratch (PretrainedTrainer
    defaults; scratch then ~= the stock nnU-Net recipe); linear warmup over 10 % of the epochs, then poly 0.9.
    Deep supervision ON: PretrainedTrainer hard-codes it off (flag False, set_deep_supervision_enabled = no-op);
    here the flag is set in __init__ (DS loss + DS targets) and set_deep_supervision_enabled is restored to
    nnUNetTrainer's, so nnUNetTrainer.on_train_start switches the decoder's deep_supervision on.
    Meant for DDP (-num_gpus 2): the plan's global batch 2 is split 1 per GPU, so batch stays comparable to all
    earlier runs while 2 GPUs give ~2x the epochs per 5 h. Subclasses only set the epoch count."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.enable_deep_supervision = True
        self.save_every = 10

    def initialize(self):
        _guard_weight_loading(self)
        super().initialize()

    def set_deep_supervision_enabled(self, enabled: bool):
        # PretrainedTrainer overrides this with `pass` (it never trains with DS), which left the decoder single-output
        # while loss + targets were deep-supervised (smoke 25012689: "all args must be either tuple or list").
        # Restore nnU-Net's implementation so on_train_start (True) and perform_actual_validation (False) switch it.
        nnUNetTrainer.set_deep_supervision_enabled(self, enabled)


class FISBeFT_sgdds_smoke(FISBeFT_sgdds):
    """3 epochs + final --npz validation on 2 GPUs: checks DS + DDP + weight loading, measures s/epoch."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 3
        self.warmup_duration_whole_net = 1
        self.save_every = 1


class FISBeFT_sgdds_180ep(FISBeFT_sgdds):
    """Phase 1 (Fix A/B). Smoke 25020314 (2 L40S DDP): 72.4 s/epoch steady (1-GPU 138.5 s -> 1.9x), ~20 min startup
    (13 min DDP gap before epoch 0 + ~3 min epoch-0 compile), in-process --npz validation 11.7 min.
    180 x 72.5 s + 20 + 12 min ~= 4.15 h (4.35 h if --val must be redone); warmup 18 epochs."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 180
        self.warmup_duration_whole_net = 18



class FISBeFT_sgdds_180ep_rep2(FISBeFT_sgdds_180ep):
    """Identical to FISBeFT_sgdds_180ep; exists only to get a separate output folder for a repeat run
    (B1 confirmation, 2026-11-28). nnU-Net does not fix seeds, so each run is an independent draw."""


class FISBeFT_sgdds_180ep_rep3(FISBeFT_sgdds_180ep):
    """Identical to FISBeFT_sgdds_180ep; third repeat (Option 1 3-vs-3 design, 2026-11-29)."""
