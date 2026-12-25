"""Lightning fit with upstream State checkpoint policy and no early stopping."""
import random
from pathlib import Path

import numpy as np


def fit(model, dm, config, work, signature, physical_gpu):
    import lightning.pytorch as pl
    import torch
    from state.tx.utils import get_checkpoint_callbacks

    training = config["training"]
    callbacks = get_checkpoint_callbacks(str(work), "training", training["val_freq"], training["ckpt_every_n_steps"])
    checkpoint_dir = work / "training/checkpoints"
    last = checkpoint_dir / "last.ckpt"
    saved = torch.load(last, map_location="cpu", weights_only=False) if last.is_file() else None
    if saved is not None and saved.get("benchmark_signature") != signature:
        raise ValueError("State checkpoint protocol/config/input/code changed; recovery files retained")
    completed = int(saved["global_step"]) if saved else 0
    resume_rng = saved.get("benchmark_rng") if saved else None

    class Progress(pl.Callback):
        def __init__(self):
            self.history = []

        def state_dict(self):
            return {"history": self.history}

        def load_state_dict(self, state):
            self.history = state["history"]

        def on_train_start(self, trainer, module):
            if resume_rng is not None:
                random.setstate(resume_rng["python"])
                np.random.set_state(resume_rng["numpy"])
                torch.set_rng_state(resume_rng["torch"])
                if torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(resume_rng["cuda"])

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            if trainer.global_step and trainer.global_step % 100 == 0:
                value = outputs["loss"] if isinstance(outputs, dict) else outputs
                print(f"[State] step {trainer.global_step}/{training['max_steps']}; "
                      f"batch_loss={float(value.detach()):.6f}", flush=True)

        def on_validation_end(self, trainer, module):
            if trainer.sanity_checking:
                return
            loss = trainer.callback_metrics.get("val_loss")
            if loss is None or not torch.isfinite(loss):
                raise ValueError("Missing/nonfinite official State validation loss")
            self.history.append({"step": trainer.global_step, "val_loss": float(loss)})
            print(f"[State] step {trainer.global_step}/{training['max_steps']}; val={float(loss):.6f}", flush=True)

        def on_save_checkpoint(self, trainer, module, checkpoint):
            checkpoint["benchmark_signature"] = signature
            checkpoint["benchmark_rng"] = {"python": random.getstate(), "numpy": np.random.get_state(),
                                            "torch": torch.get_rng_state(),
                                            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

    progress = Progress()
    # Preserve the official rolling best + full last checkpoint policy. Both
    # remain temporary and are removed after successful NPZ evaluation.
    trainer = pl.Trainer(
        accelerator="cpu" if physical_gpu == "cpu" else "gpu", devices=training["devices"],
        strategy=training["strategy"], max_steps=training["max_steps"], max_epochs=-1,
        val_check_interval=training["val_freq"], check_val_every_n_epoch=None,
        gradient_clip_val=training["gradient_clip_val"],
        accumulate_grad_batches=training["gradient_accumulation_steps"],
        precision=config["adapter"]["precision"], use_distributed_sampler=False,
        logger=False, callbacks=[progress, *callbacks], default_root_dir=str(work / "training"))
    if completed < training["max_steps"]:
        trainer.fit(model, datamodule=dm, ckpt_path=str(last) if saved else None)
        if trainer.interrupted:
            raise KeyboardInterrupt("State fit interrupted; official Lightning checkpoint retained")
    else:
        # Recover validation history without running the completed fit again.
        for value in saved.get("callbacks", {}).values():
            if isinstance(value, dict) and "history" in value:
                progress.history = value["history"]
    if completed < training["max_steps"]:
        selected = next(cb.best_model_path for cb in callbacks if cb.monitor == "val_loss")
    else:
        selected = next((value["best_model_path"] for value in saved.get("callbacks", {}).values()
                         if isinstance(value, dict) and value.get("best_model_path")), "")
    best = Path(selected) if selected else checkpoint_dir / "best.ckpt"
    del saved
    if not best.is_file():
        raise RuntimeError("Official best-validation checkpoint missing; recovery files retained")
    checkpoint = torch.load(best, map_location="cpu", weights_only=False)
    if checkpoint.get("benchmark_signature") != signature:
        raise ValueError("Best State checkpoint identity mismatch")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    result = {"history": progress.history, "selected_step": int(checkpoint["global_step"]),
              "optimizer_steps": training["max_steps"], "early_stopping": False,
              "fit_loop": "lightning.pytorch.Trainer", "checkpoint_selection": "official val_loss minimum",
              "resume": "Lightning loop/optimizer/RNG; standard worker prefetch may replay samples"}
    # The model retains a Trainer reference; detach only after training, so
    # persistent official DataLoader workers/handles can be reclaimed per fold.
    def shutdown(loaders):
        if isinstance(loaders, (list, tuple)):
            for loader in loaders:
                shutdown(loader)
            return
        iterator = getattr(loaders, "_iterator", None)
        if iterator is not None and hasattr(iterator, "_shutdown_workers"):
            iterator._shutdown_workers()
            loaders._iterator = None
    shutdown(getattr(trainer, "train_dataloader", None))
    shutdown(getattr(trainer, "val_dataloaders", None))
    model._trainer = None
    dm.trainer = None
    del checkpoint, trainer
    return result
