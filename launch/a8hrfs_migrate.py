#!/usr/bin/env python
"""Bring an HRFormer-S fit that was trained with BatchNorm in the flow head to the per-frame flow head (31 December 2026).

    python launch/a8hrfs_migrate.py            # the service must be stopped; GPU, about 30 minutes

Why. HRFormer-S passes a step one frame at a time. The two BatchNorm layers of the Spotiflow flow head then normalize
every training frame by its own statistics, and at validation they use running averages that are dominated by the last
few training frames. hrformer.per_frame_flow_head replaces them by a GroupNorm with one channel per group, which
computes on every frame, in training and in evaluation, what BatchNorm computed in training. The trained weights are
kept; only the running statistics, which training never used, are dropped.

What this does, for ``<runs>/a8hrfs/fits/C1hwf_s0``:

1. Shows on real training frames that the stored model in training mode (BatchNorm, one frame) and the new model give
   the same outputs, loss and gradient. Stops if they do not.
2. Validates every kept epoch checkpoint again with the new flow head (the fit's own validation path).
3. Writes the newest resume checkpoint and the epoch checkpoints in the new form, with the validation records of step
   2 as the history of the fit and the earlier records kept beside them, and ``best.pt`` from the best epoch.
4. Moves the files as they were into ``premigration/`` and records everything in ``migration.json``.
Nothing is trained. The optimizer state is unchanged (the parameters keep their names and order).
"""
import copy
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

FIT, SEED = "C1hwf", 0


def old_description(new: dict) -> dict:
    """The backbone description that fits wrote before the flow head changed."""
    return {k: v for k, v in new.items() if k != "flow_head_normalization"}


def migrate_payload(payload: dict, new_info: dict, commit: str, note: dict) -> dict:
    """A checkpoint in the new form: model without the running statistics of the flow head, new backbone description.

    Raises ValueError if the checkpoint is not an HRFormer-S checkpoint of the earlier form."""
    from bragg_spotiflow import hrformer
    arch = payload.get("architecture", {})
    if arch.get("backbone") == new_info:
        raise ValueError("the checkpoint already has the per-frame flow head")
    if arch.get("backbone") != old_description(new_info):
        raise ValueError("the checkpoint was not written for HRFormer-S with BatchNorm in the flow head")
    model = hrformer.drop_flow_head_statistics(payload["model"])
    dropped = sorted(set(payload["model"]) - set(model))
    if len(dropped) != 6:
        raise ValueError(f"expected the running statistics of two BatchNorm layers, found {dropped}")
    out = dict(payload, model=model, architecture=dict(arch, backbone=new_info, commit=commit))
    out["state"] = copy.deepcopy(payload["state"])
    out["state"].setdefault("migrations", []).append(dict(note, dropped=dropped))
    return out


def main() -> int:
    import numpy as np
    import torch
    import torch.nn as nn

    import a8hrfs_fits as launcher
    from bragg_spotiflow import core, data, hrformer, train
    from bragg_spotiflow import film as F
    from bragg_spotiflow import model as M

    if subprocess.run(["systemctl", "is-active", "--quiet", "spotiflow-a8hrfs"]).returncode == 0:
        print("the service spotiflow-a8hrfs is running; stop it first", file=sys.stderr)
        return 75
    main_cfg, cfg, _, budgets = launcher.configuration()
    budget, device = budgets[FIT], torch.device("cuda")
    folder = train.fit_dir(cfg, FIT, SEED)
    new_info, commit = hrformer.info(M.variant_of(FIT)), core.git_commit()
    newest = sorted(folder.glob("resume_*.pt"))[-1]
    payload = torch.load(newest, map_location="cpu", weights_only=False)
    if payload.get("architecture", {}).get("backbone") == new_info:
        print(f"{newest.name} already has the per-frame flow head; nothing to do")
        return 0
    if payload["fit"] != [FIT, SEED] or payload["budget"] != budget or int(budget["accumulate"]) != int(budget["batch"]):
        raise core.StopAndAsk("The checkpoint is of another fit or budget, or its steps were not passed one frame at a time.")
    record = {"fit": [FIT, SEED], "commit": commit, "time": core.utc_now(), "resume_file": newest.name, "update": int(payload["state"]["update"]),
              "why": "the flow head's BatchNorm layers saw one frame per pass in training and running averages of the last few frames in validation"}

    with core.run_lock(main_cfg):
        ctx = train.make_context(cfg)
        dataset, train_frames, val_frames = ctx["dataset"], np.asarray(ctx["train_frames"]), np.asarray(ctx["val_frames"])
        kw = {"pos_weight": float(cfg["loss"]["pos_weight"]), "positive_threshold": float(cfg["loss"]["positive_threshold"])}
        loss_kw = kw | {"dice_weight": 0.0, "dice_eps": float(cfg["loss"]["dice_eps"])}

        def new_model(state: dict):
            net = M.build_model(FIT, SEED)
            net.load_state_dict(hrformer.drop_flow_head_statistics(state))           # strict
            return net.to(device)

        def old_model(state: dict):
            net = M.build_model(FIT, SEED)
            for name, layer in list(net.net._flow.named_children()):                 # back to the package's BatchNorm
                if isinstance(layer, nn.GroupNorm):
                    setattr(net.net._flow, name, nn.BatchNorm2d(layer.num_channels, eps=layer.eps))
            net.load_state_dict(state)                                               # strict, with the running statistics
            return net.to(device)

        # 1. the same function in training
        picks = np.sort(np.concatenate([train_frames[dataset.alpha[train_frames] == a][[7, 1201]] for a in (1.0, 2.0, 4.0)]))
        batch = data.unpack(next(iter(data.loader(dataset, [picks], 0))), device)
        parts = train.split_parts(batch, len(picks))

        def passes(net, training: bool):
            net.train(training)
            net.zero_grad(set_to_none=True)
            outs, total = [], 0.0
            for p in parts:
                o = F.forward(net, p["img"], dataset, p["frame"])
                t = train.part_terms(M.spotiflow_loss(o, p, **kw), p, batch)
                t["loss"].backward()
                total += float(t["loss"])
                outs.append((o["heatmaps"][0].detach().clone(), o["flow"].detach().clone()))
            grad = torch.cat([q.grad.flatten() for q in net.parameters()]).double().cpu()
            return outs, total, grad

        net = old_model(payload["model"])
        names_old = [n for n, _ in net.named_parameters()]
        old = passes(net, True)
        old_eval_loss = passes(net, False)[1]
        del net
        torch.cuda.empty_cache()
        net = new_model(payload["model"])
        names_new = [n for n, _ in net.named_parameters()]
        new_train, new_eval = passes(net, True), passes(net, False)
        del net
        torch.cuda.empty_cache()
        worst = max(float((a - b).abs().max()) for x, y in zip(old[0], new_train[0]) for a, b in zip(x, y))
        worst_eval = max(float((a - b).abs().max()) for x, y in zip(new_train[0], new_eval[0]) for a, b in zip(x, y))
        grad = float((old[2] - new_train[2]).norm() / old[2].norm())
        record["equivalence"] = {"frames": picks.tolist(), "largest_output_difference_stored_model_in_training_mode_against_new_model": worst,
                                 "largest_output_difference_new_model_training_against_evaluation_mode": worst_eval,
                                 "loss_stored_model_training_mode": old[1], "loss_new_model": new_train[1], "loss_new_model_evaluation_mode": new_eval[1],
                                 "loss_stored_model_evaluation_mode_running_statistics": old_eval_loss,
                                 "relative_gradient_difference": grad, "parameter_names_and_order_equal": names_old == names_new}
        print("equivalence:", record["equivalence"], flush=True)
        if not (worst < 1e-3 and worst_eval < 1e-5 and grad < 1e-3 and names_old == names_new and abs(old[1] - new_train[1]) < 1e-4 * abs(old[1])):
            raise core.StopAndAsk(f"The new flow head does not reproduce the stored model in training mode: {record['equivalence']}. Nothing was changed.")

        # 2. the kept epochs, validated with the new flow head
        epochs = sorted(folder.glob("epoch_*.pt"))
        states, results = {}, []
        for path in epochs:
            kept = torch.load(path, map_location="cpu", weights_only=False)
            epoch = int(path.stem.split("_")[1])
            before = next(v for v in kept["state"]["history"]["val"] if v["epoch"] == epoch)
            net = new_model(kept["model"])
            tick = time.time()
            now = train.validate(cfg, net, val_frames, dataset, ctx["group_index"], ctx["n_groups"], ctx["centres"], device, loss_kw, lambda: None,
                                 unresolved=ctx["unresolved"], batch=int(budget["val_batch"]))
            now |= {"epoch": epoch, "update": int(kept["state"]["update"])}
            del net
            torch.cuda.empty_cache()
            states[epoch] = kept
            results.append({"epoch": epoch, "with_batchnorm_statistics": before, "with_per_frame_flow_head": now})
            print(f"epoch {epoch}: IR-AP {before['irap']:.4f} -> {now['irap']:.4f}, AP {before['ap']:.4f} -> {now['ap']:.4f}, loss {before['loss_loss']:.4f} -> {now['loss_loss']:.4f}, "
                  f"flow loss {before['loss_flow']:.4f} -> {now['loss_flow']:.4f} ({time.time() - tick:.0f} s)", flush=True)
        record["validation"] = results

        # 3. the files in the new form
        note = {"what": "flow head: BatchNorm -> per frame and channel (GroupNorm, one channel per group)", "time": record["time"], "commit": commit}
        fresh = {r["epoch"]: r["with_per_frame_flow_head"] for r in results}
        earlier = {r["epoch"]: r["with_batchnorm_statistics"] for r in results}

        def history_of(state: dict) -> dict:
            state["history"]["val_with_batchnorm_statistics"] = [earlier.get(v["epoch"], v) for v in state["history"]["val"]]
            state["history"]["val"] = [fresh.get(v["epoch"], v) for v in state["history"]["val"]]
            best = max(state["history"]["val"], key=lambda v: (v["irap"], -v["epoch"]), default=None)      # ties keep the earlier epoch
            if best is not None:
                state["best"] = {"irap": best["irap"], "epoch": best["epoch"], "ap": best["ap"]}
            return state

        backup = folder / "premigration"
        backup.mkdir(exist_ok=True)
        resume_new = migrate_payload(payload, new_info, commit, note)
        history_of(resume_new["state"])
        written = []
        for path in sorted(folder.glob("resume_*.pt")) + epochs + [folder / "best.pt", folder / "history.json"]:
            if path.exists():
                shutil.move(str(path), str(backup / path.name))
        with core.atomic_path(newest) as tmp:
            torch.save(resume_new, tmp)
        written.append(newest.name)
        for epoch, kept in states.items():
            new = migrate_payload(kept, new_info, commit, note)
            history_of(new["state"])
            with core.atomic_path(folder / f"epoch_{epoch:02d}.pt") as tmp:
                torch.save(new, tmp)
            written.append(f"epoch_{epoch:02d}.pt")
        best = resume_new["state"]["best"]
        if best.get("epoch") in states:
            with core.atomic_path(folder / "best.pt") as tmp:
                torch.save({"model": hrformer.drop_flow_head_statistics(states[best["epoch"]]["model"]), "epoch": best["epoch"], "update": int(states[best["epoch"]]["state"]["update"]),
                            "val": fresh[best["epoch"]], "fit": [FIT, SEED]}, tmp)
            written.append("best.pt")
        core.write_json(folder / "history.json", resume_new["state"]["history"])
        record |= {"written": written, "moved_to": str(backup), "best": best}
        core.write_json(folder / "migration.json", record)
    print(f"migrated {newest.name} and {len(states)} epoch checkpoints; the earlier files are in {backup}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
