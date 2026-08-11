import os
import torch
import torch.optim as optim
import time
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from models.FracFormer import Fracformer, parse_arg, PoseLoss
from metrics_pose import compute_pose_metrics
from FractureLoader import PelvisDataLoader

# ─────────────────────────────────────────────────────────────────────────────
#  Training mode
# ─────────────────────────────────────────────────────────────────────────────
USE_PELVIS = True
boneName   = 'Pelvis'

model_name          = 'FracFormer_Att2'
checkpoint_path      = os.path.join('checkpoint', model_name + '.pth')
best_checkpoint_path = os.path.join('checkpoint', model_name + '_best.pth')


def load_checkpoint(model, optimizer, scheduler, checkpoint_path, is_transfer_learning=False):
    if os.path.isfile(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        pretrained_dict = checkpoint['model_state_dict']
        pretrained_dict = {k.replace('module.', ''): v for k, v in pretrained_dict.items()}
        model_dict = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()

        filtered_dict   = {k: v for k, v in pretrained_dict.items()
                           if k in model_dict and v.shape == model_dict[k].shape}
        mismatched_keys = [k for k in pretrained_dict if k not in filtered_dict]
        missing_keys    = [k for k in model_dict if k not in pretrained_dict]

        model_dict.update(filtered_dict)
        if hasattr(model, 'module'):
            model.module.load_state_dict(model_dict)
        else:
            model.load_state_dict(model_dict)

        if mismatched_keys or missing_keys:
            all_diff = mismatched_keys + missing_keys
            print(f"Weight Transfer: {len(all_diff)} layers skipped/missing.")
            for mk in all_diff[:5]: print(f"  - {mk}")

        if is_transfer_learning:
            print(f"Transfer Learning initialized from: {checkpoint_path}")
            print("Optimizer, scheduler, and epoch reset to 0.")
            return 0, float('inf'), 0

        # Only load optimizer/scheduler if we are resuming the same training run
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_metric = checkpoint.get('best_metric', float('inf'))
            Best_epoch  = checkpoint.get('best_epoch', 0)
            print(f"Checkpoint loaded perfectly. Resuming from epoch {start_epoch}")
            return start_epoch, best_metric, Best_epoch
        except ValueError as e:
            print(f"Warning: Optimizer state mismatch (likely due to architecture change).")
            print(f"Skipping optimizer load. Starting fresh training with loaded weights.")
            return 0, float('inf'), 0
    else:
        print("No checkpoint found, starting from scratch.")
        return 0, float('inf'), 0


def save_checkpoint(model, optimizer, scheduler, epoch, best_metric, best_epoch, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    state_dict = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
    torch.save({
        'model_state_dict':     state_dict,
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'epoch':                epoch,
        'best_metric':          best_metric,
        'best_epoch':           best_epoch,
    }, path)


if __name__ == "__main__":
    torch.backends.cudnn.enabled   = True
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda:6') if torch.cuda.device_count() > 6 else torch.device('cuda:0')

    args  = parse_arg()
    model = Fracformer(args).to(device)

    train_dataset = PelvisDataLoader(split='train', npoints=args.num_points)
    val_dataset   = PelvisDataLoader(split='val',   npoints=args.num_points)
    print(f"Training on: Full Pelvis (SA+LI+RI) | {args.num_points} input pts")

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=128, shuffle=True,
        num_workers=5, pin_memory=True, persistent_workers=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=128, shuffle=False,
        num_workers=5, pin_memory=True, persistent_workers=True
    )

    # Loss and optimizer
    criterion = PoseLoss().to(device)
    optimizer  = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=5e-4)
    scheduler  = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=300, eta_min=1e-6)

    # Checkpoint loading
    transfer_checkpoint_path = os.path.join('checkpoint', 'FracFormer_Attlite_Pelvis_best.pth')

    if os.path.exists(transfer_checkpoint_path) and not os.path.exists(checkpoint_path):
        print("\n--- Initializing Transfer Learning from Pretrained Model ---")
        start_epoch, best_metric, Best_epoch = load_checkpoint(
            model, optimizer, scheduler, transfer_checkpoint_path, is_transfer_learning=True
        )
    else:
        # Resume normal training from current checkpoint
        start_epoch, best_metric, Best_epoch = load_checkpoint(
            model, optimizer, scheduler, checkpoint_path
        )
        
    # --- FORCE NEW LEARNING RATE AFTER RESUMING ---
    # Because load_checkpoint overwrites the optimizer with the old LR (3e-4),
    # we manually force it to 1e-3 here so you don't lose your 13 epochs of progress.
    if start_epoch > 0:
        for param_group in optimizer.param_groups:
            param_group['lr'] = 5e-4
        # Re-initialize the scheduler to decay from 1e-3 over the remaining epochs
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=300, eta_min=1e-6)
        # Advance the scheduler to the current epoch
        for _ in range(start_epoch):
            scheduler.step()

    niter = 100  # Total number of epochs
    metric_every = 50

    writer = SummaryWriter(log_dir=os.path.join('runs', model_name))

    # Text log file — one line per epoch with all metrics
    os.makedirs('logs', exist_ok=True)
    log_file_path = os.path.join('logs', f'{model_name}_training_log.txt')
    log_file = open(log_file_path, 'a')  # append so resume doesn't erase history
    if os.path.getsize(log_file_path) == 0:  # write header only for new files
        log_file.write(
            f"{'Epoch':>6}  {'TrainLoss':>10}  {'ValLoss':>10}  "
            f"{'Trans_mm':>10}  {'Rot_deg':>8}  {'CD_mm':>8}  {'PA':>6}  "
            f"{'LR':>10}  {'GradNorm':>9}\n"
        )
        log_file.flush()

    epoch_bar = tqdm(range(start_epoch, niter), desc="Training", unit="epoch",
                     dynamic_ncols=True, colour="cyan")

    for epoch in epoch_bar:
        # ─────────────────────────────── TRAINING ────────────────────────────
        model.train()
        epoch_loss = epoch_loss_trans = epoch_loss_rot = 0.0
        num_batches = 0

        batch_bar = tqdm(
            enumerate(train_loader), total=len(train_loader),
            desc=f"  Epoch {epoch+1:>3}/{niter} [Train]",
            unit="batch", leave=False, dynamic_ncols=True, colour="green",
        )

        for i, batch in batch_bar:
            optimizer.zero_grad()

            Fractures  = batch['Fractures'].to(device)   # [B, 2048, 3]
            Label      = batch['Label'].to(device)        # [B, 2048]
            BoneLabel  = batch['BoneLabel'].to(device)    # [B, 2048]
            gt_T       = batch['gt_transforms'].to(device)  # [B, 21, 4, 4]
            gt_valid   = batch['gt_valid_mask'].to(device)   # [B, 21] bool

            # Build one-hot encoded input
            num_frag_classes = args.num_frag_classes
            label_idx      = Label.clamp(0, num_frag_classes - 1)
            encoded_label  = torch.nn.functional.one_hot(label_idx, num_classes=num_frag_classes).float()
            bone_idx       = BoneLabel.clamp(0, 2)
            encoded_bone   = torch.nn.functional.one_hot(bone_idx, num_classes=3).float()
            Fractures_label = torch.cat((Fractures, encoded_label, encoded_bone), dim=2).contiguous()

            # Build global fragment id per point: BoneLabel * 7 + Label
            global_labels = (BoneLabel * 7 + label_idx).clamp(0, 20)  # [B, N]

            # Forward pass → (trans, rot_6d, valid_mask)
            pred_trans, pred_rot6d, valid_mask = model(Fractures_label)

            # Loss
            loss, loss_trans, loss_rot = criterion(
                pred_trans, pred_rot6d, valid_mask, gt_T, gt_valid,
                Fractures, global_labels
            )

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

            epoch_loss       += loss.item()
            epoch_loss_trans += loss_trans.item()
            epoch_loss_rot   += loss_rot.item()
            num_batches      += 1

            global_step = epoch * len(train_loader) + i
            writer.add_scalar('Loss/Train_Batch',       loss.item(),       global_step)
            writer.add_scalar('Loss/Train_Trans_Batch', loss_trans.item(), global_step)
            writer.add_scalar('Loss/Train_Rot_Batch',   loss_rot.item(),   global_step)

            batch_bar.set_postfix(
                loss=f"{loss.item():.4f}",
                trans=f"{loss_trans.item():.4f}",
                rot=f"{loss_rot.item():.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
            )

        nb = max(num_batches, 1)
        avg_train_loss = epoch_loss / nb
        writer.add_scalar('Loss/Train_Epoch',       avg_train_loss,           epoch)
        writer.add_scalar('Loss/Train_Trans_Epoch', epoch_loss_trans / nb,    epoch)
        writer.add_scalar('Loss/Train_Rot_Epoch',   epoch_loss_rot   / nb,    epoch)

        # ─────────────────────────────── VALIDATION ──────────────────────────
        model.eval()
        val_loss = 0.0
        val_batches = 0
        val_metrics_list = []

        val_bar = tqdm(
            enumerate(val_loader), total=len(val_loader),
            desc=f"  Epoch {epoch+1:>3}/{niter} [Val]",
            unit="batch", leave=False, dynamic_ncols=True, colour="blue",
        )

        with torch.no_grad():
            for i, batch in val_bar:
                Fractures  = batch['Fractures'].to(device)
                Label      = batch['Label'].to(device)
                BoneLabel  = batch['BoneLabel'].to(device)
                gt_T       = batch['gt_transforms'].to(device)
                gt_valid   = batch['gt_valid_mask'].to(device)

                label_idx_v    = Label.clamp(0, args.num_frag_classes - 1)
                encoded_label  = torch.nn.functional.one_hot(label_idx_v, num_classes=args.num_frag_classes).float()
                bone_idx       = BoneLabel.clamp(0, 2)
                encoded_bone   = torch.nn.functional.one_hot(bone_idx, num_classes=3).float()
                Fractures_label = torch.cat((Fractures, encoded_label, encoded_bone), dim=2).contiguous()

                global_labels_v = (BoneLabel * 7 + label_idx_v).clamp(0, 20)  # [B, N]

                pred_trans, pred_rot6d, valid_mask = model(Fractures_label)

                loss, loss_trans, loss_rot = criterion(
                    pred_trans, pred_rot6d, valid_mask, gt_T, gt_valid,
                    Fractures, global_labels_v
                )

                val_loss    += loss.item()
                val_batches += 1
                val_bar.set_postfix(val_loss=f"{loss.item():.4f}")

                # Accumulate pose metrics
                try:
                    m = compute_pose_metrics(
                        pred_trans, pred_rot6d, valid_mask, batch, device,
                        pa_threshold=0.05,
                    )
                    val_metrics_list.append(m)
                except Exception as e:
                    tqdm.write(f"  [Metrics warning] {e}")

        avg_val_loss = val_loss / max(val_batches, 1)
        writer.add_scalar('Loss/Val_Epoch', avg_val_loss, epoch)

        if val_metrics_list:
            avg_trans = sum(m['trans_mm'] for m in val_metrics_list) / len(val_metrics_list)
            avg_rot   = sum(m['rot_deg']  for m in val_metrics_list) / len(val_metrics_list)
            avg_cd    = sum(m['cd_mm']    for m in val_metrics_list) / len(val_metrics_list)
            avg_pa    = sum(m['pa']       for m in val_metrics_list) / len(val_metrics_list)

            writer.add_scalar('Metrics/Val_Trans_mm', avg_trans, epoch)
            writer.add_scalar('Metrics/Val_Rot_deg',  avg_rot,   epoch)
            writer.add_scalar('Metrics/Val_CD_mm',    avg_cd,    epoch)
            writer.add_scalar('Metrics/Val_PA',       avg_pa,    epoch)

            tqdm.write(
                f"  [Val Epoch {epoch+1}] "
                f"Trans={avg_trans:.2f}mm  Rot={avg_rot:.2f}°  "
                f"CD={avg_cd:.2f}mm  PA={avg_pa:.3f}"
            )
        else:
            avg_rot = float('inf')

        # Best model: save on lowest rotation error (most clinically meaningful)
        is_best = (avg_rot < best_metric)
        if is_best:
            best_metric = avg_rot
            Best_epoch  = epoch
            save_checkpoint(model, optimizer, scheduler, epoch,
                            best_metric, Best_epoch, best_checkpoint_path)
            tqdm.write(f"*** New best Rot={best_metric:.2f}° at epoch {epoch+1} ***")

        epoch_bar.set_postfix(
            train_loss=f"{avg_train_loss:.4f}",
            val_loss=f"{avg_val_loss:.4f}",
            best_rot=f"{best_metric:.2f}°",
            best_ep=Best_epoch,
            grad=f"{grad_norm.item():.2f}",
            lr=f"{scheduler.get_last_lr()[0]:.2e}",
        )

        # Write epoch summary to text log
        current_lr = scheduler.get_last_lr()[0]
        log_trans = avg_trans if val_metrics_list else float('nan')
        log_rot   = avg_rot   if val_metrics_list else float('nan')
        log_cd    = avg_cd    if val_metrics_list else float('nan')
        log_pa    = avg_pa    if val_metrics_list else float('nan')
        log_file.write(
            f"{epoch+1:>6}  {avg_train_loss:>10.4f}  {avg_val_loss:>10.4f}  "
            f"{log_trans:>10.2f}  {log_rot:>8.2f}  {log_cd:>8.2f}  {log_pa:>6.3f}  "
            f"{current_lr:>10.2e}  {grad_norm.item():>9.2f}\n"
        )
        log_file.flush()

        scheduler.step()
        save_checkpoint(model, optimizer, scheduler, epoch,
                        best_metric, Best_epoch, checkpoint_path)

    writer.close()

