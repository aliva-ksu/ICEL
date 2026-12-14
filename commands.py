
#train ICEL

!python /path/to/training/train_448.py \
  --root_dir /path/to/labeled_all_data \
  --annotation /path/to/ann_tune_train_val_test.csv \
  --unlabeled_dir /path/to/unlabeled_all_data \
  --backbone convnext_small \
  --batch_size 8 \
  --img_size 448 \
  --warmup_epochs 20 \
  --warmup_lr 1e-3 \
  --warmup_patience 8 \
  --mt_epochs 180 \
  --mt_lr 1e-4 \
  --patience 40 \
  --weight_decay 1e-3 \
  --ema_alpha 0.999 \
  --consistency_weight 0.05 \
  --unlabeled_subsample 2000 \
  --lambda_reg 0.2 \
  --calibration_weight 0.3 \
  --interval_weight 0.5 \
  --checkpoint_dir /path/to/ICEL

# -------------------------------------------------------------------------------------------------------
#train baselines


# Plain MSE
!python /path/to/training/train_baselines.py \
  --mode plain_mse \
  --seed 0 \
  --select_smooth 3 \
  --root_dir /path/to/labeled_all_data \
  --annotation /path/to/ann_tune_train_val_test.csv \
  --backbone convnext_small \
  --batch_size 8 \
  --img_size 448 \
  --warmup_epochs 20 --warmup_lr 1e-3 --warmup_patience 8 \
  --mt_epochs 180 --mt_lr 1e-4 --patience 40 --weight_decay 1e-3 \
  --checkpoint_dir /path/to/baselines_448_seeded/plain_mse

# MC Dropout 
!python /path/to/training/train_baselines.py \ \
  --mode mc_dropout --seed 0 --select_smooth 3 \
  --root_dir /path/to/labeled_all_data \
  --annotation /path/to/ann_tune_train_val_test.csv \
  --backbone convnext_small --batch_size 8 --img_size 448 \
  --warmup_epochs 20 --warmup_lr 1e-3 --warmup_patience 8 \
  --mt_epochs 180 --mt_lr 1e-4 --patience 40 --weight_decay 1e-3 \
  --checkpoint_dir /path/to/baselines_448_seeded/mc_dropout


# EDR supervised 
!python /path/to/training/train_baselines.py \
  --mode edr_supervised --seed 0 --select_smooth 3 \
  --root_dir /path/to/labeled_all_data \
  --annotation /path/to/ann_tune_train_val_test.csv \
  --backbone convnext_small --batch_size 8 --img_size 448 \
  --warmup_epochs 20 --warmup_lr 1e-3 --warmup_patience 8 --lambda_reg 0.2 \
  --mt_epochs 180 --mt_lr 1e-4 --patience 40 --weight_decay 1e-3 \
  --checkpoint_dir /path/to/baselines_448_seeded/edr_sup


# EDR + Mean Teacher
!python /path/to/training/train_baselines.py \
--mode edr_mt --seed 0 --select_smooth 3 \
  --root_dir /path/to/labeled_all_data \
  --annotation /path/to/ann_tune_train_val_test.csv \
  --unlabeled_dir /path/to/unlabeled_all_data \
  --backbone convnext_small --batch_size 8 --img_size 448 \
  --warmup_epochs 20 --warmup_lr 1e-3 --warmup_patience 8 \
  --mt_epochs 180 --mt_lr 1e-4 --patience 40 --weight_decay 1e-3 \
  --ema_alpha 0.999 --consistency_weight 0.05 --unlabeled_subsample 2000 \
  --lambda_reg 0.2 \
 --checkpoint_dir /path/to/baselines_448_seeded/edr_mt


#train ablation
#Repeat with --config A2, A3, A4, A6, A7

!python /path/to/training/train_ablation.py \
      --seed 0 --select_smooth 3 \
      --root_dir /path/to/labeled_all_data \
      --annotation /path/to/ann_tune_train_val_test.csv \
      --unlabeled_dir /path/to/unlabeled_all_data \
      --base_dir /path/to/ablation_448_seeded \
      --config A7 \
      --batch_size 8 \
      --img_size 448 \
      --warmup_lr 1e-3 \
      --warmup_patience 8 \
      --mt_epochs 180 \
      --mt_lr 1e-4 \
      --patience 40 \
      --weight_decay 1e-3 \
      --unlabeled_subsample 2000


#train ablation A8


!python /path/to/training/train_ablation_A8.py \
  --seed 0 --select_smooth 3 \
  --root_dir /path/to/labeled_all_data \
  --annotation /path/to/ann_tune_train_val_test.csv \
  --unlabeled_dir /path/to/unlabeled_all_data \
  --backbone convnext_small --batch_size 8 --img_size 448 \
  --warmup_epochs 20 --warmup_lr 1e-3 --warmup_patience 8 \
  --mt_epochs 180 --mt_lr 1e-4 --patience 40 \
  --weight_decay 1e-3 --ema_alpha 0.999 \
  --consistency_weight 0.05 --lambda_reg 0.2 \
  --calibration_weight 0.3 --interval_weight 0.5 \
  --unlabeled_subsample 2000 \
  --beta_floor 1e-4 \
  --checkpoint_dir /path/to/ablation_448_seeded/checkpoints_ablation_A8_no_beta_floor



#train uncertainty baselines

# Gaussian NLL  
!python train_uncertainty_baseline.py \
--method gaussian --seed 0 \
--root_dir            /path/to/labeled_all_data \
--annotation          /path/to/annotation.csv \
--unlabeled_dir       /path/to/unlabeled_all_data \
--batch_size 8 --img_size 448 \
--warmup_epochs 20 --warmup_lr 1e-3 --mt_epochs 180 --mt_lr 1e-4 \
--weight_decay 1e-3 --consistency_weight 0.05 \
--checkpoint_dir /path/to/gaussian_nll \


# Quantile regression (base for CQR)
!python train_uncertainty_baseline.py
--method quantile --seed 0 \
--root_dir            /path/to/labeled_all_data \
--annotation          /path/to/annotation.csv \
--unlabeled_dir       /path/to/unlabeled_all_data \
--batch_size 8 --img_size 448 \
--warmup_epochs 20 --warmup_lr 1e-3 --mt_epochs 180 --mt_lr 1e-4 \
--weight_decay 1e-3 --consistency_weight 0.05
--cuncertainty_baseline /path/to/quantile


# Beta-floor sweep training
for BF in 0.1 0.25 1.0; do
!python /path/to/training/train_variable_beta.py \
  --seed 0 --select_smooth 3 --deterministic \
  --beta_floor $BF \
  --root_dir /path/to/labeled_all_data \
  --annotation /path/to/ann_tune_train_val_test.csv \
  --unlabeled_dir /path/to/unlabeled_all_data \
  --backbone convnext_small --batch_size 8 --img_size 448 \
  --warmup_epochs 20 --warmup_lr 1e-3 --warmup_patience 8 \
  --mt_epochs 180 --mt_lr 1e-4 --patience 40 \
  --weight_decay 1e-3 --ema_alpha 0.999 --consistency_weight 0.05 \
  --unlabeled_subsample 2000 --lambda_reg 0.2 \
  --calibration_weight 0.3 --interval_weight 0.5 \
  --checkpoint_dir /path/to/beta_sweep/betafloor_${BF}
done

#field finetuning

python field_finetune.py \
    --lab_ckpt   /path/to/ICEL_lab_best_model.pth \
    --train_csv  /path/to/field_train.csv \
    --test_csv   /path/to/field_test.csv \
    --root_dir   /path/to/field_data \
    --model_file models/evidential_cnn.py \
    --out_dir    field_finetune_out/ \
    --epochs 40 --lr 1e-4


# -------------------------------------------------------------------------------------------------------

#evaluate ICEL model

!python /path/to/evaluation/eval.py \
  --checkpoint /path/to/ICEL/best_model.pth \
  --root_dir /path/to/labeled_all_data \
  --annotation /path/to/annotation.csv \
  --img_size 448 --tta \
  --output_dir /path/to/ICEL_output

#evaluate baselines

#plain mse
!python /path/to/evaluation/eval_plain_mse.py \
  --checkpoint /path/to/plain_mse_best_model.pth \
  --root_dir /path/to/labeled_all_data \
  --annotation /path/to/annotation.csv \
  --img_size 448 --tta \
  --output_dir /path/to/plain_mse_output



#mc-dropout

!python /path/to/evaluation/eval_mc_dropout.py \
  --checkpoint /path/to/mc_dropout_best_model.pth \
  --root_dir /path/to/labeled_all_data \
  --annotation /path/to/annotation.csv \
  --img_size 448 --tta  --mc_samples 50 \
  --output_dir /path/to/mc_dropout_output

#edr-supervised

#edt+MT



#evaluate ablation


#for A2, A3, A4, A6, A7, A8
!python /path/to/evaluation/eval_fixed_patched.py \
  --checkpoint /path/to/ablation_448/checkpoints_ablation_A2_no_warmup/best_model.pth \
  --root_dir /path/to/labeled_all_data \
  --annotation /path/annotation.csv \
  --img_size 448 --tta \
  --output_dir /path/to/ouput_ablation_A2


# for A5
python /path/to/evaluation/eval.py \
  --checkpoint /path/to/ICEL/best_model.pth \
  --root_dir /path/to/labeled_all_data \
  --annotation /path/to/annotation.csv \
  --img_size 448 \
  --output_dir /path/to/ouput_ablation_A5

#evaluate beta variable models (for all beta values)

!python /path/to/evaluation/eval.py \
  --checkpoint /path/to/beta_variable_best_model.pth \
  --root_dir /path/to/labeled_all_data \
  --annotation /path/to/annotation.csv \
  --img_size 448 --tta \
  --output_dir /path/to/beta_variable_output


#evaluation uncertainty baselines

#for quantile

!python /path/to/evaluation/eval_uncertainty_baseline.py \
  --checkpoint /path/to/quantile/best_model.pth \
  --model_file /path/to/models/evidential_cnn.py \
  --root_dir   /path/to/labeled_all_data \
  --annotation /path/to/annotation.csv \
  --calib_csv  /path/to/calibration.csv \
  --img_size 448 --tta \
  --output_dir /path/to/calibration_eval_quantile_seed0/


#for gaussian NLL
!python /path/to/evaluation/eval_uncertainty_baseline.py \
  --checkpoint /path/to/gaussian_nll/best_model.pth \
  --model_file /path/to/odels/evidential_cnn.py \
  --root_dir   /path/to/labeled_all_data \
  --annotation /path/to/annotation.csv \
  --img_size 448 --tta \
  --output_dir /path/to/calibration_eval_gaussian_seed0/



# -------------------------------------------------------------------------------------------------------


#analysis


#conformal baselines
!python /path/to/conformal_baselines.py \
    --val_csv  /path/to/ICEL_on_val_predictions.csv \
    --test_csv /path/to/ICEL_predictions.csv \
    --coverage 0.95


 # Paired bootstrap: ICEL vs rebuilt conformal baselines (ΔIS)
!python /path/to/analysis/paired_bootstrap.py \
  --val_csv /path/to/eval_outputs/plain_mse/val_predictions.csv \
  --test_csv /path/to/eval_outputs/plain_mse/predictions.csv \
  --coverage 0.95


# Gaussian-NLL \delta IS vs ICEL
!python /path/to/paired_bootstrap_preformed.py \
  --icel_csv     /path/to/ICEL_predictions.csv \
  --baseline_csv /path/to/gaussian_nll_predictions.csv \
  --name "Gaussian NLL" --B 2000 --coverage 0.95

# Quantile-regression ΔIS vs ICEL
!python /path/to/paired_bootstrap_preformed.py \
  --icel_csv     /path/to/ICEL_predictions.csv \
  --baseline_csv /path/to/quantile_predictions.csv \
  --name "Quantile regression" --B 2000 --coverage 0.95

#shift auroc
!python /path/to/analysis/shift_auroc.py \
  /path/to/ICEL_output/predictions.csv \
  --mode in_vs_shift --in-dist B_2022_rep1 B_2023_rep3 \
  --shift A_2023-Stress --unc total_unc


# Constant-width capability demo (flat selective prediction, 0.500 shift AUROC)
!python /path/to/analysis/baseline_capability.py \
  --val_csv /path/to/eval_outputs/plain_mse/val_predictions.csv \
  --test_csv /path/to/eval_outputs/plain_mse/predictions.csv \
  --coverage 0.95 --shift_group TTU_2023-Stress --unc_col total_unc


# Risk-coverage AURC  -> SI figure + AURC numbers
python /path/to/analysis/aurc_analysis.py \
  --pred_csv /path/to/eval_outputs/icel_predictions.csv \
  --out_prefix aurc

# Plot-level ranking figure (Spearman, top-20% overlap)
python /path/to/analysis/make_ranking_figure.py \
  /path/to/eval_outputs/icel_predictions.csv


# ICEL interval score
!python /path/to/analysis/interval_score.py \
  --csv /path/to/ICEL_output/predictions.csv \
  --coverage 0.95 --bootstrap 2000 --group_col source


