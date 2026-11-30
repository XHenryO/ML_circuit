import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import pandas as pd
from tqdm import tqdm

from utils.io_tools import seed_everything
from utils.visual_utils import plot_relative_error_distribution, plot_relative_error_distribution_with_stats
from utils.model_utils import load_data, load_model, forward_and_extract, unnormalize_and_store
from utils.compute_metrics import aggregate_metrics, update_per_metric_rel_errors, compute_relative_errors


seed_everything(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate(model, val_loader, scalers, global_perf_dict):
    num_metrics = len(global_perf_dict)
    true_all = [[] for _ in range(num_metrics)]
    pred_all = [[] for _ in range(num_metrics)]
    sample_errors = []

    # 字典:每个performance metric是一个key, 对应value是一个数组,包含了对应sample里的rel err
    rel_errors_by_metric = {name: [] for name in global_perf_dict}

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluating Test", leave=False):
            # mask是那个标志着有没有对应的perf metrics， 有=1， 没有=0
            # 这里的y_true / pred, 是数组形式
            y_pred, y_true, mask = forward_and_extract(model, batch)
            # 把 GNN 预测的 Performance 从标准化数值恢复成真实物理数值
            # 把有效的预测值和真实值分别收集起来，方便后面计算误差指标
            y_pred, y_true, true_all, pred_all = unnormalize_and_store(
                y_pred, y_true, mask, scalers, true_all, pred_all
            )

            # batch_rel,包含rel error的数组;    [256,16]
            # valid就是mask
            # batch_sample_errors = sum rel / num    [256,1]
            batch_rel, batch_valid, batch_sample_errors = compute_relative_errors(y_pred, y_true, mask)
            sample_errors.extend(batch_sample_errors)

            # 把当前 Batch 的二维误差矩阵，按照性能指标拆分，并累积到一个字典中
            update_per_metric_rel_errors(rel_errors_by_metric, batch_rel, batch_valid, global_perf_dict)

    # 是一个 List（列表），其中每个元素都是字典,保存了各个perf metric对应的unit，R2, MAE,RMSE,Rel err
    metrics = aggregate_metrics(true_all, pred_all, sample_errors, global_perf_dict, rel_errors_by_metric)
    return pd.DataFrame(metrics), sample_errors, rel_errors_by_metric


def main():

    test_plots = PROJECT_ROOT / "plots" / "test_rel_err"
    heldout_plots = PROJECT_ROOT / "plots" / "heldout_rel_err"
    results_dir = PROJECT_ROOT / "results"
    for directory in (test_plots, heldout_plots, results_dir):
        directory.mkdir(parents=True, exist_ok=True)

    test_loader, heldout_loader, scalers, global_perf_list = load_data()
    model = load_model(device)

    df, errs, rel_errors_by_metric = evaluate(model, test_loader, scalers, global_perf_list)
    plot_relative_error_distribution_with_stats(errs, save_path=test_plots / "test_rel_err.pdf")
    for k in list(rel_errors_by_metric.keys()):
        plot_relative_error_distribution_with_stats(rel_errors_by_metric[k], title=f'{k}', save_path=test_plots / f"{k}.pdf")
    
    df_heldout, errs_heldout, heldout_rel_errors_by_metric = evaluate(model, heldout_loader, scalers, global_perf_list)
    plot_relative_error_distribution_with_stats(errs_heldout, save_path=heldout_plots / "heldout_rel_err.pdf")
    for k in list(heldout_rel_errors_by_metric.keys()):
        if not heldout_rel_errors_by_metric[k]:
            continue
        plot_relative_error_distribution_with_stats(heldout_rel_errors_by_metric[k], title=f'{k}', save_path=heldout_plots / f"{k}.pdf")

    # Display and save
    print("\n📊 GNN Evaluation on Test Set")
    print(df.to_string(index=False))
    df.to_csv(results_dir / "gnn_test_metrics.csv", index=False)

    # Display and save
    print("\n📊 GNN Evaluation on Heldout Set")
    print(df_heldout.to_string(index=False))
    df_heldout.to_csv(results_dir / "gnn_heldout_metrics.csv", index=False)

if __name__ == "__main__":
    main()
