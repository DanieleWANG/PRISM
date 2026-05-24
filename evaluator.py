import numpy as np
import pandas as pd


def _topk_indices(values, mask, k):
    ranked = np.argsort(values)
    topk = []
    for j in range(1, len(ranked) + 1):
        idx = int(ranked[-j])
        if mask[idx] < 0.5:
            continue
        topk.append(idx)
        if len(topk) >= k:
            break
    return topk


def evaluate(prediction, ground_truth, mask, top_ks=(10,), report=False):
    del report
    assert ground_truth.shape == prediction.shape, 'shape mis-match'

    top_ks = sorted({int(k) for k in top_ks if int(k) > 0})
    if not top_ks:
        top_ks = [10]
    metric_ks = sorted(set(top_ks + [5, 10]))

    performance = {}
    # mse
    performance['mse'] = np.linalg.norm((prediction - ground_truth) * mask) ** 2 / np.sum(mask)

    # IC
    df_pred = pd.DataFrame(prediction * mask)
    df_gt = pd.DataFrame(ground_truth * mask)

    ic = []
    rank_ic = []
    mrr_top = 0.0
    all_miss_days_top = 0
    sharpe_map = {k: [] for k in metric_ks}
    prec_map = {k: [] for k in metric_ks}

    for i in range(prediction.shape[1]):
        ic.append(df_pred[i].corr(df_gt[i]))
        valid = mask[:, i] > 0.5
        if np.sum(valid) > 1:
            rank_pred = pd.Series(prediction[valid, i]).rank(method='average')
            rank_gt_series = pd.Series(ground_truth[valid, i]).rank(method='average')
            rank_ic.append(rank_pred.corr(rank_gt_series))
        else:
            rank_ic.append(np.nan)

        gt_rank = np.argsort(ground_truth[:, i])
        pred_rank = np.argsort(prediction[:, i])

        gt_top1 = None
        for j in range(1, prediction.shape[0] + 1):
            cur_rank = int(gt_rank[-j])
            if mask[cur_rank][i] < 0.5:
                continue
            gt_top1 = cur_rank
            break

        pre_top1 = None
        for j in range(1, prediction.shape[0] + 1):
            cur_rank = int(pred_rank[-j])
            if mask[cur_rank][i] < 0.5:
                continue
            pre_top1 = cur_rank
            break

        top1_pos_in_gt = 0
        for j in range(1, prediction.shape[0] + 1):
            cur_rank = int(gt_rank[-j])
            if mask[cur_rank][i] < 0.5:
                continue
            else:
                top1_pos_in_gt += 1
                if pre_top1 is not None and cur_rank == pre_top1:
                    break
        if top1_pos_in_gt == 0:
            all_miss_days_top += 1
        else:
            mrr_top += 1.0 / top1_pos_in_gt

        valid_cnt = np.sum(mask[:, i] > 0.5)
        denom_prec_default = max(1, int(valid_cnt))

        for k in metric_ks:
            pre_top = _topk_indices(prediction[:, i], mask[:, i], k)
            gt_top = set(_topk_indices(ground_truth[:, i], mask[:, i], k))

            prec = 0.0
            for idx in pre_top:
                prec += float(ground_truth[idx][i] >= 0)
            denom = float(max(1, min(k, int(valid_cnt))))
            prec_map[k].append(prec / denom)

            selected_ret = [ground_truth[idx][i] for idx in pre_top]
            real_ret = np.mean(selected_ret) if selected_ret else 0.0
            sharpe_map[k].append(real_ret)

    ic = np.array(ic, dtype=np.float64)
    rank_ic = np.array(rank_ic, dtype=np.float64)
    performance['IC'] = np.nanmean(ic)
    performance['RIC'] = np.nanmean(ic) / (np.std(ic) + 1e-12)
    performance['RankIC'] = np.nanmean(rank_ic)
    performance['RankICIR'] = np.nanmean(rank_ic) / (np.std(rank_ic) + 1e-12)

    for k in metric_ks:
        sharpe_vals = np.array(sharpe_map[k], dtype=np.float64)
        performance[f'sharpe_{k}'] = (np.mean(sharpe_vals) / (np.std(sharpe_vals) + 1e-12)) * 15.87
        performance[f'prec_{k}'] = float(np.mean(prec_map[k]))

    # Keep legacy compatibility for existing log/print code.
    performance['prec_10'] = performance['prec_10']
    performance['sharpe5'] = performance['sharpe_5']
    performance['mrr_top'] = mrr_top / max(1, prediction.shape[1])
    performance['all_miss_days_top'] = all_miss_days_top
    return performance
