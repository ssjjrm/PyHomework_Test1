import pandas as pd
import numpy as np

"""
数据清洗模块 —— 处理缺失值与异常值
"""


def handle_missing_values(df, strategy='mean', columns=None, fill_value=None):
    """
    处理缺失值（优化版）
    strategy: 'mean'/'median'/'mode'/'drop'/'fill_value'
    columns: 要处理的列名列表，None表示所有列
    fill_value: 当strategy='fill_value'时使用的填充值

    返回: (清洗后的DataFrame, 处理报告字典)
    """
    df_clean = df.copy()
    report = {}

    # 未指定列时默认处理所有列
    if columns is None:
        columns = df.columns.tolist()

    for col in columns:
        # 该列无缺失值则跳过
        missing_count = df_clean[col].isnull().sum()
        if missing_count == 0:
            continue

        original_missing = missing_count

        if strategy == 'drop':
            # 删除该列含缺失值的行
            df_clean = df_clean.dropna(subset=[col])
            removed = original_missing - df_clean[col].isnull().sum()
            report[col] = f"删除了 {removed} 条含缺失值的记录"

        elif strategy == 'mean' and df_clean[col].dtype in ['int64', 'float64']:
            # 用均值填充（仅数值列）
            fill_val = df_clean[col].mean()
            df_clean[col].fillna(fill_val, inplace=True)
            report[col] = f"用均值 {fill_val:.2f} 填充 {original_missing} 个缺失值"

        elif strategy == 'median' and df_clean[col].dtype in ['int64', 'float64']:
            # 用中位数填充（仅数值列）
            fill_val = df_clean[col].median()
            df_clean[col].fillna(fill_val, inplace=True)
            report[col] = f"用中位数 {fill_val:.2f} 填充 {original_missing} 个缺失值"

        elif strategy == 'mode':
            # 用众数填充（数值/类别列均可）
            mode_vals = df_clean[col].mode()
            if len(mode_vals) > 0:
                fill_val = mode_vals[0]
                df_clean[col].fillna(fill_val, inplace=True)
                report[col] = f"用众数 '{fill_val}' 填充 {original_missing} 个缺失值"

        elif strategy == 'fill_value' and fill_value is not None:
            # 用指定固定值填充
            df_clean[col].fillna(fill_value, inplace=True)
            report[col] = f"用指定值 '{fill_value}' 填充 {original_missing} 个缺失值"

    return df_clean, report


def detect_outliers_iqr(df, column):
    """
    使用IQR方法检测异常值（优化版）
    返回: (异常值布尔掩码, 下界, 上界)
    """
    # 计算四分位数和四分位距
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    # 异常值定义为低于 Q1-1.5IQR 或高于 Q3+1.5IQR 的点
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
    return outliers, lower_bound, upper_bound


def detect_outliers_zscore(df, column, threshold=3):
    """
    使用Z-score方法检测异常值（优化版）

    Z = (x - μ) / σ，表示数据点偏离均值多少个标准差
    通常 |Z| > 3 视为异常值（正态分布下约 99.7% 数据在 ±3σ 内）
    """
    from scipy import stats
    # 计算 Z 分数（标准化后的值），取绝对值
    z_scores = np.abs(stats.zscore(df[column].dropna()))
    # 将 Z 分数映射回原始索引，保持与 df 对齐
    z_series = pd.Series(index=df[column].index, dtype=float)
    z_series[df[column].notna()] = z_scores
    # Z 分数超过阈值（默认3）视为异常值
    outliers = z_series > threshold
    return outliers


def remove_outliers(df, column, method='iqr'):
    """
    移除异常值行（优化版）
    返回: (清洗后的DataFrame, 被移除的数量)
    """
    if method == 'iqr':
        outliers, lb, ub = detect_outliers_iqr(df, column)
    else:
        outliers = detect_outliers_zscore(df, column)
        lb, ub = None, None

    removed_count = outliers.sum()
    # 取反筛选：保留非异常值行，同时返回被移除的数量
    return df[~outliers], int(removed_count)


def get_outlier_summary(df, numeric_columns):
    """
    获取所有数值列的异常值摘要（优化版）
    返回格式化的摘要信息
    """
    summary = {}
    for col in numeric_columns:
        # 仅处理数值列且非空行数 > 0 的列
        if df[col].dtype in ['int64', 'float64'] and df[col].notna().sum() > 0:
            outliers, lb, ub = detect_outliers_iqr(df, col)
            outlier_count = int(outliers.sum())
            if outlier_count > 0:  # 只返回有异常值的列
                summary[col] = {
                    'count': outlier_count,
                    'percent': round(outlier_count / len(df) * 100, 2),
                    'lower_bound': round(float(lb), 2),
                    'upper_bound': round(float(ub), 2)
                }
    return summary


def auto_clean_data(df):
    """
    一键自动清洗（增强版）
    """
    df_clean = df.copy()
    report = {
        "missing_filled": {},
        "outliers_removed": {},
        "summary": {}
    }

    # 1. 缺失值处理
    numeric_cols = df_clean.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df_clean.select_dtypes(
        include=['object', 'category']).columns.tolist()

    total_missing_before = df_clean.isnull().sum().sum()

    # 数值列用中位数填充
    for col in numeric_cols:
        missing_count = df_clean[col].isnull().sum()
        if missing_count > 0:
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
            report["missing_filled"][col] = f"用中位数 {median_val:.2f} 填充 {missing_count} 个缺失值"

    # 类别列用众数填充
    for col in categorical_cols:
        missing_count = df_clean[col].isnull().sum()
        if missing_count > 0:
            mode_vals = df_clean[col].mode()
            if len(mode_vals) > 0:
                mode_val = mode_vals[0]
                df_clean[col].fillna(mode_val, inplace=True)
                report["missing_filled"][col] = f"用众数 '{mode_val}' 填充 {missing_count} 个缺失值"
            else:
                df_clean[col].fillna("未知", inplace=True)
                report["missing_filled"][col] = f"用'未知'填充 {missing_count} 个缺失值"

    total_missing_after = df_clean.isnull().sum().sum()

    # 2. 异常值处理（IQR 方法，只处理数值列）
    rows_before_outlier = len(df_clean)
    total_outliers_removed = 0

    for col in numeric_cols:
        outliers, lb, ub = detect_outliers_iqr(df_clean, col)
        outlier_count = int(outliers.sum())

        # 只移除少于5%的异常值，避免过度清洗
        if outlier_count > 0 and outlier_count / len(df_clean) <= 0.05:
            df_clean = df_clean[~outliers].reset_index(drop=True)
            total_outliers_removed += outlier_count
            report["outliers_removed"][col] = f"移除了 {outlier_count} 个异常值 (范围: {lb:.2f} ~ {ub:.2f})"

    rows_after_outlier = len(df_clean)

    # 生成总结
    report["summary"] = {
        "total_missing_filled": int(total_missing_before - total_missing_after),
        "total_outliers_removed": total_outliers_removed,
        "rows_before": len(df),
        "rows_after": rows_after_outlier,
        "rows_removed": len(df) - rows_after_outlier
    }

    return df_clean, report
