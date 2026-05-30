import pandas as pd
import os
import math


def load_data(file_path):
    """加载数据文件，支持CSV/Excel格式"""
    ext = os.path.splitext(file_path)[1].lower()
    try:
        if ext == '.csv':
            try:
                df = pd.read_csv(file_path, encoding='utf-8', low_memory=False)
            except UnicodeDecodeError:
                df = pd.read_csv(file_path, encoding='gbk', low_memory=False)
        elif ext == '.xlsx':
            try:
                import openpyxl
            except ImportError:
                return None, "缺少openpyxl库"
            df = pd.read_excel(file_path, engine='openpyxl')
        elif ext == '.xls':
            try:
                import xlrd
            except ImportError:
                return None, "缺少xlrd库"
            df = pd.read_excel(file_path, engine='xlrd')
        else:
            return None, f"不支持的格式: {ext}"
        df.columns = df.columns.str.strip()
        return df, None
    except Exception as e:
        return None, f"读取失败: {str(e)}"


def get_data_info(df):
    """获取数据集信息（含NaN处理）"""
    preview_data = []
    for _, row in df.head(50).iterrows():
        record = {}
        for col in df.columns:
            val = row[col]
            record[col] = None if (pd.isna(val) or (isinstance(
                val, float) and (math.isinf(val) or math.isnan(val)))) else val
        preview_data.append(record)

    return {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
        'missing': {col: int(c) for col, c in df.isnull().sum().items()},
        'missing_percent': {col: round(float(p), 2) for col, p in (df.isnull().sum() / len(df) * 100).items()},
        'numeric_columns': list(df.select_dtypes(include=['number']).columns),
        'categorical_columns': list(df.select_dtypes(include=['object', 'category']).columns),
        'preview': preview_data
    }
