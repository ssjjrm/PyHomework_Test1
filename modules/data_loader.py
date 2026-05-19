import pandas as pd
import os


def load_data(file_path):
    """
    根据文件扩展名加载CSV或Excel文件
    返回: (DataFrame, 错误信息)
    """
    ext = os.path.splitext(file_path)[1].lower()
    try:
        if ext == '.csv':
            df = pd.read_csv(file_path, encoding='utf-8')
        elif ext in ('.xls', '.xlsx'):
            df = pd.read_excel(file_path)
        else:
            return None, f"不支持的文件格式: {ext}"
        return df, None
    except UnicodeDecodeError:
        # 尝试其他编码
        try:
            df = pd.read_csv(file_path, encoding='gbk')
            return df, None
        except Exception as e:
            return None, f"文件编码错误: {str(e)}"
    except Exception as e:
        return None, f"文件读取失败: {str(e)}"


def get_data_info(df):
    """
    获取数据集的基本信息摘要
    返回字典，包含列名、类型、缺失值统计等
    """
    info = {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
        'missing': df.isnull().sum().to_dict(),
        'missing_percent': (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        'numeric_columns': list(df.select_dtypes(include=['number']).columns),
        'categorical_columns': list(df.select_dtypes(include=['object', 'category']).columns),
        'preview': df.head(100).to_dict(orient='records')
    }
    return info


def generate_sample_data():
    """
    生成示例数据（用于演示，当用户没有数据时）
    包含：日期、销售额、客户数、产品类别、地区等
    """
    import numpy as np
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=200, freq='D')
    categories = ['电子产品', '服装', '食品', '图书', '家居']
    regions = ['北京', '上海', '广州', '深圳', '成都']

    df = pd.DataFrame({
        '日期': dates,
        '销售额': np.random.normal(5000, 1500, 200).round(2),
        '客户数': np.random.poisson(50, 200),
        '产品类别': np.random.choice(categories, 200),
        '地区': np.random.choice(regions, 200),
        '折扣率': np.random.uniform(0, 0.3, 200).round(2),
        '利润': np.random.normal(1000, 400, 200).round(2)
    })
    # 故意设置一些缺失值用于演示清洗功能
    df.loc[np.random.choice(200, 10), '销售额'] = np.nan
    df.loc[np.random.choice(200, 8), '利润'] = np.nan
    return df