# modules/feature_engineering.py
import pandas as pd
import re


def preprocess_house_data(df):
    """对宁波二手房数据进行特征工程，返回增强后的DataFrame（保留原始列）"""
    df = df.copy()

    # 1. 成交价格（万元）作为目标变量
    if '成交价格' in df.columns:
        df['总价_万'] = pd.to_numeric(df['成交价格'], errors='coerce')

    # 2. 单价（元/平）
    if '元/平' in df.columns:
        df['单价'] = pd.to_numeric(df['元/平'], errors='coerce')

    # 3. 建筑面积 → 去掉 '㎡' 转为 float
    if '建筑面积' in df.columns:
        df['建筑面积'] = df['建筑面积'].astype(str).str.replace('㎡', '').str.strip()
        df['建筑面积'] = pd.to_numeric(df['建筑面积'], errors='coerce')

    # 4. 卧室数：从房屋户型中提取 (例如 "3室2厅" → 3)
    if '房屋户型' in df.columns:
        def extract_bedrooms(room_str):
            if pd.isna(room_str):
                return None
            match = re.search(r'(\d+)室', str(room_str))
            return int(match.group(1)) if match else None

        df['卧室数'] = df['房屋户型'].apply(extract_bedrooms)

    # 5. 厅数（可选，但也可以保留）
    if '房屋户型' in df.columns:
        def extract_halls(room_str):
            if pd.isna(room_str):
                return None
            match = re.search(r'(\d+)厅', str(room_str))
            return int(match.group(1)) if match else None

        df['厅数'] = df['房屋户型'].apply(extract_halls)

    # 6. 总楼层数：从所在楼层提取 (例如 "中楼层 (共6层)" → 6)
    if '所在楼层' in df.columns:
        def extract_total_floors(floor_str):
            if pd.isna(floor_str):
                return None
            match = re.search(r'共(\d+)层', str(floor_str))
            return int(match.group(1)) if match else None

        df['总楼层'] = df['所在楼层'].apply(extract_total_floors)

        # 楼层位置编码：低=0, 中=1, 高=2
        def encode_floor_pos(floor_str):
            if pd.isna(floor_str):
                return 1
            s = str(floor_str)
            if '低楼层' in s:
                return 0
            elif '中楼层' in s:
                return 1
            elif '高楼层' in s:
                return 2
            else:
                return 1

        df['楼层编码'] = df['所在楼层'].apply(encode_floor_pos)

    # 7. 房龄 (假设成交年份从成交时间中提取，若无则用2021)
    if '建成年代' in df.columns:
        df['建成年代'] = pd.to_numeric(df['建成年代'], errors='coerce')
        # 尝试从成交时间提取年份
        if '成交时间' in df.columns:
            df['成交年份'] = df['成交时间'].astype(str).str[:4]
            df['成交年份'] = pd.to_numeric(df['成交年份'], errors='coerce')
            # 若成交年份缺失，默认2021
            df['成交年份'] = df['成交年份'].fillna(2021)
        else:
            df['成交年份'] = 2021
        df['房龄'] = df['成交年份'] - df['建成年代']
        df['房龄'] = df['房龄'].clip(lower=0)

    # 8. 电梯：有电梯=1，无电梯=0
    if '配备电梯' in df.columns:
        df['有电梯'] = df['配备电梯'].apply(lambda x: 1 if str(x).strip() == '有' else 0)

    # 9. 装修情况：可编码 (毛坯=0, 简装=1, 精装=2)
    if '装修情况' in df.columns:
        deco_map = {'毛坯': 0, '简装': 1, '精装': 2, '其他': 1}
        df['装修编码'] = df['装修情况'].map(deco_map).fillna(1)

    # 10. 梯户比例（可选，可提取每梯几户作为密度特征）
    if '梯户比例' in df.columns:
        def extract_ti_hu(ratio):
            if pd.isna(ratio):
                return None
            s = str(ratio).strip()
            
            # 处理中文数字：一梯两户 -> 1梯2户
            chinese_nums = {'一': '1', '二': '2', '三': '3', '四': '4', '五': '5', 
                          '六': '6', '七': '7', '八': '8', '九': '9', '十': '10',
                          '两': '2'}  # 特别注意："两"也要转换为"2"
            for cn, num in chinese_nums.items():
                s = s.replace(cn, num)
            
            # 提取数字
            parts = s.replace('梯', ' ').replace('户', '').split()
            if len(parts) == 2:
                try:
                    return int(parts[0]) / int(parts[1])  # 梯/户，值越小越拥挤
                except:
                    return None
            return None

        df['梯户比'] = df['梯户比例'].apply(extract_ti_hu)

    # 11. 区域：提取区级行政区（例如海曙区、江北区）
    if '区' in df.columns:
        df['区域'] = df['区'].astype(str)

    # 12. 其他可能有用的数值特征：成交周期(天)、调价次数、带看次数、关注人数、浏览次
    for col in ['成交周期（天）', '调价（次）', '带看（次）', '关注（人）', '浏览（次）']:
        if col in df.columns:
            new_name = col.replace('（', '_').replace('）', '').replace('天', '_天').replace('次', '_次').replace('人',
                                                                                                                '_人')
            df[new_name] = pd.to_numeric(df[col], errors='coerce')

    # 13. 是否复式：从户型结构或房屋户型中判断
    if '户型结构' in df.columns:
        df['是否复式'] = df['户型结构'].apply(lambda x: 1 if str(x) == '复式' else 0)
    elif '房屋户型' in df.columns:
        df['是否复式'] = df['房屋户型'].apply(lambda x: 1 if '复式' in str(x) else 0)
    else:
        df['是否复式'] = 0

    return df