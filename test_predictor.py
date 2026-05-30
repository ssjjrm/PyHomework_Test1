#!/usr/bin/env python3
"""
房价估算器测试脚本
用于快速诊断预测结果为 0 的问题
"""

import pandas as pd
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(__file__))

from modules.analyzer import predict_price
from modules.feature_engineering import preprocess_house_data

def test_with_sample_data():
    """使用示例数据测试预测功能"""
    print("=" * 60)
    print("🧪 房价估算器测试")
    print("=" * 60)
    
    # 创建示例数据（至少需要10条）
    print("\n📝 创建示例数据...")
    sample_data = {
        '小区': ['阳光城', '宁兴小区', '海曙花园', '江东府', '江北万达', 
                '鄞州印象', '镇海新城', '北仑滨海', '奉化溪口', '余姚城东',
                '慈溪杭州湾', '宁海桃源'],
        '成交价格': [251, 210, 320, 450, 280, 350, 290, 260, 230, 310, 380, 270],
        '元/平': [23416, 28966, 25000, 30000, 22000, 27000, 24000, 23000, 21000, 26000, 29000, 24500],
        '房屋户型': ['3室2厅1厨1卫', '3室1厅1厨1卫', '4室2厅', '3室2厅', '2室2厅',
                    '3室2厅', '2室1厅', '3室1厅', '2室2厅', '4室2厅', '3室2厅', '2室1厅'],
        '所在楼层': ['中楼层 (共6层)', '低楼层 (共6层)', '高楼层 (共18层)', '中楼层 (共12层)', '中楼层 (共6层)',
                    '高楼层 (共20层)', '低楼层 (共6层)', '中楼层 (共11层)', '中楼层 (共6层)', '高楼层 (共18层)',
                    '中楼层 (共15层)', '低楼层 (共6层)'],
        '建筑面积': ['106.85㎡', '72.5㎡', '128㎡', '150㎡', '95㎡',
                    '110㎡', '68㎡', '88㎡', '92㎡', '135㎡', '120㎡', '75㎡'],
        '建成年代': [2002, 2007, 2015, 2018, 2010, 2016, 2005, 2012, 2008, 2017, 2019, 2009],
        '配备电梯': ['无', '无', '有', '有', '无', '有', '无', '有', '无', '有', '有', '无'],
        '梯户比例': ['一梯两户', '一梯两户', '两梯四户', '两梯四户', '一梯两户',
                    '两梯四户', '一梯两户', '两梯四户', '一梯两户', '两梯四户',
                    '两梯四户', '一梯两户'],
        '区': ['海曙区', '海曙区', '江北区', '鄞州区', '江北区',
              '鄞州区', '镇海区', '北仑区', '奉化区', '余姚市',
              '慈溪市', '宁海县']
    }
    
    df = pd.DataFrame(sample_data)
    print(f"✅ 创建了 {len(df)} 条示例数据")
    
    # 应用特征工程
    print("\n⚙️  应用特征工程...")
    try:
        df_processed = preprocess_house_data(df)
        print(f"✅ 特征工程完成")
        print(f"   原始列数: {len(df.columns)}")
        print(f"   处理后列数: {len(df_processed.columns)}")
        print(f"   新增列: {set(df_processed.columns) - set(df.columns)}")
    except Exception as e:
        print(f"❌ 特征工程失败: {e}")
        return False
    
    # 显示处理后的数据概览
    print("\n📊 数据概览:")
    print(f"   行数: {len(df_processed)}")
    print(f"   列名: {df_processed.columns.tolist()}")
    
    # 检查关键列
    required_cols = ['总价_万', '建筑面积', '卧室数', '总楼层', '楼层编码', '梯户比']
    missing_cols = [col for col in required_cols if col not in df_processed.columns]
    
    if missing_cols:
        print(f"\n❌ 缺少必要的列: {missing_cols}")
        return False
    else:
        print(f"\n✅ 所有必要的列都存在")
    
    # 显示关键列的统计信息
    print("\n📈 关键列统计:")
    for col in required_cols:
        if col in df_processed.columns:
            non_null = df_processed[col].notna().sum()
            print(f"   {col}: {non_null} 条非空数据")
            if df_processed[col].dtype in ['float64', 'int64']:
                print(f"      均值: {df_processed[col].mean():.2f}, 范围: [{df_processed[col].min()}, {df_processed[col].max()}]")
    
    # 测试预测
    print("\n🔮 测试房价预测...")
    feature_cols = ['建筑面积', '卧室数', '总楼层', '楼层编码', '梯户比']
    input_values = {
        '建筑面积': 100,
        '卧室数': 3,
        '总楼层': 18,
        '楼层编码': 1,
        '梯户比': 0.33
    }
    
    print(f"   特征: {feature_cols}")
    print(f"   输入值: {input_values}")
    
    try:
        model, pred = predict_price(
            df_processed, 
            feature_cols, 
            target='总价_万', 
            input_values=input_values
        )
        
        if model is None or pred == 0:
            print(f"\n❌ 预测失败！结果为 0")
            print("\n请查看上面的 DEBUG 日志了解详细原因")
            return False
        else:
            print(f"\n✅ 预测成功！")
            print(f"   预测价格: {pred} 万元")
            print(f"   模型类型: {type(model).__name__}")
            return True
            
    except Exception as e:
        print(f"\n❌ 预测过程出错: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_data_requirements():
    """测试数据要求"""
    print("\n" + "=" * 60)
    print("📋 数据要求检查清单")
    print("=" * 60)
    
    requirements = [
        ("目标列", "总价_万 或 单价 或 成交价格", "必须存在至少一个价格列"),
        ("特征列", "建筑面积", "数值型，单位㎡"),
        ("特征列", "卧室数", "整数，从房屋户型提取"),
        ("特征列", "总楼层", "整数，从所在楼层提取"),
        ("特征列", "楼层编码", "0=低楼层, 1=中楼层, 2=高楼层"),
        ("特征列", "梯户比", "浮点数，如 2/6=0.33"),
        ("数据量", "至少 10 条完整数据", "去除缺失值后")
    ]
    
    for category, item, description in requirements:
        print(f"\n{category}: {item}")
        print(f"  说明: {description}")

if __name__ == '__main__':
    print("\n开始测试...\n")
    
    # 显示数据要求
    test_data_requirements()
    
    # 运行测试
    success = test_with_sample_data()
    
    print("\n" + "=" * 60)
    if success:
        print("✅ 测试通过！房价估算器工作正常")
    else:
        print("❌ 测试失败！请根据上面的日志排查问题")
        print("\n建议:")
        print("1. 检查是否上传了正确的数据文件")
        print("2. 确认数据包含必要的列")
        print("3. 查看终端的 DEBUG 日志")
        print("4. 参考《房价估算器问题排查.md》文档")
    print("=" * 60 + "\n")
    
    sys.exit(0 if success else 1)
