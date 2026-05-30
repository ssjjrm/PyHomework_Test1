// 全局图表工具函数（可被其他页面共用）
// 当前版本由各页面独立管理图表实例，本文件可放置通用辅助函数

/**
 * 将 canvas 图表导出为 PNG 并下载
 * @param {EChartsInstance} chart - ECharts 实例
 * @param {string} filename - 下载文件名
 */
function downloadChartImage(chart, filename = 'chart.png') {
    if (!chart) return;
    const url = chart.getDataURL({ type: 'png', pixelRatio: 2 });
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
}

/**
 * 格式化数字精度
 * @param {number} val
 * @param {number} digits
 * @returns {string}
 */
function formatNumber(val, digits = 2) {
    if (typeof val === 'number') {
        return val.toFixed(digits);
    }
    return val;
}