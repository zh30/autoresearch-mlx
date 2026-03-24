#!/usr/bin/env python3
"""
加密货币数据集准备工具
======================
从多个来源获取加密货币数据并转换为训练格式

功能：
1. 获取真实市场价格数据 (OHLCV + 技术指标)
2. 生成专业的交易分析对话数据
3. 转换为 mlx-tune 训练格式 (JSONL)

Usage:
    python prepare_crypto_data.py                    # 获取默认数据
    python prepare_crypto_data.py --coins BTC ETH    # 指定币种
    python prepare_crypto_data.py --days 30         # 指定天数
    python prepare_crypto_data.py --output my_data   # 指定输出文件
"""

import os
import sys
import json
import time
import argparse
import random
from datetime import datetime, timedelta
from pathlib import Path

# 确保使用正确的 Python 环境
PYTHON_ENV = "/Users/henry/code/learn-mlx/mlx_env/bin/python3"

# ============================================================================
# 数据源配置
# ============================================================================

SUPPORTED_COINS = {
    "BTC": "bitcoin",
    "ETH": "ethereum", 
    "SOL": "solana",
    "BNB": "binancecoin",
    "XRP": "ripple",
    "ADA": "cardano",
    "DOGE": "dogecoin",
    "AVAX": "avalanche-2",
    "DOT": "polkadot",
    "LINK": "chainlink",
}

DEFAULT_COINS = ["BTC", "ETH", "SOL"]
DEFAULT_DAYS = 30
DEFAULT_OUTPUT = "crypto_data.jsonl"
SYSTEM_PROMPT = "你是一个专业的加密货币市场分析师，擅长技术分析、价格预测和投资策略建议。"

# ============================================================================
# 技术指标分析函数
# ============================================================================

def calculate_rsi(prices, period=14):
    """计算 RSI"""
    deltas = [prices[i] - prices[i-1] for i in range(1, len(prices))]
    gains = [d if d > 0 else 0 for d in deltas]
    losses = [-d if d < 0 else 0 for d in deltas]
    
    if len(gains) < period:
        return 50
    
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    
    if avg_loss == 0:
        return 100
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def calculate_sma(prices, period):
    """计算简单移动平均"""
    if len(prices) < period:
        return sum(prices) / len(prices)
    return sum(prices[-period:]) / period

def calculate_ema(prices, period):
    """计算指数移动平均"""
    if len(prices) < period:
        return sum(prices) / len(prices)
    
    multiplier = 2 / (period + 1)
    ema = sum(prices[:period]) / period
    
    for price in prices[period:]:
        ema = (price - ema) * multiplier + ema
    
    return ema

def calculate_macd(prices, fast=12, slow=26, signal=9):
    """计算 MACD"""
    if len(prices) < slow:
        return 0, 0, 0
    
    ema_fast = calculate_ema(prices, fast)
    ema_slow = calculate_ema(prices, slow)
    macd_line = ema_fast - ema_slow
    
    # Signal line 需要 MACD 历史数据，简化为只用 MACD
    return macd_line, 0, 0

def get_market_sentiment(rsi, price_change_pct):
    """判断市场情绪"""
    if rsi > 70:
        sentiment = "极度贪婪"
    elif rsi > 60:
        sentiment = "贪婪"
    elif rsi > 40:
        sentiment = "中性"
    elif rsi > 30:
        sentiment = "恐惧"
    else:
        sentiment = "极度恐惧"
    
    if price_change_pct > 5:
        trend = "强势上涨"
    elif price_change_pct > 2:
        trend = "上涨"
    elif price_change_pct > -2:
        trend = "横盘"
    elif price_change_pct > -5:
        trend = "下跌"
    else:
        trend = "强势下跌"
    
    return sentiment, trend

# ============================================================================
# 交易分析对话生成
# ============================================================================

TRADING_TEMPLATES = [
    {
        "instruction": "分析 {coin} 当前走势",
        "response": "{coin} 技术分析：\n\n当前价格 ${price}，24小时{change_str} {change_pct}%。\n\n技术指标：\n- RSI(14): {rsi:.1f} ({rsi_status})\n- SMA20: ${sma20:.2f}\n- EMA50: ${ema50:.2f}\n- MACD: {macd_str}\n\n市场情绪：{sentiment}，{trend}\n\n关键支撑位：${support1:.0f} / ${support2:.0f}\n关键阻力位：${resistance1:.0f} / ${resistance2:.0f}\n\n交易建议：{advice}"
    },
    {
        "instruction": "{coin} 现在能买吗？价格 {price}",
        "response": "基于技术分析评估 {coin}：\n\n【技术面】\nRSI {rsi:.1f} 处于 {rsi_zone} 区域\n价格 {price_above_sma} SMA20 (${sma20:.2f})\n趋势强度：{trend_strength}\n\n【综合建议】\n{advice}\n\n风险提示：以上仅为技术分析，不构成投资建议。请DYOR。"
    },
    {
        "instruction": "预测 {coin} 短期走势",
        "response": "{coin} 短期走势预测：\n\n当前市况：{sentiment}，{trend}\n24小时成交量：{volume_level}\n\n【走势判断】\n{trend} 概率较高\n短期支撑：${support1:.0f}\n短期阻力：${resistance1:.0f}\n\n【关键因素】\n1. RSI 指标显示 {rsi_signal}\n2. MACD {macd_signal}\n3. 价格位于 {price_channel}通道\n\n【操作建议】\n{action_advice}"
    },
    {
        "instruction": "{coin} 支撑位和阻力位在哪？",
        "response": "{coin} 关键技术位：\n\n【支撑位】\n一级支撑：${support1:.0f}\n二级支撑：${support2:.0f}\n强支撑（如果跌破）：${strong_support:.0f}\n\n【阻力位】\n一级阻力：${resistance1:.0f}\n二级阻力：${resistance2:.0f}\n强阻力（如果突破）：${strong_resistance:.0f}\n\n【当前价格位置】\n价格 ${price} {price_position}\n\n交易策略：{strategy}"
    },
    {
        "instruction": "分析 {coin} 的投资价值",
        "response": "{coin} 投资价值分析：\n\n【价格位置】\n当前价格：${price}\n24小时变化：{change_pct}% ({change_str})\n市值：{market_cap}\n\n【技术面评估】\n趋势：{overall_trend}\n动量：{momentum}\n波动性：{volatility}\n\n【风险评估】\nRSI {rsi_status}\n价格 {price_valuation}\n\n【综合评分】\n长期投资吸引力：{attractiveness}\n短期交易机会：{trading_opportunity}\n\n注：投资有风险，决策需谨慎。"
    },
]

def generate_analysis_response(coin, price, change_pct, rsi, sma20, ema50, macd, volume_level, use_templates=True):
    """生成完整的分析回复"""
    
    # 计算额外指标
    support1 = price * 0.97
    support2 = price * 0.93
    strong_support = price * 0.85
    resistance1 = price * 1.03
    resistance2 = price * 1.07
    strong_resistance = price * 1.15
    
    change_str = "上涨" if change_pct >= 0 else "下跌"
    
    # RSI 状态
    if rsi > 70:
        rsi_status = "超买区域"
        rsi_zone = "超买"
        rsi_signal = "过热，可能回调"
    elif rsi > 60:
        rsi_status = "偏强"
        rsi_zone = "偏强"
        rsi_signal = "偏强但未超买"
    elif rsi > 40:
        rsi_status = "中性"
        rsi_zone = "中性"
        rsi_signal = "无明显方向"
    elif rsi > 30:
        rsi_status = "偏弱"
        rsi_zone = "偏弱"
        rsi_signal = "偏弱但未超卖"
    else:
        rsi_status = "超卖区域"
        rsi_zone = "超卖"
        rsi_signal = "超卖，可能反弹"
    
    sentiment, trend = get_market_sentiment(rsi, change_pct)
    
    # MACD 信号
    macd_val, _, _ = macd
    if macd_val > 0:
        macd_str = "金叉（看涨）"
        macd_signal = "形成金叉，看涨信号"
    else:
        macd_str = "死叉（看跌）"
        macd_signal = "形成死叉，看跌信号"
    
    # 交易建议
    if rsi > 70 and change_pct > 3:
        advice = "注意风险，RSI 超买且涨幅较大，考虑部分止盈"
        action_advice = "建议观望或轻仓，避免追高"
        trend_strength = "强势但可能回调"
        strategy = "阻力位附近可考虑分批减仓，回调后再补回"
    elif rsi < 30 and change_pct < -3:
        advice = "超卖区域，可能存在反弹机会，但需等企稳信号"
        action_advice = "可小仓位试探性买入，严格止损"
        trend_strength = "弱势但可能反弹"
        strategy = "支撑位附近可考虑分批建仓"
    elif rsi > 60:
        advice = "偏强走势，可继续持有但不建议追高"
        action_advice = "持有为主，回调可加仓"
        trend_strength = "偏强"
        strategy = "回调到支撑位加仓"
    elif rsi < 40:
        advice = "偏弱走势，观望为主，不建议抄底"
        action_advice = "耐心等待企稳"
        trend_strength = "偏弱"
        strategy = "等待突破信号再入场"
    else:
        advice = "区间震荡，高抛低吸为主"
        action_advice = "区间操作，快进快出"
        trend_strength = "中性"
        strategy = "支撑位买入，阻力位卖出"
    
    # 投资评估
    if change_pct > 5:
        overall_trend = "强势上涨"
        momentum = "强劲"
    elif change_pct > 0:
        overall_trend = "温和上涨"
        momentum = "温和"
    elif change_pct > -5:
        overall_trend = "温和下跌"
        momentum = "疲软"
    else:
        overall_trend = "大幅下跌"
        momentum = "极弱"
    
    volatility = "高" if abs(change_pct) > 5 else "中" if abs(change_pct) > 2 else "低"
    
    if rsi < 40 and change_pct < -3:
        attractiveness = "较高（超卖反弹预期）"
        trading_opportunity = "较好（短线机会）"
    elif rsi > 70:
        attractiveness = "较低（估值偏高）"
        trading_opportunity = "一般（追高风险大）"
    else:
        attractiveness = "中等"
        trading_opportunity = "中等"
    
    market_cap_rank = random.choice(["前5", "前10", "前20", "中等"])
    market_cap = f"${price * random.uniform(1e7, 1e9):,.0f}"
    
    # 计算模板中需要的额外变量
    price_above_sma = "高于" if price > sma20 else "低于"
    price_channel = "上升" if price > sma20 else "下降"
    
    price_diff_pct = abs(price - support1) / support1
    if price_diff_pct < 0.02:
        price_position = "接近支撑位"
    elif price_diff_pct < 0.05:
        price_position = "处于中间区域"
    else:
        price_position = "接近阻力位"
    
    if rsi > 75:
        price_valuation = "严重高估"
    elif rsi > 65:
        price_valuation = "偏高"
    elif rsi > 35:
        price_valuation = "合理"
    elif rsi > 25:
        price_valuation = "偏低"
    else:
        price_valuation = "严重低估"
    
    # 填充模板
    template = random.choice(TRADING_TEMPLATES)
    
    # 预计算所有值
    format_kwargs = {
        "coin": coin,
        "price": f"{price:.2f}",
        "change_pct": f"{abs(change_pct):.2f}",
        "change_str": change_str,
        "rsi": rsi,
        "rsi_status": rsi_status,
        "rsi_zone": rsi_zone,
        "rsi_signal": rsi_signal,
        "sma20": sma20,
        "ema50": ema50,
        "macd_str": macd_str,
        "macd_signal": macd_signal,
        "sentiment": sentiment,
        "trend": trend,
        "support1": support1,
        "support2": support2,
        "strong_support": strong_support,
        "resistance1": resistance1,
        "resistance2": resistance2,
        "strong_resistance": strong_resistance,
        "advice": advice,
        "action_advice": action_advice,
        "trend_strength": trend_strength,
        "strategy": strategy,
        "volume_level": volume_level,
        "overall_trend": overall_trend,
        "momentum": momentum,
        "volatility": volatility,
        "attractiveness": attractiveness,
        "trading_opportunity": trading_opportunity,
        "market_cap": market_cap,
        "price_above_sma": price_above_sma,
        "price_channel": price_channel,
        "price_position": price_position,
        "price_valuation": price_valuation,
    }
    
    response = template["response"].format(**format_kwargs)
    
    return response

def generate_user_question(coin, price, use_templates=True):
    """生成用户问题"""
    questions = [
        f"分析一下 {coin} 当前走势，现在价格 {price}",
        f"{coin} 能买吗？价格 {price}",
        f"预测 {coin} 短期走势",
        f"{coin} 支撑位和阻力位在哪？",
        f"分析 {coin} 的投资价值",
        f"{coin} 现在行情怎么样？",
        f"帮我看看 {coin}，价格 {price}",
        f"{coin} 接下来怎么走？",
        f"对 {coin} 有什么建议？价格 {price}",
        f"分析一下 {coin} 的技术面",
    ]
    return random.choice(questions)

# ============================================================================
# 数据生成（使用模拟数据）
# ============================================================================

def generate_crypto_data(coins, days):
    """
    生成加密货币分析数据
    由于无法访问真实API，使用模拟数据
    """
    print(f"生成 {len(coins)} 个币种，近 {days} 天的分析数据...")
    
    all_data = []
    
    for coin in coins:
        coin_id = SUPPORTED_COINS.get(coin, coin.lower())
        print(f"  处理 {coin} ({coin_id})...")
        
        # 基础价格（模拟）
        base_price = {
            "BTC": 67500,
            "ETH": 3450,
            "SOL": 145,
            "BNB": 605,
            "XRP": 0.62,
            "ADA": 0.48,
            "DOGE": 0.165,
            "AVAX": 38.5,
            "DOT": 7.8,
            "LINK": 18.2,
        }.get(coin, 100)
        
        # 生成每日数据点
        prices = []
        num_points = min(days * 24, 720)  # 最多720个点
        
        current_price = base_price * random.uniform(0.9, 1.1)
        
        for i in range(num_points):
            # 模拟价格波动
            change = random.gauss(0, 0.02)
            current_price *= (1 + change)
            prices.append(current_price)
        
        # 生成多轮对话
        num_conversations = random.randint(50, 150)
        
        for _ in range(num_conversations):
            # 随机选择价格点
            idx = random.randint(50, len(prices) - 1)
            price = prices[idx]
            
            # 计算指标
            recent_prices = prices[max(0, idx-50):idx+1]
            rsi = calculate_rsi(recent_prices)
            sma20 = calculate_sma(recent_prices, 20)
            ema50 = calculate_ema(recent_prices, 50)
            macd = calculate_macd(recent_prices)
            
            # 价格变化
            if idx > 0:
                change_pct = (price - prices[idx-1]) / prices[idx-1] * 100
            else:
                change_pct = 0
            
            # 成交量
            volume_level = random.choice(["较高", "正常", "较低", "放量", "缩量"])
            
            # 生成问答
            user_question = generate_user_question(coin, price)
            assistant_response = generate_analysis_response(
                coin, price, change_pct, rsi, sma20, ema50, macd, volume_level
            )
            
            # 构建消息格式
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_question},
                {"role": "assistant", "content": assistant_response}
            ]
            
            all_data.append({"messages": messages})
    
    return all_data

# ============================================================================
# 数据保存
# ============================================================================

def save_to_jsonl(data, output_path):
    """保存为 JSONL 格式"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"\n数据已保存到: {output_path}")
    print(f"共 {len(data)} 条训练数据")

def count_tokens(output_path):
    """估算 token 数量"""
    with open(output_path, 'r', encoding='utf-8') as f:
        total_chars = sum(len(line) for line in f)
    # 粗略估算：中文约2字符/token，英文约4字符/token
    estimated_tokens = total_chars // 3
    print(f"估算 token 数量: ~{estimated_tokens:,}")

# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="加密货币数据集准备工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python prepare_crypto_data.py                    # 默认设置
  python prepare_crypto_data.py --coins BTC ETH   # 指定币种
  python prepare_crypto_data.py --days 30          # 生成30天数据
  python prepare_crypto_data.py --output my_data  # 指定输出文件
  python prepare_crypto_data.py --preview          # 预览数据
        """
    )
    
    parser.add_argument(
        "--coins",
        nargs="+",
        default=DEFAULT_COINS,
        choices=list(SUPPORTED_COINS.keys()),
        help=f"要处理的加密货币（默认: {DEFAULT_COINS}）"
    )
    
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_DAYS,
        help=f"数据时间范围天数（默认: {DEFAULT_DAYS}）"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT,
        help=f"输出文件路径（默认: {DEFAULT_OUTPUT}）"
    )
    
    parser.add_argument(
        "--preview",
        action="store_true",
        help="只预览，不保存文件"
    )
    
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="限制生成样本数量"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("加密货币数据集准备工具")
    print("=" * 60)
    print(f"币种: {args.coins}")
    print(f"天数: {args.days}")
    print(f"输出: {args.output}")
    print("=" * 60)
    print()
    
    # 生成数据
    data = generate_crypto_data(args.coins, args.days)
    
    # 限制样本数量
    if args.num_samples:
        data = data[:args.num_samples]
    
    # 预览
    if args.preview:
        print("\n【数据预览】")
        print("-" * 40)
        for i, item in enumerate(data[:3]):
            print(f"\n样本 {i+1}:")
            for msg in item["messages"]:
                role = msg["role"]
                content = msg["content"]
                if len(content) > 150:
                    content = content[:150] + "..."
                print(f"  [{role}]: {content}")
        print("-" * 40)
    
    # 保存
    if not args.preview:
        save_to_jsonl(data, args.output)
        count_tokens(args.output)
        
        # 统计
        print("\n【统计信息】")
        total_messages = sum(len(item["messages"]) for item in data)
        avg_length = sum(len(item["messages"][-1]["content"]) for item in data) / len(data)
        print(f"  总对话数: {len(data)}")
        print(f"  总消息数: {total_messages}")
        print(f"  平均回复长度: {avg_length:.0f} 字符")
        
        # 币种分布
        print("\n  币种分布:")
        for coin in args.coins:
            count = sum(1 for item in data if item["messages"][1]["content"].startswith(f"分析一下 {coin}") or 
                                        item["messages"][1]["content"].startswith(f"{coin}"))
            print(f"    {coin}: {count}")
    
    print("\n" + "=" * 60)
    print("完成！")
    print("=" * 60)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
