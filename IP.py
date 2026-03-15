import time
from scapy.all import sniff, IP, TCP, UDP, ICMP
import pandas as pd
import numpy as np

# --------------------------
# 配置项
# --------------------------
TARGET_IP = "192.168.183.2"  # 替换为你要检测的目标IP（局域网/公网IP）
SNAP_TIME = 30  # 抓包持续时间（秒），可根据需求调整
MODEL_FEATURES = [  # 你的模型输入特征维度（需和训练时完全一致！）
    'total_packets',  # 总包数
    'sent_bytes',  # 发送字节数
    'recv_bytes',  # 接收字节数
    'total_connections',  # 总连接数（不同目标IP数）
    'tcp_count',  # TCP协议包数
    'udp_count',  # UDP协议包数
    'icmp_count',  # ICMP协议包数
    'avg_packet_size',  # 平均包大小（字节）
    'sent_rate',  # 发送速率（字节/秒）
    'recv_rate',  # 接收速率（字节/秒）
    # 可根据你的实际训练特征继续添加（如目的端口统计、TCP标志位等）
]

# --------------------------
# 全局变量：用于统计该IP的流量特征
# --------------------------
ip_stats = {
    'total_packets': 0,
    'sent_bytes': 0,
    'recv_bytes': 0,
    'total_connections': set(),  # 用集合存储不同的目标IP（避免重复计数）
    'tcp_count': 0,
    'udp_count': 0,
    'icmp_count': 0,
    'total_size_sent': 0,
    'total_size_recv': 0,
    'total_size': 0,
}


# --------------------------
# 回调函数：处理每个抓到的数据包
# --------------------------
def packet_handler(packet):
    global ip_stats

    if IP in packet:
        src_ip = packet[IP].src
        dst_ip = packet[IP].dst
        packet_size = len(packet)

        # 判断该包是否与目标IP相关（源或目标）
        if src_ip == TARGET_IP or dst_ip == TARGET_IP:
            ip_stats['total_packets'] += 1
            ip_stats['total_size'] += packet_size

            # 发送/接收字节统计
            if src_ip == TARGET_IP:  # 该IP是源（发送）
                ip_stats['sent_bytes'] += packet_size
                ip_stats['total_size_sent'] += packet_size
            if dst_ip == TARGET_IP:  # 该IP是目标（接收）
                ip_stats['recv_bytes'] += packet_size
                ip_stats['total_size_recv'] += packet_size

            # 协议类型统计
            if TCP in packet:
                ip_stats['tcp_count'] += 1
            elif UDP in packet:
                ip_stats['udp_count'] += 1
            elif ICMP in packet:
                ip_stats['icmp_count'] += 1

            # 连接数统计（不同目标IP算一个连接）
            if src_ip == TARGET_IP:
                ip_stats['total_connections'].add(dst_ip)
            elif dst_ip == TARGET_IP:
                ip_stats['total_connections'].add(src_ip)


# --------------------------
# 主函数：启动抓包并提取特征
# --------------------------
def capture_and_extract_features(target_ip, duration_sec):
    global ip_stats

    print(f"[*] 开始抓取 IP {target_ip} 的流量，持续 {duration_sec} 秒...")
    ip_stats = {  # 重置统计变量
        'total_packets': 0,
        'sent_bytes': 0,
        'recv_bytes': 0,
        'total_connections': set(),
        'tcp_count': 0,
        'udp_count': 0,
        'icmp_count': 0,
        'total_size_sent': 0,
        'total_size_recv': 0,
        'total_size': 0,
    }

    # 启动Scapy抓包（过滤器：只抓目标IP相关的流量）
    filter_str = f"host {target_ip}"  # Scapy的BPF语法，等效于 "src host {ip} or dst host {ip}"
    packets = sniff(filter=filter_str, prn=packet_handler, timeout=duration_sec)

    # 计算衍生特征
    total_connections = len(ip_stats['total_connections'])  # 去重后的连接数
    avg_packet_size = ip_stats['total_size'] / ip_stats['total_packets'] if ip_stats['total_packets'] > 0 else 0
    sent_rate = ip_stats['sent_bytes'] / duration_sec if duration_sec > 0 else 0
    recv_rate = ip_stats['recv_bytes'] / duration_sec if duration_sec > 0 else 0

    # 构造特征向量（按你的模型输入顺序！必须和训练时一致）
    features = [
        ip_stats['total_packets'],  # 总包数
        ip_stats['sent_bytes'],  # 发送字节数
        ip_stats['recv_bytes'],  # 接收字节数
        total_connections,  # 总连接数
        ip_stats['tcp_count'],  # TCP包数
        ip_stats['udp_count'],  # UDP包数
        ip_stats['icmp_count'],  # ICMP包数
        avg_packet_size,  # 平均包大小
        sent_rate,  # 发送速率
        recv_rate,  # 接收速率
        # 如果你的模型有其他特征（如目的端口统计、协议占比等），在此继续添加！
    ]

    # 确保特征维度与模型输入层匹配（例如你的模型输入层是10维，则features需为10个值）
    # 若特征数量不足，需补0或调整模型；若过多，需删减
    features = features[:len(MODEL_FEATURES)]  # 按MODEL_FEATURES定义的维度截取

    print("[+] 抓包完成，提取的特征向量：", features)
    return features


# --------------------------
# 执行示例
# --------------------------
if __name__ == "__main__":
    target_ip = TARGET_IP  # 输入你要检测的IP
    duration = SNAP_TIME  # 抓包时长（秒）

    try:
        features = capture_and_extract_features(target_ip, duration)
        print("\n=== 最终特征向量（用于模型输入）===")
        print(features)

        # TODO：下一步将此features输入你的XGBoost/RandomForest模型，得到分类结果（正常/恶意）
        # 我可继续帮你写模型推理代码！

    except Exception as e:
        print(f"[-] 抓包失败：{e}")
        print("提示：请确保以管理员权限运行脚本（Windows需管理员，Linux/macOS需sudo）")