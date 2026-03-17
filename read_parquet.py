#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
从 parquet 文件中读取第一组数据（第一行）

用法：
python read_first_parquet.py --file /path/to/file.parquet
"""

import argparse
import pandas as pd


def read_first_row(parquet_path):
    # 读取 parquet
    df = pd.read_parquet(parquet_path)

    print("数据总行数:", len(df))
    print("字段:", df.columns.tolist())

    # 取第一行
    first_row = df.iloc[0]

    print("\n=== 第一组数据 ===")
    print(first_row)

    return first_row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True, help="parquet 文件路径")
    args = parser.parse_args()

    read_first_row(args.file)