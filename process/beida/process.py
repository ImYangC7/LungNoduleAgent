#!/usr/bin/env python3
"""
读取病例表中的 ID 编号，再通过用户提供的映射表定位 CT 目录，mask 转为黑白 PNG（mask）
和image转为灰度 PNG（image）。最后保存的 PNG 结构如下：

输出结构：
  beida_processed/
    masks/
        {case_id}.png
    images/
        {case_id}.png
    cases.xlsx
    case_mapping.csv
"""

import os
import csv
import numpy as np
import nrrd
import pydicom
from PIL import Image

import argparse
import pandas as pd
import shutil

# 靶区目录 -> (CT目录, 输出子目录名)
CATEGORY_MAP = {
    '浸润前病变靶区': ('浸润前', '浸润前病变'),
    '浸润型腺癌靶区': ('浸润',   '浸润型腺癌'),
    '微浸润腺癌靶区': ('微浸润', '微浸润腺癌'),
}


# ── 读取 ID→姓名 映射表 ────────────────────────────────────────────────────────

def read_csv_mapping(csv_path):
    mapping = {}
    with open(csv_path, 'r', encoding='gbk', errors='replace') as f:
        reader = csv.reader(f)
        next(reader)  # 跳过表头
        for row in reader:
            if len(row) >= 2:
                case_id = row[0].strip()
                name = row[1].strip()
                mapping[case_id] = name
    return mapping


# ── 查找 DICOM 目录 ────────────────────────────────────────────────────────────

def find_dicom_dir(ct_base_dir, patient_name):
    """递归查找患者目录下所有含.DCM文件的目录"""
    patient_dir = os.path.join(ct_base_dir, patient_name)
    if not os.path.isdir(patient_dir):
        return None
    for root, dirs, files in os.walk(patient_dir):
        if any(f.upper().endswith('.DCM') for f in files):
            return root
    return None


# ── 加载 DICOM 序列 z 坐标索引 ────────────────────────────────────────────────

def load_dicom_z_index(dicom_dir):
    """返回 [(z_pos, filepath), ...] 按 z 排序"""
    entries = []
    for f in os.listdir(dicom_dir):
        if not f.upper().endswith('.DCM'):
            continue
        fpath = os.path.join(dicom_dir, f)
        try:
            ds = pydicom.dcmread(fpath, stop_before_pixels=True)
            z = float(ds.ImagePositionPatient[2])
            entries.append((z, fpath))
        except Exception:
            pass
    entries.sort(key=lambda x: x[0])
    return entries


def find_closest_dicom(dicom_index, target_z, tolerance=3.0):
    """找最近切片，距离超过 tolerance mm 则返回 None"""
    if not dicom_index:
        return None
    best_z, best_path = min(dicom_index, key=lambda x: abs(x[0] - target_z))
    if abs(best_z - target_z) <= tolerance:
        return best_path
    return None


# ── 图像转换 ──────────────────────────────────────────────────────────────────

def dicom_to_png(dcm_path, wc=-600, ww=1500):
    """DICOM → 8-bit 灰度 PIL Image（不做窗宽窗位，仅归一化）"""
    ds = pydicom.dcmread(dcm_path)
    arr = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, 'RescaleSlope', 1))
    intercept = float(getattr(ds, 'RescaleIntercept', 0))
    arr = arr * slope + intercept
    arr_min = arr.min()
    arr_max = arr.max()
    if arr_max > arr_min:
        arr = ((arr - arr_min) / (arr_max - arr_min) * 255).astype(np.uint8)
    else:
        arr = np.zeros_like(arr, dtype=np.uint8)
    return Image.fromarray(arr)


def mask_to_png(mask_2d):
    """二值掩码 → 黑白 PIL Image（前景白=255，背景黑=0）"""
    arr = (mask_2d > 0).astype(np.uint8) * 255
    return Image.fromarray(arr)


def process_case_with_index(case_id, seg_path, patient_name, out_dir, dicom_index):
        try:
            seg_data, seg_header = nrrd.read(seg_path)
        except Exception as e:
            print(f"  [ERROR] 读取 {seg_path} 失败: {e}")
            return 0

        nonzero_slices = [i for i in range(seg_data.shape[2]) if seg_data[:, :, i].any()]
        if not nonzero_slices:
            print(f"  [WARN]  {case_id}: seg.nrrd 无非零切片，跳过")
            return 0

        z_idx = nonzero_slices[0]
        dcm_path = None
        if z_idx < len(dicom_index):
            dcm_path = dicom_index[z_idx][1]
        if dcm_path:
            try:
                ct_img = dicom_to_png(dcm_path)
            except Exception as e:
                print(f"  [WARN]  {case_id} slice {z_idx}: DICOM 读取失败: {e}")
                return 0
            mask_slice = seg_data[:, :, z_idx].T
            mask_img = mask_to_png(mask_slice)
            mask_path = os.path.join(out_dir, 'masks', f'{case_id}.png')
            img_path = os.path.join(out_dir, 'images', f'{case_id}.png')
            os.makedirs(os.path.dirname(mask_path), exist_ok=True)
            os.makedirs(os.path.dirname(img_path), exist_ok=True)
            mask_img.save(mask_path)
            ct_img.save(img_path)
            return 1
        else:
            print(f"  [WARN]  {case_id} slice {z_idx}: 无匹配 DICOM，跳过该病例")
            return 0
# ── 单个病例处理 ───────────────────────────────────────────────────────────────

def process_case(case_id, seg_path, ct_base_dir, patient_name, out_dir, dicom_index=None):
    
    """
    读取 seg.nrrd，找非零切片，匹配 DICOM，保存 mask + image PNG。
    返回保存的切片数。
    """
    # 读取 seg.nrrd
    try:
        seg_data, seg_header = nrrd.read(seg_path)
    except Exception as e:
        print(f"  [ERROR] 读取 {seg_path} 失败: {e}")
        return 0

    # seg_data shape: (x, y, z)
    nonzero_slices = [i for i in range(seg_data.shape[2]) if seg_data[:, :, i].any()]
    if not nonzero_slices:
        print(f"  [WARN]  {case_id}: seg.nrrd 无非零切片，跳过")
        return 0

    # 从 header 获取 z 原点和间距
    space_origin = seg_header.get('space origin', np.zeros(3))
    space_dirs = seg_header.get('space directions', np.eye(3))
    z_origin = float(space_origin[2])
    z_spacing = abs(float(space_dirs[2][2]))

    # dicom_index 由主流程传入，若为None则跳过
    if dicom_index is None:
        print(f"  [WARN]  {case_id}: 未传入dicom_index，跳过")
        return 0

    # 只保存第一个非零切片
    z_idx = nonzero_slices[0]

    # 先判断DICOM是否有匹配
    dcm_path = None
    if z_idx < len(dicom_index):
        dcm_path = dicom_index[z_idx][1]
    if dcm_path:
        try:
            ct_img = dicom_to_png(dcm_path)
        except Exception as e:
            print(f"  [WARN]  {case_id} slice {z_idx}: DICOM 读取失败: {e}")
            return 0
        # 保存掩码
        mask_slice = seg_data[:, :, z_idx].T  # → (row=y, col=x)
        mask_img = mask_to_png(mask_slice)
        mask_path = os.path.join(out_dir, 'masks', f'{case_id}.png')
        os.makedirs(os.path.dirname(mask_path), exist_ok=True)
        mask_img.save(mask_path)
        # 保存 CT 图像
        img_path = os.path.join(out_dir, 'images', f'{case_id}.png')
        os.makedirs(os.path.dirname(img_path), exist_ok=True)
        ct_img.save(img_path)
        return 1
    else:
        print(f"  [WARN]  {case_id} slice {z_idx}: 无匹配 DICOM，跳过该病例")
        return 0


# ── 枚举所有病例 ───────────────────────────────────────────────────────────────

def iter_cases(mask_category_dir):
    """
    yield (case_id, seg_nrrd_path)
    兼容两种目录结构：
      - 子目录型（浸润前病变靶区）：{dir}/{case_id}/{case_id}.seg.nrrd
      - 平铺型（浸润型/微浸润型靶区）：{dir}/{case_id}.seg.nrrd
    """
    for entry in os.scandir(mask_category_dir):
        if entry.is_dir():
            # 子目录型
            case_id = entry.name
            seg_path = os.path.join(entry.path, f'{case_id}.seg.nrrd')
            if os.path.isfile(seg_path):
                yield case_id, seg_path
        elif entry.is_file() and entry.name.endswith('.seg.nrrd'):
            # 平铺型
            case_id = entry.name.replace('.seg.nrrd', '')
            yield case_id, entry.path


# ── 主流程 ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='beida mask/dicom to png')
    parser.add_argument('--base-dir', type=str, required=True,
                        help='原始 CT、mask 和映射文件的根目录')
    parser.add_argument('--output_dir', type=str, required=True, help='输出目录')
    parser.add_argument('--excel', type=str, required=True,
                        help='病例总表 Excel 路径')
    parser.add_argument('--mapping-csv', type=str, required=True,
                        help='病例 ID 到 CT 目录名的映射 CSV')
    args = parser.parse_args()
    base_dir = args.base_dir
    output_dir = args.output_dir
    excel_path = args.excel

    csv_path = args.mapping_csv
    id_to_name = read_csv_mapping(csv_path)
    print(f"匹配表加载完成，共 {len(id_to_name)} 条记录")
    df = pd.read_excel(excel_path)
    print(f"总表加载完成，共 {len(df)} 条记录")

    total_cases = 0
    total_slices = 0
    skipped = 0
    paired_rows = []
    for idx, row in df.iterrows():
        case_id = str(row['靶区名字']).strip()
        patient_name = id_to_name.get(case_id, '')
        if not patient_name:
            print(f"  [WARN]  {case_id}: 匹配表无姓名，跳过")
            skipped += 1
            continue

        # 查找mask（所有靶区目录）
        seg_path = None
        for mask_dir in ['浸润前病变靶区', '浸润型腺癌靶区', '微浸润腺癌靶区']:
            mask_base = os.path.join(base_dir, mask_dir)
            sub_dir = os.path.join(mask_base, case_id, f'{case_id}.seg.nrrd')
            flat_file = os.path.join(mask_base, f'{case_id}.seg.nrrd')
            if os.path.isfile(sub_dir):
                seg_path = sub_dir
                break
            elif os.path.isfile(flat_file):
                seg_path = flat_file
                break
        if not seg_path:
            print(f"  [WARN]  {case_id}: 未找到seg.nrrd文件，跳过")
            skipped += 1
            continue

        # 查找DICOM（所有CT目录）
        dicom_index = []
        for ct_dir in ['浸润前', '浸润', '微浸润']:
            ct_base = os.path.join(base_dir, ct_dir)
            dicom_dir = find_dicom_dir(ct_base, patient_name)
            if dicom_dir:
                dicom_index = load_dicom_z_index(dicom_dir)
                break
        if not dicom_index:
            print(f"  [WARN]  {case_id}: 未找到DICOM目录，跳过")
            skipped += 1
            continue

        n = process_case(case_id, seg_path, '', patient_name, output_dir, dicom_index=dicom_index)
        if n > 0:
            print(f"保存 {n} 张")
            total_slices += n
            total_cases += 1
            paired_rows.append(row)
        else:
            print("跳过")
            skipped += 1

    # 只保存配对成功的ID的表格数据
    if paired_rows:
        paired_df = df.loc[[r.name for r in paired_rows]]
        paired_df.to_excel(os.path.join(output_dir, os.path.basename(excel_path)), index=False)
    else:
        print("无配对成功的病例，未保存excel")
    shutil.copy2(csv_path, os.path.join(output_dir, os.path.basename(csv_path)))

    print(f"\n完成！共处理 {total_cases} 个病例，保存 {total_slices} 张切片，跳过 {skipped} 个。")
    print(f"输出目录：{output_dir}")


if __name__ == '__main__':
    main()
