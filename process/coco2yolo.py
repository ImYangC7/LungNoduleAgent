import os
import json
from tqdm import tqdm


import argparse

def parse_args():
    parser = argparse.ArgumentParser(description='COCO转YOLO格式，支持train/val/test同时处理')
    parser.add_argument('--splits', nargs='+', default=['train','val','test'],
                        help='要处理的数据集分割，支持train val test')
    parser.add_argument('--coco_dir', type=str, default='/data3/wangchangmiao/jinhui/lnagent/beida_coco',
                        help='COCO标注文件所在目录')
    parser.add_argument('--img_dir', type=str, default='/data3/wangchangmiao/jinhui/lnagent/beida_processed/images',
                        help='原始图片目录')
    parser.add_argument('--out_dir', type=str, default='lo' \
    'beida_processed/dataset',
                        help='输出YOLO数据集根目录')
    return parser.parse_args()

def coco2yolo_bbox(bbox, img_w, img_h):
    x, y, w, h = bbox
    x_c = x + w / 2
    y_c = y + h / 2
    return [
        x_c / img_w,
        y_c / img_h,
        w / img_w,
        h / img_h
    ]


def process_split(split, coco_dir, img_dir, out_dir):
    ann_file = os.path.join(coco_dir, f'instances_{split}.json')
    yolo_img_dir = os.path.join(out_dir, split, 'images')
    yolo_label_dir = os.path.join(out_dir, split, 'labels')
    os.makedirs(yolo_img_dir, exist_ok=True)
    os.makedirs(yolo_label_dir, exist_ok=True)
    if not os.path.exists(ann_file):
        print(f'警告: 未找到 {ann_file}，跳过 {split}')
        return
    with open(ann_file, 'r') as f:
        coco = json.load(f)
    images = {img['id']: img for img in coco['images']}
    cat2idx = {cat['id']: i for i, cat in enumerate(coco['categories'])}
    imgid2anns = {}
    for ann in coco['annotations']:
        imgid2anns.setdefault(ann['image_id'], []).append(ann)
    for img_id, img in tqdm(images.items(), desc=f'Processing {split}'):        
        img_name = img['file_name']
        img_w, img_h = img['width'], img['height']
        anns = imgid2anns.get(img_id, [])
        yolo_lines = []
        for ann in anns:
            if ann.get('iscrowd', 0):
                continue
            cat_idx = cat2idx[ann['category_id']]
            bbox = coco2yolo_bbox(ann['bbox'], img_w, img_h)
            yolo_line = f"{cat_idx} {' '.join(f'{v:.6f}' for v in bbox)}"
            yolo_lines.append(yolo_line)
        label_path = os.path.join(yolo_label_dir, os.path.splitext(img_name)[0] + '.txt')
        with open(label_path, 'w') as f:
            f.write('\n'.join(yolo_lines))
        src_img = os.path.join(img_dir, img_name)
        dst_img = os.path.join(yolo_img_dir, img_name)
        if not os.path.exists(dst_img):
            try:
                os.symlink(src_img, dst_img)
            except Exception:
                import shutil
                shutil.copy(src_img, dst_img)

def main():
    args = parse_args()
    for split in args.splits:
        process_split(split, args.coco_dir, args.img_dir, args.out_dir)

if __name__ == '__main__':
    main()
