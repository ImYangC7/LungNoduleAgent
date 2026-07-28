_base_ = [
    '../_base_/models/faster-rcnn_r50_fpn.py',
    '../_base_/datasets/shenzhen_coco.py',
    '../_base_/schedules/schedule_1x.py', '../_base_/default_runtime.py'
]

work_dir = 'outputs/shenzhen-faster-rcnn'
