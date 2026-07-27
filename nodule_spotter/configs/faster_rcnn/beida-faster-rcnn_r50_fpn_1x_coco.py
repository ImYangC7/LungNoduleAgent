_base_ = [
    '../_base_/models/faster-rcnn_r50_fpn.py',
    '../_base_/datasets/beida_coco.py',
    '../_base_/schedules/schedule_1x.py', '../_base_/default_runtime.py'
]

work_dir = '/data3/wangchangmiao/jinhui/lnagent/nodule_spotter_run/beida-faster-rcnn'